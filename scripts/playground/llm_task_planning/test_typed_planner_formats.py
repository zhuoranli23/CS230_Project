"""CPU-only checks of the existing planner interfaces, without a new runtime."""

import ast
from collections import Counter
from contextlib import redirect_stdout
import copy
import hashlib
import io
import json
import os
from pathlib import Path
import pickle
import random
import re
import shutil
import subprocess
import tempfile
import types
import typing
import unittest
from unittest.mock import Mock

from PIL import Image

from . import llm_task_planning as p


ROOT = Path(__file__).resolve().parents[3]
SCRIPT = ROOT / "scripts/playground/finetune_unsloth_planner_pretraining.py"
OPEN = "The compartment is accessible."
CLOSED = "It is not that the compartment is accessible."
SHELF = "The parcel is on the shelf."
NOT_SHELF = "It is not that the parcel is on the shelf."
INSIDE = "The parcel is in the compartment."
NOT_INSIDE = "It is not that the parcel is in the compartment."
A = {"action_name": "unlock compartment", "manuality": "unimanual",
     "precondition": [CLOSED], "effect": [OPEN]}
B = {"action_name": "place parcel in compartment", "manuality": "unimanual",
     "precondition": [OPEN, SHELF], "effect": [INSIDE, NOT_SHELF]}
AB = {"action_name": "unlock compartment and place parcel in compartment",
      "manuality": "bimanual", "bimanual_type": "uncoordinated",
      "precondition": [CLOSED, SHELF], "effect": [OPEN, INSIDE, NOT_SHELF]}
COORDINATED = {"action_name": "align workpiece while holding fixture",
               "manuality": "bimanual", "bimanual_type": "coordinated",
               "precondition": ["The workpiece is in the fixture."],
               "effect": ["The workpiece is aligned."]}
GOAL = {"action_name": "goal is achieved", "precondition": [], "effect": []}
S0, SM, S1 = [CLOSED, SHELF, NOT_INSIDE], [OPEN, SHELF, NOT_INSIDE], [OPEN, INSIDE, NOT_SHELF]
CAT = [{"action_name": a["action_name"], "execution_variants": [{"manuality": "unimanual"}],
        "precondition": a["precondition"], "effect": a["effect"]} for a in (A, B)]
MODES = ((False, False), (False, True), (True, False))

KITCHEN_OPEN = "The food container is open."
KITCHEN_CLOSED = "It is not that the food container is open."
FOOD_CERAMIC = "The food is on the ceramic plate."
NOT_FOOD_CERAMIC = "It is not that the food is on the ceramic plate."
FOOD_CONTAINER = "The food is in the food container."
NOT_FOOD_CONTAINER = "It is not that the food is in the food container."
FOOD_PAPER = "The food is on the paper plate."
NOT_CLEAN = "It is not that the ceramic plate is clean."
KITCHEN_A = {"action_name": "open food container", "manuality": "unimanual",
             "precondition": [KITCHEN_CLOSED], "effect": [KITCHEN_OPEN]}
KITCHEN_B = {"action_name": "pour food from ceramic plate into food container", "manuality": "unimanual",
             "precondition": [KITCHEN_OPEN, FOOD_CERAMIC], "effect": [FOOD_CONTAINER, NOT_FOOD_CERAMIC]}
KITCHEN_AB = {"action_name": "open food container and pour food from ceramic plate into food container",
              "manuality": "bimanual", "bimanual_type": "uncoordinated",
              "precondition": [KITCHEN_CLOSED, FOOD_CERAMIC],
              "effect": [KITCHEN_OPEN, FOOD_CONTAINER, NOT_FOOD_CERAMIC]}
KITCHEN_COORDINATED = {"action_name": "wash ceramic plate with sponge",
                       "manuality": "bimanual", "bimanual_type": "coordinated",
                       "precondition": [NOT_CLEAN, "The ceramic plate is in the sink.",
                                        "The ceramic plate has soap suds.", "The faucet is on.",
                                        "The sponge is available."],
                       "effect": ["The ceramic plate is clean.", "It is not that the ceramic plate has soap suds."]}
KITCHEN_S0 = [KITCHEN_CLOSED, FOOD_CERAMIC, NOT_FOOD_CONTAINER, FOOD_PAPER, NOT_CLEAN]
KITCHEN_SM = [KITCHEN_OPEN, FOOD_CERAMIC, NOT_FOOD_CONTAINER, FOOD_PAPER, NOT_CLEAN]
KITCHEN_S1 = [KITCHEN_OPEN, FOOD_CONTAINER, NOT_FOOD_CERAMIC, FOOD_PAPER, NOT_CLEAN]
KITCHEN_CAT = [{"action_name": a["action_name"], "execution_variants": [{"manuality": "unimanual"}],
                "precondition": a["precondition"], "effect": a["effect"]} for a in (KITCHEN_A, KITCHEN_B)]


def load_cpu_interfaces():
    # Execute the actual functions/class without importing the CUDA/DDP launcher.
    wanted = {"PlanDataset", "build_planner_prompt", "convert_to_conversation",
              "extract_action_sequence", "_resolve_planner_behavior_flags", "_coerce_bool",
              "run_inference", "run_inference_gpt4o", "run_inference_ddp",
              "run_inference_gpt4o_ddp", "save_inference_results", "_shard_indices_round_robin"}
    tree = ast.parse(SCRIPT.read_text())
    nodes = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name in wanted]
    from paw.foundation_model.parsing import parse_json
    scope = {**vars(typing), "os": os, "json": json, "pickle": pickle, "random": random,
             "hashlib": hashlib, "shutil": shutil, "np": p.np, "Image": Image,
             "ListConfig": list, "IS_DIST": False, "RANK": 0,
             "torch": types.SimpleNamespace(distributed=types.SimpleNamespace(is_initialized=lambda: False)),
             "tqdm": lambda x, **kw: x, "rank0_print": lambda *args: None,
             "is_rank0": lambda: True, "ddp_all_gather_object": lambda x: [x],
             "create_operators_str": p.create_operators_str,
             "create_operators_str_no_pre_eff": p.create_operators_str_no_pre_eff,
             "llm_task_planning": p, "parse_json": parse_json}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(SCRIPT), "exec"), scope)
    return scope


def names_and_types(action):
    return {k: action[k] for k in ("action_name", "manuality", "bimanual_type") if k in action}


def fixture(root, video="workbench", manifest=True):
    root = Path(root)
    for mode in ("both_hands", "one_hand"):
        path = root / video / ("plan_step_001_to_plan_step_002__" + mode)
        path.mkdir(parents=True)
        sequence = [{"state": S0, "action": AB}, {"state": S1, "action": GOAL}]
        if mode == "one_hand":
            sequence = [{"state": S0, "action": A}, {"state": SM, "action": B}, {"state": S1, "action": GOAL}]
        data = {"belief_state": S0, "action_catalog": CAT, "action_history": [COORDINATED],
                "state_action_sequence": sequence, "trajectory_variant": {"secret": "SECRET_EXPANSION"},
                "goal_from_action_sequence": {"language_goal": "Store parcel. " +
                    ("You can use both hands." if mode == "both_hands" else "You can only use one hand.")}}
        for name, value in data.items():
            (path / (name + ".json")).write_text(json.dumps(value))
        Image.new("RGB", (8, 8), "green").save(path / "img_current_observation.png")
    if manifest:
        (root / "manifest.json").write_text(json.dumps({
            "version": "general-purpose-typed-bimanual-subsequences-v2", "video_names": [video],
            "data_dir": "/unavailable/original/machine"}))


def json_blocks(prompt):
    return [json.loads(b) for b in re.findall(r"```json\n(.*?)\n```", prompt, re.S)]


def formatted(prompt):
    return prompt.format(initial_state="[]", operators="INPUT_CATALOG", language_goal="INPUT_GOAL", prev_actions="[]")


class PromptTests(unittest.TestCase):
    def test_history_only_difference_and_format(self):
        for stem in ("VLM", "ABSTRACT_WORLD_MODEL", "BASELINE_NOPREEFF"):
            full = getattr(p, stem + "_TASK_PLANNING_PROMPT")
            no = getattr(p, stem + "_NOHISTORY_TASK_PLANNING_PROMPT")
            self.assertEqual(p._without_action_history(full), no)
            self.assertNotIn("{prev_actions}", no)
            for prompt in (full, no):
                self.assertTrue(json_blocks(formatted(prompt)))
                self.assertIn("Input Action Catalog Format", prompt)
                self.assertIn("Output Selected Action Format", prompt)
                self.assertNotIn("all possible", prompt)
                self.assertNotIn("noodles", prompt)

    def test_input_examples_match_actual_formatters(self):
        for stem in ("VLM", "ABSTRACT_WORLD_MODEL", "BASELINE_NOPREEFF"):
            prompt = formatted(getattr(p, stem + "_TASK_PLANNING_PROMPT"))
            example = re.search(r"```text\n(.*?)```", prompt, re.S)[1]
            formatter = p.create_operators_str_no_pre_eff if stem == "BASELINE_NOPREEFF" else p.create_operators_str
            catalog = KITCHEN_CAT if stem == "ABSTRACT_WORLD_MODEL" else CAT
            self.assertEqual(example, formatter(catalog))

    def test_formatter_types_and_legacy(self):
        multi = {**CAT[0], "execution_variants": [{"manuality": "unimanual"},
                 {"manuality": "bimanual", "bimanual_type": "coordinated"}]}
        legacy = {k: v for k, v in A.items() if k != "manuality"}
        catalog = [A, AB, COORDINATED, multi, legacy]
        for formatter in (p.create_operators_str, p.create_operators_str_no_pre_eff):
            before = copy.deepcopy(catalog)
            result = formatter(catalog)
            self.assertEqual(catalog, before)
            self.assertIn('execution_variants: ' + json.dumps(multi["execution_variants"]), result)
            self.assertIn("bimanual_type: coordinated", result)
            self.assertIn("bimanual_type: uncoordinated", result)
            self.assertNotIn("manuality", result.split("action 4:\n")[1])
            self.assertEqual(result.count("action_name: goal is achieved"), 1)
        baseline = p.create_operators_str_no_pre_eff(catalog)
        for predicate in (OPEN, CLOSED, SHELF, INSIDE):
            self.assertNotIn(predicate, baseline)
        self.assertNotIn("precondition:", baseline)
        self.assertEqual(p.create_operators_str_no_pre_eff([legacy]),
                         "action 0:\naction_name: unlock compartment\n\naction 1:\naction_name: goal is achieved\n\n")

    def test_baseline_examples_have_execution_types_only(self):
        prompt = p.BASELINE_NOPREEFF_TASK_PLANNING_PROMPT
        plan = json_blocks(formatted(prompt))[0]
        for pair in plan:
            self.assertEqual(set(pair), {"action"})
            a = pair["action"]
            self.assertEqual(a, names_and_types(a))
            if a["action_name"] != "goal is achieved":
                self.assertIn(a["manuality"], ("unimanual", "bimanual"))
                self.assertEqual("bimanual_type" in a, a["manuality"] == "bimanual")
        self.assertEqual(plan[-1]["action"], {"action_name": "goal is achieved"})
        self.assertIn("Never split\na coordinated", prompt)
        self.assertIn("previously executed actions do not have to satisfy", prompt)

    def test_paired_world_rollouts(self):
        prompt = formatted(p.ABSTRACT_WORLD_MODEL_TASK_PLANNING_PROMPT)
        paired = prompt.split("### Paired World-Model Rollout Examples", 1)[1].split("### Output Format", 1)[0]
        initial, both, one = json_blocks(paired)
        self.assertEqual(initial, KITCHEN_S0)
        self.assertEqual([pair["action"] for pair in both], [KITCHEN_AB, GOAL])
        self.assertEqual([pair["action"] for pair in one], [KITCHEN_A, KITCHEN_B, GOAL])
        self.assertEqual(one[1]["state"], KITCHEN_SM)
        for sequence in (both, one):
            self.assertEqual(sequence[0]["state"], KITCHEN_S0)
            self.assertEqual(sequence[-1]["state"], KITCHEN_S1)
            for pair in sequence:
                self.assertIn(FOOD_PAPER, pair["state"])
                self.assertIn(NOT_CLEAN, pair["state"])
            for current, after in zip(sequence, sequence[1:]):
                a = current["action"]
                self.assertLessEqual(set(a["precondition"]), set(current["state"]))
                state = set(current["state"])
                for effect in a["effect"]:
                    positive = effect.removeprefix("It is not that ")
                    opposite = (positive[0].upper() + positive[1:]) if effect.startswith("It is not that ") else "It is not that " + effect[0].lower() + effect[1:]
                    state.discard(opposite)
                    state.add(effect)
                self.assertEqual(state, set(after["state"]))
        self.assertNotIn(KITCHEN_OPEN, KITCHEN_AB["precondition"])
        self.assertFalse(set(KITCHEN_B["precondition"]).issubset(KITCHEN_S0))
        self.assertIn("coordinated action requiring simultaneous support has no such one-hand", paired)

    def test_world_kitchen_examples_and_food_identity(self):
        for prompt in (p.ABSTRACT_WORLD_MODEL_TASK_PLANNING_PROMPT,
                       p.ABSTRACT_WORLD_MODEL_NOHISTORY_TASK_PLANNING_PROMPT):
            text = formatted(prompt)
            illustrations = text.split("### Output Format (strict contract)", 1)[0]
            for other_domain in ("compartment", "parcel", "workpiece", "fixture", "shelf", "The pot", "predicate1"):
                self.assertNotIn(other_domain, illustrations)
            blocks = json_blocks(text)
            self.assertEqual(blocks[:3], [KITCHEN_A, KITCHEN_AB, KITCHEN_COORDINATED])
            self.assertIn("open fridge door and\n  move food container from countertop into fridge", text)
            for rule in ("can all be true simultaneously", "If food is already in the food container",
                         "exception is to cross-location exclusivity, not polarity",
                         "leave it unknown", "not assumptions about the current task input",
                         "Do not rename them food_1/food_2"):
                self.assertIn(rule, text)

    def test_world_output_format_is_generic_and_typed(self):
        for prompt in (p.ABSTRACT_WORLD_MODEL_TASK_PLANNING_PROMPT,
                       p.ABSTRACT_WORLD_MODEL_NOHISTORY_TASK_PLANNING_PROMPT):
            output = formatted(prompt).split("### Output Format (strict contract)", 1)[1].split("### Task Input", 1)[0]
            for domain_word in ("kitchen", "food", "plate", "faucet", "fridge", "compartment", "parcel"):
                self.assertNotRegex(output.lower(), r"\b" + re.escape(domain_word) + r"\b")
            blocks = json_blocks(output)
            self.assertEqual(len(blocks), 1)
            template = blocks[0]
            self.assertEqual(template, [
                {"state": ["predicate1", "predicate2", "..."], "action": {
                    "action_name": "action_name", "manuality": "unimanual",
                    "precondition": ["predicate1", "predicate2", "..."],
                    "effect": ["predicate1", "predicate2", "..."]}},
                {"state": ["predicate1", "predicate2", "..."], "action": GOAL}])
            for requirement in ('"manuality": "bimanual"', '"bimanual_type": "uncoordinated"',
                                '"bimanual_type": "coordinated"', "Unimanual actions omit bimanual_type",
                                "not execution_variants", "never emit ellipses or omitted steps"):
                self.assertIn(requirement, output)

    def test_world_model_core_preserved(self):
        original = subprocess.check_output(["git", "show", "HEAD:scripts/playground/llm_task_planning/llm_task_planning.py"], cwd=ROOT, text=True)
        node = next(n for n in ast.parse(original).body if isinstance(n, ast.Assign) and
                    any(isinstance(t, ast.Name) and t.id == "ABSTRACT_WORLD_MODEL_TASK_PLANNING_PROMPT" for t in n.targets))
        old, new = ast.literal_eval(node.value), p.ABSTRACT_WORLD_MODEL_TASK_PLANNING_PROMPT
        # Only illustrative predicates change; the negation rules stay verbatim.
        old = old.replace('(e.g., "It is not that X")', '(e.g., "It is not that the faucet is on.")')
        old = old.replace('(e.g., "X is true")', '(e.g., "The faucet is on.")')
        for title in ("Predicate Semantics and Negation", "Step-by-Step Planning and World Modeling (think silently; do not output reasoning)",
                      "Trajectory-Level Global Consistency Check (CRITICAL)", "Consistency Requirements"):
            section = lambda text: text.split("### " + title, 1)[1].split("\n### ", 1)[0].strip()
            self.assertEqual(section(old), section(new), title)
        for phrase in ("Action selection", "State transition prediction", "Full-state world modeling", "Unknown is not established",
                       "only from applying", "state inertia", "geometric conditions", "not establish an unsatisfied precondition",
                       "A must be applicable initially", "B must be applicable AFTER A", "Never serialize a coordinated"):
            self.assertIn(phrase, new)
        self.assertNotIn("Egocentric Image", new)


class InterfaceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.scope = load_cpu_interfaces()

    def test_manifest_and_legacy_loading(self):
        for video, manifest in (("workbench", True), ("IMG_legacy", False)):
            with self.subTest(video=video), tempfile.TemporaryDirectory() as d:
                fixture(d, video, manifest)
                dataset = self.scope["PlanDataset"](dataset_path=d, goal_from_action_sequence=True)
                self.assertEqual(len(dataset.examples), 2)
                self.assertEqual(dataset.task_ids, [video])

    def test_six_conversations_preserve_data_and_boundaries(self):
        with tempfile.TemporaryDirectory() as d:
            fixture(d)
            for baseline, world in MODES:
                for history in (True, False):
                    dataset = self.scope["PlanDataset"](dataset_path=d, goal_from_action_sequence=True,
                        is_baseline=baseline, planner_world_model=world, use_action_history=history)
                    for i, example in enumerate(dataset.examples):
                        chat = dataset.get_ft_dataset([i])[0]["messages"]
                        prompt = chat[0]["content"][0]["text"]
                        target = json_blocks(chat[1]["content"][0]["text"])[0]
                        source = Path(d) / example["task_id"] / example["plan_folder"]
                        raw = json.loads((source / "state_action_sequence.json").read_text())
                        expected = [{"action": names_and_types(x["action"])} for x in raw] if baseline else raw
                        self.assertEqual(target, expected)
                        self.assertEqual(any(x["type"] == "image" for x in chat[0]["content"]), not world)
                        self.assertEqual("#### Action History" in prompt, history)
                        self.assertNotIn("SECRET_EXPANSION", prompt)
                        self.assertNotIn("synthetic_midpoint", prompt)
                        self.assertNotIn("source_hand", example["action_catalog"])
                        if baseline:
                            self.assertNotIn("Current Belief State", prompt)
                            self.assertNotIn(SHELF, prompt)
                            self.assertEqual(json.loads(example["action_history"]), [names_and_types(COORDINATED)])
                        else:
                            self.assertEqual(json.loads(example["action_history"]), [COORDINATED])

    def test_baseline_loader_preserves_all_types_and_terminal(self):
        with tempfile.TemporaryDirectory() as d:
            fixture(d)
            source = Path(d) / "workbench/plan_step_001_to_plan_step_002__both_hands"
            legacy = {k: v for k, v in A.items() if k != "manuality"}
            actions = [A, AB, COORDINATED, legacy, GOAL]
            (source / "state_action_sequence.json").write_text(json.dumps([{"state": [], "action": a} for a in actions]))
            dataset = self.scope["PlanDataset"](dataset_path=d, goal_from_action_sequence=True, is_baseline=True)
            actual = json.loads(dataset.examples[0]["gt_plan"])
            self.assertEqual(actual, [{"action": names_and_types(a)} for a in actions])

    def test_original_inference_and_json_save_preserve_typed_output(self):
        with tempfile.TemporaryDirectory() as d, tempfile.TemporaryDirectory() as saved:
            fixture(d)
            for baseline, world in MODES:
                dataset = self.scope["PlanDataset"](dataset_path=d, goal_from_action_sequence=True,
                    is_baseline=baseline, planner_world_model=world)
                e = dataset.examples[0]
                answer = "```json\n" + e["gt_plan"] + "\n```"
                planner = types.SimpleNamespace(generate=Mock(return_value=answer))
                self.scope["multimodal_query"] = Mock(return_value=[answer])
                for entry in ("run_inference_ddp", "run_inference_gpt4o_ddp"):
                    args = {"planner": planner} if entry == "run_inference_ddp" else {}
                    postfix = f"{entry}_{baseline}_{world}"
                    with redirect_stdout(io.StringIO()):
                        results = self.scope[entry](dataset, [0], save_dir=saved, experiment_postfix=postfix, **args)
                    self.assertEqual(len(results), 1)
                    self.assertEqual(results[0]["pred_plan"], json.loads(e["gt_plan"]))
                    path = next((Path(saved) / postfix).glob("*/pred_plan.json"))
                    self.assertEqual(json.loads(path.read_text()), results[0]["pred_plan"])
                self.assertEqual(planner.generate.call_args.kwargs["include_image"], not world)
                api = self.scope["multimodal_query"].call_args.kwargs
                self.assertEqual(api["engine"], "gpt-5.6-sol")
                self.assertEqual(api["reasoning_effort"], "medium")
                self.assertEqual(bool(api["images"]), not world)

    def test_training_and_evaluation_not_refactored(self):
        old = subprocess.check_output(["git", "show", "HEAD:" + str(SCRIPT.relative_to(ROOT))], cwd=ROOT, text=True)
        def functions(source):
            result = {}
            for node in ast.parse(source).body:
                if isinstance(node, ast.FunctionDef):
                    result[node.name] = ast.dump(node)
                elif isinstance(node, ast.ClassDef):
                    for member in node.body:
                        if isinstance(member, ast.FunctionDef):
                            result[node.name + "." + member.name] = ast.dump(member)
            return result
        before, after = functions(old), functions(SCRIPT.read_text())
        self.assertEqual(set(before), set(after))
        allowed = {"PlanDataset._load_dataset", "run_inference_gpt4o", "run_inference_gpt4o_ddp", "main"}
        self.assertLessEqual({name for name in before if before[name] != after[name]}, allowed)
        for text in ("typed_planner", "validate_token_lengths", "run_post_training_inference", "typed_diagnostics", '"--override"'):
            self.assertNotIn(text, SCRIPT.read_text())


@unittest.skipUnless(os.environ.get("PAW_TYPED_DATASET"), "Set PAW_TYPED_DATASET for the read-only full dataset regression")
class DatasetRegressionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = Path(os.environ["PAW_TYPED_DATASET"])
        cls.scope = load_cpu_interfaces()
        cls.manifest = json.loads((cls.root / "manifest.json").read_text())
        cls.full = cls.scope["PlanDataset"](dataset_path=str(cls.root), goal_from_action_sequence=True)
        cls.baseline = cls.scope["PlanDataset"](dataset_path=str(cls.root), goal_from_action_sequence=True, is_baseline=True)

    def test_all_examples_and_six_conversations(self):
        expected = {(video, folder) for video, folders in self.manifest["expected_example_directories"].items() for folder in folders}
        conversations = 0
        counts = Counter()
        for dataset in (self.full, self.baseline):
            self.assertEqual(len(dataset.examples), self.manifest["total_example_count"])
            self.assertEqual({(e["task_id"], e["plan_folder"]) for e in dataset.examples}, expected)
            for i, e in enumerate(dataset.examples):
                source = self.root / e["task_id"] / e["plan_folder"]
                read = lambda name: json.loads((source / name).read_text())
                meta, raw = read("trajectory_variant.json"), read("state_action_sequence.json")
                original_history, catalog = read("action_history.json"), read("action_catalog.json")
                baseline = dataset.is_baseline
                if not baseline:
                    counts[meta["ability_mode"]] += 1
                self.assertEqual(e["goal"], read("goal_from_action_sequence.json")["language_goal"])
                self.assertEqual(json.loads(e["belief_state"]), read("belief_state.json"))
                self.assertEqual(json.loads(e["gt_plan"]), [{"action": names_and_types(x["action"])} for x in raw] if baseline else raw)
                self.assertEqual(json.loads(e["action_history"]), [names_and_types(a) for a in original_history] if baseline else original_history)
                formatter = p.create_operators_str_no_pre_eff if baseline else p.create_operators_str
                self.assertEqual(e["action_catalog"], formatter(catalog))
                for world in ((False,) if baseline else (False, True)):
                    for history in (False, True):
                        dataset.planner_world_model, dataset.use_action_history = world, history
                        messages = dataset.get_ft_dataset([i])[0]["messages"]
                        user, target = messages[0]["content"], messages[1]["content"][0]["text"]
                        self.assertEqual(json_blocks(target)[0], json.loads(e["gt_plan"]))
                        self.assertEqual(any(v["type"] == "image" for v in user), not world)
                        text = user[0]["text"]
                        actual_catalog = text.split("#### Action Catalog\n", 1)[1].split("\n\n#### Action History", 1)[0].split("\n\nNow ", 1)[0].split("\n\nNOW,", 1)[0]
                        self.assertEqual(actual_catalog, e["action_catalog"])
                        self.assertEqual("#### Action History" in text, history)
                        self.assertNotIn("synthetic_midpoint_state", text)
                        self.assertNotIn("top_level_action_index", text)
                        if baseline:
                            self.assertNotIn("#### Current Belief State", text)
                        conversations += 1
            print(f"Checked {len(dataset.examples)} examples; baseline={dataset.is_baseline}", flush=True)
        self.assertEqual(conversations, 6 * len(expected))
        print(f"Read-only dataset regression: {len(expected)} examples, {dict(counts)}, {conversations} conversations", flush=True)

    def test_withheld_entire_video_and_overlap(self):
        video = "IMG_5209" if "IMG_5209" in self.full.task_ids else self.full.task_ids[0]
        other = next(v for v in self.full.task_ids if v != video)
        expected = {i for i, e in enumerate(self.full.examples) if e["task_id"] == video}
        for withheld in (video, other):
            with tempfile.TemporaryDirectory() as d:
                kwargs = {"generalization_type": "withheld", "random_seed": 42,
                          "test_task_ids": [withheld], "validation_task_ids": [withheld], "save_dir": d}
                split = self.full.create_train_test_split(**kwargs)
                self.assertEqual(split, self.full.create_train_test_split(**kwargs))
                self.assertEqual(set(split["val_idxs"]), set(split["test_idxs"]))
                self.assertFalse(set(split["train_idxs"]) & set(split["test_idxs"]))
                target = "test_idxs" if withheld == video else "train_idxs"
                self.assertLessEqual(expected, set(split[target]))
                self.assertEqual(set().union(*(set(split[k]) for k in ("train_idxs", "val_idxs", "test_idxs"))), set(range(len(self.full.examples))))


if __name__ == "__main__":
    unittest.main()
