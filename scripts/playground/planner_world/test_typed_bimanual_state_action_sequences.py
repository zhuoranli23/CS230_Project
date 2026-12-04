import copy
import importlib
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock


MODULE_NAME = (
    "scripts.playground.planner_world.typed_bimanual_state_action_sequences"
)
typed = importlib.import_module(MODULE_NAME)


def unimanual(name, precondition, effect, source_hand=None):
    action = {
        "action_name": name,
        "manuality": "unimanual",
        "precondition": precondition,
        "effect": effect,
    }
    if source_hand is not None:
        action["source_hand"] = source_hand
    return action


def coordinated(name, precondition, effect):
    return {
        "action_name": name,
        "manuality": "bimanual",
        "bimanual_type": "coordinated",
        "precondition": precondition,
        "effect": effect,
    }


def wrapper(parent_name, first, second, parent_pre, parent_effect):
    return {
        "bimanual_action_definition": {
            "action_name": parent_name,
            "manuality": "bimanual",
            "bimanual_type": "uncoordinated",
            "precondition": parent_pre,
            "effect": parent_effect,
        },
        "sequential_unimanual_action_definitions": [first, second],
    }


def catalog_entry(action, variants):
    return {
        "action_name": action["action_name"],
        "precondition": copy.deepcopy(action["precondition"]),
        "effect": copy.deepcopy(action["effect"]),
        "execution_variants": variants,
    }


class TypedBimanualPlannerDataTests(unittest.TestCase):
    def setUp(self):
        self.closed = "It is not that the cabinet is open."
        self.opened = "The cabinet is open."
        self.box_counter = "The box is on the counter."
        self.box_cabinet = "The box is in the cabinet."
        self.not_box_counter = "It is not that the box is on the counter."
        self.cup_counter = "The cup is on the counter."
        self.cup_shelf = "The cup is on the shelf."
        self.not_cup_counter = "It is not that the cup is on the counter."
        self.clean = "The plate is clean."

        first = unimanual(
            "open cabinet",
            [self.closed],
            [self.opened],
            "right",
        )
        second = unimanual(
            "move box from counter into cabinet",
            [self.opened, self.box_counter],
            [self.box_cabinet, self.not_box_counter],
            "left",
        )
        self.first_wrapper = wrapper(
            "open cabinet and move box from counter into cabinet",
            first,
            second,
            [self.closed, self.box_counter],
            [self.opened, self.box_cabinet, self.not_box_counter],
        )

        third = unimanual(
            "open shelf",
            ["It is not that the shelf is open."],
            ["The shelf is open."],
            "left",
        )
        fourth = unimanual(
            "move cup from counter to shelf",
            ["The shelf is open.", self.cup_counter],
            [self.cup_shelf, self.not_cup_counter],
            "right",
        )
        self.second_wrapper = wrapper(
            "open shelf and move cup from counter to shelf",
            third,
            fourth,
            ["It is not that the shelf is open.", self.cup_counter],
            ["The shelf is open.", self.cup_shelf, self.not_cup_counter],
        )
        self.coordinated = coordinated(
            "hold and wash plate",
            ["It is not that the plate is clean."],
            [self.clean],
        )

    def test_fractional_timestamp(self):
        self.assertEqual(62.575, typed._parse_timestamp("01:02.575"))
        with self.assertRaises(typed.TypedTrajectoryError):
            typed._parse_timestamp("01:70")

    def test_max_concurrency_validation(self):
        self.assertEqual(4, typed._validated_max_concurrency(4))
        for value in (0, -1, True, 1.5, "4"):
            with self.assertRaises(typed.TypedTrajectoryError):
                typed._validated_max_concurrency(value)

    def test_typed_schema_variants(self):
        self.assertEqual([], typed._validate_typed_operator(self.first_wrapper, "x"))
        self.assertEqual(
            [],
            typed._validate_typed_operator(
                unimanual("place cup", [], [self.cup_shelf]), "x"
            ),
        )
        self.assertEqual([], typed._validate_typed_operator(self.coordinated, "x"))
        invalid = copy.deepcopy(self.first_wrapper)
        invalid["sequential_unimanual_action_definitions"][1]["source_hand"] = "right"
        self.assertTrue(typed._validate_typed_operator(invalid, "x"))

    def test_forward_validator_accepts_minimal_conflict_repair(self):
        previous = [self.opened, self.box_counter]
        required = [self.closed]
        result = {
            "state_new": [self.box_counter, self.closed],
            "added": [self.closed],
            "removed": [self.opened],
            "conflicts_resolved": [
                {
                    "kept": self.closed,
                    "removed": self.opened,
                    "reason": "explicit negation conflict",
                }
            ],
        }
        self.assertEqual([], typed.validate_forward_result(previous, required, result))

    def test_forward_validator_rejects_missing_invented_duplicate_and_removal(self):
        previous = [self.opened, self.box_counter]
        required = [self.closed]
        bad_results = [
            {
                "state_new": [self.box_counter],
                "added": [],
                "removed": [self.opened],
                "conflicts_resolved": [
                    {"kept": self.closed, "removed": self.opened, "reason": "explicit negation conflict"}
                ],
            },
            {
                "state_new": [self.box_counter, self.closed, "Invented."],
                "added": [self.closed, "Invented."],
                "removed": [self.opened],
                "conflicts_resolved": [
                    {"kept": self.closed, "removed": self.opened, "reason": "explicit negation conflict"}
                ],
            },
            {
                "state_new": [self.box_counter, self.box_counter, self.closed],
                "added": [self.closed],
                "removed": [self.opened],
                "conflicts_resolved": [
                    {"kept": self.closed, "removed": self.opened, "reason": "explicit negation conflict"}
                ],
            },
            {
                "state_new": [self.closed],
                "added": [self.closed],
                "removed": [self.opened, self.box_counter],
                "conflicts_resolved": [
                    {"kept": self.closed, "removed": self.opened, "reason": "explicit negation conflict"}
                ],
            },
        ]
        for result in bad_results:
            self.assertTrue(typed.validate_forward_result(previous, required, result))

    def test_forward_validator_preserves_distinct_food_locations(self):
        ceramic_food = "The food is on the ceramic plate."
        container_food = "The food is in the food container."
        result = {
            "state_new": [container_food],
            "added": [container_food],
            "removed": [ceramic_food],
            "conflicts_resolved": [
                {
                    "kept": container_food,
                    "removed": ceramic_food,
                    "reason": "semantic conflict",
                }
            ],
        }
        errors = typed.validate_forward_result(
            [ceramic_food], [container_food], result
        )
        self.assertTrue(
            any("food-location fluents" in error for error in errors), errors
        )

    def test_backward_validator_and_rejections(self):
        action = unimanual("turn lamp on", [], ["The lamp is on."])
        forward = ["The cup is on the table."]
        next_state = ["The cup is on the table.", "The lamp is on.", "The door is open."]
        catalog = forward + ["The lamp is on.", "The door is open."]
        candidates = typed._build_backward_candidates(forward, next_state, action, catalog)
        decisions = []
        propagated = []
        for candidate in candidates:
            decision = "blocked" if candidate["predicate"] == "The lamp is on." else "propagate"
            decisions.append(
                {"candidate_id": candidate["candidate_id"], "decision": decision, "reason": "test"}
            )
            if decision == "propagate":
                propagated.append(candidate["predicate"])
        valid = {
            "state_previous_refined": forward + propagated,
            "candidate_decisions": decisions,
        }
        self.assertEqual(
            [],
            typed.validate_backward_result(
                forward, next_state, action, catalog, candidates, valid
            ),
        )
        missing = copy.deepcopy(valid)
        missing["candidate_decisions"] = missing["candidate_decisions"][:-1]
        self.assertTrue(
            typed.validate_backward_result(
                forward, next_state, action, catalog, candidates, missing
            )
        )
        affected = copy.deepcopy(valid)
        lamp_index = next(
            index for index, candidate in enumerate(candidates)
            if candidate["predicate"] == "The lamp is on."
        )
        affected["candidate_decisions"][lamp_index]["decision"] = "propagate"
        affected["state_previous_refined"] = forward + [
            candidate["predicate"] for index, candidate in enumerate(candidates)
            if affected["candidate_decisions"][index]["decision"] == "propagate"
        ]
        self.assertTrue(
            typed.validate_backward_result(
                forward, next_state, action, catalog, candidates, affected
            )
        )

    def test_affirmative_catalog_supports_signed_total_states(self):
        universe = ["The lamp is on.", "The door is open."]
        state = ["It is not that the lamp is on.", "The door is open."]
        self.assertEqual([], typed._validate_total_state(state, universe, "state"))
        self.assertTrue(
            typed._validate_total_state(["The door is open."], universe, "state")
        )
        self.assertEqual(
            "It is not that the lamp is on.",
            typed._opposite_in_catalog("The lamp is on.", universe),
        )

    def test_unaffected_multi_location_food_must_propagate(self):
        action = unimanual(
            "pour food from paper plate into container",
            ["The food is on the paper plate."],
            [
                "The food is in the container.",
                "It is not that the food is on the paper plate.",
            ],
        )
        forward = ["The food is on the paper plate."]
        next_state = [
            "The food is in the container.",
            "It is not that the food is on the paper plate.",
            "The food is on the ceramic plate.",
        ]
        catalog = [
            "The food is in the container.",
            "The food is on the paper plate.",
            "The food is on the ceramic plate.",
        ]
        candidates = typed._build_backward_candidates(
            forward, next_state, action, catalog
        )
        decisions = []
        propagated = []
        for candidate in candidates:
            decision = "blocked"
            if candidate["source"] == "effect_opposite":
                decision = "propagate"
            decisions.append(
                {
                    "candidate_id": candidate["candidate_id"],
                    "decision": decision,
                    "reason": "test",
                }
            )
            if decision == "propagate":
                propagated.append(candidate["predicate"])
        result = {
            "state_previous_refined": forward + propagated,
            "candidate_decisions": decisions,
        }
        errors = typed.validate_backward_result(
            forward,
            next_state,
            action,
            catalog,
            candidates,
            result,
        )
        self.assertTrue(any("multi-location food" in error for error in errors))

    def test_retry_feedback_is_injected(self):
        responses = [
            "```json\n{\"goals\": []}\n```",
            "```json\n{\"goals\": [{\"slice_id\": \"S000_001\", \"language_goal\": \"Open the cabinet.\"}]}\n```",
        ]
        prompts = []

        def fake_call(messages, **kwargs):
            prompts.append(messages[0]["content"])
            return [responses.pop(0)]

        with mock.patch.object(typed, "get_chat_completions", side_effect=fake_call):
            result, audit = typed._model_json_call(
                typed.TYPED_SLICE_GOAL_PROMPT,
                {"slices": "[]"},
                lambda value: typed.validate_goal_batch(["S000_001"], value),
                "test goals",
                "mock-model",
                "medium",
                2,
            )
        self.assertEqual(2, audit["attempt_count"])
        self.assertIn("previous attempt was rejected", prompts[1].lower())
        self.assertEqual("S000_001", result["goals"][0]["slice_id"])

    def test_goal_validator_rejects_manuality_leakage(self):
        bad = {
            "goals": [
                {
                    "slice_id": "S000_001",
                    "language_goal": "Open the cabinet with one hand.",
                }
            ]
        }
        self.assertTrue(typed.validate_goal_batch(["S000_001"], bad))

    def test_slice_counts(self):
        specs = typed._slice_specs(15)
        self.assertEqual(121, len(specs))
        self.assertEqual(120, sum(spec["start"] < spec["end"] for spec in specs))
        self.assertEqual((15, 15), (specs[-1]["start"], specs[-1]["end"]))

    def test_all_uncoordinated_parents_expand_without_mixing(self):
        sources = [self.first_wrapper, self.second_wrapper]
        actions = [typed._top_level_definition(source) for source in sources]
        states = [
            [self.closed, self.box_counter, "It is not that the shelf is open.", self.cup_counter],
            [self.opened, self.box_cabinet, self.not_box_counter, "It is not that the shelf is open.", self.cup_counter],
            [self.opened, self.box_cabinet, self.not_box_counter, "The shelf is open.", self.cup_shelf, self.not_cup_counter],
        ]
        trajectory = {
            "video_name": "V",
            "states": states,
            "actions": actions,
            "typed_action_sources": sources,
        }
        cache = {
            0: {
                "state": [self.opened, self.box_counter, "It is not that the shelf is open.", self.cup_counter],
                "first_action": typed._planning_action(sources[0]["sequential_unimanual_action_definitions"][0]),
                "second_action": typed._planning_action(sources[0]["sequential_unimanual_action_definitions"][1]),
                "source_hands": ["right", "left"],
            },
            1: {
                "state": [self.opened, self.box_cabinet, self.not_box_counter, "The shelf is open.", self.cup_counter],
                "first_action": typed._planning_action(sources[1]["sequential_unimanual_action_definitions"][0]),
                "second_action": typed._planning_action(sources[1]["sequential_unimanual_action_definitions"][1]),
                "source_hands": ["left", "right"],
            },
        }
        sequence, expansions = typed._build_state_action_sequence(
            trajectory, 0, 2, "one_hand", cache
        )
        self.assertEqual(4, len(sequence) - 1)
        self.assertEqual(2, len(expansions))
        parent_triples = {
            typed._action_triple(source["bimanual_action_definition"])
            for source in sources
        }
        self.assertFalse(
            any(typed._action_triple(item["action"]) in parent_triples for item in sequence[:-1])
        )

    def test_coordinated_action_blocks_one_hand_variant(self):
        self.assertTrue(typed._contains_coordinated([self.coordinated]))
        self.assertFalse(typed._contains_coordinated([self.first_wrapper]))

    def test_catalog_filtering(self):
        parent = self.first_wrapper["bimanual_action_definition"]
        nested = self.first_wrapper["sequential_unimanual_action_definitions"]
        catalog = [
            catalog_entry(parent, [{"manuality": "bimanual", "bimanual_type": "uncoordinated"}]),
            catalog_entry(nested[0], [{"manuality": "unimanual"}]),
            catalog_entry(nested[1], [{"manuality": "unimanual"}]),
            catalog_entry(self.coordinated, [{"manuality": "bimanual", "bimanual_type": "coordinated"}]),
        ]
        both = typed._build_both_hands_catalog(catalog, [self.first_wrapper])
        self.assertFalse(
            typed._catalog_has_variant(both, parent, "bimanual", "uncoordinated")
        )
        self.assertEqual([], typed.validate_action_catalog(both, "both_hands", [self.first_wrapper]))
        one = typed._build_one_hand_catalog(catalog)
        self.assertEqual(2, len(one))
        self.assertEqual([], typed.validate_action_catalog(one, "one_hand", [self.first_wrapper]))

    def test_atomic_commit_preserves_old_output_on_failure(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            stage = root / "stage"
            final = root / "final"
            stage.mkdir()
            final.mkdir()
            (stage / "new").write_text("new")
            (final / "old").write_text("old")
            real_replace = os.replace
            calls = 0

            def flaky_replace(source, destination):
                nonlocal calls
                calls += 1
                if calls == 2:
                    raise OSError("injected failure")
                return real_replace(source, destination)

            with mock.patch.object(typed.os, "replace", side_effect=flaky_replace):
                with self.assertRaises(OSError):
                    typed._atomic_commit_directory(stage, final)
            self.assertTrue((final / "old").exists())

    def test_stale_subsequence_manifest_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            typed._json_dump(
                root / "manifest.json",
                {
                    "version": "stale",
                    "expected_example_directories": {},
                    "total_example_count": 0,
                },
            )
            errors = typed._validate_subsequence_output(
                root, {"version": typed.TYPED_SUBSEQUENCE_VERSION}
            )
            self.assertTrue(errors)
            self.assertIn("version", errors[0])

    def test_cpu_only_public_module_import(self):
        command = [
            sys.executable,
            "-c",
            (
                "import sys; "
                "from scripts.playground.planner_world.extract_state_action_sequences "
                "import generate_typed_bimanual_planner_finetuning_data; "
                "assert 'scripts.playground.planner_world.planners' not in sys.modules; "
                "assert 'torch' not in sys.modules"
            ),
        ]
        result = subprocess.run(
            command,
            cwd=str(Path(__file__).resolve().parents[3]),
            env={**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[3])},
            capture_output=True,
            text=True,
        )
        self.assertEqual(0, result.returncode, result.stderr)


if __name__ == "__main__":
    unittest.main(verbosity=2)
