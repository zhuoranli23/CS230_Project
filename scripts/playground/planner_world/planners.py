import os
import sys
import json
import time
from pathlib import Path
from typing import Dict, Any, Optional, Union, List
from omegaconf import OmegaConf
import numpy as np
from PIL import Image
from openai.types.shared import reasoning_effort

from planner_world_v0 import HistoryBuffer

import paw.utils.env
from paw.foundation_model.gemini import query_gemini, upload_video_to_gemini
from paw.foundation_model.gpt import get_chat_completions, paraphrase_negation, multimodal_query, create_jsonl_file, upload_finetuning_file
from paw.foundation_model.gpt_async import multimodal_query_parallel_sync
from paw.foundation_model.parsing import parse_json, extract_python_program
from paw.utils.log import log_output_to_file
import cv2

# TODO: create modules in src
PLAYGROUND_DIR = Path(__file__).resolve().parents[1]
if str(PLAYGROUND_DIR) not in sys.path:
    sys.path.append(str(PLAYGROUND_DIR))
from finetune_unsloth import UnslothVLMPredicator, PredicateDataset
import finetune_unsloth
from finetune_unsloth_planner_pretraining import UnslothVLMPlanner, build_planner_prompt
from llm_task_planning.llm_task_planning import load_operators, create_operators_str, create_operators_str_no_pre_eff
import llm_task_planning.llm_task_planning as llm_task_planning
from dds_cloudapi_sdk import Config
from dds_cloudapi_sdk import Client
from dds_cloudapi_sdk.image_resizer import image_to_base64
from dds_cloudapi_sdk.tasks.v2_task import V2Task
from pycocotools import mask as mask_utils
import supervision as sv


class VisionLanguageModelPlanner:

    def __init__(
        self,
        config: Dict[str, Any],
        planner_cfg: Union[Dict[str, Any], OmegaConf],
        language_goal: Optional[str] = None,
        use_action_history: bool = True,
    ):

        self.config = config
        self.planner_cfg = planner_cfg
        self.history_buffer_cfg = config.get("HISTORY_BUFFER", {})
        self.operators_dir = config.get("operators_dir", "")
        
        self.language_goal = language_goal
        self.use_action_history = use_action_history
        
        # for bookkeeping
        self.plan_index = 0

        # history buffer
        self.history_buffer = HistoryBuffer(self.history_buffer_cfg)

        # load the planner
        if self.planner_cfg.mode == "inference_gpt4o":
            self.planner = None
        elif self.planner_cfg.mode == "inference":
            self.planner = UnslothVLMPlanner(**self.planner_cfg.MODEL)
        else:
            raise ValueError(f"Invalid planner model: {self.planner_cfg.mode}")
        
        # load the operators
        self.operators_path = os.path.join(self.operators_dir, "unified_actions.json")
        with open(self.operators_path, "r") as f:
            self.operators = json.load(f)
        self.operators_str = create_operators_str_no_pre_eff(self.operators)

    def reset(self, language_goal: Optional[str] = None):
        self.history_buffer = HistoryBuffer(self.config.get("HISTORY_BUFFER", {}))
        if language_goal is not None:
            self.language_goal = language_goal
        self.plan_index = 0

    def plan_generation(self, language_goal: Optional[str] = None, verbose: bool = False, log_dir: Optional[str] = None, max_attempts: int = 3):

        if language_goal is None:
            assert self.language_goal is not None, "Language goal is not provided"
            language_goal = self.language_goal

        obs_hist = self.history_buffer.get_observation_history()
        action_high_hist = obs_hist["action_high"]
        obs_low_hist = obs_hist["obs_low"]

        imgs = [obs_low_hist[i].data["rgb"] for i in range(len(obs_low_hist))]
        last_img = imgs[-1]
        prev_actions = [action_high_hist[i].action for i in range(len(action_high_hist))] if self.history_buffer.action_high_history_length > 0 else []
        prev_actions_str = json.dumps(prev_actions, indent=4)

        prompt_example = {
            "goal": language_goal,
            "action_history": prev_actions_str,
            "action_catalog": self.operators_str,
            # Not used in baseline prompt templates, kept for compatibility.
            "belief_state": "[]",
        }
        input_prompt = build_planner_prompt(
            example=prompt_example,
            is_baseline=True,
            use_action_history=self.use_action_history,
            planner_world_model=False,
        )

        for _ in range(max_attempts):
            try:
                if self.planner_cfg.mode == "inference_gpt4o":
                    response = multimodal_query(input_prompt, [last_img], engine=self.planner_cfg.INFERENCE.engine)[0]
                    # response = multimodal_query(input_prompt, [], engine=self.planner_cfg.INFERENCE.engine)[0]
                elif self.planner_cfg.mode == "inference":
                    response = self.planner.generate(last_img, input_prompt, include_image=True)
                    # response, total_time, generation_time = llm_task_planning.make_inference(last_img, input_prompt, self.planner_model, self.planner_tokenizer, max_new_tokens=self.planner_cfg["INFERENCE"]["max_new_tokens"], temperature=self.planner_cfg["INFERENCE"]["temperature"], min_p=self.planner_cfg["INFERENCE"]["min_p"])
                    # response, total_time, generation_time = llm_task_planning.make_inference(None, input_prompt, self.planner_model, self.planner_tokenizer, max_new_tokens=self.planner_cfg["INFERENCE"]["max_new_tokens"], temperature=self.planner_cfg["INFERENCE"]["temperature"], min_p=self.planner_cfg["INFERENCE"]["min_p"])
                    # print(f"Total time: {total_time}, Generation time: {generation_time}")
                    # print(f"Response: {response}")

                state_action_sequence = parse_json(response)
                plan_action_names = [step["action"]["action_name"] for step in state_action_sequence]
                plan_full_sequence = [step for step in state_action_sequence]
                plan_full_sequence_str = json.dumps(plan_full_sequence, indent=4)
                break
            except Exception as e:
                print(f"Error in plan_generation: {e}")
                response = ""
                plan_action_names = []
                plan_full_sequence = []
                plan_full_sequence_str = ""

        plan_step_dir = None
        if verbose and log_dir:

            # create a folder for this planning step
            plan_step_dir = os.path.join(log_dir, f"plan_step_{self.plan_index}")
            os.makedirs(plan_step_dir, exist_ok=True)

            # save the images to the folder
            
            cv2.imwrite(os.path.join(plan_step_dir, "img_current_observation.png"), last_img[:, :, ::-1])

            # save the plan to a file
            with log_output_to_file(os.path.join(plan_step_dir, "plan_generation.txt")):
                print("\n\n" + "=" * 100)
                print("plan_generation")
                print("-" * 50)
                print("llm input")
                print(f"Input prompt: {input_prompt}")
                print("-" * 50)
                print("llm output")
                print(f"Response: {response}")
                print("-" * 50)
                print("plan generation")
                print(f"Plan action names: {plan_action_names}")
                print(f"Plan full sequence: {plan_full_sequence_str}")
                print("\n\n" + "=" * 100)

        self.plan_index += 1

        return plan_action_names, plan_full_sequence, plan_step_dir


class IntuitivePlanner:

    def __init__(
        self,
        config: Dict[str, Any],
        predictor_cfg: Union[Dict[str, Any], OmegaConf],
        planner_cfg: Union[Dict[str, Any], OmegaConf],
        language_goal: Optional[str] = None,
        use_action_history: bool = True,
        planner_world_model: bool = False,
    ):

        # TODO: eventually, we might want to use just one config

        self.config = config
        self.predictor_cfg = predictor_cfg
        self.planner_cfg = planner_cfg
        self.operators_dir = config.get("operators_dir", "")
        self.predicates_path = os.path.join(self.operators_dir, "unified_predicates.json")
        self.history_buffer_cfg = config.get("HISTORY_BUFFER", {})
        
        self.language_goal = language_goal
        self.use_action_history = use_action_history
        self.planner_world_model = planner_world_model
        
        # for bookkeeping
        self.plan_index = 0

        # history buffer
        self.history_buffer = HistoryBuffer(self.history_buffer_cfg)

        # load predictor
        if self.predictor_cfg.mode == "inference":
            self.predictor = UnslothVLMPredicator(**self.predictor_cfg.MODEL)
        elif self.predictor_cfg.mode == "inference_gpt4":
            self.predictor = None
        else:
            raise ValueError(f"Invalid predictor mode: {self.predictor_cfg.mode}")

        # load the predicate set
        # self.predicate_dataset = PredicateDataset(**self.predictor_cfg.DATASET)
        # self.predicate_set = self.predicate_dataset.predicates
        self.predicate_set = set(json.load(open(self.predicates_path, "r")))

        # DEBUGGING: set a predicate filter
        # self.blocklist = ["kettle", "pot", "induction cooker", "outlet", "base"]
        self.blocklist = []
        def keep_predicate(p: str) -> bool:
            s = p.lower().strip()
            return not any(b in s for b in self.blocklist)
        self.predicate_set = [p for p in self.predicate_set if keep_predicate(p)]

        print(f"There are {len(self.predicate_set)} predicates")

        # NEW: set the list of relevant objects, the list of relevant predicates for the relevant objects, the list of belief predicates
        # IMPORTANT: Must follow this exact order:
        # 1. Get relevant objects
        # 2. Get three-valued predicates FIRST
        # 3. Get binary predicates (checks for overlap with three-valued predicates)
        # 4. Get actions that target three-valued predicates
        self.relevant_objects = self.get_relevant_objects()
        self.relevant_three_valued_predicates = self.get_relevant_three_valued_predicates()
        self.relevant_binary_predicates = self.get_relevant_binary_predicates()
        self.actions_that_target_three_valued_predicates = self.get_actions_that_target_three_valued_predicates()

        # NEW: set the discovered relevant object list, the belief state
        self.discovered_relevant_objects = set()
        self.belief_state = {} # predicate name to value

        # Precompute predicate universes for quick membership checks
        self._three_valued_predicate_universe = set()
        for obj_name, preds in self.relevant_three_valued_predicates.items():
            for p in preds:
                self._three_valued_predicate_universe.add(p)

        self._binary_predicate_universe = set()
        for obj_name, preds in self.relevant_binary_predicates.items():
            for p in preds:
                self._binary_predicate_universe.add(p)
        
        # load the planner
        if self.planner_cfg.mode == "inference_gpt4o":
            self.planner = None
        elif self.planner_cfg.mode == "inference":
            # self.planner_model, self.planner_tokenizer = llm_task_planning.load_model(self.planner_cfg["MODEL"])
            # TODO: need to load the checkpoint
            self.planner = UnslothVLMPlanner(**self.planner_cfg.MODEL)
        else:
            raise ValueError(f"Invalid planner model: {self.planner_cfg.mode}")

        # load the operators
        self.operators_path = os.path.join(self.operators_dir, "unified_actions.json")
        with open(self.operators_path, "r") as f:
            self.operators = json.load(f)
        self.operators_str = create_operators_str(self.operators)
    
    def reset(self, language_goal: Optional[str] = None, relevant_objects: Optional[List[str]] = None, plan_type: Optional[str] = None):
        self.history_buffer = HistoryBuffer(self.config.get("HISTORY_BUFFER", {}))
        if language_goal is not None:
            self.language_goal = language_goal
        self.plan_index = 0
        # Reset discovered objects and belief state for a fresh episode
        self.discovered_relevant_objects = set()
        self.belief_state = {}
        if relevant_objects is not None:
            self.relevant_objects = relevant_objects

        ################ BOIL WATER DOMAIN ################
        # if plan_type is not None:
        #     if plan_type == "kettle":
        #         self.relevant_objects = ["kettle", "kettle lid", "faucet", "water bottle", "water bottle cap"]
        #     elif plan_type == "mug":
        #         self.relevant_objects = ["mug", "faucet", "water bottle", "water bottle cap", "microwave", "bowl"]
        #     elif plan_type == "pot":
        #         self.relevant_objects = ["pot", "pot lid", "faucet", "water bottle", "water bottle cap", "induction cooker"]
        #     else:
        #         raise ValueError(f"Invalid plan type: {plan_type}")

        ################ MAKE INSTANT NOODLES DOMAIN ################
        # assert plan_type is not None, "plan_type must be provided"
        # if plan_type is not None:
        #     if plan_type == "bowl_noodle_soak_sausage":
        #         self.relevant_objects = ["instant noodle bowl", "sausage", "spatula", "electric kettle",]
        #     elif plan_type == "bowl_noodle_soak_egg":
        #         self.relevant_objects = ["instant noodle bowl", "fried egg", "spatula", "electric kettle",]
        #     elif plan_type == "bowl_noodle_microwave_sausage":
        #         self.relevant_objects = ["instant noodle bowl", "sausage", "spatula", "pan", "electric kettle", "microwave"]
        #     elif plan_type == "bowl_noodle_microwave_egg":
        #         self.relevant_objects = ["instant noodle bowl", "fried egg", "spatula", "pan", "electric kettle", "microwave"]
        #     elif plan_type == "bag_noodle_bowl_soak_sausage":
        #         self.relevant_objects = ["instant noodle bag", "instant noodle block", "sausage", "spatula", "electric kettle", "ceramic bowl", "pan lid"]
        #     elif plan_type == "bag_noodle_bowl_soak_egg":
        #         self.relevant_objects = ["instant noodle bag", "instant noodle block", "fried egg", "spatula", "electric kettle", "ceramic bowl", "pan lid"]
        #     elif plan_type == "bag_noodle_bowl_microwave_sausage":
        #         self.relevant_objects = ["instant noodle bag", "instant noodle block", "sausage", "spatula", "pan", "electric kettle", "ceramic bowl", "microwave"]
        #     elif plan_type == "bag_noodle_bowl_microwave_egg":
        #         self.relevant_objects = ["instant noodle bag", "instant noodle block", "fried egg", "spatula", "pan", "electric kettle", "ceramic bowl", "microwave"]
        #     elif plan_type == "bag_noodle_pot_soak_sausage":
        #         self.relevant_objects = ["instant noodle bag", "instant noodle block", "sausage", "spatula", "pan", "electric kettle", "pot"]
        #     elif plan_type == "bag_noodle_pot_soak_egg":
        #         self.relevant_objects = ["instant noodle bag", "instant noodle block", "fried egg", "spatula", "pan", "electric kettle", "pot"]
        #     elif plan_type == "bag_noodle_pot_stove_sausage":
        #         self.relevant_objects = ["instant noodle bag", "instant noodle block", "sausage", "spatula", "pan", "electric kettle", "pot", "stove"]
        #     elif plan_type == "bag_noodle_pot_stove_egg":
        #         self.relevant_objects = ["instant noodle bag", "instant noodle block", "fried egg", "spatula", "pan", "electric kettle", "pot", "stove"]
        #     else:
        #         raise ValueError(f"Invalid plan type: {plan_type}")
        #     assert not ("sausage" in self.relevant_objects and "fried egg" in self.relevant_objects), "sausage and fried egg cannot be detected together"

    def _is_three_valued_predicate(self, predicate: str) -> bool:
        return predicate in self._three_valued_predicate_universe

    def _is_binary_predicate(self, predicate: str) -> bool:
        return predicate in self._binary_predicate_universe

    def _get_object_predicates(self, object_name: str):
        binary_preds = self.relevant_binary_predicates.get(object_name, [])
        three_preds = self.relevant_three_valued_predicates.get(object_name, [])
        return binary_preds, three_preds

    def _get_action_name(self, action_high) -> str:
        if action_high is None:
            return ""
        action_field = getattr(action_high, "action", None)
        if isinstance(action_field, str):
            return action_field
        if isinstance(action_field, dict):
            return action_field.get("action") or action_field.get("action_name") or ""
        return ""

    def _get_action_type(self, action_high) -> str:
        action_name = self._get_action_name(action_high)
        if "inspect" in action_name.lower() or "check" in action_name.lower():
            return "information_gathering"
        return "manipulation"

    def _action_targets_three_valued_predicate(self, action_name: str, object_name: str, predicate: str) -> bool:
        actions_for_pred = self.actions_that_target_three_valued_predicates.get(object_name, {}).get(predicate, [])
        return action_name in set(actions_for_pred)

    def _evaluate_predicates(self, img: np.ndarray, predicates: List[str], verbose: bool = False, log_dir: Optional[str] = None, max_attempts: int = 5) -> Dict[str, str]:
        """
        Evaluate given predicates on the provided image using the configured predictor (GPT-4o or Unsloth model).

        Returns a mapping from predicate -> label ("true"/"false" strings as produced by the classifier).
        """
        evaluated: Dict[str, str] = {}

        if len(predicates) == 0:
            return evaluated

        if self.predictor_cfg.mode == "inference_gpt4":
            queries = []
            for predicate in predicates:
                prompt_str = finetune_unsloth.PROMPT_TEMPLATE.format(predicate=predicate)
                queries.append({
                    'text_prompt': prompt_str,
                    'images': [img]
                })

            print(f"Running {len(queries)} predicate queries in parallel (belief update)...")
            start_time = time.time()
            results = multimodal_query_parallel_sync(queries, engine=self.predictor_cfg.INFERENCE.engine)
            end_time = time.time()
            print(f"Completed all queries in {end_time - start_time:.2f} seconds")

            for predicate, result in zip(predicates, results):
                if result is not None:
                    try:
                        output_str = result[0]
                        # print("type(output_str):", type(output_str))
                        # print(f"output_str: {output_str}")
                        pred_label = parse_json(output_str)["answer"]
                        evaluated[predicate] = pred_label
                    except Exception as e:
                        print(f"Error parsing result for predicate '{predicate}': {e}")
                else:
                    print(f"Failed to get result for predicate '{predicate}'")

        elif self.predictor_cfg.mode == "inference":
            pil_img = Image.fromarray(img)
            for predicate in predicates:
                prompt_str = finetune_unsloth.PROMPT_TEMPLATE.format(predicate=predicate)
                for _ in range(max_attempts):
                    try:
                        output_str = self.predictor.generate(pil_img, prompt_str)
                        pred_label = parse_json(output_str)["answer"]
                        evaluated[predicate] = pred_label
                        break
                    except Exception as e:
                        print(f"Error in evaluating predicate '{predicate}': {e}")

        if verbose and log_dir:
            plan_step_dir = os.path.join(log_dir, f"plan_step_{self.plan_index}")
            os.makedirs(plan_step_dir, exist_ok=True)
            with open(os.path.join(plan_step_dir, "predicate_evaluation.json"), "w") as f:
                json.dump({p: evaluated.get(p, None) for p in predicates}, f, indent=4)
            print("\n\n" + "=" * 100)
            print("predicate_evaluation")
            print("-" * 50)
            for p in predicates:
                v = evaluated.get(p, "<none>")
                print(f"{p}: {v}")
            print("\n\n" + "=" * 100)

        return evaluated

    def belief_state_update(self, action_high: Optional[Any] = None, verbose: bool = False, log_dir: Optional[str] = None, max_attempts: int = 5):
        """
        Update belief state following Section 1.6 rules using the latest observation in the history buffer.

        Steps:
        1) Detect relevant visible objects (using relevant_object_detection)
        2) Evaluate predicates for detected objects (state classification)
        3) Update discovered objects and belief_state according to action type and targeting
        """

        obs_hist = self.history_buffer.get_observation_history()
        obs_low_hist = obs_hist["obs_low"]
        if len(obs_low_hist) == 0:
            print("belief_state_update: no low-level observations available.")
            return

        current_timestamp = obs_low_hist[-1].timestamp
        imgs = [obs_low_hist[i].data["rgb"] for i in range(len(obs_low_hist))]
        last_img = imgs[-1]

        # Step 1: relevant object detection

        detected_objects = self.relevant_object_detection(last_img, verbose=verbose, log_dir=log_dir, max_attempts=max_attempts)
        # if self.plan_index == 0:
        #     detected_objects = self.relevant_objects
        # if self.plan_index == 1 and "mug" in self.relevant_objects:
        #     detected_objects.add("mug")
        
        ##########MAKE INSTANT NOODLES DOMAIN#########
        # if "electric kettle" in self.relevant_objects:
        #     detected_objects = self.relevant_objects
        # else:
        #     print("Using DINO-X for relevant object detection")
        #     detected_objects = self.relevant_object_detection_dino(last_img, verbose=verbose, log_dir=log_dir, max_attempts=max_attempts)
        # print("Using DINO-X for relevant object detection")
        # detected_objects = self.relevant_object_detection_dino(last_img, verbose=verbose, log_dir=log_dir, max_attempts=max_attempts)
        # import pdb; pdb.set_trace()

        # Step 2: evaluate truth values for predicates associated with detected objects
        predicates_to_evaluate: List[str] = []
        for obj in detected_objects:
            binary_preds, three_preds = self._get_object_predicates(obj)
            predicates_to_evaluate.extend(binary_preds)
            predicates_to_evaluate.extend(three_preds)

        evaluated_map: Dict[str, str] = {}
        if len(predicates_to_evaluate) > 0:
            evaluated_map = self._evaluate_predicates(last_img, predicates_to_evaluate, verbose=verbose, log_dir=log_dir, max_attempts=max_attempts)
            print("\n\n" + "=" * 100)
            print("predicate_evaluation")
            print("-" * 50)
            for p in evaluated_map:
                v = evaluated_map.get(p, "<none>")
                print(f"{p}: {v}")
            print("\n\n" + "=" * 100)
        
        # Append the high-level observation (evaluated predicates of the image) to the history buffer
        self.history_buffer.create_and_add_observation_high(data={"evaluated_map": evaluated_map}, timestamp=current_timestamp)

        # Action context
        action_name = self._get_action_name(action_high)
        action_type = self._get_action_type(action_high)  # "information_gathering" or "manipulation" or ""

        # Step 3: update belief state
        for obj in detected_objects:
            binary_preds, three_preds = self._get_object_predicates(obj)

            is_new_object = (obj not in self.discovered_relevant_objects)
            if is_new_object:
                # 3.1 New object discovered
                self.discovered_relevant_objects.add(obj)

                # (a) Add all evaluated binary predicates (store as normalized strings "true"/"false")
                for p in binary_preds:
                    val_str = evaluated_map.get(p, None)
                    if val_str is None:
                        continue
                    normalized = str(val_str).strip().lower()
                    if normalized in ["true", "yes", "1"]:
                        self.belief_state[p] = "true"
                    elif normalized in ["false", "no", "0"]:
                        self.belief_state[p] = "false"
                    else:
                        # Skip if cannot normalize
                        continue

                # (b) Initialize all three-valued predicates to unknown
                for p in three_preds:
                    self.belief_state[p] = "unknown"

            else:
                # 3.2 Existing object: update according to action type and target
                # (a) Binary predicates: always update from perception (store as normalized strings)
                for p in binary_preds:
                    val_str = evaluated_map.get(p, None)
                    if val_str is None:
                        continue
                    normalized = str(val_str).strip().lower()
                    if normalized in ["true", "yes", "1"]:
                        self.belief_state[p] = "true"
                    elif normalized in ["false", "no", "0"]:
                        self.belief_state[p] = "false"
                    else:
                        continue

                # (b) Three-valued predicates: update conditioned on action type and targeting
                for p in three_preds:
                    if action_name and self._action_targets_three_valued_predicate(action_name, obj, p):
                        val_str = evaluated_map.get(p, None)
                        if val_str is None:
                            continue
                        normalized = str(val_str).strip().lower()

                        if action_type == "information_gathering":
                            # Unknown -> Known (true/false) based on observation
                            if normalized in ["true", "yes", "1"]:
                                self.belief_state[p] = "true"
                            elif normalized in ["false", "no", "0"]:
                                self.belief_state[p] = "false"
                            else:
                                # If classifier returns unexpected, keep as-is
                                pass
                        elif action_type == "manipulation":
                            # Only update if predicate is already known; do not convert unknown -> known on manipulation
                            current_val = self.belief_state.get(p, "unknown")
                            if isinstance(current_val, str) and current_val.strip().lower() != "unknown":
                                # Known -> Known (true/false) based on observation after manipulation
                                if normalized in ["true", "yes", "1"]:
                                    self.belief_state[p] = "true"
                                elif normalized in ["false", "no", "0"]:
                                    self.belief_state[p] = "false"
                                else:
                                    pass
                            else:
                                # Keep as unknown if it was unknown
                                pass
                        else:
                            # Unknown action type; do not modify three-valued predicate
                            pass
                    else:
                        # If not targeted by the action, keep previous value (ignore evaluated result)
                        # Ensure the predicate exists in belief; if never initialized (shouldn't happen), initialize to unknown
                        if p not in self.belief_state:
                            self.belief_state[p] = "unknown"

        # Log the updated belief state
        if verbose and log_dir:
            plan_step_dir = os.path.join(log_dir, f"plan_step_{self.plan_index}")
            os.makedirs(plan_step_dir, exist_ok=True)
            # Save the current observation image
            cv2.imwrite(os.path.join(plan_step_dir, "img_current_observation.png"), last_img[:, :, ::-1])
            with open(os.path.join(plan_step_dir, "belief_state.json"), "w") as f:
                json.dump(dict(sorted(self.belief_state.items())), f, indent=4)
            with open(os.path.join(plan_step_dir, "detected_objects.json"), "w") as f:
                json.dump(sorted(list(detected_objects)), f, indent=4)
            print("\n\n" + "=" * 100)
            print("belief_state_update")
            print("-" * 50)
            print(f"Detected objects: {sorted(list(detected_objects))}")
            print("-" * 50)
            print("Belief state (binary and three-valued):")
            for predicate, value in sorted(self.belief_state.items()):
                print(f"{predicate}: {value}")
            print("\n\n" + "=" * 100)

        # Note: We intentionally avoid appending a new high-level observation to the history buffer here
        # to prevent disrupting legacy code paths that assume the latest high-level observation contains
        # a specific schema (e.g., "predicate_to_value").
        

    def _format_belief_state_for_planner(self) -> List[str]:
        """
        Convert internal belief state into a list of natural language predicates suitable for the planner input.

        - Binary predicates: True -> predicate; False -> "It is not that " + predicate (lowercasing first letter)
        - Three-valued predicates: unknown -> "It is not that it is known whether " + predicate
                                   true/false -> same handling as binary with the value
        """
        initial_predicates: List[str] = []
        neg_prefix = "It is not that"
        unknown_prefix = "It is not that it is known whether"

        def lower_leading_capital(text: str) -> str:
            t = text.strip()
            if t and t[0].isalpha() and t[0].isupper():
                return t[0].lower() + t[1:]
            return t

        for predicate, value in self.belief_state.items():
            if self._is_three_valued_predicate(predicate):
                if isinstance(value, str) and value.strip().lower() == "unknown":
                    p = lower_leading_capital(predicate)
                    initial_predicates.append(f"{unknown_prefix} {p}")
                else:
                    # treat as known true/false
                    is_true = str(value).strip().lower() in ["true", "yes", "1"]
                    if is_true:
                        initial_predicates.append(predicate)
                    else:
                        p = lower_leading_capital(predicate)
                        initial_predicates.append(f"{neg_prefix} {p}")
            else:
                # Binary predicate
                is_true = str(value).strip().lower() in ["true", "yes", "1"]
                if is_true:
                    initial_predicates.append(predicate)
                else:
                    p = lower_leading_capital(predicate)
                    initial_predicates.append(f"{neg_prefix} {p}")

        return initial_predicates

    def plan_generation(self, language_goal: Optional[str] = None, verbose: bool = False, log_dir: Optional[str] = None, max_attempts: int = 5):
        """
        Generate a multi-step plan using the current belief state as input to the planner (GPT or Qwen).

        This does not modify the legacy plan() method and follows the same LLM usage pattern.
        """
        if language_goal is None:
            assert self.language_goal is not None, "Language goal is not provided"
            language_goal = self.language_goal

        # Build initial state string from belief state
        initial_predicates = self._format_belief_state_for_planner()
        initial_state_str = json.dumps(initial_predicates, indent=4)

        response = ""
        plan: List[str] = []

        obs_hist = self.history_buffer.get_observation_history()
        action_high_hist = obs_hist["action_high"]
        obs_low_hist = obs_hist["obs_low"]
        if len(obs_low_hist) == 0:
            print("belief_state_update: no low-level observations available.")
            return

        current_timestamp = obs_low_hist[-1].timestamp
        imgs = [obs_low_hist[i].data["rgb"] for i in range(len(obs_low_hist))]
        last_img = imgs[-1]
        prev_actions = [action_high_hist[i].action for i in range(len(action_high_hist))] if self.history_buffer.action_high_history_length > 0 else []
        prev_actions_str = json.dumps(prev_actions, indent=4)

        prompt_example = {
            "belief_state": initial_state_str,
            "goal": language_goal,
            "action_history": prev_actions_str,
            "action_catalog": self.operators_str,
        }
        input_prompt = build_planner_prompt(
            example=prompt_example,
            is_baseline=False,
            use_action_history=self.use_action_history,
            planner_world_model=self.planner_world_model,
        )
        
        for _ in range(max_attempts):
            try:
                if self.planner_cfg.mode == "inference_gpt4o":
                    response = multimodal_query(
                        input_prompt,
                        [] if self.planner_world_model else [last_img],
                        engine=self.planner_cfg.INFERENCE.engine,
                    )[0]
                elif self.planner_cfg.mode == "inference":
                    response = self.planner.generate(
                        last_img,
                        input_prompt,
                        include_image=(not self.planner_world_model),
                    )
                    # response, total_time, generation_time = llm_task_planning.make_inference(last_img, input_prompt, self.planner_model, self.planner_tokenizer, max_new_tokens=self.planner_cfg["INFERENCE"]["max_new_tokens"], temperature=self.planner_cfg["INFERENCE"]["temperature"], min_p=self.planner_cfg["INFERENCE"]["min_p"])
                    # response, total_time, generation_time = llm_task_planning.make_inference(None, input_prompt, self.planner_model, self.planner_tokenizer, max_new_tokens=self.planner_cfg["INFERENCE"]["max_new_tokens"], temperature=self.planner_cfg["INFERENCE"]["temperature"], min_p=self.planner_cfg["INFERENCE"]["min_p"])
                    # print(f"Total time: {total_time}, Generation time: {generation_time}")
                    # print(f"Response: {response}")

                state_action_sequence = parse_json(response)
                plan_action_names = [step["action"]["action_name"] for step in state_action_sequence]
                plan_full_sequence = [step for step in state_action_sequence]
                plan_full_sequence_str = json.dumps(plan_full_sequence, indent=4)
                break
            except Exception as e:
                print(f"Error in plan_generation: {e}")
                response = ""
                plan_action_names = []
                plan_full_sequence = []
                plan_full_sequence_str = ""

        plan_step_dir = None
        if verbose and log_dir:
            plan_step_dir = os.path.join(log_dir, f"plan_step_{self.plan_index}")
            os.makedirs(plan_step_dir, exist_ok=True)
            with log_output_to_file(os.path.join(plan_step_dir, "plan_generation.txt")):
                print("\n\n" + "=" * 100)
                print("plan_generation")
                print("-" * 50)
                print("belief_state")
                for predicate, value in sorted(self.belief_state.items()):
                    print(f"{predicate}: {value}")
                print("-" * 50)
                print("llm input")
                print(f"Input prompt: {input_prompt}")
                print("-" * 50)
                print("llm output")
                print(f"Response: {response}")
                print("-" * 50)
                print("plan generation")
                print(f"Plan action names: {plan_action_names}")
                print(f"Plan full sequence: {plan_full_sequence_str}")
                print("\n\n" + "=" * 100)

        self.plan_index += 1

        return plan_action_names, plan_full_sequence, plan_step_dir

    def _build_or_load_object_predicate_dictionary(self):
        """
        Build or load the objects-to-predicates dictionary.
        
        Returns:
            Dict mapping object names (lowercase) to their associated predicates (capitalized).
        """

        dict_path = os.path.join(self.operators_dir, "object_predicate_dic.json")
        
        # Try to load existing dictionary
        if os.path.exists(dict_path):
            print(f"Loading object-predicate dictionary from {dict_path}")
            with open(dict_path, 'r') as f:
                return json.load(f)

        print("Building object-predicate dictionary from scratch...")
        ########BOIL WATER DOMAIN#########
        # object_predicate_dic = {
        #     "kettle": ["It is known whether the kettle contains water.", "The kettle contains water.", "The kettle is in the sink.", "The kettle is on the counter.", "The kettle is on the kettle base.", "The kettle is plugged in.", "The kettle is turned on.", "The kettle is under the faucet water stream.", "The kettle lid is on the kettle.", "The kettle lid is open."],
        #     "kettle lid": ["The kettle lid is on the counter.", "The kettle lid is on the kettle.", "The kettle lid is open."],
        #     "pot": ["It is known whether the pot contains water.", "The pot contains water.", "The pot is in the sink.", "The pot is on the counter.", "The pot is on the induction cooker.", "The pot is on the shelf.", "The pot lid is on the pot.", "The pot lid is open."],
        #     "pot lid": ["The pot lid is on the counter.", "The pot lid is on the pot.", "The pot lid is open."],
        #     "mug": ["The mug contains water.", "The mug is in the sink.", "The mug is inside the microwave.", "The mug is on the counter near the microwave.", "The mug is on the counter.", "The mug is on the drying rack."],
        #     "microwave": ["It is known whether the microwave is empty.", "The microwave is empty.", "The microwave is on.", "The microwave door is open."],
        #     "bowl": ["The bowl is in the microwave.", "The bowl is on the counter."],
        #     "faucet": ["The faucet is turned on."],
        #     "water bottle": ["The water bottle cap is on the water bottle.", "The water bottle cap is open.", "The water bottle contains water.", "The water bottle is on the counter.", "The water bottle is on the shelf."],
        #     "water bottle cap": ["The water bottle cap is on the counter."],
        #     "induction cooker": ["The induction cooker is turned on.",]
        # }
        ##########MAKE INSTANT NOODLES DOMAIN############
        # object_predicate_dic = {
        #     "instant noodle bowl": ["The instant noodle bowl contains water.","The instant noodle bowl is in the microwave.","The instant noodle bowl is on the countertop.","The instant noodle bowl lid is on the countertop.","The instant noodle bowl lid is on the instant noodle bowl.","The instant noodle bowl lid is open.",],
        #     "instant noodle bag": ["The clip is on the instant noodle bag.", "The instant noodle bag is open."],
        #     "instant noodle block": ["The instant noodle block is in the ceramic bowl.","The instant noodle block is in the instant noodle bag.","The instant noodle block is in the pot.",],
        #     "fried egg": ["The fried egg is in the ceramic bowl.","The fried egg is in the instant noodle bowl.","The fried egg is in the pot.","The fried egg is on the ceramic plate.","The fried egg is on the pan.",],
        #     "sausage": ["The sausage is in the ceramic bowl.","The sausage is in the pot.","The sausage is inside the instant noodle bowl.","The sausage is on the ceramic plate.","The sausage is on the pan.",],
        #     "spatula": ["The spatula is available.",],
        #     "electric kettle": ["The electric kettle contains water.","The electric kettle is plugged in.", "It is known whether the water is hot.", "The water is hot."],
        #     "ceramic bowl": ["The ceramic bowl contains water.","The ceramic bowl is in the microwave.","The ceramic bowl is on the countertop.",],
        #     "microwave": ["The microwave door is open.","The microwave is turned on.",],
        #     "pan": ["The pan lid is open."],
        #     "pan lid": ["The pan lid is on the ceramic bowl.","The pan lid is on the countertop.","The pan lid is on the pan.","The pan lid is open.",],
        #     "pot": ["The pot contains water.","The pot is on the stove.","The pot lid is on the countertop.","The pot lid is on the pot.","The pot lid is open.",],
        #     "stove": ["The stove is turned on.",]
        # }
        ###########CLEAN UP KITCHEN DOMAIN############
        object_predicate_dic = {
            "ceramic plate": ["The ceramic plate has soap suds.","The ceramic plate is clean.","The ceramic plate is in the dish rack.","The ceramic plate is in the sink.","The ceramic plate is on the countertop.","The ceramic plate is on the dining table.",],
            "countertop": ["The countertop is clean.","The tissue is in the tissue box.","The tissue is in the trash can.","The tissue is on the countertop."],
            "dish soap bottle": ["The dish soap bottle contains dish soap."],
            "faucet": ["The faucet is on.","The dish soap bottle contains dish soap.","The sponge is available."],
            "food container": ["The food container is in the fridge.","The food container is on the countertop.","The food container is on the dining table.","The food container is open."],
            "food": ["The food is in the food container.","The food is on the ceramic plate.","The food is on the paper plate.","The food container is in the fridge.","The food container is on the countertop.","The food container is on the dining table.","The food container is open."],
            "fridge door": ["The fridge door is open."],
            # "ketchup bottle": ["The ketchup bottle is in the fridge.","The ketchup bottle is on the countertop.","The ketchup bottle is on the dining table."],
            # "paper plate": ["The paper plate is in the trash can.","The paper plate is on the countertop.","The paper plate is on the dining table."],
            "sponge": ["The sponge is available."],
            "tissue": ["The tissue is in the tissue box.","The tissue is in the trash can.","The tissue is on the countertop.",]
        }

        # dict_path = os.path.join(self.operators_dir, "object_predicate_dic.json")
        
        # # Try to load existing dictionary
        # if os.path.exists(dict_path):
        #     print(f"Loading object-predicate dictionary from {dict_path}")
        #     with open(dict_path, 'r') as f:
        #         return json.load(f)
        
        # print("Building object-predicate dictionary from scratch...")
        # object_predicate_dic = {}
        
        # # LLM prompt for extracting relevant objects from a predicate
        # extract_objects_prompt = """You are an AI assistant that helps extract relevant objects from natural language state predicates.

        # # Task
        # Given a natural language state predicate, identify and extract all relevant objects that are described by or involved in this predicate.

        # # Instructions
        # - Carefully read the predicate
        # - Identify all objects (physical entities, body parts, appliances, etc.) mentioned or involved in the predicate
        # - Extract the object names as they appear in the predicate
        # - Return all identified object names in lowercase
        # - Be thorough - include all relevant objects, even if they play different roles in the predicate
        # - **IMPORTANT**: Do NOT count stationary surfaces as objects. For example, counter, sink, floor, table, wall, ceiling, etc. are NOT objects and should be excluded.

        # # Input Predicate
        # {predicate}

        # # Output Format
        # Respond with a JSON object containing a list of the extracted object names in lowercase:

        # ```json
        # {{
        # "objects": ["object1", "object2", ...]
        # }}
        # ```

        # # Examples

        # Example 1:
        # Input: "The right hand is holding the kettle."
        # Output:
        # ```json
        # {{
        # "objects": ["right hand", "kettle"]
        # }}
        # ```

        # Example 2:
        # Input: "The knife is on the counter."
        # Output (counter is excluded as it's a stationary surface):
        # ```json
        # {{
        # "objects": ["knife"]
        # }}
        # ```

        # Example 3:
        # Input: "Water flows into the pot."
        # Output:
        # ```json
        # {{
        # "objects": ["water", "pot"]
        # }}
        # ```

        # Example 4:
        # Input: "The mug is inside the sink."
        # Output (sink is excluded as it's a stationary surface):
        # ```json
        # {{
        # "objects": ["mug"]
        # }}
        # ```

        # Example 5:
        # Input: "It is known whether the cereal box contains a cereal bag."
        # Output:
        # ```json
        # {{
        # "objects": ["cereal box", "cereal bag"]
        # }}
        # ```

        # Example 6:
        # Input: "The salt bottle is held by the left hand."
        # Output:
        # ```json
        # {{
        # "objects": ["salt bottle", "left hand"]
        # }}
        # ```

        # Now extract the objects from the given predicate."""

        # # Process each predicate in predicate_set
        # for i, predicate in enumerate(self.predicate_set):
        #     print(f"Processing predicate {i+1}/{len(self.predicate_set)}: {predicate}")
            
        #     # Prepare the prompt
        #     prompt = extract_objects_prompt.format(predicate=predicate)
            
        #     # Query LLM
        #     max_attempts = 50
        #     extracted_objects = []
        #     for attempt in range(max_attempts):
        #         try:
        #             response = multimodal_query(prompt, [], engine="gpt-4o", temperature=0.8)[0]
        #             if attempt >= 25:
        #                 response = multimodal_query(prompt, [], engine="gpt-5", reasoning_effort="high")[0]
        #             parsed = parse_json(response)
        #             extracted_objects = parsed.get("objects", [])
        #             break
        #         except Exception as e:
        #             print(f"  Attempt {attempt+1} failed: {e}")
        #             time.sleep(1)
        #             if attempt == max_attempts - 1:
        #                 print(f"  Failed to extract objects for predicate: {predicate}")
        #                 extracted_objects = []
            
        #     # Add predicate to each extracted object
        #     for obj in extracted_objects:
        #         obj_lower = obj.strip().lower()
        #         predicate_capitalized = predicate.strip()
        #         # Ensure first letter is capitalized
        #         if predicate_capitalized and predicate_capitalized[0].islower():
        #             predicate_capitalized = predicate_capitalized[0].upper() + predicate_capitalized[1:]
                
        #         if obj_lower not in object_predicate_dic:
        #             object_predicate_dic[obj_lower] = []
        #         if predicate_capitalized not in object_predicate_dic[obj_lower]:
        #             object_predicate_dic[obj_lower].append(predicate_capitalized)
        
        # Save the dictionary
        print(f"Saving object-predicate dictionary to {dict_path}")
        with open(dict_path, 'w') as f:
            json.dump(object_predicate_dic, f, indent=4)
        
        return object_predicate_dic

    def get_relevant_objects(self):
        """
        Get the list of relevant objects from the objects-to-predicates dictionary.
        
        Returns:
            List of relevant object names (lowercase).
        """
        object_predicate_dic = self._build_or_load_object_predicate_dictionary()
        relevant_objects = list(object_predicate_dic.keys())
        return relevant_objects

    def get_relevant_binary_predicates(self):
        """
        Get the list of relevant binary predicates for the relevant objects.
        
        Binary predicates are those WITHOUT the "It is known whether" prefix.
        IMPORTANT: This function checks for overlap with three-valued predicates and excludes them.
        Must be called AFTER get_relevant_three_valued_predicates().
            
        Returns:
            Dict mapping object names to lists of binary predicates.
        """
        # Try to load from cache first
        cache_path = os.path.join(self.operators_dir, "relevant_binary_predicates.json")
        if os.path.exists(cache_path):
            print(f"Loading relevant binary predicates from cache: {cache_path}")
            with open(cache_path, 'r') as f:
                return json.load(f)
        
        print("Generating relevant binary predicates...")
        object_predicate_dic = self._build_or_load_object_predicate_dictionary()
        relevant_binary_predicates = {}
        
        three_valued_prefix = "It is known whether"
        
        # Build a set of all three-valued predicates for overlap checking
        all_three_valued_predicates = set()
        for obj, preds in self.relevant_three_valued_predicates.items():
            for pred in preds:
                all_three_valued_predicates.add(pred.strip())
        
        for obj in self.relevant_objects:
            if obj not in object_predicate_dic:
                relevant_binary_predicates[obj] = []
                continue
            
            binary_preds = []
            for predicate in object_predicate_dic[obj]:
                # Check if it's NOT a three-valued predicate (doesn't have the prefix)
                if predicate.strip().startswith(three_valued_prefix):
                    continue
                
                # Additional check: ensure this predicate is not already in three-valued predicates
                # (in case it exists without the prefix in the dictionary)
                if predicate.strip() in all_three_valued_predicates:
                    print(f"  Skipping '{predicate}' for '{obj}' - already in three-valued predicates")
                    continue
                
                binary_preds.append(predicate)
            
            relevant_binary_predicates[obj] = binary_preds
        
        # Final validation: check for any overlap between binary and three-valued predicates
        overlap_found = False
        for obj in self.relevant_objects:
            binary_set = set(pred.strip() for pred in relevant_binary_predicates.get(obj, []))
            three_valued_set = set(pred.strip() for pred in self.relevant_three_valued_predicates.get(obj, []))
            overlap = binary_set.intersection(three_valued_set)
            if overlap:
                print(f"WARNING: Overlap detected for object '{obj}': {overlap}")
                overlap_found = True
        
        if not overlap_found:
            print("✓ Validation passed: No overlap between binary and three-valued predicates")
        else:
            raise ValueError("Overlap detected between binary and three-valued predicates. Please check the predicate dictionary.")
        
        # Save to cache
        print(f"Saving relevant binary predicates to cache: {cache_path}")
        with open(cache_path, 'w') as f:
            json.dump(relevant_binary_predicates, f, indent=4)
        
        return relevant_binary_predicates

    def get_relevant_three_valued_predicates(self):
        """
        Get the list of relevant three-valued predicates for the relevant objects.
        
        Three-valued predicates are those WITH the "It is known whether" prefix.
        The prefix is removed in the output.
            
        Returns:
            Dict mapping object names to lists of three-valued predicates (with prefix removed).
        """
        # Try to load from cache first
        cache_path = os.path.join(self.operators_dir, "relevant_three_valued_predicates.json")
        if os.path.exists(cache_path):
            print(f"Loading relevant three-valued predicates from cache: {cache_path}")
            with open(cache_path, 'r') as f:
                return json.load(f)
        
        print("Generating relevant three-valued predicates...")
        object_predicate_dic = self._build_or_load_object_predicate_dictionary()
        relevant_three_valued_predicates = {}
        
        three_valued_prefix = "It is known whether"
        
        for obj in self.relevant_objects:
            if obj not in object_predicate_dic:
                relevant_three_valued_predicates[obj] = []
                continue
            
            three_valued_preds = []
            for predicate in object_predicate_dic[obj]:
                # Check if it's a three-valued predicate
                if predicate.strip().startswith(three_valued_prefix):
                    # Remove the prefix
                    clause = predicate.strip()[len(three_valued_prefix):].strip()
                    # Capitalize first letter
                    if clause and clause[0].islower():
                        clause = clause[0].upper() + clause[1:]
                    three_valued_preds.append(clause)
            
            relevant_three_valued_predicates[obj] = three_valued_preds
        
        # Save to cache
        print(f"Saving relevant three-valued predicates to cache: {cache_path}")
        with open(cache_path, 'w') as f:
            json.dump(relevant_three_valued_predicates, f, indent=4)
        
        return relevant_three_valued_predicates

    def get_actions_that_target_three_valued_predicates(self):
        """
        Get the list of action names that target (modify/change) three-valued predicates.
        
        Uses LLM (GPT-5) to identify actions that can modify each three-valued predicate.
            
        Returns:
            Dict with structure: {object_name: {predicate: [action_names]}}
        """
        # Try to load from cache first
        cache_path = os.path.join(self.operators_dir, "actions_that_target_three_valued_predicates.json")
        if os.path.exists(cache_path):
            print(f"Loading actions that target three-valued predicates from cache: {cache_path}")
            with open(cache_path, 'r') as f:
                return json.load(f)

        ########BOIL WATER DOMAIN#########
        # actions_that_target_three_valued_predicates = {
        #     "kettle": {"The kettle contains water.": ["inspect the closed kettle for water and find it contains water", "inspect the closed kettle for water and find it does not contain water", "inspect the open kettle for water and find it contains water", "inspect the open kettle for water and find it does not contain water", "fill the kettle with water from the faucet", "pour water from the water bottle to the kettle"],},
        #     "pot": {"The pot contains water.": ["inspect the closed pot for water and find it contains water", "inspect the closed pot for water and find it does not contain water", "inspect the open pot for water and find it contains water", "inspect the open pot for water and find it does not contain water", "fill the pot with water from the faucet", "pour water from the water bottle to the pot"],},
        #     "microwave": {"The microwave is empty.": ["inspect the closed microwave for emptiness and find it is empty", "inspect the closed microwave for emptiness and find it is not empty", "move bowl from microwave to counter", "move the mug with water from counter near the microwave to microwave"],},
        # }

        ########MAKE INSTANT NOODLES DOMAIN############
        # actions_that_target_three_valued_predicates = {
        #     "electric kettle": {"The water is hot.": ["inspect the temperature of the water in the electric kettle and find the water is hot", "inspect the temperature of the water in the electric kettle and find the water is not hot", "heat water with the electric kettle"],},
        # }

        ########CLEAN UP KITCHEN DOMAIN############
        actions_that_target_three_valued_predicates = {}
        
        # print("Generating actions that target three-valued predicates using LLM...")
        # identify_actions_prompt = """You are an AI assistant that helps identify actions that can modify state predicates in a robotic task planning domain.

        # # Task
        # Given a three-valued state predicate and a list of available actions (with their names, preconditions, and effects), identify all actions that can modify or change the value of the given predicate.

        # # Three-Valued State Predicates
        # Three-valued state predicates model uncertainty of state information. They can have three different values:
        # - **true**: The predicate is known to be true
        # - **false**: The predicate is known to be false  
        # - **unknown**: It is not known whether the predicate is true or false

        # # Instructions
        # - An action can modify a three-valued predicate if, after applying the action, the value of the predicate would change
        # - This includes:
        # - Information-gathering/inspection actions that change the predicate from "unknown" to "true" or "false"
        # - Manipulation actions that change the predicate from "true" to "false" or vice versa
        # - Actions that could indirectly affect the predicate's value
        # - Carefully examine the action name, preconditions, and effects for each action
        # - Reason thoroughly about whether each action could change the given predicate
        # - Be comprehensive - find ALL actions that could modify the predicate

        # # Input

        # ## Three-Valued State Predicate
        # {predicate}

        # ## Available Actions
        # {operators}

        # # Output Format
        # Respond with a JSON object containing a list of action names that can modify the predicate:

        # ```json
        # {{
        #     "action_names": ["action1", "action2", ...]
        # }}
        # ```

        # # Example

        # Input Predicate: "The kettle contains water."
        # Available Actions: [actions with names, preconditions, effects]

        # Output:
        # ```json
        # {{
        #     "action_names": ["inspect the kettle for water and find it contains water", "inspect the kettle for water and find it does not contain water", "wait while kettle fills with water"]
        # }}
        # ```

        # Now identify the actions that can modify the given predicate."""

        # actions_that_target_three_valued_predicates = {}
        
        # for obj, predicates in self.relevant_three_valued_predicates.items():
        #     if len(predicates) == 0:
        #         continue
            
        #     actions_that_target_three_valued_predicates[obj] = {}
            
        #     for predicate in predicates:
        #         print(f"Identifying actions for three-valued predicate: {predicate}")
                
        #         # Prepare the prompt
        #         prompt = identify_actions_prompt.format(
        #             predicate=predicate,
        #             operators=self.operators_str
        #         )
                
        #         # Query LLM
        #         max_attempts = 50
        #         action_names = []
        #         for attempt in range(max_attempts):
        #             try:
        #                 response = multimodal_query(prompt, [], engine="gpt-4o", temperature=0.8)[0]
        #                 if attempt >= 25:
        #                     response = multimodal_query(prompt, [], engine="gpt-5", reasoning_effort="high")[0]
        #                 parsed = parse_json(response)
        #                 action_names = parsed.get("action_names", [])
        #                 break
        #             except Exception as e:
        #                 print(f"  Attempt {attempt+1} failed: {e}")
        #                 time.sleep(1)
        #                 if attempt == max_attempts - 1:
        #                     print(f"  Failed to identify actions for predicate: {predicate}")
        #                     action_names = []
                
        #         actions_that_target_three_valued_predicates[obj][predicate] = action_names
        
        # Save to cache
        print(f"Saving actions that target three-valued predicates to cache: {cache_path}")
        with open(cache_path, 'w') as f:
            json.dump(actions_that_target_three_valued_predicates, f, indent=4)
        
        return actions_that_target_three_valued_predicates

    def relevant_object_detection(self, img: np.ndarray, verbose: bool = False, log_dir: Optional[str] = None, max_attempts: int = 10):
        """
        Detect which relevant objects are visible in the current observation.
        
        Args:
            img: RGB image observation
            verbose: Whether to log detailed information
            log_dir: Directory to save logs
            max_attempts: Maximum number of retry attempts
            
        Returns:
            Set of relevant object names that are visible in the current observation
        """
        
        # Create prompt for object detection
        relevant_objects_str = ", ".join(self.relevant_objects)
        
        object_detection_prompt = f"""
        You are an AI assistant that helps identify objects in kitchen scenes from an egocentric (first-person) viewpoint.

        # Task
        Given the image, identify which of the following relevant objects are currently visible in the scene:
        {relevant_objects_str}

        # Instructions
        - Look carefully at the image from the first-person perspective
        - Only identify the specified relevant objects, do not hallucinate or include other objects that are not specified in the list of relevant objects
        - Only identify objects that are visible and recognizable in the current view
        - Do not include objects that are mentioned but not actually visible or not recognizable in the current view

        # Output Format
        **Respond with a JSON object containing a list of the visible relevant objects in a fenced JSON code block, strictly and exactly following the JSON structure format shown below**:

        ```json
        {{
        "visible_relevant_objects": ["object1", "object2", ...]
        }}
        ```

        For example, if you can see a kettle and a pot in the image and they are specified in the provided list of relevant objects, respond with:
        ```json
        {{
        "visible_relevant_objects": ["kettle", "pot"]
        }}
        ```

        If no relevant objects are visible, respond with:
        ```json
        {{
        "visible_relevant_objects": []
        }}
        ```
        """

        discovered_objects = set()
        
        for attempt in range(max_attempts):
            try:
                response = multimodal_query(object_detection_prompt, [img], engine="gpt-5.6-sol")[0]
                parsed_response = parse_json(response)
                visible_relevant_objects = parsed_response.get("visible_relevant_objects", [])
                
                # Filter to only include valid relevant objects
                discovered_objects = set(obj for obj in visible_relevant_objects if obj in self.relevant_objects)
                
                if verbose:
                    print(f"Detected relevant objects: {discovered_objects}")
                
                break
                
            except Exception as e:
                print(f"Error in object detection attempt {attempt + 1}: {e}")
                if attempt == max_attempts - 1:
                    print("Failed to detect objects after all attempts")
                    discovered_objects = set()
        
        if verbose and log_dir:
            # Create a folder for this detection step
            plan_step_dir = os.path.join(log_dir, f"plan_step_{self.plan_index}")
            os.makedirs(plan_step_dir, exist_ok=True)
            
            # Save the image
            cv2.imwrite(os.path.join(plan_step_dir, f"img_for_object_detection.png"), img[:, :, ::-1])
            
            # Log the detection results
            with log_output_to_file(os.path.join(plan_step_dir, "object_detection.txt")):
                print("\n\n" + "=" * 100)
                print("relevant_object_detection")
                print("-" * 50)
                print("prompt")
                print(object_detection_prompt)
                print("-" * 50)
                print("detected objects")
                print(f"Discovered objects: {discovered_objects}")
                print("\n\n" + "=" * 100)
        
        return discovered_objects


    def relevant_object_detection_dino(self, img: np.ndarray, verbose: bool = False, log_dir: Optional[str] = None, max_attempts: int = 3):
        """
        Detect which relevant objects are visible in the current observation using DINO-X.

        Args:
            img: RGB image observation (H,W,3) np.uint8
            verbose: Whether to log detailed information
            log_dir: Directory to save logs and annotated images
            max_attempts: Maximum number of retry attempts

        Returns:
            Set of relevant object names that are visible in the current observation
        """

        # Prepare prompt in the required format: "obj1 . obj2 . obj3"
        assert not ("pot" in self.relevant_objects and "pan lid" in self.relevant_objects), "pot and pan lid cannot be detected together"
        classes = [o.strip().lower() for o in self.relevant_objects]
        text_prompt = " . ".join(classes)

        # Encode image to base64 using the SDK helper, following demo.py
        try:
            bgr = img[:, :, ::-1]
            # Write a temporary image file; prefer log_dir if provided for easier inspection
            if log_dir:
                plan_step_dir = os.path.join(log_dir, f"plan_step_{self.plan_index}")
                os.makedirs(plan_step_dir, exist_ok=True)
                tmp_image_path = os.path.join(plan_step_dir, "img_for_object_detection.png")
            else:
                tmp_image_path = os.path.join("/tmp", f"img_for_object_detection_{time.time_ns()}.png")
            if not cv2.imwrite(tmp_image_path, bgr):
                raise RuntimeError("Failed to write image for DINO-X request")
            image_b64 = image_to_base64(tmp_image_path)
        except Exception as e:
            print(f"Error preparing image for DINO-X: {e}")
            return set()

        # Initialize DINO-X client
        token = os.environ.get("DDS_CLOUDAPI_TOKEN", None)
        if token is None:
            print("DDS_CLOUDAPI_TOKEN environment variable is not set. Skipping DINO-X detection.")
            return set()

        api_path = "/v2/task/dinox/detection"
        api_body = {
            "model": "DINO-X-1.0",
            "image": image_b64,
            "prompt": {"type": "text", "text": text_prompt},
            "mask_format": "coco_rle",
            "targets": ["bbox", "mask"],
            "bbox_threshold": 0.25,
            "iou_threshold": 0.8,
        }

        discovered_objects = set()
        result = None

        for _ in range(max_attempts):
            try:
                client = Client(Config(token))
                task = V2Task(api_path=api_path, api_body=api_body)
                client.run_task(task)
                result = task.result
                break
            except Exception as e:
                print(f"Error calling DINO-X API: {e}")

        if result is None or not result.get("objects", []):
            print("DINO-X returned no results.")
            # Logging original image if requested
            if verbose and log_dir:
                plan_step_dir = os.path.join(log_dir, f"plan_step_{self.plan_index}")
                os.makedirs(plan_step_dir, exist_ok=True)
                cv2.imwrite(os.path.join(plan_step_dir, f"img_for_object_detection.png"), bgr)
                with log_output_to_file(os.path.join(plan_step_dir, "object_detection.txt")):
                    print("\n\n" + "=" * 100)
                    print("relevant_object_detection_dino")
                    print("-" * 50)
                    print("prompt")
                    print(text_prompt)
                    print("-" * 50)
                    print("detected objects")
                    print(f"Discovered objects: {discovered_objects}")
                    print("\n\n" + "=" * 100)
            return discovered_objects

        objects = result.get("objects", [])

        # Decode results and build annotations
        boxes = []
        masks = []
        confidences = []
        class_names = []
        class_name_to_id = {name: idx for idx, name in enumerate(classes)}
        class_ids = []

        for obj in objects:
            try:
                cls_name = str(obj.get("category", "")).strip().lower()
                # Filter to only include configured relevant objects
                if cls_name in classes:
                    discovered_objects.add(cls_name)
                # Collect for visualization regardless, so logs match detections
                boxes.append(obj["bbox"])  # [x1, y1, x2, y2]
                # Decode coco_rle mask to boolean array
                mask_decoded = mask_utils.decode(obj["mask"]).astype(bool)
                masks.append(mask_decoded)
                confidences.append(float(obj.get("score", 0.0)))
                class_names.append(cls_name)
                class_ids.append(class_name_to_id.get(cls_name, -1))
            except Exception as e:
                print(f"Error processing DINO-X object entry: {e}")

        # Logging
        if verbose and log_dir:
            plan_step_dir = os.path.join(log_dir, f"plan_step_{self.plan_index}")
            os.makedirs(plan_step_dir, exist_ok=True)

            # Save the original image (BGR)
            cv2.imwrite(os.path.join(plan_step_dir, f"img_for_object_detection.png"), bgr)

            # Prepare supervision detections
            if len(boxes) > 0:
                try:
                    boxes_np = np.array(boxes)
                    masks_np = np.array(masks) if len(masks) > 0 else None
                    class_ids_np = np.array(class_ids) if len(class_ids) > 0 else None
                    labels = [f"{n} {c:.2f}" for n, c in zip(class_names, confidences)]

                    detections = sv.Detections(
                        xyxy=boxes_np,
                        mask=masks_np,
                        class_id=class_ids_np,
                    )

                    # Draw boxes and labels
                    annotated = bgr.copy()
                    annotated = sv.BoxAnnotator().annotate(scene=annotated, detections=detections)
                    annotated = sv.LabelAnnotator().annotate(scene=annotated, detections=detections, labels=labels)
                    cv2.imwrite(os.path.join(plan_step_dir, "annotated_object_detection.jpg"), annotated)

                    # Draw masks on top
                    annotated_mask = sv.MaskAnnotator().annotate(scene=annotated.copy(), detections=detections)
                    cv2.imwrite(os.path.join(plan_step_dir, "annotated_object_detection_with_mask.jpg"), annotated_mask)
                except Exception as e:
                    print(f"Error creating annotations for DINO-X detections: {e}")

            # Log textual results
            with log_output_to_file(os.path.join(plan_step_dir, "object_detection.txt")):
                print("\n\n" + "=" * 100)
                print("relevant_object_detection_dino")
                print("-" * 50)
                print("prompt")
                print(text_prompt)
                print("-" * 50)
                print("detected objects")
                print(f"Discovered objects: {discovered_objects}")
                print("\n\n" + "=" * 100)

        return discovered_objects







    

        
