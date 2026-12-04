import json
import os
import re
import time
from datetime import datetime
from typing import Any, Dict, List, Optional

import numpy as np
from omegaconf import OmegaConf  # type: ignore

from planner_world_v0 import *
from planners import IntuitivePlanner, VisionLanguageModelPlanner


def _coerce_bool(value: Any, *, name: str) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        v = value.strip().lower()
        if v in {"true", "1", "yes", "y", "t"}:
            return True
        if v in {"false", "0", "no", "n", "f"}:
            return False
    raise ValueError(f"{name} must be a boolean-like value, got: {value!r}")


class PlanningBackend:
    """
    Backend for online human-in-the-loop planning.

    This class keeps planner state, action history, and belief updates while
    exposing observe/plan entrypoints for a separate user-facing frontend.
    """

    _INFO_KEYWORDS = ("inspect", "check")
    _UNKNOWN_PREFIX = "it is not that it is known whether"
    _STATE_NEED_INITIAL_OBSERVE = "need_initial_observe"
    _STATE_READY_TO_PLAN = "ready_to_plan"
    _STATE_ACTION_PROPOSED = "action_proposed"

    def __init__(
        self,
        task_domain_name: str,
        base_cfg_path: str,
        predictor_cfg_path: Optional[str],
        sft_predictor_checkpoint_path: Optional[str],
        planner_cfg_path: str,
        sft_planner_checkpoint_path: Optional[str],
        output_dir: str,
        data_dir: str,
        operator_version_name: str,
        planner_type: Optional[str] = None,
        is_baseline: bool = False,
        use_action_history: bool = True,
        planner_world_model: bool = False,
        goal_from_action_sequence: bool = False,
        goal_from_state_summary: bool = True,
        language_goal: Optional[str] = None,
    ):
        # Paths and logging directories
        self.task_domain_name = task_domain_name
        self.output_root = os.path.join(output_dir, task_domain_name)
        self.is_baseline = _coerce_bool(is_baseline, name="is_baseline")
        self.use_action_history = _coerce_bool(use_action_history, name="use_action_history")
        self.planner_world_model = _coerce_bool(planner_world_model, name="planner_world_model")
        self.goal_from_action_sequence = _coerce_bool(
            goal_from_action_sequence, name="goal_from_action_sequence"
        )
        self.goal_from_state_summary = _coerce_bool(
            goal_from_state_summary, name="goal_from_state_summary"
        )
        if self.goal_from_action_sequence == self.goal_from_state_summary:
            raise ValueError(
                "Exactly one of goal_from_action_sequence / goal_from_state_summary must be True."
            )
        if self.is_baseline and self.planner_world_model:
            raise ValueError("planner_world_model can only be used when is_baseline is False.")

        expected_planner_type = "baseline" if self.is_baseline else "intuitiveplanning"
        if planner_type:
            planner_type_normalized = planner_type.replace("_", "").lower()
            if planner_type_normalized != expected_planner_type:
                raise ValueError(
                    f"planner_type={planner_type!r} conflicts with is_baseline={self.is_baseline}. "
                    f"Expected {expected_planner_type!r}."
                )
        self.planner_type = expected_planner_type
        self.goal_source_name = (
            "goal_from_action_sequence"
            if self.goal_from_action_sequence
            else "goal_from_state_summary"
        )
        self.language_goal: Optional[str] = language_goal
        self.last_proposed_action: Optional[Dict[str, Any]] = None
        self._backend_state = self._STATE_NEED_INITIAL_OBSERVE

        # Load configs
        base_cfg = OmegaConf.load(base_cfg_path)
        planner_cfg = OmegaConf.merge(base_cfg, OmegaConf.load(planner_cfg_path))
        if sft_planner_checkpoint_path is not None and hasattr(planner_cfg, "MODEL"):
            planner_cfg.MODEL.sft_checkpoint_path = sft_planner_checkpoint_path

        # Keep action history long to preserve full conversation context
        history_buffer_cfg = {
            "observation_low_history_length": 1,
            "observation_high_history_length": 1,
            "action_low_history_length": 0,
            "action_high_history_length": 100,
        }
        config = {
            "HISTORY_BUFFER": history_buffer_cfg,
            "operators_dir": os.path.join(data_dir, operator_version_name),
            "PLANNER_BEHAVIOR": {
                "is_baseline": self.is_baseline,
                "use_action_history": self.use_action_history,
                "planner_world_model": self.planner_world_model,
                "goal_from_action_sequence": self.goal_from_action_sequence,
                "goal_from_state_summary": self.goal_from_state_summary,
            },
        }

        # Build session directory naming similar to gym runner
        session_dir = os.path.join(self.output_root)
        predictor_cfg = None
        if self._is_intuitive():
            assert predictor_cfg_path is not None, "predictor_cfg_path required for IntuitivePlanning"
            predictor_cfg = OmegaConf.merge(base_cfg, OmegaConf.load(predictor_cfg_path))
            if sft_predictor_checkpoint_path is not None and hasattr(predictor_cfg, "MODEL"):
                predictor_cfg.MODEL.sft_checkpoint_path = sft_predictor_checkpoint_path
            if "gpt" in predictor_cfg_path:
                session_dir += "_predictor_gpt"
            elif "qwen" in predictor_cfg_path:
                if sft_predictor_checkpoint_path is not None:
                    checkpoint_name = os.path.basename(sft_predictor_checkpoint_path)
                    session_dir += f"_predictor_qwen_ft_{checkpoint_name}"
                else:
                    session_dir += "_predictor_qwen_zs"

        if "gpt" in planner_cfg_path:
            session_dir += "_planner_gpt"
        elif "qwen" in planner_cfg_path:
            if sft_planner_checkpoint_path is not None:
                checkpoint_name = os.path.basename(sft_planner_checkpoint_path)
                session_dir += f"_planner_qwen_ft_{checkpoint_name}"
            else:
                session_dir += "_planner_qwen_zs"

        planner_behavior_suffix = (
            f"_{self.planner_type}"
            f"_history_{'on' if self.use_action_history else 'off'}"
            f"_world_model_{'on' if self.planner_world_model else 'off'}"
            f"_goal_{self.goal_source_name}"
        )
        session_dir += planner_behavior_suffix
        session_dir = os.path.join(session_dir, datetime.now().strftime("%Y%m%d_%H%M%S"))
        os.makedirs(session_dir, exist_ok=True)
        self.session_root_dir = session_dir
        self.task_plan_index = -1

        if self._is_intuitive():
            self.planner = IntuitivePlanner(
                config,
                predictor_cfg,
                planner_cfg,
                language_goal=self.language_goal,
                use_action_history=self.use_action_history,
                planner_world_model=self.planner_world_model,
            )
        elif self._is_baseline():
            self.planner = VisionLanguageModelPlanner(
                config,
                planner_cfg,
                language_goal=self.language_goal,
                use_action_history=self.use_action_history,
            )
        else:
            raise ValueError(f"Unknown planner_type: {self.planner_type}")

        # Save configs for reproducibility
        with open(os.path.join(self.session_root_dir, "config.json"), "w") as f:
            json.dump(config, f, indent=4)
        if predictor_cfg is not None:
            OmegaConf.save(predictor_cfg, os.path.join(self.session_root_dir, "predictor_cfg.yaml"))
        OmegaConf.save(planner_cfg, os.path.join(self.session_root_dir, "planner_cfg.yaml"))
        self._start_new_task_session()

    # ------------------------------------------------------------------ #
    # Helper utilities
    # ------------------------------------------------------------------ #
    def _is_intuitive(self) -> bool:
        return not self.is_baseline

    def _is_baseline(self) -> bool:
        return self.is_baseline

    def _assert_state(self, allowed_states: List[str], function_name: str):
        if self._backend_state in allowed_states:
            return
        allowed_str = ", ".join(allowed_states)
        raise ValueError(
            f"Invalid call to {function_name}() in state '{self._backend_state}'. "
            f"Allowed states: [{allowed_str}]."
        )

    def _start_new_task_session(self) -> str:
        self.task_plan_index += 1
        self.session_dir = os.path.join(
            self.session_root_dir, f"task_plan_{self.task_plan_index}"
        )
        os.makedirs(self.session_dir, exist_ok=True)
        return self.session_dir

    def _resolve_task_plan_type(self, language_goal: Optional[str]) -> Optional[str]:
        if language_goal in [None, ""]:
            return None

        task_domain_name = self.task_domain_name.strip().lower()
        language_goal_lower = language_goal.lower()

        if task_domain_name == "boil_water":
            matches = [
                task_plan_type
                for task_plan_type in ["kettle", "mug", "pot"]
                if re.search(rf"\b{re.escape(task_plan_type)}\b", language_goal_lower)
            ]
            if len(matches) > 1:
                raise ValueError(
                    "Ambiguous task plan type in language_goal. "
                    f"Matched multiple task types: {matches}."
                )
            return matches[0] if matches else None

        if task_domain_name == "make_instant_noodles":
            def _normalize_goal(goal: str) -> str:
                return re.sub(r"\s+", " ", goal.strip().rstrip(".").lower())

            goal_to_plan_type = {
                "prepare the instant noodle bowl with sausage by soaking": "bowl_noodle_soak_sausage",
                "prepare the instant noodle bowl with a fried egg by soaking": "bowl_noodle_soak_egg",
                "prepare the instant noodle bowl with sausage using the microwave": "bowl_noodle_microwave_sausage",
                "prepare the instant noodle bowl with a fried egg using the microwave": "bowl_noodle_microwave_egg",
                "prepare instant noodles from the instant noodle bag in a ceramic bowl with sausage by soaking": "bag_noodle_bowl_soak_sausage",
                "prepare instant noodles from the instant noodle bag in a ceramic bowl with a fried egg by soaking": "bag_noodle_bowl_soak_egg",
                "prepare instant noodles from the instant noodle bag in a ceramic bowl with sausage using the microwave": "bag_noodle_bowl_microwave_sausage",
                "prepare instant noodles from the instant noodle bag in a ceramic bowl with a fried egg using the microwave": "bag_noodle_bowl_microwave_egg",
                "prepare instant noodles from the instant noodle bag in a pot with sausage by soaking": "bag_noodle_pot_soak_sausage",
                "prepare instant noodles from the instant noodle bag in a pot with a fried egg by soaking": "bag_noodle_pot_soak_egg",
                "prepare instant noodles from the instant noodle bag in a pot with sausage using the stove": "bag_noodle_pot_stove_sausage",
                "prepare instant noodles from the instant noodle bag in a pot with a fried egg using the stove": "bag_noodle_pot_stove_egg",
            }
            normalized_goal = _normalize_goal(language_goal)
            if normalized_goal not in goal_to_plan_type:
                raise ValueError(
                    "Unknown make_instant_noodles language_goal. "
                    f"Expected one of {list(goal_to_plan_type.keys())}, got: {language_goal!r}"
                )
            return goal_to_plan_type[normalized_goal]

        return None

    def _is_info_gathering(self, action_name: str) -> bool:
        lname = action_name.lower()
        return any(k in lname for k in self._INFO_KEYWORDS)

    def _has_not_token(self, action_name: str) -> bool:
        return "not" in action_name.lower()

    def _get_operator_by_name(self, action_name: str) -> Optional[Dict[str, Any]]:
        for op in getattr(self.planner, "operators", []):
            if op.get("action_name", "") == action_name:
                return op
        return None

    def _extract_unknown_predicate(self, action: Dict[str, Any]) -> str:
        for predicate in action.get("precondition", []) or []:
            if self._UNKNOWN_PREFIX in predicate.lower():
                return predicate
        raise ValueError("Failed to find unknown predicate in info-gathering action preconditions.")

    def _find_opposite_info_action(self, action: Dict[str, Any], want_not: bool) -> Dict[str, Any]:
        unknown_predicate = self._extract_unknown_predicate(action)
        for op in getattr(self.planner, "operators", []):
            name = op.get("action_name", "")
            if not self._is_info_gathering(name):
                continue
            if unknown_predicate not in (op.get("precondition", []) or []):
                continue
            if self._has_not_token(name) == want_not:
                return op
        raise ValueError("Opposite optimistic determinism action not found for the provided action.")

    def _is_ground_truth_aligned(self, action_name: str, ground_truth: str) -> bool:
        gt = (ground_truth or "").strip().lower()
        has_not = self._has_not_token(action_name)
        return (gt == "yes" and not has_not) or (gt == "no" and has_not)

    def _initialize_belief_if_needed(self):
        if not self._is_intuitive():
            return
        if len(getattr(self.planner, "belief_state", {})) > 0:
            return
        obs_hist = self.planner.history_buffer.get_observation_history()
        obs_low_hist = obs_hist["obs_low"]
        if len(obs_low_hist) == 0:
            return

        class _PseudoAction:
            pass

        pseudo = _PseudoAction()
        pseudo.action = {"action_name": "camera_sweep", "precondition": [], "effect": []}
        # Initialize belief with the current observation but without logging an action to history
        self.planner.belief_state_update(action_high=pseudo, verbose=True, log_dir=self.session_dir)

    def _append_observation(self, image_observation: np.ndarray) -> float:
        timestamp = time.time()
        self.planner.history_buffer.create_and_add_observation_low(
            data={"rgb": image_observation}, timestamp=timestamp
        )
        return timestamp

    def _resolve_language_goal(self, language_goal: Optional[str] = None) -> str:
        if language_goal not in [None, ""]:
            self.language_goal = language_goal
        if self.language_goal in [None, ""]:
            raise ValueError("Language goal is not set. Provide language_goal in init/reset/plan call.")
        return self.language_goal

    def _run_plan_generation(
        self,
        language_goal_for_prompt: str,
        is_intervention: bool = False,
        intervention_msg: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        obs_hist = self.planner.history_buffer.get_observation_history()
        if len(obs_hist["obs_low"]) == 0:
            raise ValueError(
                "No observation in history. Call observe() with an image before planning."
            )

        plan_output = self.planner.plan_generation(
            language_goal=language_goal_for_prompt, verbose=True, log_dir=self.session_dir
        )
        if not isinstance(plan_output, (tuple, list)) or len(plan_output) != 3:
            self.last_proposed_action = None
            raise ValueError(
                "Planner returned invalid output. Ensure observation history is valid before planning."
            )
        plan_action_names, plan_full_sequence, plan_step_dir = plan_output

        if plan_action_names is None or len(plan_action_names) == 0 or plan_full_sequence is None:
            self.last_proposed_action = None
            return None

        # Log plan outputs explicitly
        if plan_step_dir is not None:
            with open(os.path.join(plan_step_dir, "plan_action_names.json"), "w") as f:
                json.dump(plan_action_names, f, indent=4)
            with open(os.path.join(plan_step_dir, "plan_full_sequence.json"), "w") as f:
                json.dump(plan_full_sequence, f, indent=4)
            if is_intervention:
                with open(os.path.join(plan_step_dir, "intervention.json"), "w") as f:
                    json.dump({"intervention": True, "message": intervention_msg}, f, indent=4)

        first_action_entry = plan_full_sequence[0]
        action_dict = first_action_entry.get("action", {})
        needs_operator_lookup = (
            not action_dict
            or "action_name" not in action_dict
            or "precondition" not in action_dict
            or "effect" not in action_dict
        )
        if needs_operator_lookup:
            # Baseline planners often return only action names; recover full schema from operators.
            first_action_name = action_dict.get("action_name", "") if action_dict else ""
            if not first_action_name:
                first_action_name = plan_action_names[0]
            action_dict = self._get_operator_by_name(first_action_name) or {
                "action_name": first_action_name,
                "precondition": [],
                "effect": [],
            }
        self.last_proposed_action = action_dict
        return action_dict

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #
    def observe(
        self,
        image_observation: np.ndarray,
        info_ground_truth: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        """
        Update backend after receiving a new observation and optional
        info-ground-truth feedback.
        """
        self._assert_state(
            [self._STATE_NEED_INITIAL_OBSERVE, self._STATE_ACTION_PROPOSED],
            "observe",
        )
        timestamp = self._append_observation(image_observation)

        if self._backend_state == self._STATE_NEED_INITIAL_OBSERVE:
            if info_ground_truth is not None:
                raise AssertionError("Initial observe must not include ground truth.")

            # Initialize belief on first observation for intuitive planning.
            if self._is_intuitive() and len(getattr(self.planner, "belief_state", {})) == 0:
                self._initialize_belief_if_needed()
                if len(getattr(self.planner, "belief_state", {})) == 0:
                    raise ValueError(
                        "belief state initialization fails, no relevant object detected, "
                        "belief state is empty need re-initialization"
                    )

            self._backend_state = self._STATE_READY_TO_PLAN
            return None

        if self.last_proposed_action is None:
            raise ValueError(
                "No proposed action available to record in history. "
                "Call plan() or intervention_replan() first."
            )

        # Handle info-gathering ground truth alignment
        action_to_record = self.last_proposed_action
        if info_ground_truth is not None:
            action_name = self.last_proposed_action.get("action_name", "")
            if not self._is_info_gathering(action_name):
                raise ValueError("Ground truth provided but last proposed action is not info-gathering.")
            aligned = self._is_ground_truth_aligned(action_name, info_ground_truth)
            if not aligned:
                want_not = not self._has_not_token(action_name)
                action_to_record = self._find_opposite_info_action(self.last_proposed_action, want_not)

        # Record executed action
        self.planner.history_buffer.create_and_add_action_high(
            action=action_to_record, timestamp_start=timestamp
        )

        # Belief update only applies to intuitive planning
        if self._is_intuitive():
            obs_hist = self.planner.history_buffer.get_observation_history()
            action_high_hist = obs_hist["action_high"]
            last_action_high = action_high_hist[-1] if len(action_high_hist) > 0 else None
            if last_action_high is None:
                raise ValueError("No high-level action available for belief update.")
            self.planner.belief_state_update(
                action_high=last_action_high, verbose=True, log_dir=self.session_dir
            )

        # Consume pending action to prevent consecutive observe() without new planning.
        self.last_proposed_action = None
        self._backend_state = self._STATE_READY_TO_PLAN
        return action_to_record

    def plan(
        self,
        language_goal: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        """
        Plan next action given the latest observation.
        """
        self._assert_state([self._STATE_READY_TO_PLAN], "plan")
        resolved_goal = self._resolve_language_goal(language_goal)
        action_dict = self._run_plan_generation(language_goal_for_prompt=resolved_goal)
        if action_dict is None:
            self._backend_state = self._STATE_READY_TO_PLAN
        else:
            self._backend_state = self._STATE_ACTION_PROPOSED
        return action_dict

    def intervention_replan(
        self,
        image_observation: np.ndarray,
        intervention_msg: str,
        language_goal: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        """
        Handle intervention and trigger replanning with a warning-augmented prompt.
        """
        self._assert_state([self._STATE_ACTION_PROPOSED], "intervention_replan")
        self._append_observation(image_observation)

        resolved_goal = self._resolve_language_goal(language_goal)
        normalized_msg = intervention_msg if intervention_msg not in [None, ""] else None
        if self.last_proposed_action is None:
            raise ValueError(
                "No existing proposed action to replan from. "
                "Call plan() first before intervention_replan()."
            )

        warning = (
            f"WARNING: ACTION {self.last_proposed_action.get('action_name', '')} "
            "IS INFEASIBLE GIVEN THE CURRENT PROVIDED INFORMATION."
        )
        if normalized_msg:
            normalized_msg = f"{warning} THE REASON IS THAT {normalized_msg}"
        else:
            normalized_msg = warning

        language_goal_for_prompt = (
            f"{resolved_goal}\n{normalized_msg}" if normalized_msg else resolved_goal
        )
        action_dict = self._run_plan_generation(
            language_goal_for_prompt=language_goal_for_prompt,
            is_intervention=True,
            intervention_msg=normalized_msg,
        )
        if action_dict is None:
            self._backend_state = self._STATE_READY_TO_PLAN
        else:
            self._backend_state = self._STATE_ACTION_PROPOSED
        return action_dict

    def reset(self, language_goal: Optional[str] = None, start_new_task_session: bool = True):
        resolved_language_goal = (
            language_goal if language_goal not in [None, ""] else self.language_goal
        )
        task_plan_type = None
        if self._is_intuitive():
            task_plan_type = self._resolve_task_plan_type(resolved_language_goal)

        if language_goal not in [None, ""]:
            self.language_goal = language_goal
        if self._is_intuitive():
            self.planner.reset(language_goal=self.language_goal, plan_type=task_plan_type)
        else:
            self.planner.reset(language_goal=self.language_goal)
        if start_new_task_session:
            self._start_new_task_session()
        self.last_proposed_action = None
        self._backend_state = self._STATE_NEED_INITIAL_OBSERVE


if __name__ == "__main__":

    task_domain_name = "boil_water"
    data_dir = "/path/to/data/boil_water/collection_c"
    operator_version_name = "operators_gpt4o"

    planner_type = "intuitiveplanning"
    is_baseline = False
    use_action_history = True
    planner_world_model = False
    goal_from_action_sequence = False
    goal_from_state_summary = True
    base_dir = "/path/to/data"
    base_cfg_path = os.path.join(base_dir, "configs/base.yaml")
    predictor_cfg_path = os.path.join(base_dir, "configs/boil_water/online_planning/predicator/qwen3vl_8b_instruct_bnb_4b.yaml")
    sft_predictor_checkpoint_path = None # use zero-shot Qwen3VL for predictor inference
    planner_cfg_path = os.path.join(base_dir, "configs/boil_water/online_planning/planner/qwen3vl_8b_instruct_bnb_4b.yaml")
    sft_planner_checkpoint_path = "/path/to/data/boil_water/experiments/plan_generation/v16_213153_044531_random_12epoch/sft_outputs/checkpoint-132"

    planner_type = "baseline"
    is_baseline = True
    use_action_history = True
    planner_world_model = False
    base_dir = "/path/to/data"
    base_cfg_path = os.path.join(base_dir, "configs/base.yaml")
    predictor_cfg_path = None
    sft_predictor_checkpoint_path = None
    planner_cfg_path = os.path.join(base_dir, "configs/boil_water/online_planning/planner/qwen3vl_8b_instruct_bnb_4b.yaml")
    sft_planner_checkpoint_path = "/path/to/data/boil_water/experiments/plan_generation/v17_104838_384572_random_12epoch/sft_outputs/checkpoint-132"
    goal_from_action_sequence = False
    goal_from_state_summary = True

    output_dir = "/path/to/data/boil_water/experiments/online_planning"
    language_goal = "Heat water in a suitable container."

    backend = PlanningBackend(
        task_domain_name,
        base_cfg_path,
        predictor_cfg_path,
        sft_predictor_checkpoint_path,
        planner_cfg_path,
        sft_planner_checkpoint_path,
        output_dir,
        data_dir,
        operator_version_name,
        planner_type=planner_type,
        is_baseline=is_baseline,
        use_action_history=use_action_history,
        planner_world_model=planner_world_model,
        goal_from_action_sequence=goal_from_action_sequence,
        goal_from_state_summary=goal_from_state_summary,
        language_goal=language_goal,
    )