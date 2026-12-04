import json
import os
from PIL import Image
import numpy as np
from tqdm import tqdm
import cv2
import time
import shutil
from datetime import datetime
import copy
import asyncio
import gc
from omegaconf import OmegaConf
import random

try:
    from .planner_world_v0 import *
except ImportError:
    from planner_world_v0 import *

from paw.foundation_model.gpt import multimodal_query
from paw.foundation_model.parsing import parse_json
from paw.utils.log import log_output_to_file

try:
    from .typed_bimanual_state_action_sequences import (
        generate_typed_bimanual_all_sub_state_action_sequences as _generate_typed_bimanual_all_sub_state_action_sequences,
        generate_typed_bimanual_complete_state_action_sequences as _generate_typed_bimanual_complete_state_action_sequences,
        generate_typed_bimanual_planner_finetuning_data as _generate_typed_bimanual_planner_finetuning_data,
    )
except ImportError:
    from typed_bimanual_state_action_sequences import (
        generate_typed_bimanual_all_sub_state_action_sequences as _generate_typed_bimanual_all_sub_state_action_sequences,
        generate_typed_bimanual_complete_state_action_sequences as _generate_typed_bimanual_complete_state_action_sequences,
        generate_typed_bimanual_planner_finetuning_data as _generate_typed_bimanual_planner_finetuning_data,
    )

GOAL_GENERATION_PROMPT = """
### Objective
You are an intelligent assistant specializing in inferring high-level goals for robot task planning. You will be given:
- A task plan: a chronological sequence of high-level actions, where each action is described by its name, preconditions, and effects, all in natural language.

Your objective is to **analyze the task plan step by step to infer the most appropriate high-level goal** that this task plan is intended to achieve.

### Requirements
1. The goal must be a **concrete, high-level description** of the task plan's intended outcome.
2. It must be **achievable by executing the given task plan step by step**.
3. Prefer **high-level but specific goals** over overly vague or overly detailed ones. The goal must be **high-level but specific** -- avoid overly vague or overly detailed goals.
4. Your output must reflect a **deep understanding** of the actions, their dependencies, and their cumulative effect.
5. The ordering of actions in the task plan is important and must be preserved in the goal.

### Output Format
You should output the most appropriate high-level language goal that the task plan is intended to achieve, in the following JSON format. IMPORTANT: Your response must be a fenced JSON code block that strictly follows the format shown below.
```json
{{"language_goal": "<your inferred high-level language goal>"}}
```

### Task Input

#### Task Plan
{task_plan}

Now begin by analyzing the task plan step by step. After reasoning through it, output the most appropriate high-level language goal as a fenced JSON code block strictly following the required Output Format.
"""

# GOAL_GENERATION_HIGH_PROMPT = """
# ### Objective
# You are an intelligent assistant specializing in inferring high-level goals for robot task planning. You will be given:
# - A task plan: a chronological sequence of high-level actions, where each action is described by its name, preconditions, and effects, all in natural language.

# Your objective is to **analyze the task plan step by step to infer the most appropriate high-level goal** that this task plan is intended to achieve.

# ### Requirements
# 1. The goal must be a **succinct, meaningful, and high-level language description** of the task plan's intended outcome.
# 2. It must be **achievable by executing the given task plan step by step**.
# 3. Prefer **succinct, meaningful, and high-level goals** over overly detailed ones.
# 4. Your output must reflect a **deep understanding** of the actions, their dependencies, and their cumulative effect.

# ### Output Format
# You should output the most appropriate high-level language goal that the task plan is intended to achieve, in the following JSON format. IMPORTANT: Your response must be a fenced JSON code block that strictly follows the format shown below.
# ```json
# {{"language_goal": "<your inferred high-level language goal>"}}
# ```

# ### Task Input

# #### Task Plan
# {task_plan}

# Now begin by analyzing the task plan step by step. After reasoning through it, output the most appropriate high-level language goal as a fenced JSON code block strictly following the required Output Format.
# """

GOAL_GENERATION_HIGH_PROMPT = """
### Objective
You are an intelligent assistant specialized in inferring the intended high-level goal of a robot task plan.

You will be given:
- A **task plan**: a chronological sequence of high-level actions. Each action is described in natural language and may include its name, preconditions, and effects.

Your task is to infer the **single most appropriate high-level language goal** that this task plan is intended to achieve.

### Core Principle
A task plan is typically generated to achieve a goal. Here, you must perform the reverse inference:
- given the task plan,
- infer the **intended task goal** that the plan is designed to accomplish.

The goal should capture **what the plan is trying to achieve**, rather than merely restating **how** the actions are executed.

### Requirements
1. Infer a goal that is **consistent with the entire task plan**.
2. The goal must be a **succinct, meaningful, and high-level language description** of the intended outcome.
3. The goal must be **achievable by executing the given task plan step by step**.
4. Prefer describing the **final intended accomplishment** of the plan, rather than listing intermediate states or action details.
5. Prefer the **most specific high-level goal that is clearly supported by the full plan**, but **do not invent intentions that are not grounded in the plan**.
6. Avoid goals that are:
   - overly low-level,
   - merely a paraphrase of the action sequence,
   - overly vague when a clearer high-level goal is supported.
7. Your inference should reflect a deep understanding of:
   - the semantic meaning of each action,
   - the dependencies between actions,
   - and the cumulative outcome of the full sequence.

### Output Instructions
First, carefully analyze the task plan step by step and reason about what overall goal the full sequence is intended to achieve.

Then, after completing your reasoning, output the final inferred high-level language goal in the following JSON format.

IMPORTANT:
- You should explicitly show your reasoning and analysis before the final JSON block.
- The final answer must appear as a fenced JSON code block.
- The JSON must strictly follow the format below.
- The final JSON block must contain only the inferred goal, with no extra fields.

```json
{{"language_goal": "<your inferred high-level language goal>"}}
```

### Task Input

#### Task Plan
{task_plan}

Now begin by analyzing the task plan step by step, infer the single most appropriate high-level goal it is intended to achieve, and then output the final result as a fenced JSON code block strictly following the required format.
"""

ENVIRONMENT_STATE_SUMMARIZATION_PROMPT = """
### Objective
You are an intelligent assistant specialized in understanding and summarizing environment states for robot task planning.

You will be given:
- An **environment state**: a list of natural-language descriptions about the environment. Each description captures some aspect of the current environment, such as object states, object relations, spatial arrangements, or other relevant situational information.

Your task is to carefully analyze the full environment state and produce a **concise, coherent, and comprehensive summary** of it.

### Core Principle
The environment state is presented as a list of individual natural-language descriptions. Your job is not to simply repeat them one by one, but to:
- reason over the full set of descriptions,
- integrate them into a coherent understanding of the environment,
- and produce a summary that preserves **all of the information** contained in the input without omission.

The summary should capture **the full set of conditions that hold in the environment**, including both **positive statements** and **explicitly stated negative or unknown conditions**, in a more compact and natural form, while remaining faithful to the input descriptions.

### Requirements
1. The summary must be **fully consistent with the input environment state**.
2. The summary must cover **all descriptions** in the input environment state, with **no missing information**.
3. The summary must be **concise, coherent, and natural**, rather than a mechanical repetition of the input list.
4. The summary must preserve the **full meaning** of each input description, including negations and uncertainty, even if the wording is different.
5. You may reorganize, combine, and rephrase information for clarity, but you must **not omit, distort, or weaken** any information present in the input.
6. Do **not** introduce any facts, assumptions, or inferences that are not grounded in the input environment state.
7. Your summary should reflect a deep understanding of:
   - the semantic meaning of each description,
   - the relations and dependencies across descriptions,
   - and the overall environment state formed by the full set of descriptions.

### Output Instructions
First, carefully analyze the environment state description by description and reason about the full environment state they collectively specify.

During your reasoning, you must ensure that:
- **every input description is explicitly accounted for**, and
- you **verify that no information (including negative or unknown conditions) is omitted** in your understanding.

Then, after completing your reasoning, output the final summary of the environment state in the following JSON format.

IMPORTANT:
- You should explicitly show your reasoning and analysis before the final JSON block.
- The final answer must appear as a fenced JSON code block.
- The JSON must strictly follow the format below.
- The final JSON block must contain only the summary, with no extra fields.

```json
{{"environment_state_summary": "<your summary of the environment state>"}}
```

### Task Input

#### Environment State
{environment_state}

Now begin by analyzing the environment state carefully, ensure that every input description (including negative and unknown statements) is accounted for, and then output a concise, coherent, and comprehensive summary as a fenced JSON code block strictly following the required format.
"""

FORWARD_REPAIR_PROMPT = """
You are a careful state-set editor for task planning under partial observability.

# Goal
Given:
(1) a previous state S_prev as a set of language predicates (strings),
(2) a ground-truth observation set O_observation_predicates (a set of language predicates) that MUST hold at the current step,
produce an updated state S_new (also a set of language predicates) that:
- strictly satisfies all predicates in O_observation_predicates (exactly as written),
- resolves contradictions using O_observation_predicates as the source of truth,
- makes minimal necessary changes to S_prev (inertia everywhere else).

This is NOT a commonsense completion task.
Do NOT invent new facts.
Do NOT infer likely or plausible facts.
Only edit the given previous state S_prev to enforce O_observation_predicates and resolve conflicts with O_observation_predicates to produce the updated state S_new.

# Definitions
- A language predicate is a language statement string. A language predicate can either be a **base predicate** or a **negation of a base predicate**. A base predicate is always an affirmative statement.
- Negation of a base predicate is expressed ONLY in the exact form:
  "It is not that [predicate]."
- A contradiction can be:
  (A) Explicit negation contradiction:
      X  vs  "It is not that X",
      e.g., "The pot is on the stove." vs "It is not that the pot is on the stove.",
      e.g., "It is known whether the kettle contains water." vs "It is not that it is known whether the kettle contains water."
  (B) Semantic conflict between mutually exclusive claims about the SAME entity or attribute:
      e.g., "The pot is on the stove." vs "The pot is in the sink."

Treat all predicates as exact, case-sensitive strings.
Do NOT paraphrase, rewrite, normalize, or change punctuation of any predicate.

# Task
Construct S_new for the current step using only S_prev and O_observation_predicates.
S_new represents the updated state, after incorporating the ground-truth observation set O_observation_predicates at the current step, onto the previous state S_prev.

**Follow the rules strictly in the order below.**

## **Rule 1 — Inertia**
Start from S_prev unchanged.

## **Rule 2 — Enforce Observation**
All predicates in O_observation_predicates MUST appear in S_new exactly as written.
If any predicate in O_observation_predicates is missing, add it.

## **Rule 3 — Resolve Explicit Negation Conflicts**
Definition: The base predicate of "It is not that X" is exactly the string X. A base predicate is always an affirmative statement.
For any base predicate X:
- If O_observation_predicates contains X, remove "It is not that X" from S_new if present.
- If O_observation_predicates contains "It is not that X", remove X from S_new if present.

If S_prev contains both X and "It is not that X" and O_observation_predicates contains neither:
- keep the version that requires fewer removals and fewer conflicts with O_observation_predicates,
- prefer minimal change.

## **Rule 4 — Resolve Semantic Conflicts Using O_observation_predicates**
If any predicate in S_prev semantically conflicts with any predicate in O_observation_predicates
(even if not an explicit negation),
you MUST remove the conflicting S_prev predicate so that all predicates in O_observation_predicates can hold.

Constraints:
- Only resolve conflicts that are NECESSARY to satisfy O_observation_predicates.
- Do NOT perform broad commonsense reasoning.
- Do NOT introduce alternative or intermediate predicates.
- Only remove conflicting predicates from S_prev and keep predicates from O_observation_predicates.

## **Rule 5 — Minimal Change**
Outside of enforcing O_observation_predicates and resolving conflicts with O_observation_predicates,
keep all predicates from S_prev unchanged.
Do NOT delete predicates unless required by Rules 3 or 4.

---

# Output Requirements
You need to output the updated state S_new given the previous state S_prev and the ground-truth observation set O_observation_predicates, as a fenced JSON code block:
- The output must be a valid JSON object.
- The output must be enclosed in a fenced code block using ```json```.
- The JSON structure must strictly and exactly follow the format below.

The JSON structure MUST be exactly as follows (strictly and exactly follow the format):
```json
{{
  "state_new": ["predicate1", "predicate2", ...],
  "added": ["predicate1", "predicate2", ...],
  "removed": ["predicate1", "predicate2", ...],
  "conflicts_resolved": [
    {{
      "kept": "<predicate from O_observation_predicates kept>",
      "removed": "<conflicting predicate from S_prev removed>",
      "reason": "<very brief reason: semantic conflict or explicit negation conflict>"
    }}
  ]
}}
```

Added/Removed definitions (must follow exactly):
- "added" = predicates that appear in "state_new" but NOT in S_prev.
- "removed" = predicates that appear in S_prev but NOT in "state_new".

Hard Constraints:
- Every predicate in "added" MUST appear verbatim in O_observation_predicates exactly as written.
- Every predicate in "removed" MUST come from S_prev.
- "state_new" MUST be a subset of: (S_prev ∪ O_observation_predicates).
- Do NOT introduce any predicate not present in the inputs.
- Do NOT rewrite any predicate text.

---

# Few-Shot Examples

## Example 1

### S_prev (previous state)
[
    "The towel is within reach of both hands.",
    "The left hand is free to grasp objects.",
    "The right hand is free to grasp objects.",
    "The cabinet door handle is within reach of the right hand.",
    "The left hand is wet."
]

### O_observation_predicates (ground-truth observation; must hold now)
[
    "The left hand is dry.",
    "The right hand is dry.",
    "The towel is saturated with water.",
    "It is not that the left hand holds the towel.",
    "It is not that the right hand holds the towel.",
    "The cabinet door handle is within reach of the right hand.",
    "It is not that it is known whether the cabinet contains a cutting board."
]

### Correct output
```json
{{
    "state_new": [
        "The towel is within reach of both hands.",
        "The left hand is free to grasp objects.",
        "The right hand is free to grasp objects.",
        "The cabinet door handle is within reach of the right hand.",
        "The left hand is dry.",
        "The right hand is dry.",
        "The towel is saturated with water.",
        "It is not that the left hand holds the towel.",
        "It is not that the right hand holds the towel.",
        "It is not that it is known whether the cabinet contains a cutting board."],
    "added": [
        "The left hand is dry.",
        "The right hand is dry.",
        "The towel is saturated with water.",
        "It is not that the left hand holds the towel.",
        "It is not that the right hand holds the towel.",
        "It is not that it is known whether the cabinet contains a cutting board."],
    "removed": ["The left hand is wet."],
    "conflicts_resolved": [
    {{
        "kept": "The left hand is dry.",
        "removed": "The left hand is wet.",
        "reason": "semantic conflict"
    }}]
}}
```

Notes:
- "The left hand is wet." is removed due to semantic conflict with O_observation_predicates.
- All predicates in O_observation_predicates are included exactly as written.
- All other non-conflicting predicates in S_prev are preserved by inertia.
- No new predicates are invented.

---

## Example 2

### S_prev (previous state)
[
    "The refrigerator door handle is within reach of the right hand.",
    "The right hand is free to contact the refrigerator door.",
    "It is not that it is known whether the refrigerator contains broccoli.",
    "The refrigerator door is closed.",
]

### O_observation_predicates (ground-truth observation; must hold now)
[
    "The refrigerator contains broccoli.",
    "It is known whether the refrigerator contains broccoli.",
    "The refrigerator door is open.",
    "The left hand is free.",
    "The right hand is free."
]

### Correct output
```json
{{
    "state_new": [
        "The refrigerator door handle is within reach of the right hand.",
        "The right hand is free to contact the refrigerator door.",
        "The refrigerator contains broccoli.",
        "It is known whether the refrigerator contains broccoli.",
        "The refrigerator door is open.",
        "The left hand is free.",
        "The right hand is free."],
    "added": [
        "The refrigerator contains broccoli.",
        "It is known whether the refrigerator contains broccoli.",
        "The refrigerator door is open.",
        "The left hand is free.",
        "The right hand is free."],
    "removed": ["It is not that it is known whether the refrigerator contains broccoli.", "The refrigerator door is closed."],
    "conflicts_resolved": [
    {{
        "kept": "It is known whether the refrigerator contains broccoli.",
        "removed": "It is not that it is known whether the refrigerator contains broccoli.",
        "reason": "explicit negation conflict"
    }},
    {{
        "kept": "The refrigerator door is open.",
        "removed": "The refrigerator door is closed.",
        "reason": "semantic conflict"
    }}]
}}
```

Notes:
- "It is not that it is known whether the refrigerator contains broccoli." is removed due to explicit negation conflict with O_observation_predicates.
- "The refrigerator door is closed." is removed due to semantic conflict with O_observation_predicates.
- All predicates in O_observation_predicates are included exactly as written.
- All other non-conflicting predicates in S_prev are preserved by inertia.
- No new predicates are invented.

---

# Task Inputs

## Previous State S_prev:
{S_PREV}

## Ground-Truth Observation Set O_observation_predicates:
{O_OBSERVATION_PREDICATES}

---

Now, first analyze the previous state S_prev and the ground-truth observation set O_observation_predicates task inputs, then show your analysis process step by step with respect to all the rules, requirements, and constraints, and finally output the updated state S_new strictly following the output format specified above.
"""

def is_hand_object_contact_status(predicate: str) -> bool:
    """Return True if predicate is a hand-object contact status predicate."""
    contact_words = ["free", "grasp", "hold", "touch", "within reach", "contact", "grab", "lift", "lower", "wipe", "push", "slide", "stabilize", "grip", "support", "press", "tap", "rotate", "turn", "lift", "place", "insert", "remove", "move", "open", "close", "pick", "pull", "accessible", "clear", "unobstructed"]
    pred = predicate.strip().lower()

    return "hand" in pred and any(word in pred for word in contact_words)

def is_negative_sentence(sentence: str) -> bool:
    """Return True if sentence starts with a supported negative prefix."""
    s = sentence.strip().lower()
    return s.startswith("it is not that it is known whether") or s.startswith("it is not true that") or s.startswith("it is not that")

def extract_affirmative_clause(sentence: str) -> str:
    """Extract the affirmative clause after the negative prefix. Capitalize first char and ensure trailing period.

    If no negative prefix is found, return the sentence unchanged.
    """
    s = sentence.strip()
    lowered = s.lower()
    prefixes = ["it is not that it is known whether", "it is not true that", "it is not that"]
    for pref in prefixes:
        if lowered.startswith(pref):
            clause = s[len(pref):].strip()
            if len(clause) > 0 and clause[-1] not in ['.', '!', '?']:
                clause = clause + "."
            if clause:
                clause = clause[0].upper() + clause[1:]
            return clause
    return s

def recompose_negative_sentence(original_sentence: str, affirmative_clause: str) -> str:
    """Rebuild the negative sentence using the original prefix variant and the provided affirmative clause."""
    s = original_sentence.strip()
    lowered = s.lower()
    prefixes = ["it is not that it is known whether", "it is not true that", "it is not that"]
    for pref in prefixes:
        if lowered.startswith(pref):
            # Use the original casing for the prefix as it appears in the input
            original_prefix = s[:len(pref)]
            # After "that ", the following clause should start lowercased (unless proper noun),
            # so we decapitalize the first character if it's an uppercase letter.
            clause = affirmative_clause.strip()
            if clause and clause[0].isalpha() and clause[0].isupper():
                clause = clause[0].lower() + clause[1:]
            return f"{original_prefix} {clause}"
    # If no prefix, return clause as a fallback
    return affirmative_clause

def _append_unique(items, item):
    if item not in items:
        items.append(item)

def _build_full_forward_observation_predicates(action_history, gt_action, plan_index):
    gt_observation_predicates = list()

    if len(action_history) == 0:
        assert plan_index == 0, "Plan index should be 0 (at the initial step) when action history is empty"
    else:
        prev_action = action_history[-1]
        for effect in prev_action["effect"]:
            _append_unique(gt_observation_predicates, effect)

    for precondition in gt_action["precondition"]:
        _append_unique(gt_observation_predicates, precondition)

    return gt_observation_predicates

def _fallback_forward_pass_result(state_prev, gt_observation_predicates):
    state_new = list(dict.fromkeys(gt_observation_predicates))
    return {
        "state_new": state_new,
        "added": [predicate for predicate in state_new if predicate not in state_prev],
        "removed": [predicate for predicate in state_prev if predicate not in state_new],
        "conflicts_resolved": [],
    }

def _run_full_forward_pass(state_prev, gt_observation_predicates, engine="gpt-5.5", max_attempts=10):
    state_prev_str = json.dumps(state_prev, indent=4)
    gt_observation_predicates_str = json.dumps(gt_observation_predicates, indent=4)
    forward_pass_prompt = FORWARD_REPAIR_PROMPT.format(S_PREV=state_prev_str, O_OBSERVATION_PREDICATES=gt_observation_predicates_str)

    state_new_dict = _fallback_forward_pass_result(state_prev, gt_observation_predicates)
    for attempt in range(max_attempts):
        try:
            response = multimodal_query(forward_pass_prompt, [], engine=engine)[0]
            candidate_state_new_dict = parse_json(response)
            if not forward_pass_validation(state_prev, gt_observation_predicates, candidate_state_new_dict):
                raise ValueError("Forward pass validation failed")
            state_new_dict = candidate_state_new_dict
            return state_new_dict["state_new"], state_new_dict
        except Exception as e:
            print(f"Error in forward pass, attempt {attempt + 1}: {e}")

    return state_new_dict["state_new"], state_new_dict

def _apply_hand_object_contact_updates(state_new, gt_observation_predicates):
    state_new_hand_updated = state_new.copy()
    gt_hand_update = list()
    for predicate in gt_observation_predicates:
        if is_hand_object_contact_status(predicate):
            gt_hand_update.append(predicate)
    for gt_hand_predicate in gt_hand_update:
        hand_which = ""
        if "left hand" in gt_hand_predicate:
            hand_which = "left hand"
        elif "right hand" in gt_hand_predicate:
            hand_which = "right hand"
        elif "hands" in gt_hand_predicate:
            hand_which = "hands"
        else:
            print(f"Unknown hand type in hand predicate: {gt_hand_predicate}, skipping...")
            continue
        for i in range(len(state_new_hand_updated)):
            if is_hand_object_contact_status(state_new_hand_updated[i]) and hand_which in state_new_hand_updated[i]:
                state_new_hand_updated[i] = gt_hand_predicate
    return list(dict.fromkeys(state_new_hand_updated))

def _apply_forward_state_to_planner_belief(planner, state_predicates):
    for predicate in state_predicates:
        if is_negative_sentence(predicate):
            affirmative_predicate = extract_affirmative_clause(predicate)
            if "whether" in predicate.lower():
                planner.belief_state[affirmative_predicate] = "unknown"
            else:
                planner.belief_state[affirmative_predicate] = "false"
        else:
            if "whether" in predicate.lower():
                continue
            planner.belief_state[predicate] = "true"

def from_mmss_to_seconds(mmss: str):
    return int(mmss.split(":")[0]) * 60 + int(mmss.split(":")[1])

def get_frame_indices_from_start_and_end_seconds(start_seconds: int, end_seconds: int, fps: int):
    if start_seconds == end_seconds:
        start_seconds = start_seconds - 1
    elif start_seconds > end_seconds:
        raise ValueError(f"Start time {start_seconds} is greater than end time {end_seconds}")

    # get the start and end frame index
    start_frame_index = int(start_seconds * fps)
    end_frame_index = int(end_seconds * fps)

    return start_frame_index, end_frame_index


def get_video_envs(data_dir=None, segmentation_version_name="temporal_segmentation_gemini_2.5_fps_20_hierarchical_semantic", operator_version_name="operators_gpt4o", new_fps=20, language_goal="have some hot water") -> List[VideoEnvironment]:
    temporal_segmentation_dir = os.path.join(data_dir, segmentation_version_name)
    operator_dir = os.path.join(data_dir, operator_version_name)

    fps = new_fps
    
    video_envs = []
    for video_name_file in os.listdir(temporal_segmentation_dir):
        env = _load_single_video_env(video_name_file, data_dir, segmentation_version_name, operator_version_name, new_fps, language_goal)
        if env is not None:
            video_envs.append(env)
    
    print(f"Loaded {len(video_envs)} video environments successfully")

    return video_envs


def _load_single_video_env(video_name_file, data_dir, segmentation_version_name, operator_version_name, new_fps, language_goal):
    temporal_segmentation_dir = os.path.join(data_dir, segmentation_version_name)
    operator_dir = os.path.join(data_dir, operator_version_name)

    if not video_name_file.endswith(".json"):
        return None
    video_name = video_name_file.split(".")[0]
    temporal_segmentation_json = os.path.join(temporal_segmentation_dir, video_name_file)
    operator_json = os.path.join(operator_dir, video_name + "_unified.json")
    if not os.path.exists(operator_json):
        return None
    frames_dir = os.path.join(data_dir, video_name + "_frames") if os.path.exists(os.path.join(data_dir, video_name + "_frames")) else os.path.join(data_dir, video_name + "_processed")

    temporal_segmentation_data = json.load(open(temporal_segmentation_json))
    operator_data = json.load(open(operator_json))

    actions_high = []
    for oi, (temporal_segmentation, operator) in enumerate(zip(temporal_segmentation_data, operator_data)):
        action_name = operator["action_name"]
        precondition = operator["precondition"]
        effect = operator["effect"]
        start_time = temporal_segmentation["start_time"]
        end_time = temporal_segmentation["end_time"]
        start_time = from_mmss_to_seconds(start_time)
        end_time = from_mmss_to_seconds(end_time)

        actions_high.append(
            HighLevelAction(
                action={"action_name": action_name, "precondition": precondition, "effect": effect},
                timestamp_start=start_time,
                timestamp_end=end_time,
                step_index=oi
            )
        )

    observations_low = []
    for fi, frame_name in enumerate(tqdm(sorted(os.listdir(frames_dir)), desc="Loading frames")):
        frame_path = os.path.join(frames_dir, frame_name)
        image = Image.open(frame_path)
        image = np.array(image)
        observations_low.append(Observation(data={"rgb": image}, timestamp=fi * 1.0 / new_fps))

    return VideoEnvironment(
        observations_low=observations_low,
        actions_high=actions_high,
        language_goal=language_goal,
        video_name=video_name
    )

def generate_complete_state_action_sequences(base_cfg_path=None, predictor_cfg_path=None, sft_predictor_checkpoint_path:Optional[str]=None, planner_cfg_path=None, sft_planner_checkpoint_path:Optional[str]=None, output_dir=None, data_dir=None, segmentation_version_name="temporal_segmentation_gemini_2.5_fps_20_hierarchical_semantic", operator_version_name="operators_gpt4o", new_fps=20, language_goal="have some hot water"):
    """
    Generate complete state-action sequences for videos in the data directory.
    The method is to imitate the offline evaluation framework, but without the plan generation part -- leverage the GT plan to record the state-action sequences.
    The state classification (predictor) can either be the GPT or the fine-tuned Qwen.
    """
    try:
        from .planners import IntuitivePlanner
    except ImportError:
        from planners import IntuitivePlanner


    base_cfg = OmegaConf.load(base_cfg_path)
    predictor_cfg = OmegaConf.load(predictor_cfg_path)
    predictor_cfg = OmegaConf.merge(base_cfg, predictor_cfg)
    planner_cfg = OmegaConf.load(planner_cfg_path)
    planner_cfg = OmegaConf.merge(base_cfg, planner_cfg)

    test_output_dir = os.path.join(output_dir, "generate_state_action_sequences_belief")
    if "gpt" in predictor_cfg_path:
        test_output_dir += f"_predictor_gpt"
    elif "qwen" in predictor_cfg_path:
        if sft_predictor_checkpoint_path is not None:
            predictor_cfg.MODEL.sft_predictor_checkpoint_path = sft_predictor_checkpoint_path
            checkpoint_name = os.path.basename(sft_predictor_checkpoint_path)
            test_output_dir += f"_predictor_qwen_ft_{checkpoint_name}"
        else:
            predictor_cfg.MODEL.sft_predictor_checkpoint_path = sft_predictor_checkpoint_path
            test_output_dir += f"_predictor_qwen_zs"
    # if "gpt" in planner_cfg_path:
    #     test_output_dir += f"_planner_gpt"
    # elif "qwen" in planner_cfg_path:
    #     if sft_planner_checkpoint_path is not None:
    #         planner_cfg.MODEL.sft_planner_checkpoint_path = sft_planner_checkpoint_path
    #         checkpoint_name = os.path.basename(sft_planner_checkpoint_path)
    #         test_output_dir += f"_planner_qwen_ft_{checkpoint_name}"
    #     else:
    #         planner_cfg.MODEL.sft_planner_checkpoint_path = sft_planner_checkpoint_path
    #         test_output_dir += f"_planner_qwen_zs"

    test_output_dir += f"/{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    os.makedirs(test_output_dir, exist_ok=True)

    history_buffer_cfg = {"observation_low_history_length": 1, "observation_high_history_length": 1, "action_low_history_length": 0, "action_high_history_length": 100} # set action_high_history_length to very large to ensure we can record the full action history
    config = {"HISTORY_BUFFER": history_buffer_cfg, "operators_dir": os.path.join(data_dir, operator_version_name)} 
    planner = IntuitivePlanner(config, predictor_cfg, planner_cfg)

    # save planner config to a file
    with open(os.path.join(test_output_dir, "config.json"), "w") as f:
        json.dump(config, f, indent=4)
    OmegaConf.save(predictor_cfg, os.path.join(test_output_dir, "predictor_cfg.yaml"))
    OmegaConf.save(planner_cfg, os.path.join(test_output_dir, "planner_cfg.yaml"))

    temporal_segmentation_dir = os.path.join(data_dir, segmentation_version_name)
    video_env_files = [f for f in os.listdir(temporal_segmentation_dir) if f.endswith(".json")]

    for video_name_file in video_env_files:
        # check if the video is a kettle plan, pot plan, or a mug plan
        video_stem = os.path.splitext(video_name_file)[0]
        if not video_stem.startswith("IMG_"):
            raise ValueError(f"Unexpected video filename format: {video_name_file}")
        video_index_str = video_stem.split("_")[-1]
        if not video_index_str.isdigit():
            raise ValueError(f"Unexpected video filename format: {video_name_file}")

        video_index = int(video_index_str)

        # #########BOIL WATER DOMAIN#########
        # if 21 <= video_index <= 132:
        #     plan_type = "kettle"
        # elif 9501 <= video_index <= 9561:
        #     plan_type = "mug"
        # elif 9569 <= video_index <= 9658:
        #     plan_type = "pot"
        # else:
        #     raise ValueError(f"Video index {video_index_str} is not in kettle/mug/pot ranges")
        
        #########MAKE INSTANT NOODLES DOMAIN#########
        if 3758 <= video_index <= 3777:
            plan_type = "bowl_noodle_soak_sausage"
        elif 3783 <= video_index <= 3795:
            plan_type = "bowl_noodle_soak_egg"
        elif 3808 <= video_index <= 3812:
            plan_type = "bowl_noodle_microwave_sausage"
        elif 3813 <= video_index <= 3817:
            plan_type = "bowl_noodle_microwave_egg"
        elif 3823 <= video_index <= 3843:
            plan_type = "bag_noodle_bowl_soak_sausage"
        elif 3844 <= video_index <= 3859:
            plan_type = "bag_noodle_bowl_soak_egg"
        elif 3865 <= video_index <= 3873:
            plan_type = "bag_noodle_bowl_microwave_sausage"
        elif 3875 <= video_index <= 3885:
            plan_type = "bag_noodle_bowl_microwave_egg"
        elif 3892 <= video_index <= 3901:
            plan_type = "bag_noodle_pot_soak_sausage"
        elif 3910 <= video_index <= 3913:
            plan_type = "bag_noodle_pot_soak_egg"
        elif 3916 <= video_index <= 3919:
            plan_type = "bag_noodle_pot_stove_sausage"
        elif 3920 <= video_index <= 3924:
            plan_type = "bag_noodle_pot_stove_egg"
        else:
            raise ValueError(f"Video index {video_index_str} is not in bowl_noodle_soak/bowl_noodle_microwave/bag_noodle_bowl_soak/bag_noodle_bowl_microwave/bag_noodle_pot_soak/bag_noodle_pot_stove ranges")

        video_env = _load_single_video_env(
            video_name_file, data_dir, segmentation_version_name, operator_version_name, new_fps, language_goal
        )
        if video_env is None:
            raise ValueError(f"Failed to load video environment: {video_name_file}")

        video_test_output_dir = os.path.join(test_output_dir, video_env.video_name)
        os.makedirs(video_test_output_dir, exist_ok=True)

        planner.reset(language_goal=video_env.language_goal, plan_type=plan_type)

        # make the first observation in a new environment
        obs = video_env.reset()
        
        frame_index = 0  # for bookkeeping
        gt_plan = []  # for bookkeeping
        state_prev = []
        state_new = []
        while obs is not None:

            # add the current observation to the history buffer
            rgb = obs.data["rgb"]
            current_timestamp = obs.timestamp
            planner.history_buffer.create_and_add_observation_low(data={"rgb": rgb}, timestamp=current_timestamp)

            # WHEN we need to replan
            # now we assume we know WHEN
            # print(f"gt plan is {video_env.get_current_gt_plan()}")
            if gt_plan != video_env.get_current_gt_plan():

                # sleep for 20 seconds to avoid limits of using GPT for predicate evaluation
                time.sleep(10)

                if frame_index == 0:
                    # Run belief update with a pseudo exploration action WITHOUT adding it to the history buffer
                    class _PseudoAction: pass
                    pseudo = _PseudoAction()
                    pseudo.action = {"action_name": "camera_sweep", "precondition": [], "effect": []}
                    planner.belief_state_update(action_high=pseudo, verbose=True, log_dir=video_test_output_dir)
                else:
                    # Fetch the last executed high-level action via history buffer and run belief update
                    obs_hist = planner.history_buffer.get_observation_history()
                    action_high_hist = obs_hist["action_high"]
                    last_executed_action_high = action_high_hist[-1] if len(action_high_hist) > 0 else None
                    assert last_executed_action_high is not None, "Not at the initial step, last executed high-level action should not be None"
                    planner.belief_state_update(action_high=last_executed_action_high, verbose=True, log_dir=video_test_output_dir)
                
                # # Plan from current belief
                # plan, plan_step_dir = planner.plan_generation(language_goal=video_env.language_goal, verbose=True, log_dir=video_test_output_dir)
                plan_index = planner.plan_index
                plan_step_dir = os.path.join(video_test_output_dir, f"plan_step_{plan_index}")
                assert os.path.exists(plan_step_dir), f"Plan step directory {plan_step_dir} does not exist, the belief update is not done saving the directory"
                planner.plan_index += 1

                # get gt plan
                gt_plan = video_env.get_current_gt_plan()
                if len(gt_plan) > 0:
                    gt_action = {"action_name": gt_plan[0].action["action_name"], "precondition": gt_plan[0].action["precondition"], "effect": gt_plan[0].action["effect"]}
                else:
                    gt_action = {"action_name": "goal is achieved", "precondition": [], "effect": []}
                
                # get the action history
                obs_hist = planner.history_buffer.get_observation_history()
                action_high_hist = obs_hist["action_high"]
                action_history = [action_high_hist[i].action for i in range(len(action_high_hist))]

                # FULL FORWARD PASS: cumulatively recover ground-truth state values from actions.
                gt_observation_predicates = _build_full_forward_observation_predicates(action_history, gt_action, plan_index)
                state_new, state_new_dict = _run_full_forward_pass(state_prev, gt_observation_predicates, engine="gpt-5.5")
                state_new = _apply_hand_object_contact_updates(state_new, gt_observation_predicates)
                _apply_forward_state_to_planner_belief(planner, state_new)

                # get the current belief state after full forward repair
                belief_state = planner._format_belief_state_for_planner()
                
                # # infer the language goal from the action history -- if the current belief state is the goal state
                # input_prompt = GOAL_GENERATION_HIGH_PROMPT.format(task_plan=json.dumps(action_history, indent=4))
                # for _ in range(10):
                #     try:
                #         response = multimodal_query(input_prompt, [], engine="gpt-5.5")[0]
                #         inferred_goal = parse_json(response)
                #         break
                #     except Exception as e:
                #         print(f"Error in goal generation: {e}")
                #         inferred_goal = {"language_goal": "goal is achieved"}
                # if len(action_history) == 0:
                #     inferred_goal = {"language_goal": "goal is achieved"}

                with open(os.path.join(plan_step_dir, "forward_pass_result.json"), "w") as f:
                    json.dump(state_new_dict, f, indent=4)
                with open(os.path.join(plan_step_dir, "belief_state.json"), "w") as f:
                    json.dump(belief_state, f, indent=4)
                with open(os.path.join(plan_step_dir, "gt_action.json"), "w") as f:
                    json.dump(gt_action, f, indent=4)
                with open(os.path.join(plan_step_dir, "action_history.json"), "w") as f:
                    json.dump(action_history, f, indent=4)
                # with open(os.path.join(plan_step_dir, "inferred_goal.json"), "w") as f:
                #     json.dump(inferred_goal, f, indent=4)

                # add the gt plan to the history buffer
                # TODO: use the predicted plan instead
                planner.history_buffer.create_and_add_action_high(action=gt_action, timestamp_start=current_timestamp)
                state_prev = state_new.copy()

            # call the policy using the history buffer
            # action_low = policy.predict(obs_hist, plan)
            
            # execute the low-level action
            obs = video_env.execute_low_level_action()
            # add the low-level action to the history buffer
            planner.history_buffer.create_and_add_action_low(action={"frame_index": frame_index}, timestamp=current_timestamp)

            frame_index += 1

def forward_pass_validation(state_prev, gt_observation_predicates, state_new_dict) -> bool:

    if not (isinstance(state_prev, list) and isinstance(gt_observation_predicates, list)):
        return False
    for x in state_prev + gt_observation_predicates:
        if not isinstance(x, str):
            return False
    if len(state_prev) != len(set(state_prev)):
        return False
    if len(gt_observation_predicates) != len(set(gt_observation_predicates)):
        return False

    if not isinstance(state_new_dict, dict):
        return False
    for k in ["state_new", "added", "removed"]:
        if k not in state_new_dict:
            return False

    state_new = state_new_dict["state_new"]
    added = state_new_dict["added"]
    removed = state_new_dict["removed"]

    if not (isinstance(state_new, list) and isinstance(added, list) and isinstance(removed, list)):
        return False

    # all strings (prevents set() surprises)
    for x in state_new + added + removed:
        if not isinstance(x, str):
            return False

    # no duplicates anywhere
    if len(state_new) != len(set(state_new)):
        return False
    if len(added) != len(set(added)):
        return False
    if len(removed) != len(set(removed)):
        return False

    prev_set = set(state_prev)
    obs_set = set(gt_observation_predicates)
    new_set = set(state_new)
    added_set = set(added)
    removed_set = set(removed)

    # 1. O ⊆ S_new
    if not obs_set.issubset(new_set):
        return False

    # 2. S_new ⊆ (S_prev ∪ O)
    if not new_set.issubset(prev_set | obs_set):
        return False

    # 3. added == (S_new − S_prev) and added ⊆ O
    if added_set != (new_set - prev_set):
        return False
    if not added_set.issubset(obs_set):
        return False

    # 4. removed == (S_prev − S_new) and removed ⊆ S_prev
    if removed_set != (prev_set - new_set):
        return False
    if not removed_set.issubset(prev_set):
        return False

    return True

def generate_state_action_sequences_forward_pass(output_dir=None, data_dir=None, segmentation_version_name="temporal_segmentation_gemini_2.5_fps_20_hierarchical_semantic", operator_version_name="operators_gpt4o", new_fps=20, language_goal="have some hot water"):
    
    test_output_dir = os.path.join(output_dir, "generate_state_action_sequences_forward_pass")
    test_output_dir += f"/{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    os.makedirs(test_output_dir, exist_ok=True)

    history_buffer_cfg = {"observation_low_history_length": 1, "observation_high_history_length": 1, "action_low_history_length": 0, "action_high_history_length": 100} # set action_high_history_length to very large to ensure we can record the full action history

    temporal_segmentation_dir = os.path.join(data_dir, segmentation_version_name)
    video_env_files = [f for f in os.listdir(temporal_segmentation_dir) if f.endswith(".json")]
    
    for video_name_file in video_env_files:
        video_env = _load_single_video_env(
            video_name_file, data_dir, segmentation_version_name, operator_version_name, new_fps, language_goal
        )
        if video_env is None:
            continue

        video_test_output_dir = os.path.join(test_output_dir, video_env.video_name)
        os.makedirs(video_test_output_dir, exist_ok=True)

        history_buffer = HistoryBuffer(history_buffer_cfg)
        # planner.reset(language_goal=video_env.language_goal)

        # make the first observation in a new environment
        obs = video_env.reset()
        
        # bookkeeping parameters
        frame_index = 0  
        plan_index = 0  
        gt_plan = []  
        
        # forward pass variables
        state_prev = []
        state_new = []

        while obs is not None:

            # add the current observation to the history buffer
            rgb = obs.data["rgb"]
            current_timestamp = obs.timestamp
            history_buffer.create_and_add_observation_low(data={"rgb": rgb}, timestamp=current_timestamp)

            # WHEN we need to replan
            # now we assume we know WHEN
            # print(f"gt plan is {video_env.get_current_gt_plan()}")
            if gt_plan != video_env.get_current_gt_plan():

                # save the plan step directory
                plan_step_dir = os.path.join(video_test_output_dir, f"plan_step_{plan_index}")
                os.makedirs(plan_step_dir, exist_ok=True)

                ## FORWARD PASS ##
                # get the observation history
                obs_hist = history_buffer.get_observation_history()
                action_high_hist = obs_hist["action_high"]
                obs_low_hist = obs_hist["obs_low"]

                current_timestamp = obs_low_hist[-1].timestamp
                imgs = [obs_low_hist[i].data["rgb"] for i in range(len(obs_low_hist))]
                last_img = imgs[-1]
                cv2.imwrite(os.path.join(plan_step_dir, "img_current_observation.png"), last_img[:, :, ::-1])

                # get the action history
                action_history = [action_high_hist[i].action for i in range(len(action_high_hist))] if history_buffer.action_high_history_length > 0 else []

                # get gt plan
                gt_plan = video_env.get_current_gt_plan()
                if len(gt_plan) > 0:
                    gt_action = {"action_name": gt_plan[0].action["action_name"], "precondition": gt_plan[0].action["precondition"], "effect": gt_plan[0].action["effect"]}
                else:
                    gt_action = {"action_name": "goal is achieved", "precondition": [], "effect": []}
                
                # create ground-truth observation predicate set from prev action's effects and next action's preconditions
                gt_observation_predicates = set()

                if len(action_history) == 0:
                    assert plan_index == 0, "Plan index should be 0 (at the initial step) when action history is empty"
                else:
                    prev_action = action_history[-1]
                    for effect in prev_action["effect"]:
                        gt_observation_predicates.add(effect)
                
                for precondition in gt_action["precondition"]:
                    gt_observation_predicates.add(precondition)
                
                gt_observation_predicates = list(gt_observation_predicates)
                gt_observation_predicates_str = json.dumps(gt_observation_predicates, indent=4)

                state_prev_str = json.dumps(state_prev, indent=4)

                # start forward pass and validation
                forward_pass_prompt = FORWARD_REPAIR_PROMPT.format(S_PREV=state_prev_str, O_OBSERVATION_PREDICATES=gt_observation_predicates_str)
                max_attempts = 10
                for attempt in range(max_attempts):
                    try:
                        response = multimodal_query(forward_pass_prompt, [], engine="gpt-5.5")[0]
                        state_new_dict = parse_json(response)
                        if not forward_pass_validation(state_prev, gt_observation_predicates, state_new_dict):
                            raise ValueError("Forward pass validation failed")
                        state_new = state_new_dict["state_new"]
                        break
                    except Exception as e:
                        print(f"Error in forward pass, attempt {attempt + 1}: {e}")
                        state_new = gt_observation_predicates

                # infer the language goal from the action history -- if the current belief state is the goal state
                goal_gen_prompt = GOAL_GENERATION_PROMPT.format(task_plan=json.dumps(action_history, indent=4))
                max_attempts = 10
                for attempt in range(max_attempts):
                    try:
                        response = multimodal_query(goal_gen_prompt, [], engine="gpt-5.5")[0]
                        inferred_goal = parse_json(response)
                        break
                    except Exception as e:
                        print(f"Error in goal generation, attempt {attempt + 1}: {e}")
                        inferred_goal = {"language_goal": "goal is achieved"}
                if len(action_history) == 0:
                    inferred_goal = {"language_goal": "goal is achieved"}

                with open(os.path.join(plan_step_dir, "forward_pass_result.json"), "w") as f:
                    json.dump(state_new_dict, f, indent=4)
                with open(os.path.join(plan_step_dir, "belief_state.json"), "w") as f:
                    json.dump(state_new, f, indent=4)
                with open(os.path.join(plan_step_dir, "gt_action.json"), "w") as f:
                    json.dump(gt_action, f, indent=4)
                with open(os.path.join(plan_step_dir, "action_history.json"), "w") as f:
                    json.dump(action_history, f, indent=4)
                with open(os.path.join(plan_step_dir, "inferred_goal.json"), "w") as f:
                    json.dump(inferred_goal, f, indent=4)

                # add the gt plan to the history buffer
                history_buffer.create_and_add_action_high(action=gt_action, timestamp_start=current_timestamp)

                plan_index += 1
                state_prev = state_new.copy()

            # call the policy using the history buffer
            # action_low = policy.predict(obs_hist, plan)
            
            # execute the low-level action
            obs = video_env.execute_low_level_action()
            # add the low-level action to the history buffer
            history_buffer.create_and_add_action_low(action={"frame_index": frame_index}, timestamp=current_timestamp)

            frame_index += 1
        del video_env
        gc.collect()

    print(f"Use Forward Pass: All state action sequences have been generated and saved to {test_output_dir}")


def generate_state_action_sequences_forward_pass_async(output_dir=None, data_dir=None, segmentation_version_name="temporal_segmentation_gemini_2.5_fps_20_hierarchical_semantic", operator_version_name="operators_gpt4o", new_fps=20, language_goal="have some hot water", max_concurrency=4):
    
    test_output_dir = os.path.join(output_dir, "generate_state_action_sequences_forward_pass")
    test_output_dir += f"/{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    os.makedirs(test_output_dir, exist_ok=True)

    history_buffer_cfg = {"observation_low_history_length": 1, "observation_high_history_length": 1, "action_low_history_length": 0, "action_high_history_length": 100}

    temporal_segmentation_dir = os.path.join(data_dir, segmentation_version_name)
    video_env_files = [f for f in os.listdir(temporal_segmentation_dir) if f.endswith(".json")]

    def _process_one_video(video_env):
        video_test_output_dir = os.path.join(test_output_dir, video_env.video_name)
        os.makedirs(video_test_output_dir, exist_ok=True)

        history_buffer = HistoryBuffer(history_buffer_cfg)

        obs = video_env.reset()

        frame_index = 0
        plan_index = 0
        gt_plan = []

        state_prev = []
        state_new = []

        while obs is not None:

            rgb = obs.data["rgb"]
            current_timestamp = obs.timestamp
            history_buffer.create_and_add_observation_low(data={"rgb": rgb}, timestamp=current_timestamp)

            if gt_plan != video_env.get_current_gt_plan():

                plan_step_dir = os.path.join(video_test_output_dir, f"plan_step_{plan_index}")
                os.makedirs(plan_step_dir, exist_ok=True)

                obs_hist = history_buffer.get_observation_history()
                action_high_hist = obs_hist["action_high"]
                obs_low_hist = obs_hist["obs_low"]

                current_timestamp = obs_low_hist[-1].timestamp
                imgs = [obs_low_hist[i].data["rgb"] for i in range(len(obs_low_hist))]
                last_img = imgs[-1]
                cv2.imwrite(os.path.join(plan_step_dir, "img_current_observation.png"), last_img[:, :, ::-1])

                action_history = [action_high_hist[i].action for i in range(len(action_high_hist))] if history_buffer.action_high_history_length > 0 else []

                gt_plan = video_env.get_current_gt_plan()
                if len(gt_plan) > 0:
                    gt_action = {"action_name": gt_plan[0].action["action_name"], "precondition": gt_plan[0].action["precondition"], "effect": gt_plan[0].action["effect"]}
                else:
                    gt_action = {"action_name": "goal is achieved", "precondition": [], "effect": []}
                
                # ##################### SAVE STATE WITHOUT PRE################
                # gt_observation_predicates_wopre = list()

                # if len(action_history) == 0:
                #     assert plan_index == 0, "Plan index should be 0 (at the initial step) when action history is empty"
                # else:
                #     prev_action = action_history[-1]
                #     for effect in prev_action["effect"]:
                #         if effect not in gt_observation_predicates_wopre:
                #             gt_observation_predicates_wopre.append(effect)
                
                # # for precondition in gt_action["precondition"]:
                # #     if precondition not in gt_observation_predicates_wopre:
                # #         gt_observation_predicates.append(precondition)
                
                # gt_observation_predicates_wopre_str = json.dumps(gt_observation_predicates_wopre, indent=4)

                # state_prev_str = json.dumps(state_prev, indent=4)

                # forward_pass_prompt = FORWARD_REPAIR_PROMPT.format(S_PREV=state_prev_str, O_OBSERVATION_PREDICATES=gt_observation_predicates_wopre_str)
                # max_attempts = 10
                # for attempt in range(max_attempts):
                #     try:
                #         response = multimodal_query(forward_pass_prompt, [], engine="gpt-5.5")[0]
                #         state_new_dict = parse_json(response)
                #         if not forward_pass_validation(state_prev, gt_observation_predicates_wopre, state_new_dict):
                #             raise ValueError("Forward pass validation failed")
                #         state_new_wopre = state_new_dict["state_new"]
                #         break
                #     except Exception as e:
                #         print(f"Error in forward pass, attempt {attempt + 1}: {e}")
                #         state_new_wopre = gt_observation_predicates_wopre
                
                # ## hand-object contact status update
                # state_new_wopre_hand_updated = state_new_wopre.copy()
                # gt_hand_update = list()
                # for predicate in gt_observation_predicates_wopre:
                #     if is_hand_object_contact_status(predicate):
                #         gt_hand_update.append(predicate)
                # for gt_hand_predicate in gt_hand_update:
                #     hand_which = ""
                #     if "left hand" in gt_hand_predicate:
                #         hand_which = "left hand"
                #     elif "right hand" in gt_hand_predicate:
                #         hand_which = "right hand"
                #     elif "hands" in gt_hand_predicate:
                #         hand_which = "hands"
                #     else:
                #         print(f"Unknown hand type in hand predicate: {gt_hand_predicate}, skipping...")
                #         continue
                #     for i in range(len(state_new_wopre_hand_updated)):
                #         if is_hand_object_contact_status(state_new_wopre_hand_updated[i]) and hand_which in state_new_wopre_hand_updated[i]:
                #             state_new_wopre_hand_updated[i] = gt_hand_predicate
                # state_new_wopre = state_new_wopre_hand_updated.copy()
                # state_new_wopre = list(dict.fromkeys(state_new_wopre))
                

                ##################### SAVE STATE WITH PRE################
                gt_observation_predicates = list()

                if len(action_history) == 0:
                    assert plan_index == 0, "Plan index should be 0 (at the initial step) when action history is empty"
                else:
                    prev_action = action_history[-1]
                    for effect in prev_action["effect"]:
                        if effect not in gt_observation_predicates:
                            gt_observation_predicates.append(effect)
                
                for precondition in gt_action["precondition"]:
                    if precondition not in gt_observation_predicates:
                        gt_observation_predicates.append(precondition)
                
                gt_observation_predicates_str = json.dumps(gt_observation_predicates, indent=4)

                state_prev_str = json.dumps(state_prev, indent=4)

                forward_pass_prompt = FORWARD_REPAIR_PROMPT.format(S_PREV=state_prev_str, O_OBSERVATION_PREDICATES=gt_observation_predicates_str)
                max_attempts = 10
                for attempt in range(max_attempts):
                    try:
                        response = multimodal_query(forward_pass_prompt, [], engine="gpt-5.5")[0]
                        state_new_dict = parse_json(response)
                        if not forward_pass_validation(state_prev, gt_observation_predicates, state_new_dict):
                            raise ValueError("Forward pass validation failed")
                        state_new = state_new_dict["state_new"]
                        break
                    except Exception as e:
                        print(f"Error in forward pass, attempt {attempt + 1}: {e}")
                        state_new = gt_observation_predicates
                
                ## hand-object contact status update
                state_new_hand_updated = state_new.copy()
                gt_hand_update = list()
                for predicate in gt_observation_predicates:
                    if is_hand_object_contact_status(predicate):
                        gt_hand_update.append(predicate)
                for gt_hand_predicate in gt_hand_update:
                    hand_which = ""
                    if "left hand" in gt_hand_predicate:
                        hand_which = "left hand"
                    elif "right hand" in gt_hand_predicate:
                        hand_which = "right hand"
                    elif "hands" in gt_hand_predicate:
                        hand_which = "hands"
                    else:
                        print(f"Unknown hand type in hand predicate: {gt_hand_predicate}, skipping...")
                        continue
                    for i in range(len(state_new_hand_updated)):
                        if is_hand_object_contact_status(state_new_hand_updated[i]) and hand_which in state_new_hand_updated[i]:
                            state_new_hand_updated[i] = gt_hand_predicate
                state_new = state_new_hand_updated.copy()
                state_new = list(dict.fromkeys(state_new))

                goal_gen_prompt = GOAL_GENERATION_PROMPT.format(task_plan=json.dumps(action_history, indent=4))
                max_attempts = 10
                for attempt in range(max_attempts):
                    try:
                        response = multimodal_query(goal_gen_prompt, [], engine="gpt-5.5")[0]
                        inferred_goal = parse_json(response)
                        break
                    except Exception as e:
                        print(f"Error in goal generation, attempt {attempt + 1}: {e}")
                        inferred_goal = {"language_goal": "goal is achieved"}
                if len(action_history) == 0:
                    inferred_goal = {"language_goal": "goal is achieved"}

                with open(os.path.join(plan_step_dir, "forward_pass_result.json"), "w") as f:
                    json.dump(state_new_dict, f, indent=4)
                with open(os.path.join(plan_step_dir, "belief_state.json"), "w") as f:
                    json.dump(state_new, f, indent=4)
                # with open(os.path.join(plan_step_dir, "belief_state_wopre.json"), "w") as f:
                #     json.dump(state_new_wopre, f, indent=4)
                with open(os.path.join(plan_step_dir, "gt_action.json"), "w") as f:
                    json.dump(gt_action, f, indent=4)
                with open(os.path.join(plan_step_dir, "action_history.json"), "w") as f:
                    json.dump(action_history, f, indent=4)
                with open(os.path.join(plan_step_dir, "inferred_goal.json"), "w") as f:
                    json.dump(inferred_goal, f, indent=4)

                history_buffer.create_and_add_action_high(action=gt_action, timestamp_start=current_timestamp)

                plan_index += 1
                state_prev = state_new.copy()

            obs = video_env.execute_low_level_action()
            history_buffer.create_and_add_action_low(action={"frame_index": frame_index}, timestamp=current_timestamp)

            frame_index += 1
        del video_env
        gc.collect()

    async def _runner():
        sem = asyncio.Semaphore(max_concurrency)
        error_logs = []

        async def _wrapped(video_name_file):
            async with sem:
                try:
                    video_env = _load_single_video_env(
                        video_name_file, data_dir, segmentation_version_name, operator_version_name, new_fps, language_goal
                    )
                    if video_env is None:
                        return
                    await asyncio.to_thread(_process_one_video, video_env)
                except Exception as e:
                    name = video_name_file.split(".")[0]
                    msg = f"[{name}] Error in generate_state_action_sequences_forward_pass_async: {e}"
                    print(msg)
                    error_logs.append(msg)

        await asyncio.gather(*[_wrapped(v) for v in video_env_files])
        return error_logs

    print(f"Starting async generate_state_action_sequences_forward_pass for {len(video_env_files)} videos with concurrency={max_concurrency}")
    error_logs = asyncio.run(_runner())
    if error_logs:
        log_path = os.path.join(test_output_dir, "generate_state_action_sequences_forward_pass_error_logs.txt")
        try:
            with open(log_path, "w") as f:
                for line in error_logs:
                    f.write(f"{line}\n")
            print(f"Saved generate_state_action_sequences_forward_pass async error logs to {log_path}")
        except Exception as e:
            print(f"Failed to write generate_state_action_sequences_forward_pass async error logs: {e}")

    print(f"Use Forward Pass (async): All state action sequences have been generated and saved to {test_output_dir}")

# def generate_state_action_transitions_forward_pass_async(output_dir=None, data_dir=None, segmentation_version_name="temporal_segmentation_gemini_2.5_fps_20_hierarchical_semantic", operator_version_name="operators_gpt4o", new_fps=20, language_goal="have some hot water", max_concurrency=4):
    
#     test_output_dir = os.path.join(output_dir, "generate_state_action_transitions_forward_pass")
#     test_output_dir += f"/{datetime.now().strftime('%Y%m%d_%H%M%S')}"
#     os.makedirs(test_output_dir, exist_ok=True)

#     history_buffer_cfg = {"observation_low_history_length": 1, "observation_high_history_length": 1, "action_low_history_length": 0, "action_high_history_length": 100}

#     temporal_segmentation_dir = os.path.join(data_dir, segmentation_version_name)
#     video_env_files = [f for f in os.listdir(temporal_segmentation_dir) if f.endswith(".json")]

#     def _process_one_video(video_env):
#         video_test_output_dir = os.path.join(test_output_dir, video_env.video_name)
#         os.makedirs(video_test_output_dir, exist_ok=True)

#         history_buffer = HistoryBuffer(history_buffer_cfg)

#         obs = video_env.reset()

#         frame_index = 0
#         plan_index = 0
#         gt_plan = []

#         state_prev = []
#         state_new = []

#         while obs is not None:

#             rgb = obs.data["rgb"]
#             current_timestamp = obs.timestamp
#             history_buffer.create_and_add_observation_low(data={"rgb": rgb}, timestamp=current_timestamp)

#             if gt_plan != video_env.get_current_gt_plan():

#                 plan_step_dir = os.path.join(video_test_output_dir, f"plan_step_{plan_index}")
#                 os.makedirs(plan_step_dir, exist_ok=True)

#                 obs_hist = history_buffer.get_observation_history()
#                 action_high_hist = obs_hist["action_high"]
#                 obs_low_hist = obs_hist["obs_low"]

#                 current_timestamp = obs_low_hist[-1].timestamp
#                 imgs = [obs_low_hist[i].data["rgb"] for i in range(len(obs_low_hist))]
#                 last_img = imgs[-1]
#                 cv2.imwrite(os.path.join(plan_step_dir, "img_current_observation.png"), last_img[:, :, ::-1])

#                 action_history = [action_high_hist[i].action for i in range(len(action_high_hist))] if history_buffer.action_high_history_length > 0 else []

#                 gt_plan = video_env.get_current_gt_plan()
#                 if len(gt_plan) > 0:
#                     gt_action = {"action_name": gt_plan[0].action["action_name"], "precondition": gt_plan[0].action["precondition"], "effect": gt_plan[0].action["effect"]}
#                 else:
#                     gt_action = {"action_name": "goal is achieved", "precondition": [], "effect": []}
                
#                 gt_observation_predicates = list()

#                 if len(action_history) == 0:
#                     assert plan_index == 0, "Plan index should be 0 (at the initial step) when action history is empty"
#                 else:
#                     prev_action = action_history[-1]
#                     for effect in prev_action["effect"]:
#                         gt_observation_predicates.append(effect)
                
#                 if plan_index == 0:
#                     for precondition in gt_action["precondition"]:
#                         gt_observation_predicates.append(precondition)
                
#                 gt_observation_predicates_str = json.dumps(gt_observation_predicates, indent=4)

#                 state_prev_str = json.dumps(state_prev, indent=4)

#                 forward_pass_prompt = FORWARD_REPAIR_PROMPT.format(S_PREV=state_prev_str, O_OBSERVATION_PREDICATES=gt_observation_predicates_str)
#                 max_attempts = 10
#                 for attempt in range(max_attempts):
#                     try:
#                         response = multimodal_query(forward_pass_prompt, [], engine="gpt-5.5")[0]
#                         state_new_dict = parse_json(response)
#                         if not forward_pass_validation(state_prev, gt_observation_predicates, state_new_dict):
#                             raise ValueError("Forward pass validation failed")
#                         state_new = state_new_dict["state_new"]
#                         break
#                     except Exception as e:
#                         print(f"Error in forward pass, attempt {attempt + 1}: {e}")
#                         state_new = gt_observation_predicates

#                 goal_gen_prompt = GOAL_GENERATION_PROMPT.format(task_plan=json.dumps(action_history, indent=4))
#                 max_attempts = 10
#                 for attempt in range(max_attempts):
#                     try:
#                         response = multimodal_query(goal_gen_prompt, [], engine="gpt-5.5")[0]
#                         inferred_goal = parse_json(response)
#                         break
#                     except Exception as e:
#                         print(f"Error in goal generation, attempt {attempt + 1}: {e}")
#                         inferred_goal = {"language_goal": "goal is achieved"}
#                 if len(action_history) == 0:
#                     inferred_goal = {"language_goal": "goal is achieved"}

#                 with open(os.path.join(plan_step_dir, "forward_pass_result.json"), "w") as f:
#                     json.dump(state_new_dict, f, indent=4)
#                 with open(os.path.join(plan_step_dir, "belief_state.json"), "w") as f:
#                     json.dump(state_new, f, indent=4)
#                 with open(os.path.join(plan_step_dir, "gt_action.json"), "w") as f:
#                     json.dump(gt_action, f, indent=4)
#                 with open(os.path.join(plan_step_dir, "action_history.json"), "w") as f:
#                     json.dump(action_history, f, indent=4)
#                 with open(os.path.join(plan_step_dir, "inferred_goal.json"), "w") as f:
#                     json.dump(inferred_goal, f, indent=4)

#                 history_buffer.create_and_add_action_high(action=gt_action, timestamp_start=current_timestamp)

#                 plan_index += 1
#                 state_prev = state_new.copy()

#             obs = video_env.execute_low_level_action()
#             history_buffer.create_and_add_action_low(action={"frame_index": frame_index}, timestamp=current_timestamp)

#             frame_index += 1
#         del video_env
#         gc.collect()

#     async def _runner():
#         sem = asyncio.Semaphore(max_concurrency)
#         error_logs = []

#         async def _wrapped(video_name_file):
#             async with sem:
#                 try:
#                     video_env = _load_single_video_env(
#                         video_name_file, data_dir, segmentation_version_name, operator_version_name, new_fps, language_goal
#                     )
#                     if video_env is None:
#                         return
#                     await asyncio.to_thread(_process_one_video, video_env)
#                 except Exception as e:
#                     name = video_name_file.split(".")[0]
#                     msg = f"[{name}] Error in generate_state_action_sequences_forward_pass_async: {e}"
#                     print(msg)
#                     error_logs.append(msg)

#         await asyncio.gather(*[_wrapped(v) for v in video_env_files])
#         return error_logs

#     print(f"Starting async generate_state_action_sequences_forward_pass for {len(video_env_files)} videos with concurrency={max_concurrency}")
#     error_logs = asyncio.run(_runner())
#     if error_logs:
#         log_path = os.path.join(test_output_dir, "generate_state_action_sequences_forward_pass_error_logs.txt")
#         try:
#             with open(log_path, "w") as f:
#                 for line in error_logs:
#                     f.write(f"{line}\n")
#             print(f"Saved generate_state_action_sequences_forward_pass async error logs to {log_path}")
#         except Exception as e:
#             print(f"Failed to write generate_state_action_sequences_forward_pass async error logs: {e}")

#     print(f"Use Forward Pass (async): All state action sequences have been generated and saved to {test_output_dir}")

def generate_all_sub_state_action_sequences(complete_state_action_sequences_dir, all_sub_state_action_sequences_dir, data_dir, operator_version_name):

    assert os.path.exists(complete_state_action_sequences_dir), f"Complete state action sequences directory {complete_state_action_sequences_dir} does not exist"
    # if os.path.exists(all_sub_state_action_sequences_dir):
    #     shutil.rmtree(all_sub_state_action_sequences_dir)
    os.makedirs(all_sub_state_action_sequences_dir, exist_ok=True)

    operator_dir = os.path.join(data_dir, operator_version_name)
    action_catalog = json.load(open(os.path.join(operator_dir, "unified_actions.json")))
    random.shuffle(action_catalog)
    with open(os.path.join(operator_dir, "unified_actions.json"), "w") as f:
        json.dump(action_catalog, f, indent=4)

    video_filenames = [f for f in os.listdir(complete_state_action_sequences_dir) if f.startswith("IMG_") or "_to_" in f]
    for video_filename in video_filenames:
        # check if the video is a kettle plan, pot plan, or a mug plan
        video_stem = os.path.splitext(video_filename)[0]
        if not video_stem.startswith("IMG_"):
            raise ValueError(f"Unexpected video filename format: {video_filename}")
        video_index_str = video_stem.split("_")[-1]
        if not video_index_str.isdigit():
            raise ValueError(f"Unexpected video filename format: {video_filename}")

        video_index = int(video_index_str)

        # ###########BOIL WATER DOMAIN###########
        # if 21 <= video_index <= 132:
        #     plan_type = "kettle"
        # elif 9501 <= video_index <= 9561:
        #     plan_type = "mug"
        # elif 9569 <= video_index <= 9658:
        #     plan_type = "pot"
        # else:
        #     raise ValueError(f"Video index {video_index_str} is not in kettle/mug/pot ranges")

        #########MAKE INSTANT NOODLES DOMAIN#########
        if 3758 <= video_index <= 3777:
            plan_type = "bowl_noodle_soak_sausage"
        elif 3783 <= video_index <= 3795:
            plan_type = "bowl_noodle_soak_egg"
        elif 3808 <= video_index <= 3812:
            plan_type = "bowl_noodle_microwave_sausage"
        elif 3813 <= video_index <= 3817:
            plan_type = "bowl_noodle_microwave_egg"
        elif 3823 <= video_index <= 3843:
            plan_type = "bag_noodle_bowl_soak_sausage"
        elif 3844 <= video_index <= 3859:
            plan_type = "bag_noodle_bowl_soak_egg"
        elif 3865 <= video_index <= 3873:
            plan_type = "bag_noodle_bowl_microwave_sausage"
        elif 3875 <= video_index <= 3885:
            plan_type = "bag_noodle_bowl_microwave_egg"
        elif 3892 <= video_index <= 3901:
            plan_type = "bag_noodle_pot_soak_sausage"
        elif 3910 <= video_index <= 3913:
            plan_type = "bag_noodle_pot_soak_egg"
        elif 3916 <= video_index <= 3919:
            plan_type = "bag_noodle_pot_stove_sausage"
        elif 3920 <= video_index <= 3924:
            plan_type = "bag_noodle_pot_stove_egg"
        else:
            raise ValueError(f"Video index {video_index_str} is not in bowl_noodle_soak/bowl_noodle_microwave/bag_noodle_bowl_soak/bag_noodle_bowl_microwave/bag_noodle_pot_soak/bag_noodle_pot_stove ranges")

        video_dir = os.path.join(complete_state_action_sequences_dir, video_filename)
        step_filenames = [f for f in os.listdir(video_dir) if f.startswith("plan_step_")]
        for i in range(len(step_filenames)):
            for j in range(i, len(step_filenames)):
                if i == 0 and j == 0:
                    continue
                # if i == j: goal is achieved
                sub_state_action_sequence_dir = os.path.join(all_sub_state_action_sequences_dir, video_filename, f"plan_step_{i}_to_plan_step_{j}")
                os.makedirs(sub_state_action_sequence_dir, exist_ok=True)
                start_step_dir = os.path.join(video_dir, f"plan_step_{i}")
                end_step_dir = os.path.join(video_dir, f"plan_step_{j}")
                shutil.copy(os.path.join(start_step_dir, "action_history.json"), os.path.join(sub_state_action_sequence_dir, "action_history.json"))
                shutil.copy(os.path.join(start_step_dir, "belief_state.json"), os.path.join(sub_state_action_sequence_dir, "belief_state.json"))
                shutil.copy(os.path.join(start_step_dir, "img_current_observation.png"), os.path.join(sub_state_action_sequence_dir, "img_current_observation.png"))
                # if j == len(step_filenames) - 1:
                #     # from an intermediate step to the final step, the goal should be a high-level task goal (e.g., "Prepare hot water using the kettle.")
                #     is_kettle_plan, is_pot_plan, is_mug_plan = False, False, False 
                #     final_action_history = json.load(open(os.path.join(end_step_dir, "action_history.json")))
                #     for action in final_action_history:
                #         if "kettle" in action["action_name"].lower():
                #             is_kettle_plan = True
                #             break
                #         elif "pot" in action["action_name"].lower():
                #             is_pot_plan = True
                #             break
                #         elif "mug" in action["action_name"].lower():
                #             is_mug_plan = True
                #             break
                #     if is_kettle_plan:
                #         final_inferred_goal = {"language_goal": "Prepare hot water using the kettle."}
                #     elif is_pot_plan:
                #         final_inferred_goal = {"language_goal": "Prepare hot water using the pot."}
                #     elif is_mug_plan:
                #         final_inferred_goal = {"language_goal": "Prepare hot water using the mug."}
                #     else:
                #         raise ValueError(f"Unknown plan type -- Not a kettle, pot, or mug plan: {final_action_history}")
                #     with open(os.path.join(sub_state_action_sequence_dir, "goal.json"), "w") as f:
                #         json.dump(final_inferred_goal, f, indent=4)
                # else:
                #     shutil.copy(os.path.join(end_step_dir, "inferred_goal.json"), os.path.join(sub_state_action_sequence_dir, "goal.json"))
                state_action_sequence = []
                action_sequence = []
                for k in range(i, j+1):
                    step_dir = os.path.join(video_dir, f"plan_step_{k}")
                    with open(os.path.join(step_dir, "belief_state.json"), "r") as f:
                        step_belief_state = json.load(f)
                    with open(os.path.join(step_dir, "gt_action.json"), "r") as f:
                        step_gt_action = json.load(f)
                    if k == j:
                        step_gt_action = {"action_name": "goal is achieved", "precondition": [], "effect": []}
                    state_action_sequence.append({"state": step_belief_state, "action": step_gt_action})
                    if step_gt_action["action_name"] != "goal is achieved":
                        action_sequence.append(step_gt_action)
                with open(os.path.join(sub_state_action_sequence_dir, "state_action_sequence.json"), "w") as f:
                    json.dump(state_action_sequence, f, indent=4)
                shutil.copy(os.path.join(operator_dir, "unified_actions.json"), os.path.join(sub_state_action_sequence_dir, "action_catalog.json"))

                # Generate goal without action history, based on the action sequence only, 
                # e.g., for step 0, ..., step X, ..., step Y, ..., step T, the goal of step X to step Y will only be determined by the action sequnece from step X to step Y, 
                # not considering the action history from step 0 to step X
                if j == len(step_filenames) - 1:
                    # when starting from an intermediate step to the final step, the goal should be a high-level task goal (e.g., "Prepare hot water using the kettle.")
                    
                    # ###########BOIL WATER DOMAIN###########
                    # if plan_type == "kettle":
                    #     inferred_goal = {"language_goal": "Heat water using the kettle."}
                    # elif plan_type == "mug":
                    #     inferred_goal = {"language_goal": "Heat water using the mug."}
                    # elif plan_type == "pot":
                    #     inferred_goal = {"language_goal": "Heat water using the pot."}

                    #########MAKE INSTANT NOODLES DOMAIN#########
                    if plan_type == "bowl_noodle_soak_sausage":
                        inferred_goal = {"language_goal": "Prepare the instant noodle bowl with sausage by soaking."}
                    elif plan_type == "bowl_noodle_soak_egg":
                        inferred_goal = {"language_goal": "Prepare the instant noodle bowl with a fried egg by soaking."}
                    elif plan_type == "bowl_noodle_microwave_sausage":
                        inferred_goal = {"language_goal": "Prepare the instant noodle bowl with sausage using the microwave."}
                    elif plan_type == "bowl_noodle_microwave_egg":
                        inferred_goal = {"language_goal": "Prepare the instant noodle bowl with a fried egg using the microwave."}
                    elif plan_type == "bag_noodle_bowl_soak_sausage":
                        inferred_goal = {"language_goal": "Prepare instant noodles from the instant noodle bag in a ceramic bowl with sausage by soaking."}
                    elif plan_type == "bag_noodle_bowl_soak_egg":
                        inferred_goal = {"language_goal": "Prepare instant noodles from the instant noodle bag in a ceramic bowl with a fried egg by soaking."}
                    elif plan_type == "bag_noodle_bowl_microwave_sausage":
                        inferred_goal = {"language_goal": "Prepare instant noodles from the instant noodle bag in a ceramic bowl with sausage using the microwave."}
                    elif plan_type == "bag_noodle_bowl_microwave_egg":
                        inferred_goal = {"language_goal": "Prepare instant noodles from the instant noodle bag in a ceramic bowl with a fried egg using the microwave."}
                    elif plan_type == "bag_noodle_pot_soak_sausage":
                        inferred_goal = {"language_goal": "Prepare instant noodles from the instant noodle bag in a pot with sausage by soaking."}
                    elif plan_type == "bag_noodle_pot_soak_egg":
                        inferred_goal = {"language_goal": "Prepare instant noodles from the instant noodle bag in a pot with a fried egg by soaking."}
                    elif plan_type == "bag_noodle_pot_stove_sausage":
                        inferred_goal = {"language_goal": "Prepare instant noodles from the instant noodle bag in a pot with sausage using the stove."}
                    elif plan_type == "bag_noodle_pot_stove_egg":
                        inferred_goal = {"language_goal": "Prepare instant noodles from the instant noodle bag in a pot with a fried egg using the stove."}
                    else:
                        raise ValueError(f"Unknown instant noodles plan type: {plan_type}")

                else:
                    if len(action_sequence) > 0:
                        input_prompt = GOAL_GENERATION_HIGH_PROMPT.format(task_plan=json.dumps(action_sequence, indent=4))
                        for _ in range(10):
                            try:
                                response = multimodal_query(input_prompt, [], engine="gpt-5.5")[0]
                                inferred_goal = parse_json(response)
                                break
                            except Exception as e:
                                print(f"Error in goal generation: {e}")
                                inferred_goal = {"language_goal": "goal is achieved"}
                    else:
                        inferred_goal = {"language_goal": "goal is achieved"}

                # # Generate goal as a summary of the belief state of the last step
                # last_step_belief_state = json.load(open(os.path.join(end_step_dir, "belief_state.json")))
                # input_prompt = ENVIRONMENT_STATE_SUMMARIZATION_PROMPT.format(environment_state=json.dumps(last_step_belief_state, indent=4))
                # for _ in range(10):
                #     try:
                #         response = multimodal_query(input_prompt, [], engine="gpt-5.5")[0]
                #         last_step_belief_state_summary = parse_json(response)
                #         last_step_belief_state_summary = {"language_goal": last_step_belief_state_summary["environment_state_summary"]}
                #         break
                #     except Exception as e:
                #         print(f"Error in belief state summarization: {e}")
                #         last_step_belief_state_summary = {"language_goal": "goal is achieved"}
                
                with open(os.path.join(sub_state_action_sequence_dir, "goal_from_action_sequence.json"), "w") as f:
                    json.dump(inferred_goal, f, indent=4)
                # with open(os.path.join(sub_state_action_sequence_dir, "goal_from_belief_state.json"), "w") as f:
                #     json.dump(last_step_belief_state_summary, f, indent=4)
                print("\n\n" + "=" * 100)
                print(f"{video_filename}/plan_step_{i}_to_plan_step_{j}:")
                print(f"Goal from action sequence: {inferred_goal}")
                # print(f"Goal from belief state: {last_step_belief_state_summary}")
                print("\n\n" + "=" * 100)

    print(f"All sub state action sequences have been generated and saved to {all_sub_state_action_sequences_dir}")

def generate_all_sub_state_action_sequences_with_distractor_operators_pretraining(complete_state_action_sequences_dir, all_sub_state_action_sequences_dir, data_dir, operator_version_name):

    assert os.path.exists(complete_state_action_sequences_dir), f"Complete state action sequences directory {complete_state_action_sequences_dir} does not exist"
    if os.path.exists(all_sub_state_action_sequences_dir):
        shutil.rmtree(all_sub_state_action_sequences_dir)
    os.makedirs(all_sub_state_action_sequences_dir, exist_ok=True)

    operator_dir = os.path.join(data_dir, operator_version_name)
    max_length = 0

    video_filenames = [f for f in os.listdir(complete_state_action_sequences_dir) if f.startswith("IMG_") or "_to_" in f]
    for video_filename in video_filenames:
        video_dir = os.path.join(complete_state_action_sequences_dir, video_filename)
        step_filenames = [f for f in os.listdir(video_dir) if f.startswith("plan_step_")]
        for i in range(len(step_filenames)):
            for j in range(i, len(step_filenames)):
                if i == 0 and j == 0:
                    continue
                # if i == j: goal is achieved
                sub_state_action_sequence_dir = os.path.join(all_sub_state_action_sequences_dir, video_filename, f"plan_step_{i}_to_plan_step_{j}")
                os.makedirs(sub_state_action_sequence_dir, exist_ok=True)

                start_step_dir = os.path.join(video_dir, f"plan_step_{i}")
                end_step_dir = os.path.join(video_dir, f"plan_step_{j}")
                shutil.copy(os.path.join(start_step_dir, "action_history.json"), os.path.join(sub_state_action_sequence_dir, "action_history.json"))
                if i == j:
                    shutil.copy(os.path.join(start_step_dir, "belief_state_wopre.json"), os.path.join(sub_state_action_sequence_dir, "belief_state.json"))
                else:
                    shutil.copy(os.path.join(start_step_dir, "belief_state.json"), os.path.join(sub_state_action_sequence_dir, "belief_state.json"))
                shutil.copy(os.path.join(start_step_dir, "img_current_observation.png"), os.path.join(sub_state_action_sequence_dir, "img_current_observation.png"))
                shutil.copy(os.path.join(end_step_dir, "inferred_goal.json"), os.path.join(sub_state_action_sequence_dir, "goal.json"))
                state_action_sequence = []
                for k in range(i, j+1):
                    step_dir = os.path.join(video_dir, f"plan_step_{k}")
                    if k == j:
                        with open(os.path.join(step_dir, "belief_state_wopre.json"), "r") as f:
                            step_belief_state = json.load(f)
                    else:
                        with open(os.path.join(step_dir, "belief_state.json"), "r") as f:
                            step_belief_state = json.load(f)
                        # with open(os.path.join(step_dir, "belief_state_wopre.json"), "r") as f:
                        #     step_belief_state = json.load(f)
                    with open(os.path.join(step_dir, "gt_action.json"), "r") as f:
                        step_gt_action = json.load(f)
                    if k == j:
                        step_gt_action = {"action_name": "goal is achieved", "precondition": [], "effect": []}
                    state_action_sequence.append({"state": step_belief_state, "action": step_gt_action})
                with open(os.path.join(sub_state_action_sequence_dir, "state_action_sequence.json"), "w") as f:
                    json.dump(state_action_sequence, f, indent=4)
                
                # get action space for this plan example: operators in the groundtruth plan and randomly selected distractor operators from other videos
                operators_example = []
                gt_plan_operators = json.load(open(os.path.join(operator_dir, video_filename + "_unified.json")))
                operators_example.extend(gt_plan_operators)
                # other_plan_operators = [json.load(open(os.path.join(operator_dir, video_base_name + "_unified.json"))) for video_base_name in video_filenames if video_base_name != video_filename]
                other_plan_operators = []
                for video_base_name in video_filenames:
                    if video_base_name != video_filename:
                        other_plan_operators.extend(json.load(open(os.path.join(operator_dir, video_base_name + "_unified.json"))))
                # times = random.randint(1, 2)
                times = random.random()
                other_plan_operators = random.sample(other_plan_operators, min(len(other_plan_operators), int(times*len(gt_plan_operators))))
                operators_example.extend(other_plan_operators)
                random.shuffle(operators_example)
                if len(operators_example) > max_length:
                    max_length = len(operators_example)
                    max_step = sub_state_action_sequence_dir
                with open(os.path.join(sub_state_action_sequence_dir, "action_catalog.json"), "w") as f:
                    json.dump(operators_example, f, indent=4)
    print(f"Max length of action catalog: {max_length}")
    print(f"Max step: {max_step}")
    print(f"All sub state action sequences have been generated and saved to {all_sub_state_action_sequences_dir}")


def generate_typed_bimanual_complete_state_action_sequences(**kwargs):
    """CPU-only forward-backward reconstruction for final typed operators."""
    return _generate_typed_bimanual_complete_state_action_sequences(**kwargs)


def generate_typed_bimanual_all_sub_state_action_sequences(**kwargs):
    """Generate capability-conditioned typed-bimanual training slices."""
    return _generate_typed_bimanual_all_sub_state_action_sequences(**kwargs)


def generate_typed_bimanual_planner_finetuning_data(**kwargs):
    """Run the complete typed-bimanual planner-data generation pipeline."""
    return _generate_typed_bimanual_planner_finetuning_data(**kwargs)

if __name__ == "__main__":
    
    data_dir = "/path/to/data/make_instant_noodles"
    segmentation_version_name = "temporal_segmentation_gemini_3_fps_20_hierarchical_semantic"
    operator_version_name = "operators_gpt5"
    new_fps = 20
    language_goal = "NOT REQUIRED FOR DATA GENERATION"
    base_dir = "/path/to/data"
    base_cfg_path = os.path.join(base_dir, "configs/base.yaml")
    predictor_cfg_path = os.path.join(base_dir, "configs/make_instant_noodles/sft_data_generation/predicator/gpt5.yaml")
    sft_predictor_checkpoint_path = None
    planner_cfg_path = os.path.join(base_dir, "configs/make_instant_noodles/sft_data_generation/planner/gpt5.yaml")
    sft_planner_checkpoint_path = None
    

    output_dir = "/path/to/data/make_instant_noodles/experiments/planner_sft_data_generation"
    data_dir = "/path/to/data/make_instant_noodles"

    complete_state_action_sequences_version_name = "generate_state_action_sequences_belief_predictor_gpt"
    extraction_version_name = "v22"

    all_sub_state_action_sequnces_version_name = "generate_all_sub_state_action_sequences_belief_predictor_gpt"
    complete_state_action_sequences_dir = os.path.join(output_dir, complete_state_action_sequences_version_name, extraction_version_name)
    all_sub_state_action_sequences_dir = os.path.join(output_dir, all_sub_state_action_sequnces_version_name, extraction_version_name)
    generate_all_sub_state_action_sequences(complete_state_action_sequences_dir, all_sub_state_action_sequences_dir, data_dir, operator_version_name)
    # generate_all_sub_state_action_sequences_with_distractor_operators_pretraining(complete_state_action_sequences_dir, all_sub_state_action_sequences_dir, data_dir, operator_version_name)
