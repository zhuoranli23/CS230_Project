import json
import os
import sys
import argparse
from tqdm import tqdm
import time

import paw.utils.env
#print(os.environ["OPENAI_API_KEY"])

from paw.foundation_model.gpt import get_chat_completions, paraphrase_negation, multimodal_query, create_jsonl_file, upload_finetuning_file
from paw.foundation_model.parsing import parse_json, extract_python_program, parse_jsons
from paw.foundation_model.prompts.state_extraction import FORWARD_PASS_PROMPT, BACKWARD_PASS_PROMPT, FORWARD_PASS_PROMPT_CONTINUE, BACKWARD_PASS_PROMPT_CONTINUE, FORWARD_PASS_PROMPT_FINAL
from contextlib import contextmanager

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

class FlushFile:
    """A file wrapper that automatically flushes after each write operation."""
    def __init__(self, file_obj):
        self.file_obj = file_obj
    
    def write(self, data):
        self.file_obj.write(data)
        self.file_obj.flush()
    
    def flush(self):
        self.file_obj.flush()


@contextmanager
def log_output_to_file(log_file_path):
    """Context manager to redirect stdout and stderr to a log file with immediate flushing."""
    # Save original stdout and stderr
    original_stdout = sys.stdout
    original_stderr = sys.stderr
    
    try:
        with open(log_file_path, "w") as log_file:
            # Wrap the file to auto-flush on every write
            flushed_log = FlushFile(log_file)
            sys.stdout = flushed_log
            sys.stderr = flushed_log
            yield log_file_path
    finally:
        # Always restore original stdout/stderr
        sys.stdout = original_stdout
        sys.stderr = original_stderr


def forward_pass(operators):

    messages = []
    states = []
    for i in range(len(operators) + 1):
        print("="*100)
        if i == 0:
            print(f"Extracting state for action {operators[i]['action_name']}")
            input_str = FORWARD_PASS_PROMPT.format(operators=json.dumps(operators, indent=4), action_number=i+1, action_name="\"{}\"".format(operators[i]['action_name']))
        elif i == len(operators):
            print("Extracting final state")
            input_str = FORWARD_PASS_PROMPT_FINAL
        else:
            print(f"Extracting state for action {operators[i]['action_name']}")
            input_str = FORWARD_PASS_PROMPT_CONTINUE.format(action_number=i+1, action_name="\"{}\"".format(operators[i]['action_name']))
        print("-"*30)
        print("input string:")
        print(input_str)
        messages.append({"role": "user", "content": input_str})
        state = None
        for _ in range(3):
            try:
                response = get_chat_completions(messages, engine="gpt-5")
                response_text = response[0]
                print(response_text)
                state = parse_json(response_text)
                break
            except Exception as e:
                print(e)
                continue
        if state is None:
            print(f"Failed to extract state")
            break
        states.append(state)
        messages.append({"role": "assistant", "content": response_text})
        print("-"*30)
        print("response:")
        print(response_text)

    print(json.dumps(states, indent=4))
    return states, messages
    

def backward_pass(operators, states):

    messages = []
    states_after_backward_pass = []
    for i in range(len(operators) - 1, -1, -1):
        print("="*100)
        if i == len(operators) - 1:
            print(f"Extracting No.{i} state")
            input_str = BACKWARD_PASS_PROMPT.format(operators=json.dumps(operators, indent=4), states_after_forward_pass=json.dumps(states, indent=4), state_number=i)
        else:
            print(f"Extracting No.{i} state")
            input_str = BACKWARD_PASS_PROMPT_CONTINUE.format(state_number=i)
        print("-"*30)
        print("input string:")
        print(input_str)
        messages.append({"role": "user", "content": input_str})
        state = None
        for _ in range(10):
            try:
                response = get_chat_completions(messages, engine="gpt-5", temperature=0.25)
                response_text = response[0]
                print(response_text)
                state_dicts = parse_jsons(response_text)
                if len(state_dicts) == 1:
                    state = state_dicts[0]
                elif len(state_dicts) == 2:
                    state = state_dicts[-1]
                else:
                    raise ValueError(f"Unexpected number of states: {len(state_dicts)}")
                if "initial" in state["action"] or len(state["predicates"]) <= 6:
                    raise ValueError(f"Variance occurs: {state}")
                break
            except Exception as e:
                print(e)
                continue
        if state is None:
            print(f"Failed to extract state")
            break
        states_after_backward_pass.append(state)
        messages.append({"role": "assistant", "content": response_text})
        print("-"*30)

    states_after_backward_pass = states_after_backward_pass[::-1]
    states_after_backward_pass.append(states[-1])

    print(json.dumps(states_after_backward_pass, indent=4))

    return states_after_backward_pass, messages



def main(operator_path, num_trials, output_path):

    if not os.path.exists(output_path):
        os.makedirs(output_path, exist_ok=True)

    # save the config as a json file
    config = {
        "operator_path": operator_path,
        "num_trials": num_trials,
        "output_path": output_path
    }
    with open(os.path.join(output_path, "config.json"), "w") as f:
        json.dump(config, f, indent=4)

    # load operators
    video_to_operators = {}
    for operator_file in os.listdir(operator_path):
        video_name = operator_file.split(".")[0]
        if operator_file.endswith(".json"):
            with open(os.path.join(operator_path, operator_file), "r") as f:
                operators = json.load(f)
                video_to_operators[video_name] = operators

    for video_name in video_to_operators.keys():
        operators = video_to_operators[video_name]

        for trial_idx in range(num_trials):

            start_time = time.time()

            # create a new directory for the trial
            trial_output_path = os.path.join(output_path, f"{video_name}/{trial_idx}")
            if not os.path.exists(trial_output_path):
                os.makedirs(trial_output_path)

            log_file = os.path.join(trial_output_path, "log.txt")
            
            with log_output_to_file(log_file):
                states_forward, messages_forward = forward_pass(operators)
                states_backward, messages_backward = backward_pass(operators, states_forward)

            end_time = time.time()
            print(f"Finished generating state sequence for {video_name} in trial {trial_idx} in {end_time - start_time} seconds")

            # save the states and messages
            with open(os.path.join(trial_output_path, "states.json"), "w") as f:
                json.dump(states_forward, f, indent=4)
            with open(os.path.join(trial_output_path, "messages.json"), "w") as f:
                json.dump(messages_forward, f, indent=4)
            with open(os.path.join(trial_output_path, "states_backward.json"), "w") as f:
                json.dump(states_backward, f, indent=4)
            with open(os.path.join(trial_output_path, "messages_backward.json"), "w") as f:
                json.dump(messages_backward, f, indent=4)


if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument("--operator_path", type=str, default="/path/to/data/boil_water/collection_c/test_planning_operators_gpt4o")
    parser.add_argument("--num_trials", type=int, default=3)
    parser.add_argument("--output_path", type=str, default="/path/to/data/boil_water/collection_c/extracted_complete_state_sequences")
    args = parser.parse_args()

    main(**vars(args))

