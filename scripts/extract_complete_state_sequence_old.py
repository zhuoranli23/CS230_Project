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

