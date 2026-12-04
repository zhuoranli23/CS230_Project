import json
import os
from openai import OpenAI

input_file = "outputs/detected_objects.json"
task_description_file = "outputs/task_summary.txt"
# output file
output_file = "outputs/predicate_labels.json"

client = OpenAI()

# manually add essential objects if missing. Uncomment to use:
ESSENTIAL_OBJECTS = ["kettle", "tap", "cup", "sink", "stove", "water", "lid"]

def query_llm(object_name, task_description):
    """Queries GPT-4 for detailed predicate labels."""
    prompt = f"""
    The task involves: {task_description}
    What is the role of '{object_name}' in this task?
    Provide:
    1. The action associated with '{object_name}'.
    2. Preconditions before the action.
    3. Effects after the action.
    4. Partial-order constraints (what comes before and after).
    Format your response as valid JSON.
    """

    response = client.chat.completions.create(model="gpt-4",
        messages=[{"role": "user", "content": prompt}])
    
    try:
        parsed_output = json.loads(response.choices[0].message.content)
    except json.JSONDecodeError:
        parsed_output = {
            "object": object_name,
            "action": "none",
            "preconditions": [],
            "effects": [],
            "partial-order constraints": {}
        }
        print(f"[WARNING] Could not parse LLM response for {object_name}. \
              Using defaults.")

    return parsed_output

def generate_predicate_labels():
    """
    Generates predicate labels from detected objects + ensures all needed 
    objects are included.
    """
    if not os.path.exists(input_file) or not os.path.exists(task_description_file):
        print("[ERROR] Missing required files. Run object detection and task \
              description first.")
        return

    with open(input_file, "r") as f:
        detected_objects = json.load(f)
    with open(task_description_file, "r") as f:
        task_description = f.read().strip()
    predicate_labels = {}
    # Make sure essential objects are included
    all_objects = set(detected_objects) | set(ESSENTIAL_OBJECTS)

    for obj in all_objects:
        print(f"[INFO] Querying LLM for {obj}...")
        predicate_labels[obj] = query_llm(obj, task_description)

    with open(output_file, "w") as f:
        json.dump(predicate_labels, f, indent=4)
    print(f"[INFO] Predicate labels saved to {output_file}")
    """Example outputs:
    
    Example 1:
    "person": {
        "Role": "Person",
        "Actions": [
            "Pick up the kettle",
            "Open the kettle lid",
            "Turn on the tap",
            "Fill the kettle",
            "Turn off the tap",
            "Replace the kettle lid",
            "Put the kettle down on the counter"
        ],
        "Preconditions": [
            "Person is near the kettle",
            "Kettle is empty",
            "Tap is functional"
        ],
        "Effects": [
            "Kettle is lifted",
            "Kettle lid is open",
            "Tap water fills the kettle",
            "Tap is turned off",
            "Kettle lid is replaced",
            "Kettle is placed down on the counter"
        ],
        "Partial-Order Constraints": [
            "Person must first pick up the kettle before opening its lid",
            "Person must turn on the tap before filling the kettle",
            "After filling the kettle, person must turn off the tap",
            "The kettle lid must be replaced after turning off the tap",
            "Finally, person puts the kettle down on the counter"
        ]
    },

    Example 2:
    "sink": {
        "RoleOfSink": {
            "Action": "Filling the kettle",
            "Preconditions": [
                "The kettle has been picked up and its lid opened",
                "The tap on the sink needs to be turned on"
            ],
            "Effects": [
                "The kettle is filled with water",
                "The tap on the sink needs to be turned off"
            ],
            "PartialOrderConstraints": {
                "Before": [
                    "Pick up the kettle",
                    "Open the lid of the kettle",
                    "Turn on the tap"
                ],
                "After": [
                    "Turn off the tap",
                    "Replace the kettle lid",
                    "Place the kettle down on the counter"
                ]
            }
        }
    },

    Example 3:
    "kettle": {
        "1. Action": {
            "Associated with Kettle": [
                "Pick up",
                "Open lid",
                "Fill",
                "Replace lid",
                "Put down"
            ]
        },
        "2. Preconditions": {
            "Before Action": [
                "Kettle is on the counter",
                "Kettle lid is closed",
                "Tap is off"
            ]
        },
        "3. Effects": {
            "After Action": [
                "Kettle is filled with water",
                "Kettle lid is replaced",
                "Kettle is placed back on the counter"
            ]
        },
        "4. Partial-order Constraints": {
            "Pick up kettle": "Comes First",
            "Open kettle lid": "Comes After Pick up kettle and Before Fill the kettle",
            "Fill the kettle": "Comes After Open kettle lid and Before Replace the kettle lid",
            "Replace the kettle lid": "Comes After Fill the kettle and Before Put down the kettle",
            "Put down the kettle": "Comes Last"
        }
    },
    """

if __name__ == "__main__":
    generate_predicate_labels()
