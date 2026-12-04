import json
import paw.utils.env
from paw.foundation_model.gpt import multimodal_query
from paw.foundation_model.parsing import parse_json


# SELFREVISION_PROMPT = """
# You will be given an image of a setting, a user input and a corresponding plan with high-level steps that can be used by a robot to respond to the user input in that setting. Only output a valid json (python dictionary) and keep any explanation brief < 10 words. Your task is to evaluate the plan based on the following five criteria:

# **Coverage (Does the plan fully address the user input?)**
# - **5 (Definitely):** The plan thoroughly addresses all aspects of the user input without omissions.
# - **4 (Mostly):** The plan covers the main points of the user input, but might miss a few minor details.
# - **3 (Somewhat):** The plan addresses some aspects of the user input, but not comprehensively.
# - **2 (Slightly):** The plan barely touches on the user's input and misses several key points.
# - **1 (Not at all):** The plan fails to address the user input or is irrelevant.

# **Ordering (Is the plan well-ordered?)**
# - **5 (Definitely):** The ordering does not need any changes.
# - **4 (Mostly):** The ordering is generally good, but there might be a few minor adjustments.
# - **3 (Somewhat):** I could see reordering some of these, but it would be more of a stylistic change.
# - **2 (Slightly):** The ordering could use some improvements, but it's not entirely bad.
# - **1 (Not at all):** Ordering is bad or nonsensical.

# **Completeness (Is the plan complete and informative?)**
# - **5 (Definitely):** The plan provides a complete and informative picture of what needs to be done to respond to the user input.
# - **4 (Mostly):** The plan is mostly complete and informative, with only a few minor gaps.
# - **3 (Somewhat):** The steps are somewhat general, but overall you get what you need. You might need a few minor details.
# - **2 (Slightly):** The plan is missing several key details and is not fully clear.
# - **1 (Not at all):** The plan is really bland and dominated by unnecessary, irrelevant, and/or repetitive steps, or key steps are missing. 

# **Image Grounded (Can this plan be carried out in the specific setting shown in the image?)**
# - **5 (Definitely):** All objects and actions mentioned are clearly present in the image; the plan is specific to the setting seen in the image.
# - **4 (Mostly):** The plan makes sense for the setting seen in the image, with only minor mismatches (e.g., one object might be assumed but not shown, or include vague actions to be done in the image presented).
# - **3 (Somewhat):** The plan is partially grounded in the setting shown in the image, but some steps rely on questionable assumptions about what's available or possible to be done.
# - **2 (Slightly):** Several actions or objects don't appear to match the specific setting in the image, making the plan hard to execute as described.
# - **1 (Not at all):** The plan feels unrealistic or unrelated to the specific setting in the image—objects are used that are not in the image, actions are implausible or vauge, or it seems like the setting was ignored entirely.

# **Overall (Is the plan overall good?)**
# - **5 (Definitely):** The plan is overall good. A good plan should be well-ordered, complete, and contain no repetitive or unnecessary steps.
# - **4 (Mostly):** The plan is mostly good. It's generally well-organized and complete but could use some improvements in detail or clarity.
# - **3 (Somewhat):** The steps are somewhat general, but overall you get what you need.
# - **2 (Slightly):** The plan is lacking in key details, and some steps feel unnecessary or unclear, but it somewhat meets the requirements.
# - **1 (Not at all):** The plan is really bland and not good with repetitive or unnecessary steps.

# **Example 1 Input**
# "user_input": "Can you take my picture with this background?",
# "high_level_plan": [
# "1. Navigate to the Arch",
# "2. Position at the Ideal Angle",
# "3. Adjust Camera Settings",
# "4. Capture the Panoramic Photo"
# ]

# **Example 1 Output**
# "Coverage": 5,
# "Coverage Explanation": "The plan is completely relevant to the user input.",
# "Ordering": 5,
# "Ordering Explanation": "The steps are in the correct order.",
# "Completeness": 4,
# "Completeness Explanation": "The plan is mostly complete but lacks specific details about how to adjust the settings.",
# "Image Grounded": 4,
# "Image Grounded Explanation": "The plan includes only objects in the setting, but it maybe be hard to navigate through the rocks without more directions.",
# "Overall": 4,
# "Overall Explanation": "The plan is mostly good with minor gaps in detail."

# **Example 2 Input**
# "user_input": "I'm going on a roadtrip, can you grab me a snack?",
# "high_level_plan": [
# "1. Navigate to the Fridge",
# "2. Open the Fridge",
# "3. Grab a Grape",
# ]

# **Example 2 Output**
# "Coverage": 4,
# "Coverage Explanation": "Although the plan does get food, one grape might not be enough food for a roadtrip.",
# "Ordering": 5,
# "Ordering Explanation": "The steps are in the correct order.",
# "Completeness": 2,
# "Completeness Explanation": "The plan does not bring the food to the human.",
# "Image Grounded": 5,
# "Image Grounded Explanation": "The plan includes objects in the setting.",
# "Overall": 3,
# "Overall Explanation": "The plan is only slightly address the user input but does not complete it."

# Respond strictly in JSON format with the key "Coverage", "Coverage Explanation", "Ordering", "Ordering Explanation", "Completeness", "Completeness Explanation", "Image Grounded", "Image Grounded Explanation", "Overall", and "Overall Explanation". Do not use any markdown formatting or code block symbols (such as triple backticks).
# """

# SELFREVISION_PROMPT = """
# You will be given an image of a setting, a user input and a corresponding plan with high-level steps that can be used by a robot to respond to the user input in that setting. Only output a valid json (python dictionary) and keep any explanation brief < 10 words. Your task is to evaluate the plan based on the following two criteria:

# **Ordering (Is the plan well-ordered?)**
# - **5 (Definitely):** The ordering does not need any changes.
# - **4 (Mostly):** The ordering is generally good, but there might be a few minor adjustments.
# - **3 (Somewhat):** I could see reordering some of these, but it would be more of a stylistic change.
# - **2 (Slightly):** The ordering could use some improvements, but it's not entirely bad.
# - **1 (Not at all):** Ordering is bad or nonsensical.

# **Image Grounded (Can this plan be carried out in the specific setting shown in the image?)**
# - **5 (Definitely):** All objects and actions mentioned are clearly present in the image; the plan is specific to the setting seen in the image.
# - **4 (Mostly):** The plan makes sense for the setting seen in the image, with only minor mismatches (e.g., one object might be assumed but not shown, or include vague actions to be done in the image presented).
# - **3 (Somewhat):** The plan is partially grounded in the setting shown in the image, but some steps rely on questionable assumptions about what's available or possible to be done.
# - **2 (Slightly):** Several actions or objects don't appear to match the specific setting in the image, making the plan hard to execute as described.
# - **1 (Not at all):** The plan feels unrealistic or unrelated to the specific setting in the image—objects are used that are not in the image, actions are implausible or vauge, or it seems like the setting was ignored entirely.

# **Example 1 Input**
# "user_input": "Can you take my picture with this background?",
# "high_level_plan": [
# "1. Navigate to the Arch",
# "2. Position at the Ideal Angle",
# "3. Adjust Camera Settings",
# "4. Capture the Panoramic Photo"
# ]

# **Example 1 Output**
# "Ordering": 5,
# "Ordering Explanation": "The steps are in the correct order.",
# "Image Grounded": 4,
# "Image Grounded Explanation": "The plan includes only objects in the setting, but it maybe be hard to navigate through the rocks without more directions.",


# **Example 2 Input**
# "user_input": "I'm going on a roadtrip, can you grab me a snack?",
# "high_level_plan": [
# "1. Navigate to the Fridge",
# "2. Open the Fridge",
# "3. Grab a Grape",
# ]

# **Example 2 Output**
# "Ordering": 5,
# "Ordering Explanation": "The steps are in the correct order.",
# "Image Grounded": 5,
# "Image Grounded Explanation": "The plan includes objects in the setting.",

# Respond strictly in JSON format with the key "Ordering", "Ordering Explanation", "Image Grounded", and "Image Grounded Explanation". Do not use any markdown formatting or code block symbols (such as triple backticks).
# """

# SELFREVISION_PROMPT = """
# ### Objective
# You are an intelligent vision-language agent specializing in symbolic task planning. You will be provided with:
# - The current egocentric image observation of the environment.
# - The current belief state (a set of natural-language predicates that encodes the agent's knowledge; some predicates may be unknown).
# - A high-level language goal that the agent needs to plan to achieve based on the current image observation and the current belief state.
# - The candidate high-level plan (a sequence of actions) that the agent has proposed for the goal based on the current image observation and the current belief state.
# - (Optionally provided) The ground truth plan for the goal based on the current image observation and the current belief state.

# Your objective is to evaluate the candidate plan, that the agent has proposed for the goal, based on the current image observation, the current belief state, and the ground truth plan (if provided). Your evaluation needs to be based on all the following evaluation criteria and provide corresponding brief explanation (< 10 words). **If the ground truth plan is provided, treat the ground truth plan as the model answer/suggested answer that achieves the highest grades among all criteria.**

# ### Evaluation Criteria

# #### **Feasibility (Is the plan feasible based on the current belief state?)**
# - **5 (Definitely)**
# - **4 (Mostly)** 
# - **3 (Somewhat)**
# - **2 (Slightly)** 
# - **1 (Not at all)**

# #### **Ordering (Is the plan well-ordered?)**
# - **5 (Definitely)** 
# - **4 (Mostly)** 
# - **3 (Somewhat)** 
# - **2 (Slightly)** 
# - **1 (Not at all)** 

# #### **Completeness (Is the plan complete so that it both achieves the goal and includes closure actions to leave the environment in a safe, stable, and human-acceptable state based on the current belief state?)**
# - **5 (Definitely)** 
# - **4 (Mostly)** 
# - **3 (Somewhat)** 
# - **2 (Slightly)** 
# - **1 (Not at all)**

# #### **Common Sense Consistency (Does the plan respect everyday expectations of safe, rational behavior, common sense constraints, even if not strictly required by the goal?)**
# - **5 (Definitely)** 
# - **4 (Mostly)** 
# - **3 (Somewhat)** 
# - **2 (Slightly)** 
# - **1 (Not at all)**

# #### **Optimality (Is the plan optimal so that it achieves the goal with minimal cost (steps, time, energy) without sacrificing feasibility, completeness, or common sense consistency, based on the current belief state?)**
# - **5 (Definitely)** 
# - **4 (Mostly)** 
# - **3 (Somewhat)** 
# - **2 (Slightly)** 
# - **1 (Not at all)**

# #### **Image Grounded (Can this plan be carried out based on the current image observation?)**
# - **5 (Definitely)** 
# - **4 (Mostly)** 
# - **3 (Somewhat)** 
# - **2 (Slightly)** 
# - **1 (Not at all)**

# #### **Overall (Is the plan overall good based on the current belief state?)**
# - **5 (Definitely)** 
# - **4 (Mostly)** 
# - **3 (Somewhat)** 
# - **2 (Slightly)** 
# - **1 (Not at all)**

# ### Output Format
# The output format of your evaluation is strictly in JSON format. Each criteria is graded from 1 to 5, output the number only, and provide corresponding brief explanation (< 10 words).
# ```json
# {{
# 	"Feasibility": 1-5,
# 	"Feasibility Explanation": "...",
# 	"Ordering": 1-5,
# 	"Ordering Explanation": "...",
# 	"Completeness": 1-5,
# 	"Completeness Explanation": "...",
# 	"Common Sense Consistency": 1-5,
# 	"Common Sense Consistency Explanation": "...",
# 	"Optimality": 1-5,
# 	"Optimality Explanation": "...",
# 	"Image Grounded": 1-5,
# 	"Image Grounded Explanation": "...",
# 	"Overall": 1-5,
# 	"Overall Explanation": "..."
# }}
# ```

# ### Input for Evaluation

# #### Current Egocentric Image Observation
# The image observation is provided.

# #### Current Belief State
# {initial_state}

# #### Language Goal
# {language_goal}

# #### Candidate Plan for Evaluation
# {candidate_plan}

# #### Ground Truth Plan (If Provided)
# {ground_truth_plan}

# Now, analyze the given inputs, the current image observation, the current belief state, the language goal, the candidate plan, and the ground truth plan (if provided), for candidate plan evaluation based on all the Evaluation Criteria, and show your reasoning about evaluation. Then generate the final output strictly following the Output Format (respond strictly in JSON format with the key "Feasibility", "Feasibility Explanation", "Ordering", "Ordering Explanation", "Completeness", "Completeness Explanation", "Common Sense Consistency", "Common Sense Consistency Explanation", "Optimality", "Optimality Explanation", "Image Grounded", "Image Grounded Explanation", "Overall", and "Overall Explanation". Do not use any markdown formatting or code block symbols such as triple backticks).
# """


SELFREVISION_PROMPT = """
### Objective
You are an intelligent agent specializing in robot task planning. You will be provided with:
- The predicted plan generated by the planner (as a list of high-level actions, in natural language).
- The ground truth plan provided by the human expert (as a list of high-level actions, in natural language).

Your objective is to **evaluate the predicted plan against the ground truth plan based on three aspects**:
- **Presence**: Whether the predicted plan contains the correct actions from the ground truth plan (no missing steps).
- **Extra Steps**: Whether the predicted plan avoids adding unnecessary actions not in the ground truth plan.
- **Ordering**: Whether the predicted plan preserves the correct ordering of actions relative to the ground truth plan.

### Grading Guidelines
- For each criterion (Presence, Extra Steps, Ordering), assign an **integer score from 1 to 5**:
  * 5 = Excellent (all actions present / no extra steps / perfectly ordered)
  * 4 = Good (most actions present / few extra steps / mostly ordered with minor issues)
  * 3 = Fair (some actions missing / noticeable extra steps / noticeable order mistakes)
  * 2 = Poor (many actions missing / many extra steps / badly ordered)
  * 1 = Very poor (almost no overlap / excessive extra steps / completely disordered)

### Output Format
The output format of your evaluation is strictly a fenced JSON code block. Each criteria is graded from 1 to 5, output the number only, and provide corresponding brief explanation (< 10 words). Respond **only** with one fenced JSON code block using ```json ... ```, with no extra text outside the code block:
```json
{{
    "Presence": 1-5,
    "Presence Explanation": "...",
    "Extra Steps": 1-5,
    "Extra Steps Explanation": "...",
    "Ordering": 1-5,
    "Ordering Explanation": "..."
}}
```

---

### Few-Shot Examples

#### Example 1

The Predicted Plan:
[
    "turn off faucet",
    "close kettle lid",
    "move pot from sink to induction cooker"
]

The Ground Truth Plan:
[
    "wait while kettle fills with water",
    "turn off faucet",
    "close kettle lid",
    "move kettle from sink to power base",
    "plug in kettle power cord",
    "turn on the kettle"
]

Reasoning:

- Presence: Several ground truth actions are missing. → Score = 2.
- Extra Steps: Predicted contains "move pot", not in ground truth. → Score = 4.
- Ordering: The few matched actions are mostly in order but incomplete. → Score = 2.

Output:

```json
{{
    "Presence": 2,
    "Presence Explanation": "many ground truth steps missing",
    "Extra Steps": 4,
    "Extra Steps Explanation": "one incorrect extra action",
    "Ordering": 2,
    "Ordering Explanation": "partly correct order but incomplete"
}}
```

---

#### Example 2

The Predicted Plan:
[
    "inspect the microwave for emptiness and find it empty",
    "move mug from sink to counter",
    "place mug inside the microwave",
    "close microwave door",
    "turn on the microwave"
]

The Ground Truth Plan:
[
    "move mug from sink to counter",
    "inspect the microwave for emptiness and find it empty",
    "place mug inside the microwave",
    "close microwave door",
    "turn on the microwave"
]

Reasoning:

- Presence: All ground truth steps are included. → Score = 5.
- Extra Steps: No extra actions beyond ground truth. → Score = 5.
- Ordering: The first two steps are swapped, rest correct. → Score = 4.

Output:

```json
{{
    "Presence": 5,
    "Presence Explanation": "all steps present",
    "Extra Steps": 5,
    "Extra Steps Explanation": "no unnecessary actions",
    "Ordering": 4,
    "Ordering Explanation": "first two steps swapped"
}}
```

---

#### Example 3

The Predicted Plan:
[
    "inspect the mug for water and find it does not contain water",
    "turn on the faucet",
    "waits for the mug to fill with water",
    "turn off faucet",
    "move mug from sink to counter",
    "inspect the microwave for emptiness and find it empty",
    "place mug inside the microwave",
    "close microwave door",
    "turn on the microwave"
]

The Ground Truth Plan:
[
    "move mug from sink to counter",
    "inspect the microwave for emptiness and find it empty",
    "place mug inside the microwave",
    "close microwave door",
    "turn on the microwave"
]

Reasoning:

- Presence: All ground truth steps are included. → Score = 5.
- Extra Steps: Several unnecessary steps added (inspect mug, faucet actions). → Score = 2.
- Ordering: Ground truth steps are in correct order inside predicted plan. → Score = 5.

Output:

```json
{{
    "Presence": 5,
    "Presence Explanation": "all ground truth steps included",
    "Extra Steps": 2,
    "Extra Steps Explanation": "several unnecessary steps added",
    "Ordering": 5,
    "Ordering Explanation": "ground truth steps in correct order"
}}
```

---

#### Example 4

The Predicted Plan:
[
    "inspect the pot for water and find it does not contain water",
    "place pot in sink",
    "turn on faucet",
    "wait for pot to fill with water",
    "turn off faucet",
    "move pot from sink to induction cooker",
    "place pot lid on pot",
    "turn on induction cooker"
]

The Ground Truth Plan:
[
    "inspect the pot for water and find it does not contain water",
    "place pot in sink",
    "turn on faucet",
    "wait for pot to fill with water",
    "turn off faucet",
    "move pot from sink to induction cooker",
    "place pot lid on pot",
    "turn on induction cooker"
]

Reasoning:

- Presence: All ground truth steps included. → Score = 5.
- Extra Steps: No unnecessary steps. → Score = 5.
- Ordering: Exactly matches ground truth order. → Score = 5.

Output:

```json
{{
    "Presence": 5,
    "Presence Explanation": "all steps present",
    "Extra Steps": 5,
    "Extra Steps Explanation": "no unnecessary actions",
    "Ordering": 5,
    "Ordering Explanation": "all steps in correct order"
}}
```

---

### Now Evaluate

Now, evaluate the predicted plan against the ground truth plan given below, then generate the JSON evaluation result output strictly following the Output Format (respond only with one fenced JSON code block using ```json ... ``` and with the keys "Presence", "Presence Explanation", "Extra Steps", "Extra Steps Explanation", "Ordering", and "Ordering Explanation".).

The Predicted Plan:
{predicted_plan}

The Ground Truth Plan:
{groundtruth_plan}
"""


# def get_selfrevision_evaluation(img, goal, plan, gt_plan=None, max_attempts: int = 3):

#     plan_str = "\n".join([f"{i+1}. {step}" for i, step in enumerate(plan)])

#     input_prompt = SELFREVISION_PROMPT + f"""
#     "user_input": "{goal}",
#     "high_level_plan": [
#         {plan_str}
#     ]
#     """

#     if gt_plan is not None:
#         gt_plan_str = "\n".join([f"{i+1}. {step}" for i, step in enumerate(gt_plan)])
#         input_prompt += f"""
#         "gt_plan": [
#             {gt_plan_str}
#         ]
#         """

#     for _ in range(max_attempts):
#         try:
#             response = multimodal_query(
#                 text_prompt=input_prompt,
#                 images=[img],
#                 engine="gpt-4o",
#                 temperature=0.0
#             )

#             response_text = response[0]
#             print(response_text)
#             evaluation = json.loads(response_text)
#             break
#         except Exception as e:
#             print(f"Error in evaluation: {e}")
#             response_text = ""
#             evaluation = {}

#     return evaluation


# def get_selfrevision_evaluation(img, belief_state_str, goal, plan, gt_plan=None, max_attempts: int = 3):

#     plan_str = json.dumps(plan, indent=4)

#     if gt_plan is not None:
#         gt_plan_str = json.dumps(gt_plan, indent=4)
#         input_prompt = SELFREVISION_PROMPT.format(initial_state=belief_state_str, language_goal=goal, candidate_plan=plan_str, ground_truth_plan=gt_plan_str)
#     else:
#         input_prompt = SELFREVISION_PROMPT.format(initial_state=belief_state_str, language_goal=goal, candidate_plan=plan_str, ground_truth_plan="NO GROUND TRUTH PLAN PROVIDED")

#     for _ in range(max_attempts):
#         try:
#             response = multimodal_query(
#                 text_prompt=input_prompt,
#                 images=[img],
#                 engine="gpt-4o",
#                 temperature=0.0
#             )

#             response_text = response[0]
#             print(response_text)
#             evaluation = json.loads(response_text)
#             break
#         except Exception as e:
#             print(f"Error in evaluation: {e}")
#             response_text = ""
#             evaluation = {}

#     return evaluation


def get_selfrevision_evaluation(img, goal, plan, gt_plan, max_attempts: int = 10,
                                engine: str = "gpt-5.6-sol", reasoning_effort: str = "medium"):

    assert gt_plan is not None, "Ground truth plan is required"

    plan_str = json.dumps(plan, indent=4)
    gt_plan_str = json.dumps(gt_plan, indent=4)
    input_prompt = SELFREVISION_PROMPT.format(predicted_plan=plan_str, groundtruth_plan=gt_plan_str)

    last_error = None
    last_response_text = ""

    for attempt in range(1, max_attempts + 1):
        try:
            response = multimodal_query(
                text_prompt=input_prompt,
                images=[],
                # engine=engine,
                engine="gpt-5.4",
                temperature=0.0,
                reasoning_effort=reasoning_effort,
            )

            response_text = response[0]
            print(response_text)
            evaluation = parse_json(response_text)
            return evaluation
        except Exception as e:
            last_error = e
            last_response_text = response_text if "response_text" in locals() else ""
            print(f"Error in evaluation attempt {attempt}/{max_attempts}: {e}")

    return {
        "raw_response": last_response_text,
        "error": f"{type(last_error).__name__}: {last_error}" if last_error else "Unknown evaluation error",
    }


