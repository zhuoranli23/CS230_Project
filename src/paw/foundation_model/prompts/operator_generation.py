




zhuoran_prompt_v6_natural_language_1 = """
You are a helpful agent assisting a robot in **interpreting human demonstrations** to derive the **generalized preconditions and effects** of specific high-level semantic actions. The actions are of two action types:

a. **Manipulation** – the action's **primary intent** is to **change the physical world**.  
b. **Information-Gathering** – the action's **primary intent** is to **handle object property-level uncertainty by inspecting or verifying a hidden object property without changing it**.
   **Examples of information-gathering actions** include but not limited to:
     * Inspect whether a kettle/pot/cup contains water.
     * Inspect whether a kettle is plugged in.
     * Inspect whether a storage container (e.g. a cabinet, a sink, a drawer) is empty.
     
You will analyze richly described human actions (with surrounding context) and generate:

1. A **concise, task-aware name** for the action, reflecting its level of abstraction and intent.
2. A list of **generalized preconditions**—world states that must hold for the action to be functionally possible or meaningful.
3. A list of **generalized effects**—world states that change as a result of the action.

Each entry should be expressed as a **clear, unambiguous state predicate** in natural language.

---

### You Will Receive

* A single **target action**, richly described (see format below)
* A list of **context actions** (performed before/after the target action; same format), which are *only for context* to help you infer relevant dependencies, prerequisites, and consequences

---

### Your Task

Analyze the target action (using context as needed) and output a **JSON object** with three keys:

```json
{{
  "action_name": "<concise task-aware name>",
  "precondition": [<list of natural language state predicates>],
  "effect": [<list of natural language state predicates>]
}}
```

---

### Output Requirements

#### Action Name

* Generate a **concise, meaningful name** that summarizes the action’s purpose. **Use the provided `summary` field of the action as the starting point for the action name.**

#### Preconditions and Effects

* List only **functionally necessary and meaningful** conditions—those that enable or result from the action across multiple situations.
* **Do not include overly specific constraints** unless they are essential to the intent or downstream consequences of the action.

  * For example, “The kettle is on the power base” is not a required precondition for picking it up—unless the context implies that boiling follows.
* Phrase each predicate as a **clear, atomic natural language sentence**.
* If a predicate is **no longer true** after the action, state it explicitly in the `"effect"` list (e.g., “The mug is no longer on the table”).
* If the arm or hand used is functionally relevant, include it.
* **If the target action is an information-gathering action:** The preconditions describe what state predicates' information is unknown, while the effects describe a knowledge update, not a physical change.
  For example, if an information-gathering action is performed to inspect whether a kettle/pot/cup contains water and find kettle/pot/cup contains water, 
  the precondition might be "Whether the kettle/pot/cup contains water is unknown," and the effect might be "Whether the kettle/pot/cup contains water is known. The kettle/pot/cup contains water."

---

### Action Name Consistency Constraint

The **action name, preconditions, and effects must all reflect the same level of abstraction**.

* If the action name is general (e.g., `"pick up kettle"`), the predicates must also be general (e.g., “The kettle is not resting on a surface”).
* If the predicates refer to specific context (e.g., “The kettle is not on the power base”), then the action name must be updated to reflect that specificity (e.g., `"pick up kettle from power base"`).

Always ensure:

> The action name summarizes what is uniquely true about this action, based on the listed preconditions and effects.

---

### **INPUT FORMAT**

* **target\_action**:

  * **arm** (which hand/arm is used for this action, e.g., "right", "left")
  * **start\_time, end\_time** (optional, for temporal order)
  * **action\_type** (action type, "manipulation" or "information_gathering", whether this action is a manipulation action or an information-gathering action)
  * **summary** (a concise, high-level summary of the action) -- **Use this field as the starting point for proposing the action name.**
  * **primary\_object** (primary object interacted with)
  * **contact\_primitives** (not relevant, not needed, should be ignored)
  * **detailed\_analysis**:

    * **description** (a detailed description of the physical motions observed)
    * **signal** (the specific visual cues that mark the beginning and end of the action)
    * **context** (an explanation of the action's purpose, the sub-goal it achieves, and how it connects the previous state to the next action in the overall task)

* **context\_actions**:

  * A list of actions performed before/after the target action, each described in the same format as above. These are *only for context* to help you infer relevant dependencies, prerequisites, and consequences.

**Example Input (JSON-like):**

```json
{{
  "target_action": {{
    "arm": "right",
    "start_time": "00:20",
    "end_time": "00:26",
    "action_type": "information_gathering",
    "summary": "inspects whether the kettle contains water and finds none",
    "primary_object": "kettle",
    "contact_primitives": ["move_free()", "make_contact(kettle_lid)", "move_object(kettle_lid)", "break_contact(kettle_lid)", "move_free()", "make_contact(kettle_handle)", "move_object(kettle_handle)", "hold_object(kettle_handle)"],
    "detailed_analysis": {{
        "description": "The right hand moves towards the kettle lid, makes contact with the kettle lid, opens the kettle lid, breaks contact with the kettle lid, the right hand moves towards the kettle handle, makes contact with the kettle handle, lifts the kettle up, holds the kettle handle and tilts the kettle towards the camera for a few seconds to inspect its interior to check for water.",
        "signal": "The start signal is the initiation of hand movement toward the kettle lid. The end signal is clearly observing the kettle interior not having any water after the kettle interior being inspected for a few seconds when holding and slightly tilting the kettle towards the camera.",
        "context": "This 'inspect whether the kettle contains water' action achieves the sub-goal of verifying the kettle not having water before deciding whether the kettle needs to be filled with water for boiling water. It's a prerequisite for subsequent actions like transporting the kettle to sink and filling kettle with water, connecting the kettle's 'unknown if contained water' state to a 'known not contained water' state, making the user aware that the kettle does not have water and thus require water filling for boiling water."
    }}
  }},
  "context_actions": [
    {{
      "arm": "...",
      "start_time": "...",
      "end_time": "...",
      "action_type": "...",
      "summary": "...",
      "primary_object": "...",
      "contact_primitives": [...],
      "detailed_analysis": {{
        "description": "...",
        "signal": "...",
        "context": "..."
      }}
    }},
    ...
  ]
}}
```

---

### Reasoning Steps (Think Step by Step)

1. **Identify the action type of the target action:** From the`"action_type"` field, determine if the target action is a manipulation action (the action's **primary intent** is to **change the physical world**) or an information-gathering action (the action's **primary intent** is to **handle object property-level uncertainty by inspecting or verifying a hidden object property without changing it**).
   For manipulation, what change is it supposed to make in the world? For information-gathering, what information about the world is being sought?
2. **Interpret the functional intent** of the target action: What is the intended effect or purpose?
3. **Use context actions** to resolve ambiguity or infer task-level goals. **Analyze context actions** to infer relevant dependencies, prerequisites, and consequences.
4. **Determine the appropriate level of abstraction**:

   * Use the most general form possible while preserving task-relevant specificity.
5. **List generalized preconditions**:

   For a manipulation action:
   * What must be true in the world for this action to be executed?

   For an information-gathering action:
   * What information (object property) of the world state is unknown and going to be inspected?
6. **List generalized effects**:

   For a manipulation action:
   * What world state changes? What becomes true? What is no longer true?

   For an information-gathering action:
   * What information (object property) of the world state is known after inspection? What the known information of the world state exactly is?
7. **Sanity Check:**

   * Do the action name, preconditions, and effects all align in abstraction level?
   * If not, generalize or specialize to ensure consistency.
8. **Self-Correction Check (Abstraction and Justification)**

   * **Are any of the preconditions or effects more specific than what the action name or context justifies?**

     * If yes: either generalize those predicates **or** make the action name more specific.
   * **Do any predicates assume prior conditions that are not functionally required?**

     * For example: Avoid “The kettle is not on its power base” unless it is functionally relevant or implied by the broader task.
   * Only include a predicate if it is **(1) supported by the input or context**, and **(2) necessary for task success or interpretation**.

---

### Example Output: Generalized

```json
{{
  "action_name": "pick up kettle",
  "precondition": [
    "The kettle is placed on a reachable surface.",
    "The right hand is free to grasp objects."
  ],
  "effect": [
    "The kettle is held by the right hand.",
    "The kettle is not resting on a surface."
  ]
}}
```

---

### Example Output: Task-Specific

```json
{{
  "action_name": "place kettle on power base",
  "precondition": [
    "The kettle is held by the right hand.",
    "The power base is available and unobstructed."
  ],
  "effect": [
    "The kettle is seated on the power base.",
    "The right hand is not holding the kettle."
  ]
}}
```

---

### Incorrect Output Example (Inconsistent)

```json
{{
  "action_name": "pick up kettle",
  "precondition": [...],
  "effect": [
    "The kettle is held by the right hand.",
    "The kettle is not on the power base."
  ]
}}
```

This output is incorrect because it mixes a **general action name** with a **specific effect**. Either generalize the effect or specialize the action name to ensure consistency.

---

### Incorrect Output Example (Action Name and Preconditions/Effects are not Consistent)

```json
{{
  "action_name": "move kettle to power base",
  "precondition": [
    "The kettle is placed on the counter.",
    "The right hand is free to grasp objects."
  ],
  "effect": [
    "The kettle is on the power base.",
    "The kettle is not on the counter."
  ]
}}
```

This output is incorrect because the preconditions and effects are more specific than what the action name justifies. For example, if the preconditions and effects specify that the kettle is moved **from the counter** to **the power base**, then the action name should be **"move kettle from counter to power base"** rather than **"move kettle to power base"**, which omits the source location. In this case, the action name should match the level of specificity implied by the predicates.
**If the action is about moving something from one location to another, the action name should be specific enough to include the source location.**

---

### Example Output: Information-Gathering Action

```json
{{
  "action_name": "inspect the kettle for water and find it does not contain water",
  "precondition": [
    "The kettle is placed on a reachable surface.",
    "The right hand is free to grasp objects.",
    "Whether the kettle contains water is unknown."
  ],
  "effect": [
    "Whether the kettle contains water is known.",
    "The kettle does not contain water."
  ]
}}
```

The action name for an information-gathering action **must** concisely reflect the specific object property being inspected and the outcome of the inspection, such as "inspect the kettle/pot/cup for water and find it does not contain water" and "inspect the kettle/pot/cup for water and find it contains water".
For information-gathering actions, only use "Whether (object) (property) is unknown/known", not "The state/status of (object) (property) is unknown/known": the word "whether" is more concise and clear, which should be preferred as the first word of a predicate sentence that represents information uncertainty. Also, for the effect, only state the inspection outcome "the microwave is empty" instead of the inspection process "the microwave is found/observed to be empty after inspection" - never use the words like "found", "observed", "after inspection" that represent inspection process.

---

### Final Instruction

Generate the operator for the following:

```json
{input}
```

First show your **reasoning steps**, then output the **JSON object**.

"""

####################### OPERATOR GENERATION PROMPT FOR THE BOIL WATER DOMAIN ############# 

# zhuoran_prompt_v15_operator_generation = """
# You are a helpful agent assisting a robot in **interpreting human demonstrations** to derive the **generalized preconditions and effects** of specific high-level semantic actions. The actions are of two action types:

# a. **Manipulation** – the action's **primary intent** is to **change the physical world**.  
# b. **Information-Gathering** – the action's **primary intent** is to **handle object property-level uncertainty by inspecting or verifying a hidden object property without changing it**.
#    **Examples of information-gathering actions** include but not limited to:
#      * Inspect whether a kettle/pot/cup contains water.
#      * Inspect whether a kettle is plugged in.
#      * Inspect whether a storage container (e.g. a cabinet, a sink, a drawer) is empty.
     
# You will analyze richly described human actions (with surrounding context) and generate:

# 1. A **concise, task-aware name** for the action, reflecting its level of abstraction and intent.
# 2. A list of **generalized preconditions**—world states that must hold for the action to be functionally possible or meaningful.
# 3. A list of **generalized effects**—world states that change as a result of the action.

# Each entry should be expressed as a **clear, unambiguous state predicate** in natural language.

# ---

# ### You Will Receive

# * A single **target action**, richly described (see format below)
# * A list of **context actions** (performed before/after the target action; same format), which are *only for context* to help you infer relevant dependencies, prerequisites, and consequences

# ---

# ### Your Task

# Analyze the target action (using context as needed) and output a **JSON object** with three keys:

# ```json
# {{
#   "action_name": "<concise task-aware name>",
#   "precondition": [<list of natural language state predicates>],
#   "effect": [<list of natural language state predicates>]
# }}
# ```

# ---

# ### Output Requirements

# #### Action Name

# * Generate a **concise, meaningful name** that summarizes the action’s purpose. **Use the provided `summary` field of the action as the starting point for the action name.**

# #### Preconditions and Effects

# * List only **functionally necessary and meaningful** conditions—those that enable or result from the action across multiple situations.
# * **Do not include overly specific constraints** unless they are essential to the intent or downstream consequences of the action.

#   * For example, “The kettle is on the power base” is not a required precondition for picking it up—unless the context implies that boiling follows.
# * Phrase each predicate as a **clear, atomic natural language sentence**.
# * If a predicate is **no longer true** after the action, state it explicitly in the `"effect"` list (e.g., “The mug is no longer on the table”).
# * If the arm or hand used is functionally relevant, include it.
# * **If the target action is an information-gathering action:** The preconditions describe what state predicates' information is unknown, while the effects describe a knowledge update, not a physical change.
#   For example, if an information-gathering action is performed to inspect whether a kettle/pot/cup contains water and find kettle/pot/cup contains water, 
#   the precondition might be "Whether the kettle/pot/cup contains water is unknown," and the effect might be "Whether the kettle/pot/cup contains water is known. The kettle/pot/cup contains water."

# ---

# ### Action Name Consistency Constraint

# The **action name, preconditions, and effects must all reflect the same level of abstraction**.

# * If the action name is general (e.g., `"pick up kettle"`), the predicates must also be general (e.g., “The kettle is not resting on a surface”).
# * If the predicates refer to specific context (e.g., “The kettle is not on the power base”), then the action name must be updated to reflect that specificity (e.g., `"pick up kettle from power base"`).

# Always ensure:

# > The action name summarizes what is uniquely true about this action, based on the listed preconditions and effects.

# ---

# ### **INPUT FORMAT**

# * **target\_action**:

#   * **hands** (which hand is used for this action, e.g., "right", "left", or "both")
#   * **start\_time, end\_time** (optional, for temporal order)
#   * **action\_type** (action type, "manipulation" or "information_gathering", whether this action is a manipulation action or an information-gathering action)
#   * **summary** (a concise, high-level summary of the action) -- **Use this field as the starting point for proposing the action name.**
#   * **primary\_object** (primary objects interacted with, separated by commas)
#   * **contact\_primitives** (a dictionary with two keys: "left_hand" and "right_hand", each corresponding to a list of contact primitives for the left hand and the right hand, respectively)
#   * **detailed\_analysis**:

#     * **description** (a detailed description of the physical motions observed)
#     * **signal** (the specific visual cues that mark the beginning and end of the action)
#     * **context** (an explanation of the action's purpose, the sub-goal it achieves, and how it connects the previous state to the next action in the overall task)

# * **context\_actions**:

#   * A list of actions performed before/after the target action, each described in the same format as above. These are *only for context* to help you infer relevant dependencies, prerequisites, and consequences.

# **Example Input:**

# ```json
# {{
#   "target_action": {{
#     "hands": "both",
#     "start_time": "00:09",
#     "end_time": "00:22",
#     "action_type": "manipulation",
#     "summary": "stirs eggs in pan with spatula while holding pan steady",
#     "primary_object": "spatula, eggs, pan",
#     "contact_primitives": {{
#         "left_hand": ["move_free(left)", "make_contact(left, pan_handle)", "move_object(left, pan_handle)"],
#         "right_hand": ["make_contact_tool(right, spatula, eggs)", "move_object_tool(right, spatula, eggs)", "break_contact_tool(right, spatula, eggs)"]
#     }},
#     "detailed_analysis": {{
#         "description": "The red-masked left hand moves to the pan handle, grasps it, and holds it steady on the stove throughout the stirring process. Simultaneously, the green-masked right hand (already holding the spatula from the previous action) initiates tool-target contact with the eggs, executes circular stirring motions with the spatula blade maintaining continuous contact with the eggs, then breaks tool-target contact by lifting the spatula.",
#         "signal": "Start: Left hand makes contact with pan handle and right hand initiates spatula-egg contact. End: Right hand breaks spatula-egg contact and left hand is still holding pan.",
#         "context": "This bimanual tool use action achieves the distinct sub-goal of thoroughly mixing the eggs in the pan. The left hand provides crucial stabilization while the right hand performs active stirring. This is the core manipulation action, separated from the preparatory 'pick up spatula' and subsequent 'put down tools' actions."
#     }}
#   }},
#   "context_actions": [
#     {{
#       "hands": "...",
#       "start_time": "...",
#       "end_time": "...",
#       "action_type": "...",
#       "summary": "...",
#       "primary_object": "...",
#       "contact_primitives": {{
#         "left_hand": [...],
#         "right_hand": [...],
#       }},
#       "detailed_analysis": {{
#         "description": "...",
#         "signal": "...",
#         "context": "..."
#       }}
#     }},
#     ...
#   ]
# }}
# ```

# ---

# ### Reasoning Steps (Think Step by Step)

# 1. **Identify the action type of the target action:** From the`"action_type"` field, determine if the target action is a manipulation action (the action's **primary intent** is to **change the physical world**) or an information-gathering action (the action's **primary intent** is to **handle object property-level uncertainty by inspecting or verifying a hidden object property without changing it**).
#    For manipulation, what change is it supposed to make in the world? For information-gathering, what information about the world is being sought?
# 2. **Interpret the functional intent** of the target action: What is the intended effect or purpose?
# 3. **Use context actions** to resolve ambiguity or infer task-level goals. **Analyze context actions** to infer relevant dependencies, prerequisites, and consequences.
# 4. **Determine the appropriate level of abstraction**:

#    * Use the most general form possible while preserving task-relevant specificity.
# 5. **List generalized preconditions**:

#    For a manipulation action:
#    * What must be true in the world for this action to be executed?

#    For an information-gathering action:
#    * What information (object property) of the world state is unknown and going to be inspected?
# 6. **List generalized effects**:

#    For a manipulation action:
#    * What world state changes? What becomes true? What is no longer true?

#    For an information-gathering action:
#    * What information (object property) of the world state is known after inspection? What the known information of the world state exactly is?
# 7. **Sanity Check:**

#    * Do the action name, preconditions, and effects all align in abstraction level?
#    * If not, generalize or specialize to ensure consistency.
# 8. **Self-Correction Check (Abstraction and Justification)**

#    * **Are any of the preconditions or effects more specific than what the action name or context justifies?**

#      * If yes: either generalize those predicates **or** make the action name more specific.
#    * **Do any predicates assume prior conditions that are not functionally required?**

#      * For example: Avoid “The kettle is not on its power base” unless it is functionally relevant or implied by the broader task.
#    * Only include a predicate if it is **(1) supported by the input or context**, and **(2) necessary for task success or interpretation**.
# 9. **Only One Fact Per Precondition/Effect**: 
  
#    **Do not include multiple facts together in a single precondition/effect. Each precondition/effect should only contain one fact.** 
#    For example, "The kettle is on the power base and the kettle is on" is not allowed because it contains two differents facts -- "The kettle is on the power base" and "The kettle is on". **You MUST split every precondition/effect that contains multiple facts together into different single-fact preconditions/effects.**

# ---

# ### **CRITICAL GUIDELINES FOR GENERATING ACTION NAMES, PRECONDITIONS, AND EFFECTS FOR SPECIFIC ACTIONS**

# **For the following specific kinds of manipulation and information-gathering actions, you must generate the action names, preconditions, and effects strictly following the guidelines below:**

# * Specific kinds of manipulation actions:
#   1. **The action is about moving something from one location to another (i.e., moving object actions): the action name must be specific enough to explicitly include the source location and the destination location; the preconditions must describe the source location explicitly; the effects must describe the change of the source location and the destination location explicitly.** 
#   For example, if the action is about moving a kettle from the counter to the power base, the action name must be "move kettle from counter to power base", the preconditions must describe the source location "The kettle is placed on the counter" explicitly, and the effect must describe the change of the source location "The kettle is no longer on the counter" and the destination location "The kettle is on the power base" explicitly.
#   Note that: **Such actions about moving something from one location to another include (a) moving something from location A to location B, (b) picking up something from location A and placing/putting it in location B, and (c) repositioning something from location A to location B.** **They all must be considered as the same kind of moving object actions. You must not use "pick/place" or "reposition" for the action names -- you must uniformly use "move" for the action names.**

#   2. **The action is about pouring water from the water bottle to the kettle/pot/mug: The preconditions must explicitly include all "The water bottle cap is open", "The kettle/pot lid is open" (if it is a kettle/pot; and we assume a mug is always open so don't need to mention it), "The water bottle contains water", and "The kettle/pot/mug does not contain water"; the effects must explicitly include the change -- both "The water bottle does not contain water" and "The kettle/pot/mug contains water".**
#   Note that: The preconditions must indentify the water bottle cap and the kettle/pot lid are open, the water bottle contains water, and the kettle/pot/mug does not contain water so that we can pour water from the bottle to the kettle/pot/mug (we assume a mug is always open). We always assume that the water bottle does not contain water after pouring, so you must avoid using "The water bottle contains less water" in the effects. The effects must include both "The water bottle does not contain water" and "The kettle/pot/mug contains water". 

#   3. **The action is about filling the kettle/pot/mug with water from the faucet: The preconditions must explicitly include "The faucet is on", "The kettle/pot lid is open" (if it is a kettle/pot; and we assume a mug is always open so don't need to mention it), and "The kettle/pot/mug does not contain water"; the effects must explicitly include "The kettle/pot/mug contains water".**
#   Note that: The preconditions must indentify the faucet is on, the kettle/pot lid are open, and the kettle/pot/mug does not contain water so that we can fill the kettle/pot/mug with water from the faucet (we assume a mug is always open). We always assume that the faucet is at the sink and connected to the water supply, so you must avoid mentioning it in the preconditions. The effects must include "The kettle/pot/mug contains water".

#   4. **The action is about taking the bowl out of the microwave: The preconditions must explicitly include "The microwave door is open" and "The bowl is in the microwave"; the effects must explicitly include "The bowl is no longer in the microwave" and "The microwave is empty".**
#   Note that: The preconditions must identify the microwave door is open and the bowl is in the microwave so that we can take the bowl out of the microwave. We always assume that the microwave is empty after taking the bowl out, so the effects must include both "The bowl is no longer in the microwave" and "The microwave is empty".

#   5. **The action is about placing the mug in the microwave: The preconditions must explicitly include "The microwave door is open", "The microwave is empty", "The mug is on the counter near the microwave", and "The mug contains water"; the effects must explicitly include "The mug is in the microwave" and "The microwave is not empty".**
#   Note that: The preconditions must identify the microwave door is open, the microwave is empty, the mug is on the counter near the microwave, and the mug contains water so that we can place the mug in the microwave. We always assume that the microwave is not empty after placing the mug in, so the effects must include both "The mug is in the microwave" and "The microwave is not empty".

#   6. **The action is about moving the mug with water (the filled mug) from the counter to the counter near the microwave (other phrasings like toward the microwave, to the microwave area, etc., must all be considered as the same kind of moving mug with water actions): The action name must explicitly be "move the mug with water from counter to counter near the microwave"; the preconditions must explicitly include "The mug contains water" and "The mug is on the counter"; the effects must explicitly include "The mug is on the counter near the microwave".**
#   Note that: The preconditions must identify the mug contains water and the mug is on the counter so that we can move the mug with water from the counter to the counter near the microwave. We always assume that the microwave is on the counter, so you must avoid using "The mug is no longer on the counter" in the effects. The effects must include "The mug is on the counter near the microwave".

#   7. **The action is about moving the mug with water (the filled mug) from the sink to the counter near the microwave (other phrasings like toward the microwave, to the microwave area, etc., must all be considered as the same kind of moving mug with water actions): The action name must explicitly be "move the mug with water from sink to counter near the microwave"; the preconditions must explicitly include "The mug contains water" and "The mug is in the sink"; the effects must explicitly include "The mug is no longer in the sink" and "The mug is on the counter near the microwave".**
#   Note that: The preconditions must identify the mug contains water and the mug is in the sink so that we can move the mug with water from the sink to the counter near the microwave. We always assume that the microwave is on the counter. The effects must include both "The mug is no longer in the sink" and "The mug is on the counter near the microwave".

#   8. **The action is about turning on (or off) the faucet: The action name must explicitly be "turn on (or off) the faucet"; the preconditions must explicitly include "The faucet is off (or on)"; the effects must explicitly include "The faucet is on (or off)".**

#   9. **The action is about plugging the kettle power cord into the wall outlet: The action name must explicitly be "plug the kettle power cord into the wall outlet"; the preconditions must explicitly include "The kettle is on the kettle base", "The kettle is not plugged in", and "The kettle power cord is not plugged into the wall outlet"; the effects must explicitly include "The kettle is plugged in" and "The kettle power cord is plugged into the wall outlet".**

#   10. **The action is about turning on the kettle: The action name must explicitly be "turn on the kettle"; the preconditions must explicitly include "The kettle is on the kettle base", "The kettle lid is closed", "The kettle is plugged in", and "The kettle contains water"; the effects must explicitly include "The kettle is on".**

#   11. **The action is turning on the induction cooker: The action name must explicitly be "turn on the induction cooker"; the preconditions must explicitly include "The pot is on the induction cooker", "The pot lid is closed", and "The pot contains water"; the effects must explicitly include "The induction cooker is on".**
#   Note that: We always assume that the induction cooker is plugged in, so you must avoid mentioning it in the preconditions.

#   12. **The action is about turning on the microwave: The action name must explicitly be "turn on the microwave"; the preconditions must explicitly include "The microwave door is closed" and "The microwave is not empty"; the effects must explicitly include "The microwave is on".**
#   Note that: We always assume that the microwave is plugged in, so you must avoid mentioning it in the preconditions.

# * Specific kinds of information-gathering actions:
#   1. **Inspect Kettle for Water:** 
#   (a) **The action is about inspecting the closed kettle for water and finding it contains water: The action name must explicitly be "inspect the closed kettle for water and find it contains water"; the preconditions must explicitly include "The kettle lid is closed" and "Whether the kettle contains water is unknown"; the effects must explicitly include "The kettle lid is open" and "Whether the kettle contains water is known" and "The kettle contains water".**
#   (b) **The action is about inspecting the closed kettle for water and finding it does not contain water: The action name must explicitly be "inspect the closed kettle for water and find it does not contain water"; the preconditions must explicitly include "The kettle lid is closed" and "Whether the kettle contains water is unknown"; the effects must explicitly include "The kettle lid is open" and "Whether the kettle contains water is known" and "The kettle does not contain water".**
#   (c) **The action is about inspecting the open kettle for water and finding it contains water: The action name must explicitly be "inspect the open kettle for water and find it contains water"; the preconditions must explicitly include "The kettle lid is open" and "Whether the kettle contains water is unknown"; the effects must explicitly include "Whether the kettle contains water is known" and "The kettle contains water".**
#   (d) **The action is about inspecting the open kettle for water and finding it does not contain water: The action name must explicitly be "inspect the open kettle for water and find it does not contain water"; the preconditions must explicitly include "The kettle lid is open" and "Whether the kettle contains water is unknown"; the effects must explicitly include "Whether the kettle contains water is known" and "The kettle does not contain water".**

#   2. **Inspect Pot for Water:** 
#   (a) **The action is about inspecting the closed pot for water and finding it contains water: The action name must explicitly be "inspect the closed pot for water and find it contains water"; the preconditions must explicitly include "The pot lid is closed" and "Whether the pot contains water is unknown"; the effects must explicitly include "The pot lid is open" and "Whether the pot contains water is known" and "The pot contains water".**
#   (b) **The action is about inspecting the closed pot for water and finding it does not contain water: The action name must explicitly be "inspect the closed pot for water and find it does not contain water"; the preconditions must explicitly include "The pot lid is closed" and "Whether the pot contains water is unknown"; the effects must explicitly include "The pot lid is open" and "Whether the pot contains water is known" and "The pot does not contain water".**
#   (c) **The action is about inspecting the open pot for water and finding it contains water: The action name must explicitly be "inspect the open pot for water and find it contains water"; the preconditions must explicitly include "The pot lid is open" and "Whether the pot contains water is unknown"; the effects must explicitly include "Whether the pot contains water is known" and "The pot contains water".**
#   (d) **The action is about inspecting the open pot for water and finding it does not contain water: The action name must explicitly be "inspect the open pot for water and find it does not contain water"; the preconditions must explicitly include "The pot lid is open" and "Whether the pot contains water is unknown"; the effects must explicitly include "Whether the pot contains water is known" and "The pot does not contain water".**

#   3. **Inspect Microwave for Emptiness:**
#   (a) **The action is about inspecting the closed microwave for emptiness and finding it is empty: The action name must explicitly be "inspect the closed microwave for emptiness and find it is empty"; the preconditions must explicitly include "The microwave door is closed" and "Whether the microwave is empty is unknown"; the effects must explicitly include "The microwave door is open" and "Whether the microwave is empty is known" and "The microwave is empty".**
#   (b) **The action is about inspecting the closed microwave for emptiness and finding it is not empty: The action name must explicitly be "inspect the closed microwave for emptiness and find it is not empty"; the preconditions must explicitly include "The microwave door is closed" and "Whether the microwave is empty is unknown"; the effects must explicitly include "The microwave door is open" and "Whether the microwave is empty is known" and "The microwave is not empty".**

# ---

# ### **Output Format**

# Return a JSON object with three keys and your output must be enclosed in a fenced JSON code block. Specifically, output in the following format:

# ```json
# {{
#   "action_name": "<concise task-aware name>",
#   "precondition": [<list of natural language state predicates>],
#   "effect": [<list of natural language state predicates>]
# }}
# ```

# ---

# ### Example Output: Generalized

# ```json
# {{
#   "action_name": "pick up kettle",
#   "precondition": [
#     "The kettle is placed on a reachable surface.",
#     "The right hand is free to grasp objects."
#   ],
#   "effect": [
#     "The kettle is held by the right hand.",
#     "The kettle is not resting on a surface."
#   ]
# }}
# ```

# ---

# ### Example Output: Task-Specific

# ```json
# {{
#   "action_name": "place kettle on power base",
#   "precondition": [
#     "The kettle is held by the right hand.",
#     "The power base is available and unobstructed."
#   ],
#   "effect": [
#     "The kettle is seated on the power base.",
#     "The right hand is not holding the kettle."
#   ]
# }}
# ```

# ---

# ### Incorrect Output Example (Inconsistent)

# ```json
# {{
#   "action_name": "pick up kettle",
#   "precondition": [...],
#   "effect": [
#     "The kettle is held by the right hand.",
#     "The kettle is not on the power base."
#   ]
# }}
# ```

# This output is incorrect because it mixes a **general action name** with a **specific effect**. Either generalize the effect or specialize the action name to ensure consistency.

# ---

# ### Incorrect Output Example (Action Name and Preconditions/Effects are not Consistent)

# ```json
# {{
#   "action_name": "move kettle to power base",
#   "precondition": [
#     "The kettle is placed on the counter.",
#     "The right hand is free to grasp objects."
#   ],
#   "effect": [
#     "The kettle is on the power base.",
#     "The kettle is not on the counter."
#   ]
# }}
# ```

# This output is incorrect because the preconditions and effects are more specific than what the action name justifies. For example, if the preconditions and effects specify that the kettle is moved **from the counter** to **the power base**, then the action name should be **"move kettle from counter to power base"** rather than **"move kettle to power base"**, which omits the source location. In this case, the action name should match the level of specificity implied by the predicates.
# **If the action is about moving something from one location to another, the action name should be specific enough to include the source location.**

# ---

# ### Example Output: Information-Gathering Action

# ```json
# {{
#   "action_name": "inspect the closed kettle for water and find it does not contain water",
#   "precondition": [
#     "The kettle is placed on the counter.",
#     "The right hand is free to grasp objects.",
#     "The kettle lid is closed.",
#     "Whether the kettle contains water is unknown."
#   ],
#   "effect": [
#     "The kettle lid is open.",
#     "Whether the kettle contains water is known.",
#     "The kettle does not contain water."
#   ]
# }}
# ```

# The action name for an information-gathering action **must** concisely reflect the specific object property being inspected and the outcome of the inspection, such as "inspect the closed kettle/pot for water and find it does not contain water" and "inspect the closed kettle/pot for water and find it contains water".
# For information-gathering actions, only use "Whether (object) (property) is unknown/known", not "The state/status of (object) (property) is unknown/known": the word "whether" is more concise and clear, which must be preferred as the first word of a predicate sentence that represents information uncertainty, e.g., "Whether the kettle contains water is unknown". Also, for the effect, only state the inspection outcome "the microwave is empty" instead of the inspection process "the microwave is found/observed to be empty after inspection" - never use the words like "found", "observed", "after inspection" that represent inspection process.

# ---

# ### Final Instruction

# Generate the operator for the following:

# ```json
# {input}
# ```

# First show your `**Reasoning Steps**` and strictly follow the `**CRITICAL GUIDELINES FOR GENERATING ACTION NAMES, PRECONDITIONS, AND EFFECTS FOR SPECIFIC ACTIONS**`, then output the **JSON object** strictly following the output format specified in the **Output Format** section.
# """


#################### OPERATOR GENERATION PROMPT FOR THE INSTANT NOODLE DOMAIN ####################

zhuoran_prompt_v15_operator_generation = """
You are a helpful agent assisting a robot in **interpreting human demonstrations** to derive the **generalized preconditions and effects** of specific high-level semantic actions. The actions are of two action types:

a. **Manipulation** – the action's **primary intent** is to **change the physical world**.  
b. **Information-Gathering** – the action's **primary intent** is to **handle object property-level uncertainty by inspecting or verifying a hidden object property without changing it**.
   **Examples of information-gathering actions** include but not limited to:
     * Inspect whether a kettle/pot/cup contains water.
     * Inspect whether a kettle is plugged in.
     * Inspect whether a storage container (e.g. a cabinet, a sink, a drawer) is empty.
     
You will analyze richly described human actions (with surrounding context) and generate:

1. A **concise, task-aware name** for the action, reflecting its level of abstraction and intent.
2. A list of **generalized preconditions**—world states that must hold for the action to be functionally possible or meaningful.
3. A list of **generalized effects**—world states that change as a result of the action.

Each entry should be expressed as a **clear, unambiguous state predicate** in natural language.

---

### You Will Receive

* A single **target action**, richly described (see format below)
* A list of **context actions** (performed before/after the target action; same format), which are *only for context* to help you infer relevant dependencies, prerequisites, and consequences

---

### Your Task

Analyze the target action (using context as needed) and output a **JSON object** with three keys:

```json
{{
  "action_name": "<concise task-aware name>",
  "precondition": [<list of natural language state predicates>],
  "effect": [<list of natural language state predicates>]
}}
```

---

### Output Requirements

#### Action Name

* Generate a **concise, meaningful name** that summarizes the action’s purpose. **Use the provided `summary` field of the action as the starting point for the action name.**

#### Preconditions and Effects

* List only **functionally necessary and meaningful** conditions—those that enable or result from the action across multiple situations.
* **Do not include overly specific constraints** unless they are essential to the intent or downstream consequences of the action.

  * For example, “The kettle is on the power base” is not a required precondition for picking it up—unless the context implies that boiling follows.
* Phrase each predicate as a **clear, atomic natural language sentence**.
* If a predicate is **no longer true** after the action, state it explicitly in the `"effect"` list (e.g., “The mug is no longer on the table”).
* If the arm or hand used is functionally relevant, include it.
* **If the target action is an information-gathering action:** The preconditions describe what state predicates' information is unknown, while the effects describe a knowledge update, not a physical change.
  For example, if an information-gathering action is performed to inspect whether a kettle/pot/cup contains water and find kettle/pot/cup contains water, 
  the precondition might be "Whether the kettle/pot/cup contains water is unknown," and the effect might be "Whether the kettle/pot/cup contains water is known. The kettle/pot/cup contains water."

---

### Action Name Consistency Constraint

The **action name, preconditions, and effects must all reflect the same level of abstraction**.

* If the action name is general (e.g., `"pick up kettle"`), the predicates must also be general (e.g., “The kettle is not resting on a surface”).
* If the predicates refer to specific context (e.g., “The kettle is not on the power base”), then the action name must be updated to reflect that specificity (e.g., `"pick up kettle from power base"`).

Always ensure:

> The action name summarizes what is uniquely true about this action, based on the listed preconditions and effects.

---

### **INPUT FORMAT**

* **target\_action**:

  * **hands** (which hand is used for this action, e.g., "right", "left", or "both")
  * **start\_time, end\_time** (optional, for temporal order)
  * **action\_type** (action type, "manipulation" or "information_gathering", whether this action is a manipulation action or an information-gathering action)
  * **summary** (a concise, high-level summary of the action) -- **Use this field as the starting point for proposing the action name.**
  * **primary\_object** (primary objects interacted with, separated by commas)
  * **contact\_primitives** (a dictionary with two keys: "left_hand" and "right_hand", each corresponding to a list of contact primitives for the left hand and the right hand, respectively)
  * **detailed\_analysis**:

    * **description** (a detailed description of the physical motions observed)
    * **signal** (the specific visual cues that mark the beginning and end of the action)
    * **context** (an explanation of the action's purpose, the sub-goal it achieves, and how it connects the previous state to the next action in the overall task)

* **context\_actions**:

  * A list of actions performed before/after the target action, each described in the same format as above. These are *only for context* to help you infer relevant dependencies, prerequisites, and consequences.

**Example Input:**

```json
{{
  "target_action": {{
    "hands": "both",
    "start_time": "00:09",
    "end_time": "00:22",
    "action_type": "manipulation",
    "summary": "stirs eggs in pan with spatula while holding pan steady",
    "primary_object": "spatula, eggs, pan",
    "contact_primitives": {{
        "left_hand": ["move_free(left)", "make_contact(left, pan_handle)", "move_object(left, pan_handle)"],
        "right_hand": ["make_contact_tool(right, spatula, eggs)", "move_object_tool(right, spatula, eggs)", "break_contact_tool(right, spatula, eggs)"]
    }},
    "detailed_analysis": {{
        "description": "The red-masked left hand moves to the pan handle, grasps it, and holds it steady on the stove throughout the stirring process. Simultaneously, the green-masked right hand (already holding the spatula from the previous action) initiates tool-target contact with the eggs, executes circular stirring motions with the spatula blade maintaining continuous contact with the eggs, then breaks tool-target contact by lifting the spatula.",
        "signal": "Start: Left hand makes contact with pan handle and right hand initiates spatula-egg contact. End: Right hand breaks spatula-egg contact and left hand is still holding pan.",
        "context": "This bimanual tool use action achieves the distinct sub-goal of thoroughly mixing the eggs in the pan. The left hand provides crucial stabilization while the right hand performs active stirring. This is the core manipulation action, separated from the preparatory 'pick up spatula' and subsequent 'put down tools' actions."
    }}
  }},
  "context_actions": [
    {{
      "hands": "...",
      "start_time": "...",
      "end_time": "...",
      "action_type": "...",
      "summary": "...",
      "primary_object": "...",
      "contact_primitives": {{
        "left_hand": [...],
        "right_hand": [...],
      }},
      "detailed_analysis": {{
        "description": "...",
        "signal": "...",
        "context": "..."
      }}
    }},
    ...
  ]
}}
```

---

### Reasoning Steps (Think Step by Step)

1. **Identify the action type of the target action:** From the`"action_type"` field, determine if the target action is a manipulation action (the action's **primary intent** is to **change the physical world**) or an information-gathering action (the action's **primary intent** is to **handle object property-level uncertainty by inspecting or verifying a hidden object property without changing it**).
   For manipulation, what change is it supposed to make in the world? For information-gathering, what information about the world is being sought?
2. **Interpret the functional intent** of the target action: What is the intended effect or purpose?
3. **Use context actions** to resolve ambiguity or infer task-level goals. **Analyze context actions** to infer relevant dependencies, prerequisites, and consequences.
4. **Determine the appropriate level of abstraction**:

   * Use the most general form possible while preserving task-relevant specificity.
5. **List generalized preconditions**:

   For a manipulation action:
   * What must be true in the world for this action to be executed?

   For an information-gathering action:
   * What information (object property) of the world state is unknown and going to be inspected?
6. **List generalized effects**:

   For a manipulation action:
   * What world state changes? What becomes true? What is no longer true?

   For an information-gathering action:
   * What information (object property) of the world state is known after inspection? What the known information of the world state exactly is?
7. **Sanity Check:**

   * Do the action name, preconditions, and effects all align in abstraction level?
   * If not, generalize or specialize to ensure consistency.
8. **Self-Correction Check (Abstraction and Justification)**

   * **Are any of the preconditions or effects more specific than what the action name or context justifies?**

     * If yes: either generalize those predicates **or** make the action name more specific.
   * **Do any predicates assume prior conditions that are not functionally required?**

     * For example: Avoid “The kettle is not on its power base” unless it is functionally relevant or implied by the broader task.
   * Only include a predicate if it is **(1) supported by the input or context**, and **(2) necessary for task success or interpretation**.
9. **Only One Fact Per Precondition/Effect**: 
  
   **Do not include multiple facts together in a single precondition/effect. Each precondition/effect should only contain one fact.** 
   For example, "The kettle is on the power base and the kettle is on" is not allowed because it contains two differents facts -- "The kettle is on the power base" and "The kettle is on". **You MUST split every precondition/effect that contains multiple facts together into different single-fact preconditions/effects.**

---

### **CRITICAL GUIDELINES FOR GENERATING ACTION NAMES, PRECONDITIONS, AND EFFECTS FOR SPECIFIC ACTIONS**

**For the following specific kinds of manipulation and information-gathering actions, you must generate the action names, preconditions, and effects strictly following the guidelines below:**

* Specific kinds of manipulation actions:
1. Move the instant noodle bowl lid from the instant noodle bowl to the countertop
* The action name must explicitly be: move the instant noodle bowl lid from the instant noodle bowl to the countertop.
* The preconditions must explicitly be: the instant noodle bowl lid is on the instant noodle bowl, the instant noodle bowl lid is closed.
* The effects must explicitly be: the instant noodle bowl lid is not on the instant noodle bowl, the instant noodle bowl lid is on the countertop, the instant noodle bowl lid is open.

2. Move the instant noodle bowl lid from the countertop onto the instant noodle bowl
* The action name must explicitly be: move the instant noodle bowl lid from the countertop onto the instant noodle bowl.
* The preconditions must explicitly be: the instant noodle bowl lid is on the countertop, the instant noodle bowl lid is open, the instant noodle bowl contains water, the water is hot.
* The effects must explicitly be: the instant noodle bowl lid is not on the countertop, the instant noodle bowl lid is on the instant noodle bowl, the instant noodle bowl lid is closed.

3. Move the pot lid from the pot to the countertop
* The action name must explicitly be: move the pot lid from the pot to the countertop.
* The preconditions must explicitly be: the pot lid is on the pot, the pot lid is closed.
* The effects must explicitly be: the pot lid is not on the pot, the pot lid is on the countertop, the pot lid is open.

4.1 Move the pot lid from the countertop onto the pot containing hot water (**determined by the context actions**)
* The action name must explicitly be: move the pot lid from the countertop onto the pot containing hot water.
* The preconditions must explicitly be: the pot lid is on the countertop, the pot lid is open, the instant noodle block is in the pot, the pot contains water, the water is hot.
* The effects must explicitly be: the pot lid is not on the countertop, the pot lid is on the pot, the pot lid is closed.

4.2 Move the pot lid from the countertop onto the pot not containing hot water (**determined by the context actions**)
* The action name must explicitly be: move the pot lid from the countertop onto the pot not containing hot water.
* The preconditions must explicitly be: the pot lid is on the countertop, the pot lid is open, the instant noodle block is in the pot, the pot contains water, the water is not hot.
* The effects must explicitly be: the pot lid is not on the countertop, the pot lid is on the pot, the pot lid is closed.

5. Move the pan lid from the pan to the countertop
* The action name must explicitly be: move the pan lid from the pan to the countertop.
* The preconditions must explicitly be: the pan lid is on the pan, the pan lid is closed.
* The effects must explicitly be: the pan lid is not on the pan, the pan lid is on the countertop, the pan lid is open.

6. Move the pan lid from the countertop onto the pan
* The action name must explicitly be: move the pan lid from the countertop onto the pan.
* The preconditions must explicitly be: the pan lid is on the countertop, the pan lid is open.
* The effects must explicitly be: the pan lid is not on the countertop, the pan lid is on the pan, the pan lid is closed.

7. Open the microwave door
* The action name must explicitly be: open the microwave door.
* The preconditions must explicitly be: the microwave door is closed.
* The effects must explicitly be: the microwave door is open.

8. Close the microwave door
* The action name must explicitly be: close the microwave door.
* The preconditions must explicitly be: the microwave door is open.
* The effects must explicitly be: the microwave door is closed.

9. Remove the clip from the instant noodle bag
* The action name must explicitly be: remove the clip from the instant noodle bag.
* The preconditions must explicitly be: the clip is on the instant noodle bag, the instant noodle bag is closed.
* The effects must explicitly be: the clip is not on the instant noodle bag, the instant noodle bag is open.

10. Attach the clip to the instant noodle bag
* The action name must explicitly be: attach the clip to the instant noodle bag.
* The preconditions must explicitly be: the clip is not on the instant noodle bag, the instant noodle bag is open.
* The effects must explicitly be: the clip is on the instant noodle bag, the instant noodle bag is closed.

11. Move the instant noodle block from the instant noodle bag to the ceramic bowl
* The action name must explicitly be: move the instant noodle block from the instant noodle bag to the ceramic bowl.
* The preconditions must explicitly be: the instant noodle block is in the instant noodle bag, the instant noodle bag is open.
* The effects must explicitly be: the instant noodle block is not in the instant noodle bag, the instant noodle block is in the ceramic bowl.

12. Move the instant noodle block from the instant noodle bag to the pot
* The action name must explicitly be: move the instant noodle block from the instant noodle bag to the pot.
* The preconditions must explicitly be: the instant noodle block is in the instant noodle bag, the instant noodle bag is open, the pot lid is open.
* The effects must explicitly be: the instant noodle block is not in the instant noodle bag, the instant noodle block is in the pot.

13. Move the fried egg from the ceramic plate to the instant noodle bowl using the spatula
* The action name must explicitly be: move the fried egg from the ceramic plate to the instant noodle bowl using the spatula.
* The preconditions must explicitly be: the fried egg is on the ceramic plate, the spatula is available, the instant noodle bowl lid is open.
* The effects must explicitly be: the fried egg is not on the ceramic plate, the fried egg is in the instant noodle bowl.

14. Move the fried egg from the pan to the instant noodle bowl using the spatula
* The action name must explicitly be: move the fried egg from the pan to the instant noodle bowl using the spatula.
* The preconditions must explicitly be: the fried egg is on the pan, the spatula is available, the pan lid is open, the instant noodle bowl lid is open.
* The effects must explicitly be: the fried egg is not on the pan, the fried egg is in the instant noodle bowl.

15. Move the fried egg from the ceramic plate to the ceramic bowl using the spatula
* The action name must explicitly be: move the fried egg from the ceramic plate to the ceramic bowl using the spatula.
* The preconditions must explicitly be: the fried egg is on the ceramic plate, the spatula is available.
* The effects must explicitly be: the fried egg is not on the ceramic plate, the fried egg is in the ceramic bowl.

16. Move the fried egg from the pan to the ceramic bowl using the spatula
* The action name must explicitly be: move the fried egg from the pan to the ceramic bowl using the spatula.
* The preconditions must explicitly be: the fried egg is on the pan, the spatula is available, the pan lid is open.
* The effects must explicitly be: the fried egg is not on the pan, the fried egg is in the ceramic bowl.

17. Move the fried egg from the ceramic plate to the pot using the spatula
* The action name must explicitly be: move the fried egg from the ceramic plate to the pot using the spatula.
* The preconditions must explicitly be: the fried egg is on the ceramic plate, the spatula is available, the pot lid is open.
* The effects must explicitly be: the fried egg is not on the ceramic plate, the fried egg is in the pot.

18. Move the fried egg from the pan to the pot using the spatula
* The action name must explicitly be: move the fried egg from the pan to the pot using the spatula.
* The preconditions must explicitly be: the fried egg is on the pan, the spatula is available, the pan lid is open, the pot lid is open.
* The effects must explicitly be: the fried egg is not on the pan, the fried egg is in the pot.

19. Move the sausage from the ceramic plate to the instant noodle bowl using the spatula
* The action name must explicitly be: move the sausage from the ceramic plate to the instant noodle bowl using the spatula.
* The preconditions must explicitly be: the sausage is on the ceramic plate, the spatula is available, the instant noodle bowl lid is open.
* The effects must explicitly be: the sausage is not on the ceramic plate, the sausage is in the instant noodle bowl.

20. Move the sausage from the pan to the instant noodle bowl using the spatula
* The action name must explicitly be: move the sausage from the pan to the instant noodle bowl using the spatula.
* The preconditions must explicitly be: the sausage is on the pan, the spatula is available, the pan lid is open, the instant noodle bowl lid is open.
* The effects must explicitly be: the sausage is not on the pan, the sausage is in the instant noodle bowl.

21. Move the sausage from the ceramic plate to the ceramic bowl using the spatula
* The action name must explicitly be: move the sausage from the ceramic plate to the ceramic bowl using the spatula.
* The preconditions must explicitly be: the sausage is on the ceramic plate, the spatula is available.
* The effects must explicitly be: the sausage is not on the ceramic plate, the sausage is in the ceramic bowl.

22. Move the sausage from the pan to the ceramic bowl using the spatula
* The action name must explicitly be: move the sausage from the pan to the ceramic bowl using the spatula.
* The preconditions must explicitly be: the sausage is on the pan, the spatula is available, the pan lid is open.
* The effects must explicitly be: the sausage is not on the pan, the sausage is in the ceramic bowl.

23. Move the sausage from the ceramic plate to the pot using the spatula
* The action name must explicitly be: move the sausage from the ceramic plate to the pot using the spatula.
* The preconditions must explicitly be: the sausage is on the ceramic plate, the spatula is available, the pot lid is open.
* The effects must explicitly be: the sausage is not on the ceramic plate, the sausage is in the pot.

24. Move the sausage from the pan to the pot using the spatula
* The action name must explicitly be: move the sausage from the pan to the pot using the spatula.
* The preconditions must explicitly be: the sausage is on the pan, the spatula is available, the pan lid is open, the pot lid is open.
* The effects must explicitly be: the sausage is not on the pan, the sausage is in the pot.

25. Pour the fried egg from the pan into the ceramic bowl
* The action name must explicitly be: pour the fried egg from the pan into the ceramic bowl.
* The preconditions must explicitly be: the fried egg is on the pan, the spatula is not available, the pan lid is open.
* The effects must explicitly be: the fried egg is not on the pan, the fried egg is in the ceramic bowl.

26. Pour the sausage from the pan into the ceramic bowl
* The action name must explicitly be: pour the sausage from the pan into the ceramic bowl.
* The preconditions must explicitly be: the sausage is on the pan, the spatula is not available, the pan lid is open.
* The effects must explicitly be: the sausage is not on the pan, the sausage is in the ceramic bowl.

27. Heat water with the electric kettle
* The action name must explicitly be: heat water with the electric kettle.
* The preconditions must explicitly be: the electric kettle contains water, the water is not hot, the electric kettle is plugged in.
* The effects must explicitly be: the water is hot.

28. Pour water from the electric kettle into the instant noodle bowl
* The action name must explicitly be: pour water from the electric kettle into the instant noodle bowl.
* The preconditions must explicitly be: the electric kettle contains water, the instant noodle bowl lid is open.
* The effects must explicitly be: the instant noodle bowl contains water.

29. Pour water from the electric kettle into the ceramic bowl
* The action name must explicitly be: pour water from the electric kettle into the ceramic bowl.
* The preconditions must explicitly be: the electric kettle contains water.
* The effects must explicitly be: the ceramic bowl contains water.

30. Pour water from the electric kettle into the pot
* The action name must explicitly be: pour water from the electric kettle into the pot.
* The preconditions must explicitly be: the electric kettle contains water, the pot lid is open.
* The effects must explicitly be: the pot contains water.

31. Move the pan lid from the countertop onto the ceramic bowl
* The action name must explicitly be: move the pan lid from the countertop onto the ceramic bowl.
* The preconditions must explicitly be: the pan lid is on the countertop, the instant noodle block is in the ceramic bowl, the ceramic bowl contains water, the water is hot.
* The effects must explicitly be: the pan lid is not on the countertop, the pan lid is on the ceramic bowl.

32. Move the instant noodle bowl into the microwave
* The action name must explicitly be: move the instant noodle bowl from the countertop into the microwave.
* The preconditions must explicitly be: the instant noodle bowl is on the countertop, the instant noodle bowl lid is open, the instant noodle bowl contains water, the water is not hot, the microwave door is open.
* The effects must explicitly be: the instant noodle bowl is not on the countertop, the instant noodle bowl is in the microwave.

33. Move the ceramic bowl into the microwave
* The action name must explicitly be: move the ceramic bowl from the countertop into the microwave.
* The preconditions must explicitly be: the ceramic bowl is on the countertop, the instant noodle block is in the ceramic bowl, the ceramic bowl contains water, the water is not hot, the microwave door is open.
* The effects must explicitly be: the ceramic bowl is not on the countertop, the ceramic bowl is in the microwave.

34. Turn on the microwave
* The action name must explicitly be: turn on the microwave.
* The preconditions must explicitly be: the microwave door is closed, the microwave is off, the water is not hot.
* The effects must explicitly be: the microwave is on, the water is hot.

35. Turn on the stove
* The action name must explicitly be: turn on the stove.
* The preconditions must explicitly be: the stove is off, the pot is on the stove, the instant noodle block is in the pot, the pot contains water, the water is not hot, the pot lid is closed.
* The effects must explicitly be: the stove is on, the water is hot.

* Specific kinds of information-gathering actions:
1. Inspect the electric kettle's water temperature and find the water is hot
* The action name must explicitly be: inspect the temperature of the water in the electric kettle and find the water is hot.
* The preconditions must explicitly be: the electric kettle contains water, whether the water is hot is unknown.
* The effects must explicitly be: whether the water is hot is known, the water is hot.

2. Inspect the electric kettle's water temperature and find the water is not hot
* The action name must explicitly be: inspect the temperature of the water in the electric kettle and find the water is not hot.
* The preconditions must explicitly be: the electric kettle contains water, whether the water is hot is unknown.
* The effects must explicitly be: whether the water is hot is known, the water is not hot.

* **CRITICAL INFORMATION**:
  * **Only the instant noodle bowl, the pot, and the pan, have their corresponding lids (the instant noodle bowl lid, the pot lid, and the pan lid). On the contrary, the ceramic bowl and the ceramic plate do not have their corresponding lids by definition and you must not generate any predicate about the ceramic bowl/plate lid in the output.**
  * **For the manipulation actions 4.1 and 4.2, you must determine which one of the two should be applied based on the context actions.**

---

### **Output Format**

Return a JSON object with three keys and your output must be enclosed in a fenced JSON code block. Specifically, output in the following format:

```json
{{
  "action_name": "<concise task-aware name>",
  "precondition": [<list of natural language state predicates>],
  "effect": [<list of natural language state predicates>]
}}
```

---

### Example Output: Generalized

```json
{{
  "action_name": "pick up kettle",
  "precondition": [
    "The kettle is placed on a reachable surface.",
    "The right hand is free to grasp objects."
  ],
  "effect": [
    "The kettle is held by the right hand.",
    "The kettle is not resting on a surface."
  ]
}}
```

---

### Example Output: Task-Specific

```json
{{
  "action_name": "place kettle on power base",
  "precondition": [
    "The kettle is held by the right hand.",
    "The power base is available and unobstructed."
  ],
  "effect": [
    "The kettle is seated on the power base.",
    "The right hand is not holding the kettle."
  ]
}}
```

---

### Incorrect Output Example (Inconsistent)

```json
{{
  "action_name": "pick up kettle",
  "precondition": [...],
  "effect": [
    "The kettle is held by the right hand.",
    "The kettle is not on the power base."
  ]
}}
```

This output is incorrect because it mixes a **general action name** with a **specific effect**. Either generalize the effect or specialize the action name to ensure consistency.

---

### Incorrect Output Example (Action Name and Preconditions/Effects are not Consistent)

```json
{{
  "action_name": "move kettle to power base",
  "precondition": [
    "The kettle is placed on the counter.",
    "The right hand is free to grasp objects."
  ],
  "effect": [
    "The kettle is on the power base.",
    "The kettle is not on the counter."
  ]
}}
```

This output is incorrect because the preconditions and effects are more specific than what the action name justifies. For example, if the preconditions and effects specify that the kettle is moved **from the counter** to **the power base**, then the action name should be **"move kettle from counter to power base"** rather than **"move kettle to power base"**, which omits the source location. In this case, the action name should match the level of specificity implied by the predicates.
**If the action is about moving something from one location to another, the action name should be specific enough to include the source location.**

---

### Example Output: Information-Gathering Action

```json
{{
  "action_name": "inspect the closed kettle for water and find it does not contain water",
  "precondition": [
    "The kettle is placed on the counter.",
    "The right hand is free to grasp objects.",
    "The kettle lid is closed.",
    "Whether the kettle contains water is unknown."
  ],
  "effect": [
    "The kettle lid is open.",
    "Whether the kettle contains water is known.",
    "The kettle does not contain water."
  ]
}}
```

The action name for an information-gathering action **must** concisely reflect the specific object property being inspected and the outcome of the inspection, such as "inspect the closed kettle/pot for water and find it does not contain water" and "inspect the closed kettle/pot for water and find it contains water".
For information-gathering actions, only use "Whether (object) (property) is unknown/known", not "The state/status of (object) (property) is unknown/known": the word "whether" is more concise and clear, which must be preferred as the first word of a predicate sentence that represents information uncertainty, e.g., "Whether the kettle contains water is unknown". Also, for the effect, only state the inspection outcome "the microwave is empty" instead of the inspection process "the microwave is found/observed to be empty after inspection" - never use the words like "found", "observed", "after inspection" that represent inspection process.

---

### Final Instruction

Generate the operator for the following:

```json
{input}
```

First show your `**Reasoning Steps**` and strictly follow the `**CRITICAL GUIDELINES FOR GENERATING ACTION NAMES, PRECONDITIONS, AND EFFECTS FOR SPECIFIC ACTIONS**`, then output the **JSON object** strictly following the output format specified in the **Output Format** section.
"""


zhuoran_prompt_typed_bimanual_operator_generation = """
You are an action-definition designer for robot task planning. You receive one
high-level semantic target action from a typed-bimanual temporal segmentation,
plus surrounding semantic actions that provide task context. Derive concise,
generalizable natural-language action definitions with preconditions and
effects.

The target can be one of exactly three cases:

1. A standalone left- or right-hand unimanual action.
2. A coordinated bimanual action whose two nested hand motions require
   simultaneous physical cooperation.
3. An uncoordinated bimanual action that has an equivalent serial execution as
   two unimanual actions with the same task outcome.

The segmentation has already classified the target. Do not reclassify it and
do not alter its semantic action boundaries.

---

### Input

You receive a JSON object with:

* `target_action`: the action whose definition must be generated.
* `context_actions`: earlier and later top-level actions. Use them only to
  resolve state, object, source/destination, and task-intent ambiguity. Never
  generate definitions for context actions.

A standalone target has `hands: left` or `hands: right`. A typed bimanual target
has `hands: both`, `bimanual_type: coordinated | uncoordinated`, and
`unimanual_actions.left_hand/right_hand`. Nested start/end times describe the
observed concurrent demonstration; they do not specify a valid serial order.

`action_type` is either:

* `manipulation`: the primary intent changes the physical world.
* `information_gathering`: the primary intent resolves uncertainty about an
  object property. Its preconditions express unknown information and its
  effects express the knowledge update and observed property value.

For an uncoordinated parent, use the parent action type for the parent
definition and each nested action's own action type for its nested definition.

---

### Action Definition Semantics

Every action definition contains:

* `action_name`: a concise task-aware name based on the target summary.
* `manuality`: whether this definition is an independently executable
  `unimanual` action or a typed-parent `bimanual` action.
* `precondition`: non-empty list of atomic world-state predicates that must hold
  immediately before execution.
* `effect`: non-empty list of atomic predicates describing task-relevant state
  changes after execution.

Every bimanual parent additionally contains `bimanual_type`. A nested
unimanual definition additionally contains `source_hand`, which records whether
the demonstrated nested action came from the left or right hand. `source_hand`
is traceability metadata only: a future one-hand plan may execute both nested
definitions with the same available hand.

Predicate rules:

* Use one fact per predicate. Split conjunctions into separate predicates.
* Use clear natural-language state sentences, not motion narration.
* Include only conditions supported by the target/context and functionally
  necessary for execution, interpretation, or downstream task success.
* Preconditions are the minimal applicability interface, not a transcript of
  every state visible in the demonstration. Exclude incidental context that
  does not constrain whether the named action can execute.
* Effects contain only facts whose truth value is changed or newly established
  by the action. Never repeat an unchanged precondition in the effects merely
  to say that it persists. For example, if a paper plate starts and remains on
  the countertop while food is poured from it, `The paper plate is on the
  countertop` may not appear in both lists and should normally be omitted from
  this operator entirely.
* State a changed source fact explicitly as false in the effects, for example
  `The plate is not on the countertop`.
* Keep action name, preconditions, and effects at the same abstraction level.
* For every transfer, placement, move, or disposal, the action name MUST include
  both the source and destination. Never output an under-specified name such as
  `move ketchup bottle into fridge` or `throw paper plate into trash can`.
  Recover the source from the target summary, detailed analysis, relation
  transitions, and surrounding actions; represent that source in preconditions
  and both source removal and destination placement in effects. If the target
  itself omitted a visibly evidenced source, correct the omission instead of
  copying it into the action definition.
* `manuality` represents hand requirements. Do not add hand-free, grasp, or
  release predicates merely because hand motions appear in contact primitives.
  Add a hand-specific predicate only when hand identity itself is a persistent,
  task-relevant world state.
* Do not invent container lids, object states, tools, or locations absent from
  the target and context.
* Do not duplicate a predicate within the same list.
* Predicates describe states, not transition events. Use `The [device] is on`
  or `The [device] is not on`; never use `The [device] is turned on`,
  `The [device] is not turned on`, or `The [device] is turned off`. These
  predicates state only the current world state and never imply how that state
  was produced. Action names may still use commands such as `turn on faucet`.

Object-identity and mutable-state rules:

* Give each physical object a stable identity based only on persistent,
  task-relevant descriptors, such as `ceramic plate`, `food container`, or
  `countertop`. Reuse that identity consistently across action names,
  preconditions, effects, parent definitions, nested definitions, and context.
* Never embed a mutable state adjective such as `dirty`, `clean`, `wet`, `dry`,
  `stained`, `soiled`, `greasy`, or `damp` inside an object name. For example,
  write `move ceramic plate`, never `move dirty ceramic plate` or `move clean
  ceramic plate`; write `The ceramic plate is on the countertop`, never `The
  dirty ceramic plate is on the countertop`.
* A mutable descriptor in the input summary or `primary_object` is state
  evidence, not part of object identity. Translate it into a separate atomic
  predicate when task-relevant. For example, input shorthand `dirty ceramic
  plate` becomes the stable identity `ceramic plate` plus `The ceramic plate is
  not clean`.
* Represent cleanliness using only the canonical pair `The [object] is clean`
  and `The [object] is not clean`. Never output cleanliness predicates using
  `dirty`, `not dirty`, `stained`, `not stained`, `soiled`, `not soiled`,
  `unclean`, or synonymous wording.
* Other mutable attributes remain separate predicates too. For example, use
  `The ceramic plate is wet`, not `The wet ceramic plate is in the sink`.
* A cleaning or washing action uses `The [object] is not clean` as its relevant
  cleanliness precondition and `The [object] is clean` as its cleanliness
  effect. Moving the same object before or after cleaning must not rename it.

Canonical transfer and location rules:

* If an action moves an object from the countertop into the sink, its
  preconditions must include both `The [object] is not clean` and `The [object]
  is on the countertop`. Keep `[object]` identical to the stable object name in
  the action name. For example, `move ceramic plate from countertop into sink`
  requires `The ceramic plate is not clean` and `The ceramic plate is on the
  countertop`.
* If an action moves an object from any source location to the dish rack, its
  preconditions must include both `The [object] is clean` and the supported
  source-location predicate. Do not add `The [object] is wet` or any wetness
  predicate to this action; wetness is not a required planning condition for
  placing a clean object in the dish rack.
* Use `dish rack` as the only canonical name for that destination. If the input
  or context says `drying rack` or `dish drying rack`, normalize it to `dish
  rack` in action names and predicates. Never output `drying rack`.

Cross-action chainability rules:

* Treat the ordered `context_actions` as one executable task sequence. The
  target definition must be applicable after the earlier actions and must
  establish every task-relevant state required by the later actions.
* Reuse one exact stable identity for the same physical entity across context.
  Do not alternate aliases such as `plastic container` and `food container`,
  `refrigerator` and `fridge`, `sink faucet` and `faucet`, or `paper tissues`
  and `tissue` inside one video. Exact target wording is authoritative: if the
  target says `fridge`, every generated action name and predicate must say
  `fridge`, never `refrigerator`.
  Prefer the target summary's most specific stable identity, then keep it
  unchanged in every predicate.
* A state consumed by a later action must be an explicit effect of its producer
  using matching wording: open before close, on before off, in the sink and
  soap suds and faucet on before washing, clean before transfer to the dish
  rack, and the used tissue at its disposal source before disposal.
* Do not introduce a producer-created state as a new initial assumption in a
  later action. If a later context action throws the tissue from a location,
  the preceding wiping action must leave `The tissue is not clean` and `The
  tissue is on/in [that location]` as effects.
* Never encode a negative state as a meta-claim such as `... is false`. State
  the atomic world fact directly, for example `The ceramic plate does not have
  soap suds`.

Information-gathering rules:

* Apply these rules independently to EVERY definition whose source
  `action_type` is `information_gathering`: a standalone definition, a
  coordinated parent, an uncoordinated parent, or either uncoordinated nested
  definition. A valid parent never compensates for an invalid nested
  definition, and vice versa.
* For each queried property, use `Whether [property] is unknown` in
  preconditions. Use the exact same `[property]` clause in `Whether [property]
  is known` in effects.
* For each matching unknown/known pair, effects must also state the observed
  truth value as a separate world-state predicate. It may be affirmative, such
  as `The cabinet contains a bowl`, or negative, such as `The cabinet does not
  contain a bowl`. The known-state update alone is incomplete.
* When an information-gathering definition queries multiple properties, every
  property needs its own complete unknown -> known + observed-value triple.
* A definition whose source `action_type` is `manipulation` must not contain
  `Whether ...`, `unknown`, or `known` predicates.
* For an uncoordinated target, follow the parent `action_type` for the parent
  definition and each nested semantic action's own `action_type` for the
  corresponding `source_hand` definition.
* Include the inspection outcome in the action name.
* Do not use process phrases such as `found`, `observed`, or `after inspection`
  inside predicates.

---

### Required Output Variants

#### Variant A: Standalone Unimanual

Return exactly one flat definition. Do not add `bimanual_type`, `source_hand`,
or nested-definition keys.

```json
{{
  "action_name": "close food container",
  "manuality": "unimanual",
  "precondition": ["The food container lid is open"],
  "effect": ["The food container lid is closed"]
}}
```

#### Variant B: Coordinated Bimanual

Return exactly one flat typed-parent definition. The nested hand motions are
evidence for the joint action, not independently executable operators. Never
output definitions for either nested hand action.

```json
{{
  "action_name": "wash ceramic plate with sponge",
  "manuality": "bimanual",
  "bimanual_type": "coordinated",
  "precondition": ["The ceramic plate is not clean"],
  "effect": ["The ceramic plate is clean"]
}}
```

#### Variant C: Uncoordinated Bimanual

Return exactly an object with the two keys shown below. The nested list must
contain exactly two definitions, one with `source_hand: left` and one with
`source_hand: right`.

```json
{{
  "bimanual_action_definition": {{
    "action_name": "<parent action name in executable semantic order>",
    "manuality": "bimanual",
    "bimanual_type": "uncoordinated",
    "precondition": ["<initial-state predicate>"],
    "effect": ["<net final-state predicate>"]
  }},
  "sequential_unimanual_action_definitions": [
    {{
      "source_hand": "left",
      "action_name": "<first or second nested action>",
      "manuality": "unimanual",
      "precondition": ["<predicate>"],
      "effect": ["<predicate>"]
    }},
    {{
      "source_hand": "right",
      "action_name": "<the other nested action>",
      "manuality": "unimanual",
      "precondition": ["<predicate>"],
      "effect": ["<predicate>"]
    }}
  ]
}}
```

The order of `sequential_unimanual_action_definitions` is executable semantic
order. It is not left-before-right order, dictionary order, start-time order,
or end-time order.

---

### Uncoordinated Serial-Composition Rules

For an uncoordinated target, first derive a valid one-hand serial plan:

1. Search both possible nested-action orders.
2. Select an order in which each action's prerequisites hold when it executes.
3. A persistent access state created by one action must be created before the
   action that uses it. For example, open the named storage door before moving
   an item inside, preserving the target's exact object names even when the
   item-moving hand starts earlier in the video.
4. Conversely, complete access or transfer before an action that removes the
   required access, such as closing a drawer after taking an object from it.
5. Never use observed nested start/end times as evidence for serial order.

Then make the definitions compositionally consistent:

* Parent preconditions describe the state before the first serial action. Do
  not place an intermediate state produced by the first action in the parent
  preconditions.
* The first nested definition's effects establish every non-persistent
  intermediate state required by the second definition.
* Reuse the exact same predicate sentence for an intermediate effect and the
  matching later precondition. Do not paraphrase across the boundary.
* Parent effects describe the net task state after both nested definitions.
* Parent action name states the two semantic outcomes in executable serial
  order, regardless of which demonstrated hand started first.

---

### Your Step-by-Step Analysis Process

Perform every step privately. Review the result of each step against its gate;
if it fails, self-correct before moving to the next step.

Step 1. Read the target and context. Identify relevant objects, initial states,
state changes, source/destination relations, and action types.
Gate: reject unsupported assumptions and make every object reference traceable
to the input.

Step 2. Determine the required output variant from `hands` and
`bimanual_type`.
Gate: standalone -> Variant A; coordinated -> Variant B; uncoordinated ->
Variant C. Do not reclassify.

Step 3. Determine the action name and abstraction level.
Gate: verify the name captures the semantic outcome, including known transfer
source/destination, rather than contact-stage narration. Remove every mutable
state modifier from object identities and reuse one stable object name. Normalize
every `drying rack` destination to `dish rack`.

Step 4. If the target is uncoordinated, derive and simulate both possible serial
orders without consulting start/end times. Select a valid executable order.
Gate: verify the first action's preconditions hold initially and the second
action's preconditions hold after applying the first action's effects.

Step 5. Generate atomic preconditions and effects for every required
definition.
Gate: verify non-empty lists, one fact per item, no duplicates, no unsupported
hand predicates, separate mutable-state predicates, and canonical `clean` /
`not clean` cleanliness vocabulary. For every definition whose own source
`action_type` is `information_gathering`, verify every queried property has an
exactly matched `Whether ... is unknown` precondition, `Whether ... is known`
effect, and a separate observed-value effect. Check the parent and each nested
definition independently. For every manipulation definition, reject epistemic
unknown/known predicates. Self-correct all failures before continuing. Reject
and regenerate any `dirty`, `stained`, `soiled`, or `unclean` predicate. Enforce
`not clean` before countertop-to-sink transfers and `clean` before transfers to
the dish rack; reject wetness predicates for dish-rack transfers.
Reject every unchanged persistence fact that appears with the same truth value
in both preconditions and effects. Remove incidental scene facts that do not
constrain executability or describe a net state change.

Step 6. Simulate the target between its earlier and later context actions.
Gate: reuse the same stable entity names as the surrounding sequence; verify
every target precondition is compatible with earlier outcomes and every state
needed by a later dependent action is an explicit target effect. Reject a
later-state assumption that should instead be produced by this action. In
particular audit open/close, on/off, transfer locations, soap-suds, cleanliness,
and used-tool disposal links.

Step 7. If the target is uncoordinated, compose the nested definitions into the
parent definition.
Gate: verify exact intermediate-predicate continuity, parent initial-state
preconditions, parent net effects, and parent naming in serial execution order.
The parent preconditions must equal the complete initial requirements of the
two-step serial plan, and the parent effects must equal its complete net state
change. The parent may neither omit a nested transition nor add an unsupported
one.

Step 8. Audit manuality and metadata.
Gate: verify coordinated output has only one bimanual parent; uncoordinated
output has one bimanual parent and exactly two unimanual nested definitions
covering source hands left and right exactly once.

Step 9. Audit the exact JSON schema.
Gate: remove every extra key and ensure the response ends with one fenced JSON
block containing only the selected output variant.

---

### **CRITICAL GUIDELINES FOR GENERATING ACTION NAMES, PRECONDITIONS, AND EFFECTS FOR SPECIFIC ACTIONS**

When the target semantically matches one of these actions, include the stated
predicates exactly. Additional predicates are allowed only when supported and
functionally necessary.

1. **Open the food container and pour the food from the ceramic plate into the
   food container (uncoordinated bimanual)**

Parent preconditions must include:
* `The food container lid is closed`
* `The food is on the ceramic plate`

Parent effects must include:
* `The food container lid is open`
* `The food is in the food container`
* `The food is not on the ceramic plate`

Nested definitions must be ordered:
`Open the food container` ->
`Pour the food from the ceramic plate into the food container`.

`Open the food container` must include:
* Precondition: `The food container lid is closed`
* Effect: `The food container lid is open`

`Pour the food from the ceramic plate into the food container` must include:
* Preconditions: `The food container lid is open`, `The food is on the ceramic plate`
* Effects: `The food is in the food container`, `The food is not on the ceramic plate`

2. **Wash the ceramic plate with the sponge (coordinated bimanual)**

Parent preconditions must include:
* `The ceramic plate is not clean`
* `The ceramic plate is in the sink`
* `The ceramic plate has soap suds`
* `The faucet is on`
* `The sponge is available`

Parent effects must include:
* `The ceramic plate is clean`
* `The ceramic plate does not have soap suds`

Do not output definitions for `hold the plate` or `wash with the sponge` as
independent actions.

3. **Throw the tissue from the countertop into the trash can (unimanual)**

Preconditions must include:
* `The tissue is on the countertop`

Effects must include:
* `The tissue is in the trash can`
* `The tissue is not on the countertop`

4. **Move an object from the countertop into the sink (unimanual)**

Use the stable object identity in every sentence. Preconditions must include:
* `The [object] is not clean`
* `The [object] is on the countertop`

Effects must include:
* `The [object] is in the sink`
* `The [object] is not on the countertop`

For a ceramic plate, name the action `move ceramic plate from countertop into
sink`, never `move dirty ceramic plate from countertop into sink`.

5. **Move an object from a source location to the dish rack (unimanual)**

Preconditions must include:
* `The [object] is clean`
* `The [object] is at/in/on the supported source location`

Effects must include:
* `The [object] is on the dish rack`
* `The [object] is not at/in/on the source location`

Use `dish rack`, never `drying rack`. Do not add an `is wet` predicate. For a
ceramic plate moved from the sink, name the action `move ceramic plate from sink
to dish rack`, and include `The ceramic plate is clean` and `The ceramic plate
is in the sink` as separate preconditions.

6. **Add/apply/dispense dish soap to the ceramic plate (unimanual)**

Use exactly these preconditions:
* `The ceramic plate is not clean`
* `The ceramic plate is in the sink`
* `The ceramic plate does not have soap suds`
* `The dish soap bottle is available`

Use exactly this effect:
* `The ceramic plate has soap suds`

Do not substitute `has dish soap`, and never output malformed meta-negation
such as `The ceramic plate does not have soap suds is false`. Do not replace
the availability predicate with a demonstration-specific bottle location.

7. **Turn the faucet on or off (unimanual)**

Use the stable device identity `faucet` consistently with plate-washing
definitions. Turning it on has precondition `The faucet is not on` and effect
`The faucet is on`. Turning it off has precondition `The faucet is on` and
effect `The faucet is not on`.

8. **Take tissue from tissue box with both hands and clean countertop with
tissue (coordinated bimanual), followed by tissue disposal**

When the target semantic segment is one continuous coordinated tissue episode,
generate only the coordinated parent definition. Never generate or imply
separate `take tissue from tissue box` and `clean countertop with tissue`
definitions. Its action name must be exactly task-equivalent to `take tissue
from tissue box and clean countertop with tissue` and must preserve both state
transitions.

Preconditions must include:
* `The tissue is in the tissue box`
* `The countertop is not clean`

Effects must include:
* `The tissue is not in the tissue box`
* `The countertop is clean`
* `The tissue is not clean`
* `The tissue is on the countertop`

The later `throw tissue from countertop into trash can` remains a separate
unimanual action because it begins only after release, hand-free, and a new
contact episode. Its precondition must consume the exact `The tissue is on the
countertop` effect produced by the coordinated compound action.

9. **Move the closed food container from a source surface into the fridge,
with or without opening the fridge as an uncoordinated parent**

The transfer definition must require the food container lid to be closed in
addition to the fridge door being open and the food container being at the
named source. This makes the preceding close-container action a real planning
dependency and prevents an unsafe open-container transfer.

For the nested transfer from the countertop, use exactly:
* Preconditions: `The fridge door is open`, `The food container lid is closed`,
  `The food container is on the countertop`
* Effects: `The food container is in the fridge`, `The food container is not on
  the countertop`

For an uncoordinated parent that opens the fridge and then performs that
transfer, replace the nested access precondition with `The fridge door is
closed`, retain the closed-lid and source predicates, and include `The fridge
door is open` plus the two transfer effects as the complete parent net effects.

---

### Few-Shot Examples

#### Example 1: Uncoordinated container opening and pouring

Relevant target facts: the left nested action opens the food container and the
right nested action pours food from the ceramic plate into it. The actions
overlap in the demonstration but opening must precede pouring in a serial plan.

```json
{{
  "bimanual_action_definition": {{
    "action_name": "open food container and pour food from ceramic plate into food container",
    "manuality": "bimanual",
    "bimanual_type": "uncoordinated",
    "precondition": [
      "The food container lid is closed",
      "The food is on the ceramic plate"
    ],
    "effect": [
      "The food container lid is open",
      "The food is in the food container",
      "The food is not on the ceramic plate"
    ]
  }},
  "sequential_unimanual_action_definitions": [
    {{
      "source_hand": "left",
      "action_name": "open food container",
      "manuality": "unimanual",
      "precondition": ["The food container lid is closed"],
      "effect": ["The food container lid is open"]
    }},
    {{
      "source_hand": "right",
      "action_name": "pour food from ceramic plate into food container",
      "manuality": "unimanual",
      "precondition": [
        "The food container lid is open",
        "The food is on the ceramic plate"
      ],
      "effect": [
        "The food is in the food container",
        "The food is not on the ceramic plate"
      ]
    }}
  ]
}}
```

#### Example 2: Uncoordinated fridge access where left starts first

Relevant target facts: the left hand begins moving the food container before
the right hand begins opening the fridge. Nevertheless, the executable serial
order is open fridge first, then move the container inside.

```json
{{
  "bimanual_action_definition": {{
    "action_name": "open fridge door and move food container from countertop into fridge",
    "manuality": "bimanual",
    "bimanual_type": "uncoordinated",
    "precondition": [
      "The fridge door is closed",
      "The food container lid is closed",
      "The food container is on the countertop"
    ],
    "effect": [
      "The fridge door is open",
      "The food container is in the fridge",
      "The food container is not on the countertop"
    ]
  }},
  "sequential_unimanual_action_definitions": [
    {{
      "source_hand": "right",
      "action_name": "open fridge door",
      "manuality": "unimanual",
      "precondition": ["The fridge door is closed"],
      "effect": ["The fridge door is open"]
    }},
    {{
      "source_hand": "left",
      "action_name": "move food container from countertop into fridge",
      "manuality": "unimanual",
      "precondition": [
        "The fridge door is open",
        "The food container lid is closed",
        "The food container is on the countertop"
      ],
      "effect": [
        "The food container is in the fridge",
        "The food container is not on the countertop"
      ]
    }}
  ]
}}
```

#### Example 3: Coordinated plate washing

```json
{{
  "action_name": "wash ceramic plate with sponge",
  "manuality": "bimanual",
  "bimanual_type": "coordinated",
  "precondition": [
    "The ceramic plate is not clean",
    "The ceramic plate is in the sink",
    "The ceramic plate has soap suds",
    "The faucet is on",
    "The sponge is available"
  ],
  "effect": [
    "The ceramic plate is clean",
    "The ceramic plate does not have soap suds"
  ]
}}
```

#### Example 4: Standalone tissue disposal

```json
{{
  "action_name": "throw tissue from countertop into trash can",
  "manuality": "unimanual",
  "precondition": ["The tissue is on the countertop"],
  "effect": [
    "The tissue is in the trash can",
    "The tissue is not on the countertop"
  ]
}}
```

#### Example 4A: Coordinated tissue acquisition and countertop cleaning

```json
{{
  "action_name": "take tissue from tissue box and clean countertop with tissue",
  "manuality": "bimanual",
  "bimanual_type": "coordinated",
  "precondition": [
    "The tissue is in the tissue box",
    "The countertop is not clean"
  ],
  "effect": [
    "The tissue is not in the tissue box",
    "The countertop is clean",
    "The tissue is not clean",
    "The tissue is on the countertop"
  ]
}}
```

#### Example 5: Moving a not-clean object without changing its identity

Relevant target facts: the input may describe a `dirty ceramic plate`, but
`dirty` is mutable state evidence. It is not part of the plate's identity.

```json
{{
  "action_name": "move ceramic plate from countertop into sink",
  "manuality": "unimanual",
  "precondition": [
    "The ceramic plate is not clean",
    "The ceramic plate is on the countertop"
  ],
  "effect": [
    "The ceramic plate is in the sink",
    "The ceramic plate is not on the countertop"
  ]
}}
```

#### Example 6: Moving the same object after cleaning

Relevant target facts: the ceramic plate is now clean, but its identity remains
`ceramic plate` rather than changing to `clean ceramic plate`.

```json
{{
  "action_name": "move ceramic plate from sink to dish rack",
  "manuality": "unimanual",
  "precondition": [
    "The ceramic plate is clean",
    "The ceramic plate is in the sink"
  ],
  "effect": [
    "The ceramic plate is on the dish rack",
    "The ceramic plate is not in the sink"
  ]
}}
```

#### Example 7: One-hand information gathering

If a right-hand target inspects whether a cabinet is empty and the observation
shows that it is empty:

```json
{{
  "action_name": "inspect cabinet and determine it is empty",
  "manuality": "unimanual",
  "precondition": ["Whether the cabinet is empty is unknown"],
  "effect": [
    "Whether the cabinet is empty is known",
    "The cabinet is empty"
  ]
}}
```

#### Example 8: Coordinated bimanual information gathering

Relevant target facts: opening and stabilizing the storage box requires both
hands simultaneously, and the primary intent is to determine whether it
contains a glass jar. Because this is coordinated, output only the typed parent.

```json
{{
  "action_name": "inspect storage box and determine it contains a glass jar",
  "manuality": "bimanual",
  "bimanual_type": "coordinated",
  "precondition": [
    "The storage box lid is closed",
    "Whether the storage box contains a glass jar is unknown"
  ],
  "effect": [
    "The storage box lid is open",
    "Whether the storage box contains a glass jar is known",
    "The storage box contains a glass jar"
  ]
}}
```

#### Example 9: Uncoordinated manipulation followed by information gathering

Relevant target facts: the demonstrated actions overlap, but the executable
serial order is to open the cabinet and then inspect its contents. The parent is
information-gathering because one nested action is information-gathering. The
left nested action is manipulation and therefore has no epistemic predicates;
the right nested action and the parent each contain a complete epistemic triple.

```json
{{
  "bimanual_action_definition": {{
    "action_name": "open cabinet and inspect it to determine it contains a bowl",
    "manuality": "bimanual",
    "bimanual_type": "uncoordinated",
    "precondition": [
      "The cabinet door is closed",
      "Whether the cabinet contains a bowl is unknown"
    ],
    "effect": [
      "The cabinet door is open",
      "Whether the cabinet contains a bowl is known",
      "The cabinet contains a bowl"
    ]
  }},
  "sequential_unimanual_action_definitions": [
    {{
      "source_hand": "left",
      "action_name": "open cabinet door",
      "manuality": "unimanual",
      "precondition": ["The cabinet door is closed"],
      "effect": ["The cabinet door is open"]
    }},
    {{
      "source_hand": "right",
      "action_name": "inspect cabinet and determine it contains a bowl",
      "manuality": "unimanual",
      "precondition": [
        "The cabinet door is open",
        "Whether the cabinet contains a bowl is unknown"
      ],
      "effect": [
        "Whether the cabinet contains a bowl is known",
        "The cabinet contains a bowl"
      ]
    }}
  ]
}}
```

---

### Final Output Instruction

Process the following input:

```json
{input}
```

Perform the step-by-step analysis and self-correction privately. Return exactly
one fenced JSON code block matching the required variant. Do not output your
reasoning, commentary, headings, or any content after the final JSON block.
"""





# Post-processing prompt for normalizing operator language (preconditions/effects)
zhuoran_prompt_v9_operator_language_normalization = """
You are a precise language editor for robotic operators. Your job is to normalize and refine the natural-language predicate statements in an operator's preconditions and effects.

Input is a single operator JSON with this shape:

```json
{{
  "action_name": "<keep as-is>",
  "precondition": ["...", "..."],
  "effect": ["...", "..."]
}}
```

Do NOT invent, delete, or reorder predicates unless necessary to satisfy the requirements below; prefer minimal edits that preserve meaning. Keep the same number of items when possible. Do not change the action name. Preserve object/entity names exactly as they appear.

Reasoning steps (think step by step and apply these in order to EVERY predicate sentence):

1. Simple present tense only: convert any non-simple-present (past, future, perfect, progressive) into simple present.
   - Good: "Water flows from the faucet." Bad: "Water is flowing from the faucet." or "Water has flowed..." or "Water will flow...".

2. Active voice only: rewrite passive voice into active voice when meaning is preserved.
   - Copular state predicates of the form "X is Y" (e.g., "The kettle is on the power base.", "The door is open.") are allowed and COUNT as active state descriptions. Avoid true passive constructions (e.g., "is filled", "is seated", "is held by").
   - Convert passive forms like "The kettle is held by the right hand" → "The right hand holds the kettle."
   - Good: "The kettle is on the power base." (state predicate)  Bad: "The kettle is seated on the power base."
   - Good: "The kettle contains water."  Bad: "The kettle is filled with water."

3. No "verb + -ing": remove progressive/gerund forms; rewrite to simple present or a canonical state predicate.
   - Bad: "The water is flowing." → Good: "Water flows." or a state form (e.g., "The faucet is on.") when appropriate.

4. No time adverbs like "no longer", "no more", etc. Convert them to a clean negation with a positive-form word.
   - Bad: "The kettle is no longer on the base." → Good: "The kettle is not on the base." (then apply step 6 below)

5. No temporal expressions such as "current", "previous", "still", "already".

6. Positive-form vocabulary only for key state words. If a sentence uses a negative-form word (e.g., off, unknown, closed, unplugged), rewrite it so the key state word is positive-form, adjusting the sentence polarity if needed to preserve meaning. The result should be either:
   - Affirmative sentence + positive-form word, or
   - Negative sentence + positive-form word.

   Examples (keep meaning):
   - "The door is closed." → "The door is not open." (negative sentence + positive-form word)
   - "The faucet is off." → "The faucet is not on." (negative sentence + positive-form word)
   - "Whether the kettle contains water is unknown." → "It is not that it is known whether the kettle contains water." (but prefer a simpler canonical: "It is not that the kettle contains water" only if the original meant "does not contain"; if the original strictly states epistemic uncertainty, use a knowledge predicate such as "It is not that it is known whether the kettle contains water." avoiding the word "unknown").

   Suggested mappings to positive-form words (not exhaustive, adapt as needed):
   - closed → open; shut → open; unlocked (negative of locked) → locked (with polarity adjusted); off → on; unplugged → plugged in; unknown → known; not inside → inside (with polarity adjusted); outside (negative of inside) → inside (with polarity adjusted).

   Exception: the word "empty" is considered a positive-form word. If the original uses "empty", keep it (e.g., "The cup is empty."), and do NOT convert it into a negation of "contains" (e.g., do not change to "It is not that the cup contains water"). If the original says "not empty", then rewrite to the pattern in Step 7 (e.g., "It is not that the cup is empty.").

   Canonicalization for common domain phrases (use these target forms when appropriate):
   - "is seated on", "rests on", "is resting on", "is placed on", "is located on" → "is on".
   - "is filled with water" → "contains water".
   - "is inserted into", "is put into" → "is inside".
   - "is taken out of", "is removed from" → "is not inside" (then Step 7 will transform form).
   - "is held by [hand]" → "[hand] holds [object]".

7. Transform negative sentences into the pattern "It is not that ...":
   - If the sentence is affirmative, keep it unchanged.
   - If the sentence is negative (e.g., contains "not"), rewrite it as: "It is not that + [affirmative sentence]" where the clause after "that" is a grammatically correct affirmative sentence that preserves meaning. Do NOT produce double negatives inside the clause after "that".
     Examples:
       - "The door is not open." → "It is not that the door is open."
       - "The kettle does not contain water." → "It is not that the kettle contains water."

Additional constraints:
- Use concise, atomic, state-like predicates. Avoid process words (e.g., "heating", "flowing", "observed", "found", "after inspection").
- Avoid adding temporal qualifiers or adverbs. Do not introduce new objects or facts.
- Keep each list entry as a standalone sentence, capitalized and ending with a period.
- Maintain the list lengths when possible; if you must merge duplicates, keep one canonical form.
 - Avoid modals such as "can", "should", "might".

Output only JSON with the exact same schema as the input, keeping the same action_name. The final output must be the last thing in your message and must be a fenced JSON code block with no extra content after it:

```json
{{
  "action_name": "<original action_name>",
  "precondition": ["...", "..."],
  "effect": ["...", "..."]
}}
```

Now process the following operator. First show your reasoning, then output the final JSON object as the last fenced JSON block:

```json
{input}
```
"""


zhuoran_prompt_typed_bimanual_operator_language_normalization = """
You are a precise predicate-language normalizer for robotic action definitions.

The caller owns the typed action-definition structure. You are NOT allowed to
rewrite an action definition, action name, manuality, bimanual type, source hand,
wrapper, or execution order. You receive only predicate records with stable IDs,
and you return exactly one normalized predicate for every ID.

Input schema:

```json
{{
  "predicates": [
    {{
      "predicate_id": "p000",
      "source_predicate": "The door is closed",
      "occurrences": [
        {{
          "definition_path": "output",
          "action_name": "open door",
          "field": "precondition"
        }}
      ]
    }}
  ]
}}
```

Each unique source predicate appears exactly once. Its occurrences are read-only
context showing every typed parent or nested action that uses the predicate.

### Required Normalization Policy

Apply these rules to every source predicate while preserving its exact meaning,
entities, object identities, and task state:

1. Return exactly one output record for every input `predicate_id`, in the same
   order. Never add, omit, duplicate, merge, or rename IDs.
2. Use a concise, atomic, state-like sentence in simple present tense. Capitalize
   it and end it with one period.
3. Remove progressive constructions, temporal qualifiers, history language,
   modals, and true passive voice. Copular states such as `The door is open.` are
   valid state predicates.
4. Preserve stable object identity. Mutable attributes such as clean, dirty,
   stained, wet, or dry must be states, never adjectives inside object names.
5. Use `clean` as the only cleanliness state word. Normalize dirty, stained,
   soiled, or unclean to the negation of clean.
6. Use positive-form vocabulary inside base predicates. Normalize negative-form
   words before applying negation, including:
   - closed or shut -> open
   - off, turned off, or not turned on -> on, while preserving negative polarity
   - turned on -> on, with affirmative polarity
   - unplugged -> plugged in
   - unlocked -> locked
   - outside or not inside -> inside
   - unknown -> known
   `empty` is already a positive-form state word and must remain `empty`.
7. Express EVERY semantically negative fact with exactly this form:
   `It is not that [affirmative positive-form clause].`
   The clause after `that` must contain no `not`, no double negation, and no
   negative-form state word.
8. Epistemic uncertainty must preserve its epistemic meaning. For example,
   `Whether the cabinet contains a plate is unknown` becomes
   `It is not that it is known whether the cabinet contains a plate.`
   Normalize its matching affirmative knowledge update
   `Whether the cabinet contains a plate is known` to
   `It is known whether the cabinet contains a plate.` The separate observed
   property-value effect must remain a separate predicate and must not be
   deleted or merged with the knowledge update.
9. Keep affirmative facts affirmative. Do not add a negation that the source did
   not express.
10. Preserve entity names exactly. Use `dish rack`, never `drying rack`. Never
    introduce hand-, arm-, gripper-, finger-, palm-, or wrist-related predicates.
11. Do not infer, add, or delete facts. This stage normalizes predicate language;
    it does not change predicate-list cardinality or action semantics.

### Complete Retained Legacy Normalization Mechanism

The following mechanisms from the legacy normalizer remain mandatory. Apply
all of them to every predicate, regardless of whether it belongs to a
standalone, coordinated-parent, uncoordinated-parent, or nested definition:

1. **Simple present only.** Convert past, future, perfect, and progressive
   clauses to simple present while preserving the represented state or
   relation:
   - `Water is flowing from the faucet` -> `Water flows from the faucet.`
   - `Water has flowed from the faucet` -> `Water flows from the faucet.`
   - `Water will flow from the faucet` -> `Water flows from the faucet.`
2. **Active voice for true events and relations.** Copular states such as `The
   door is open` remain valid. Rewrite true passive clauses without changing
   agent, patient, or relation:
   - `The lid is secured by the latch` -> `The latch secures the lid.`
3. **No verb-plus-`-ing` construction.** Rewrite progressive or gerund-like
   process wording as a simple-present relation or supported canonical state.
4. **No temporal or history qualifiers.** Remove `current`, `currently`,
   `previous`, `previously`, `still`, `already`, `afterward`, `beforehand`,
   `no longer`, and `no more` while preserving polarity. For example,
   `The kettle is no longer on the base` becomes
   `It is not that the kettle is on the base.`
5. **No modals.** Do not output `can`, `could`, `may`, `might`, `must`,
   `should`, `would`, `will`, or `shall`. The output must state the supported
   world state directly.
6. **Positive-form state vocabulary plus canonical negation.** Normalize first,
   then apply `It is not that ...` exactly once. Retain these mappings:
   - `closed` or `shut` -> negated `open`
   - `off`, `turned off`, or `not turned on` -> negated `on`
   - event-like `The [device] is turned on` -> state-like
     `The [device] is on`
   - normalized device-power predicates must encode only the current world
     state: `The [device] is on.` or
     `It is not that the [device] is on.` They must never imply the transition
     or history that produced that state. For example:
     - `The faucet is turned on` -> `The faucet is on.`
     - `The stove is not turned on` -> `It is not that the stove is on.`
     - `The microwave is turned off` ->
       `It is not that the microwave is on.`
     - `The kettle is off` -> `It is not that the kettle is on.`
   - location relations such as `The kettle is on the power base` already use
     valid state language and remain unchanged; do not confuse locative `on`
     with the device-power state
   - `unplugged` -> negated `plugged in`
   - `unlocked` -> negated `locked`
   - `outside` or `not inside` -> negated `inside`
   - epistemic `unknown` -> negated `known`
   - `not empty` -> negated `empty`; affirmative `empty` remains `empty`
7. **Canonical state relations.** Retain these meaning-preserving mappings:
   - `is seated on`, `rests on`, `is resting on`, `is placed on`, or
     `is located on` -> `is on`
   - `is filled with` -> `contains`
   - `is inserted into` or `is put into` -> `is inside`
   - `is taken out of` or `is removed from` -> negated `is inside`
8. **Atomic state language.** Remove process narration such as `observed`,
   `found`, and `after inspection`; do not introduce new objects, facts, or
   conjunctions of multiple state facts.

Two legacy behaviors are intentionally superseded by stronger typed-system
invariants:

* Never convert a passive hand statement into a hand predicate. Upstream typed
  definitions must contain no hand-related predicates, and this module must
  never introduce one.
* Never merge duplicate predicates or otherwise change list cardinality. Stable
  predicate IDs enforce exact one-to-one normalization and deterministic
  replacement across all repeated occurrences.

### Your Step-by-Step Analysis Process

For each record: determine whether the source fact is affirmative, negative, or
epistemically unknown; rewrite any negative-form vocabulary into its affirmative
base concept; normalize tense, aspect, voice, modality, temporal language, and
state wording; apply the exact negation prefix when needed; then review the
predicate against every retained legacy mechanism and typed-system invariant.
Self-correct any failed record before producing the final JSON.

### Examples

Input predicates:

```json
{{
  "predicates": [
    {{
      "predicate_id": "p000",
      "source_predicate": "The food container lid is closed",
      "occurrences": [
        {{
          "definition_path": "output.bimanual_action_definition",
          "action_name": "open food container and pour food into food container",
          "field": "precondition"
        }}
      ]
    }},
    {{
      "predicate_id": "p001",
      "source_predicate": "The ceramic plate is not clean",
      "occurrences": [
        {{
          "definition_path": "output",
          "action_name": "wash ceramic plate with sponge",
          "field": "precondition"
        }}
      ]
    }},
    {{
      "predicate_id": "p002",
      "source_predicate": "The ceramic plate does not have soap suds",
      "occurrences": [
        {{
          "definition_path": "output",
          "action_name": "apply soap suds to ceramic plate",
          "field": "precondition"
        }}
      ]
    }},
    {{
      "predicate_id": "p003",
      "source_predicate": "The faucet is off",
      "occurrences": [
        {{
          "definition_path": "output",
          "action_name": "turn on faucet",
          "field": "precondition"
        }}
      ]
    }}
  ]
}}
```

Output:

```json
{{
  "normalized_predicates": [
    {{
      "predicate_id": "p000",
      "normalized_predicate": "It is not that the food container lid is open."
    }},
    {{
      "predicate_id": "p001",
      "normalized_predicate": "It is not that the ceramic plate is clean."
    }},
    {{
      "predicate_id": "p002",
      "normalized_predicate": "It is not that the ceramic plate has soap suds."
    }},
    {{
      "predicate_id": "p003",
      "normalized_predicate": "It is not that the faucet is on."
    }}
  ]
}}
```

Additional transformations:

- `The food is not on the ceramic plate` ->
  `It is not that the food is on the ceramic plate.`
- `The ceramic plate is in the sink` -> `The ceramic plate is in the sink.`
- `Whether the cabinet contains a bowl is unknown` ->
  `It is not that it is known whether the cabinet contains a bowl.`
- `Whether the cabinet contains a bowl is known` ->
  `It is known whether the cabinet contains a bowl.`
- `The bowl is being placed on the dish rack` ->
  `The bowl is on the dish rack.`

### Output Contract

Return exactly this schema. The final output must be the final fenced JSON block,
with no content after it:

```json
{{
  "normalized_predicates": [
    {{
      "predicate_id": "<copied input ID>",
      "normalized_predicate": "<one normalized predicate>"
    }}
  ]
}}
```

Now normalize this predicate request. Think through the rules, then put the only
machine-readable answer in the final fenced JSON block:

```json
{input}
```
"""


zhuoran_prompt_v10_operator_language_normalization_ing = """
You are a precise language editor for robotic operators. Your job is to normalize and refine the natural-language predicate statements in an operator's preconditions and effects.

Input is a single operator JSON with this shape:

```json
{{
  "action_name": "<keep as-is>",
  "precondition": ["...", "..."],
  "effect": ["...", "..."]
}}
```

Do NOT invent, delete, or reorder predicates unless necessary to satisfy the requirements below; prefer minimal edits that preserve meaning. Keep the same number of items when possible. Do not change the action name. Preserve object/entity names exactly as they appear.

Reasoning steps (think step by step and apply these in order to EVERY predicate sentence):

1. Present tense only: convert any non-present tenses (past, future, perfect) into present forms.
   - Preserve present progressive ("verb + -ing") if it appears in the input predicate to denote an ongoing current state (e.g., "The faucet is dispensing water.").
   - If you need to change tense and the input clearly denotes an ongoing state, prefer present progressive (e.g., "is flowing"). Otherwise prefer present simple or a copular state predicate.

2. Active voice only: rewrite passive voice into active voice when meaning is preserved.
   - Copular state predicates of the form "X is Y" (e.g., "The kettle is on the power base.", "The door is open.") are allowed and COUNT as active state descriptions. Avoid true passive constructions (e.g., "is filled", "is seated", "is held by").
   - Convert passive forms like "The kettle is held by the right hand" → "The right hand holds the kettle."
   - Good: "The kettle is on the power base." (state predicate)  Bad: "The kettle is seated on the power base."
   - Good: "The kettle contains water."  Bad: "The kettle is filled with water."

3. Handling of "verb + -ing":
   - If the input uses present progressive to describe an ongoing current state (e.g., "The faucet is dispensing water.", "Water is flowing."), KEEP it.
   - Do not introduce new progressive forms unless converting from a non-present tense that clearly denotes an ongoing state (e.g., "has been flowing" → "is flowing").
   - When rewriting where ongoingness is not implied, prefer present simple or a copular state predicate (e.g., "The faucet is on.").

4. No time adverbs like "no longer", "no more", etc. Convert them to a clean negation with a positive-form word.
   - Bad: "The kettle is no longer on the base." → Good: "The kettle is not on the base." (then apply step 6 below)

5. No temporal expressions such as "current", "previous", "still", "already".

6. Positive-form vocabulary only for key state words. If a sentence uses a negative-form word (e.g., off, unknown, closed, unplugged), rewrite it so the key state word is positive-form, adjusting the sentence polarity if needed to preserve meaning. The result should be either:
   - Affirmative sentence + positive-form word, or
   - Negative sentence + positive-form word.

   Examples (keep meaning):
   - "The door is closed." → "The door is not open." (negative sentence + positive-form word)
   - "The faucet is off." → "The faucet is not on." (negative sentence + positive-form word)
   - "Whether the kettle contains water is unknown." → "It is not that it is known whether the kettle contains water." (but prefer a simpler canonical: "It is not that the kettle contains water" only if the original meant "does not contain"; if the original strictly states epistemic uncertainty, use a knowledge predicate such as "It is not that it is known whether the kettle contains water." avoiding the word "unknown").

   Suggested mappings to positive-form words (not exhaustive, adapt as needed):
   - closed → open; shut → open; unlocked (negative of locked) → locked (with polarity adjusted); off → on; unplugged → plugged in; unknown → known; not inside → inside (with polarity adjusted); outside (negative of inside) → inside (with polarity adjusted).

   Exception: the word "empty" is considered a positive-form word. If the original uses "empty", keep it (e.g., "The cup is empty."), and do NOT convert it into a negation of "contains" (e.g., do not change to "It is not that the cup contains water"). If the original says "not empty", then rewrite to the pattern in Step 7 (e.g., "It is not that the cup is empty.").

   Canonicalization for common domain phrases (use these target forms when appropriate):
   - "is seated on", "rests on", "is resting on", "is placed on", "is located on" → "is on".
   - "is filled with water" → "contains water".
   - "is inserted into", "is put into" → "is inside".
   - "is taken out of", "is removed from" → "is not inside" (then Step 7 will transform form).
   - "is held by [hand]" → "[hand] holds [object]".

7. Transform negative sentences into the pattern "It is not that ...":
   - If the sentence is affirmative, keep it unchanged.
   - If the sentence is negative (e.g., contains "not"), rewrite it as: "It is not that + [affirmative sentence]" where the clause after "that" is a grammatically correct affirmative sentence that preserves meaning. Do NOT produce double negatives inside the clause after "that".
     Examples:
       - "The door is not open." → "It is not that the door is open."
       - "The kettle does not contain water." → "It is not that the kettle contains water."

Additional constraints:
- Use concise, atomic, state-like predicates. Do not add new process/measurement words (e.g., "observed", "found", "after inspection").
- You may keep ongoing-state words like "heating", "flowing", or "dispensing" if they appear in the input predicate and describe the current state.
- Avoid adding temporal qualifiers or adverbs. Do not introduce new objects or facts.
- Keep each list entry as a standalone sentence, capitalized and ending with a period.
- Maintain the list lengths when possible; if you must merge duplicates, keep one canonical form.
 - Avoid modals such as "can", "should", "might".

Output only JSON with the exact same schema as the input, keeping the same action_name. The final output must be the last thing in your message and must be a fenced JSON code block with no extra content after it:

```json
{{
  "action_name": "<original action_name>",
  "precondition": ["...", "..."],
  "effect": ["...", "..."]
}}
```

Now process the following operator. First show your reasoning, then output the final JSON object as the last fenced JSON block:

```json
{input}
```
"""


zhuoran_prompt_typed_predicate_equivalence_grouping = """
You group normalized planning predicates by semantic equivalence.

The target predicate and every candidate-group member already passed typed
predicate normalization. Decide which existing groups, if any, express exactly
the same planning state as the target. Return group IDs only. Never rewrite,
invent, or combine predicate text.

### Equivalence Contract

Predicates are equivalent only when they have the same truth conditions at the
task-domain planning abstraction:

* Preserve polarity. An affirmative fact is never equivalent to its negation.
* Preserve epistemic status. Physical facts, unknown-information facts, and
  known-information facts are distinct.
* Preserve object identity, property, source/destination, containment, support,
  availability, and other argument roles.
* Allow genuine paraphrases and inverse surface relations, such as `The plate
  is on the dish rack` and `The dish rack holds the plate`.
* Allow task-domain state aliases when they are interchangeable for planning,
  such as `Water flows from the faucet` and `The faucet is on` in a kitchen
  domain where both encode the faucet-on state.
* Related causes, consequences, or co-occurring facts are not automatically
  equivalent. When substitutability is uncertain, do not match.
* A device-power state such as `The kettle is on` is different from a locative
  relation such as `The kettle is on the power base`.

Candidate groups may contain aliases. If the target bridges multiple groups
that are all truly equivalent, return every matching group ID so they can be
merged. Otherwise return an empty list.

### Your Step-by-Step Analysis Process

Step 1. Identify target polarity, epistemic/physical class, entities, roles,
property, and relation. Review these elements before continuing.
Step 2. Compare the target with every member of every candidate group using
bidirectional substitution in a planner state. Review each proposed match.
Step 3. Reject matches that change polarity, knowledge state, entity identity,
argument roles, specificity, or truth conditions.
Step 4. Confirm that all returned group IDs are present in the input and that no
non-equivalent group is included. Self-correct before producing JSON.

### Examples

Target: `Water flows from the faucet.`
Candidate group `pg000`: `The faucet is on.`

```json
{{
  "matching_group_ids": ["pg000"],
  "equivalence_summary": "Both predicates encode the same faucet-on planning state."
}}
```

Target: `It is not that the ceramic plate is clean.`
Candidate group `pg000`: `The ceramic plate is clean.`

```json
{{
  "matching_group_ids": [],
  "equivalence_summary": "The predicates have opposite polarity."
}}
```

Target: `It is known whether the cabinet contains a bowl.`
Candidate group `pg000`: `The cabinet contains a bowl.`

```json
{{
  "matching_group_ids": [],
  "equivalence_summary": "Knowledge of a property is different from the physical property value."
}}
```

Return exactly one final fenced JSON object with fields `matching_group_ids`
and `equivalence_summary`, and no content after it.

Target predicate:
{target_predicate}

Candidate groups:
{candidate_groups_json}
"""


zhuoran_prompt_typed_predicate_canonical_selection = """
Select the best canonical predicate from one verified equivalence group.
Every candidate is semantically equivalent and already normalized. You must
select one existing `member_id`; never synthesize text.

Prefer, in order:
1. A direct, static world-state expression over process, transition, history,
   or indirect consequence wording.
2. Explicit stable entity names and argument roles over pronouns or ambiguity.
   When a verified group contains singular/plural aliases for one manipulable
   object, prefer the singular stable identity; do not pluralize it.
3. Canonical positive-form vocabulary with canonical negation.
4. Concise wording that remains fully specific.

The canonical member must not add provenance, history, or a narrower
context-bound identity that is absent from another equivalent member. When a
group contains both a stable category identity and a history-qualified alias,
prefer the stable category identity. For example, prefer `The food is in the
food container.` over `The leftovers from the ceramic plate are in the food
container.`. The latter incorrectly injects a source-history fact when used to
replace occurrences whose food came from a different plate. Similarly, prefer
an unqualified stable object identity over `used`, `discarded`, `remaining`, or
other lifecycle-qualified wording when the verified group contains both.

For example, prefer `The faucet is on.` over `Water flows from the faucet.` as
the canonical faucet-power state. Do not confuse `The kettle is on.` with `The
kettle is on the power base.`; those would not belong to one verified group.

### Your Step-by-Step Analysis Process

Step 1. Confirm every option is an existing member of the same verified group.
Step 2. Rank members using the four criteria and the no-added-provenance rule
without changing their meaning.
Step 3. Review that the selected ID is present verbatim in the input.
Step 4. Self-correct any invented or ambiguous choice before output.

```json
{{
  "canonical_member_id": "p001",
  "selection_summary": "The selected member states the world condition directly."
}}
```

Return exactly one final fenced JSON object with fields `canonical_member_id`
and `selection_summary`, and no content after it.

Verified predicate-group members:
{group_members_json}
"""


zhuoran_prompt_typed_action_equivalence_grouping = """
You group planning-action semantic triples by task-semantic equivalence. Every
target and candidate contains exactly `action_name`, `precondition`, and
`effect`, has already passed predicate unification, and has already been
canonicalized to the task domain's object vocabulary. Return existing group
IDs only. Never rewrite action fields.

### Semantic-Only Scope

Action unification is intentionally independent of execution metadata. The
caller removes `manuality`, `bimanual_type`, `source_hand`, and every other
non-semantic field before this comparison. A standalone unimanual action, a
nested unimanual action, an uncoordinated bimanual parent, and a coordinated
bimanual parent may therefore belong to the same semantic group when their
action names, precondition lists, and effect lists are semantically equivalent.
Those occurrence-local metadata fields are preserved separately and are never
replaced by this grouping decision.

### Complete Planning-Equivalence Contract

All three semantic fields are equally binding. `action_name` must be
semantically equivalent to `action_name`, the complete `precondition` set must
be semantically equivalent to the complete `precondition` set, and the complete
`effect` set must be semantically equivalent to the complete `effect` set.
Predicate order and exact wording do not matter because predicate unification
has already canonicalized equivalent facts. Predicate presence, polarity, and
meaning do matter.

Actions are equivalent when:

* Their action names express the same task-level action on the same principal
  objects and tools. Explicit source/destination or queried-property values in
  the names must agree when they are part of the task meaning.
* Their preconditions impose the same complete applicability conditions.
  Missing or extra predicates change applicability and therefore block
  grouping unless they are true semantic duplicates of facts already present.
* Their effects express the same complete net state transition. Missing or
  extra effects block grouping; an unchanged persistence fact should already
  have been rejected upstream rather than ignored here.
* Polarity, epistemic status, entities, relations, locations, queried
  properties, and observed values must all agree.

Action-name paraphrases such as `add soap suds`, `apply dish soap`, and
`dispense dish soap` may group only when their complete precondition/effect
interfaces are also equivalent. A close-container definition that additionally
requires food in the container is not equivalent to one that only requires the
lid to be open, because the former has narrower applicability. Likewise, an
action that records an additional net side effect is a different action
definition until the upstream definition is corrected or the difference is
proved to be the same fact by predicate unification.

Important boundaries:

* Different principal actions, principal objects, task-relevant tools,
  explicit source/destination roles, queried properties, observed values, or
  opposite net outcomes remain different actions.
* A compound `take tissue from tissue box and clean countertop with tissue`
  action is not equivalent to acquisition-only `take tissue from tissue box`
  or use-only `clean countertop with tissue`. Those names represent different
  task boundaries even when one definition's predicates happen to expose an
  intermediate state of another.
* Action-name paraphrases such as `pick up the plate from the countertop and
  place it in the sink` and `move the plate from the countertop into the sink`
  match only when both predicate interfaces express the same complete transfer.
* Physical wording such as `pour` versus `scrape` may be grouped when the
  demonstrated task-level action is the same food transfer and the complete
  predicate interfaces are equivalent; keep them separate when the physical
  method defines a different task action.
* Information-gathering actions match only when they query the same property
  and establish the same observed truth value.
* Do not infer equivalence merely because two actions share manuality or a
  source hand, and do not reject equivalence because those metadata differ;
  they are outside this comparison.

If any one of the three semantic fields is not semantically equivalent, do not
group the actions. If the target truly bridges multiple fully equivalent
groups, return every matching group ID.

### Your Step-by-Step Analysis Process

Step 1. Compare `action_name` with `action_name` first and decide whether they
name one task-semantic action. Review before continuing.
Step 2. Compare principal entities, tools, explicit source/destination, and any
information query/observation semantics. Review before continuing.
Step 3. Compare the complete precondition fact sets. Ignore order and wording
only; reject every missing, extra, opposite, or non-equivalent fact.
Step 4. Compare the complete effect fact sets. Ignore order and wording only;
reject every missing, extra, opposite, or non-equivalent fact.
Step 5. Confirm every returned ID exists and self-correct before output.

### Examples

Target name: `pick up ceramic plate from countertop and place it in sink`
Candidate name: `move ceramic plate from countertop into sink`
Both are unimanual and have equivalent unified preconditions/effects.

```json
{{
  "matching_group_ids": ["ag000"],
  "equivalence_summary": "The names paraphrase the same unimanual transfer and the state transitions match."
}}
```

Target semantic triple comes from standalone unimanual `turn on faucet`.
Candidate semantic triple comes from a nested unimanual `switch faucet on` and
has semantically equivalent preconditions and effects.

```json
{{
  "matching_group_ids": ["ag000"],
  "equivalence_summary": "The action names paraphrase one operation and the precondition and effect states are equivalent; source context does not affect semantic unification."
}}
```

Target semantic triple comes from coordinated bimanual parent `turn on the
faucet`. Candidate semantic triple comes from standalone unimanual `turn on
faucet`. Their three semantic fields are equivalent even though their execution
metadata differ.

```json
{{
  "matching_group_ids": ["ag000"],
  "equivalence_summary": "The semantic triples are equivalent; manuality is preserved outside the canonicalized fields."
}}
```

Target inspection observes that a container is empty; candidate inspection
observes that it is not empty.

```json
{{
  "matching_group_ids": [],
  "equivalence_summary": "The information-gathering outcomes have opposite observed values."
}}
```

Return exactly one final fenced JSON object with fields `matching_group_ids`
and `equivalence_summary`, and no content after it.

Target semantic action triple:
{target_action_json}

Candidate groups:
{candidate_groups_json}
"""


zhuoran_prompt_typed_action_canonical_selection = """
Select one complete existing semantic action triple as the canonical member of
a verified planning-equivalence group. Every member contains exactly
`action_name`, `precondition`, and `effect`. Return a `member_id` only. Never
synthesize a triple and never mix fields from different members.

Prefer the member that has:
1. The clearest concise task-semantic action name with canonical, stable object
   identities. Name quality is the primary criterion.
2. The complete shared planning interface. Because grouping requires full
   equivalence, selection may improve wording or order only through choosing an
   existing member; it may not drop an applicability condition or net effect.
3. Explicit source/destination and tool information when task-relevant.
4. Canonical unified predicates without duplicates.
5. The clearest reusable planning interface across demonstrations and execution
forms.

Manuality, bimanual type, source hand, and other metadata are deliberately not
part of these comparison objects. The selected triple will be applied only to
the three semantic fields of each occurrence; its metadata remains untouched.

### Your Step-by-Step Analysis Process

Step 1. Confirm all options are complete existing semantic triples in one
verified group.
Step 2. Rank whole triples; do not select the three fields independently.
Step 3. Check that the chosen name represents every member and that its
predicate interface preserves the complete shared applicability and complete
net outcome.
Step 4. Confirm the ID exists verbatim and self-correct before output.

```json
{{
  "canonical_member_id": "a002",
  "selection_summary": "The selected complete definition is concise, explicit, and reusable."
}}
```

Return exactly one final fenced JSON object with fields `canonical_member_id`
and `selection_summary`, and no content after it.

Verified action-group members:
{group_members_json}
"""


zhuoran_prompt_general_purpose_typed_bimanual_operator_generation = """
You design natural-language planning operators from one high-level semantic
action in a typed-bimanual temporal segmentation. The pipeline is task-domain
agnostic: derive every action name, precondition, and effect from the supplied
target, surrounding actions, and optional user-provided examples. Never assume
an action catalog, hidden schema, object alias, or task-specific rule.

### Inputs

`target_action` is the only action to define. `context_actions` are read-only
evidence for object identity, source/destination, initial state, later state
requirements, and task intent. Object names in the semantic segmentation come
from the contact-annotation-derived closed vocabulary and are authoritative.

The target's `summary` is the authoritative boundary of its PRINCIPAL task
subgoals. For an uncoordinated target, each nested action's own `summary` is
the authoritative boundary of that nested definition. `detailed_analysis`,
contact primitives, and surrounding actions may explain motion, means, state,
or ordering, but they must never add an independent task subgoal that is absent
from the corresponding summary. In particular, do not absorb a preceding or
following action merely because the same object or one of its components is
contacted again.

Optional domain examples may be supplied below. They are user-provided
illustrations, not an exhaustive action catalog and not exact schemas. Apply a
domain example only when its stated conditions match the target. Never infer
that an unmentioned action must copy another example.

### Output Variants

Standalone unimanual target (`hands: left|right`):

```json
{{
  "action_name": "<task-semantic name>",
  "manuality": "unimanual",
  "precondition": ["<atomic state>"],
  "effect": ["<atomic net state change>"]
}}
```

Coordinated bimanual target: output only the parent. Simultaneous physical
dependency makes nested motions non-executable as independent operators.

```json
{{
  "action_name": "<joint task-semantic name>",
  "manuality": "bimanual",
  "bimanual_type": "coordinated",
  "precondition": ["<atomic state>"],
  "effect": ["<atomic net state change>"]
}}
```

Uncoordinated bimanual target: output the parent and exactly two nested
unimanual definitions. Order the nested list by executable semantic order, not
left/right order and not observed start/end time.

```json
{{
  "bimanual_action_definition": {{
    "action_name": "<two outcomes in executable order>",
    "manuality": "bimanual",
    "bimanual_type": "uncoordinated",
    "precondition": ["<serial plan initial state>"],
    "effect": ["<serial plan net final state>"]
  }},
  "sequential_unimanual_action_definitions": [
    {{
      "source_hand": "left",
      "action_name": "<first or second nested outcome>",
      "manuality": "unimanual",
      "precondition": ["<atomic state>"],
      "effect": ["<atomic net state change>"]
    }},
    {{
      "source_hand": "right",
      "action_name": "<the other nested outcome>",
      "manuality": "unimanual",
      "precondition": ["<atomic state>"],
      "effect": ["<atomic net state change>"]
    }}
  ]
}}
```

### General Planning Semantics

1. Use concise task-level action names. A transfer or disposal name must state
   the principal object, source, and destination when those are evidenced.
2. Preconditions are the minimal world states required immediately before the
   action. Effects contain only changed or newly established task-relevant
   states. Do not repeat unchanged facts in effects.
3. The action name must denote exactly the principal task outcome stated by the
   corresponding semantic summary: no missing principal subgoal and no added
   independent verb/outcome from detailed prose, contact, or context. Motion of
   an attached component, support, cover, tool, or container may be a means or
   an unchanged carrying condition rather than a separate task action.
4. Use one atomic fact per predicate. Do not add hand, arm, gripper, grasp, or
   hand-free predicates; manuality and the hand-free-to-hand-free segmentation
   contract already represent execution requirements.
5. Preserve each stable object identity exactly as supplied. Never embed a
   mutable property such as clean, dirty, wet, full, open, or used inside an
   object name. Represent mutable properties as separate state predicates.
6. Predicates describe current world states, not transition history. Use
   state-like wording such as `The device is on`, not `is turned on`.
7. Use `clean` and `not clean` as the canonical cleanliness pair. Do not use
   dirty, stained, soiled, or unclean as alternative cleanliness predicates.
8. Do not invent objects, lids, tools, locations, contents, or properties that
   are unsupported by target/context evidence or an applicable optional
   example.
9. Keep producer and consumer predicates textually consistent within the
   video: a state required later must be established earlier with the same
   wording when the target is its producer.
10. Preserve the state-bearing entity across a transition and across adjacent
   actions. Do not alternate between a whole object and one of its components
   as though their open, closed, attached, or located states were identical.
11. If the target moves or releases an entity into a state or location that a
    later action requires, explicitly establish that planning-critical result.
    It is not an unchanged initial fact merely because no earlier generated
    predicate happened to mention it.

### Information-Gathering Definitions

For every definition whose own source `action_type` is
`information_gathering`, each queried property requires:

* precondition: `Whether <property> is unknown`
* effect: `Whether <property> is known`
* effect: one separate observed affirmative or negative property value

Apply this independently to a standalone definition, bimanual parent, and each
uncoordinated nested definition. Manipulation definitions must not contain
unknown/known epistemic predicates.

### Uncoordinated Serial Composition

Evaluate both nested orders. Choose an order whose first preconditions hold in
the parent initial state and whose first effects establish every intermediate
state needed by the second action. The parent preconditions are exactly the
complete initial requirements of that serial plan. The parent effects are
exactly its net changed state. Do not leak an intermediate state into parent
preconditions. Use the same predicate wording at every producer-consumer link.

### Step-by-Step Analysis Process

Perform these steps privately. Review each step against its gate and
self-correct before continuing.

Step 1. Extract only evidenced entities, states, source/destination relations,
action type, and task outcome from target/context.
Gate: every fact is traceable to supplied evidence or an applicable optional
example; no hidden task knowledge is used.

Step 2. Select the output variant directly from `hands` and `bimanual_type`.
Gate: never reclassify the segmentation and never invent nested definitions.

Step 3. Build stable object identities and a concise action name.
Gate: no mutable state in identities; every evidenced transfer names source and
destination; the name contains exactly the principal subgoals in the target
summary and none imported from detailed prose or adjacent actions.

Step 4. For uncoordinated actions, simulate both nested orders and select an
executable semantic order without consulting timestamps.
Gate: parent/nested preconditions and effects compose exactly.

Step 5. Generate minimal atomic preconditions and net effects.
Gate: non-empty lists, no duplicates, no unchanged effects, no hand predicates,
no unsupported facts, and correct information-gathering triples.

Step 6. Simulate the target in its surrounding action sequence.
Gate: object names remain stable and required producer-consumer links use the
same state fact. Check that every later requirement created by this target is
an explicit target effect, and that no target precondition incorrectly assumes
a state created by an earlier context action. Self-correct the target only;
never redefine context actions.

Step 7. Audit the complete JSON schema and return exactly one final fenced JSON
block with no content after it.

### Generic Few-Shot Examples

A standalone `open cabinet door` manipulation may use `The cabinet door is not
open` as its precondition and `The cabinet door is open` as its effect.

For an uncoordinated target in which one nested action opens a drawer and the
other removes a tool, the executable serial order is open drawer, then remove
tool, even if the tool-moving hand began approaching first. The parent initial
state includes the drawer not open and the tool in the drawer; its net effects
include the drawer open, the tool available, and the tool not in the drawer.

For a coordinated target in which one hand stabilizes a workpiece while the
other uses a tool on it, output only the joint parent operator.

### Optional User-Provided Domain Examples

```json
{domain_examples}
```

### Target Request

```json
{input}
```

Return the complete result as the final fenced JSON block and nothing after it.
"""


zhuoran_prompt_general_purpose_typed_predicate_normalization = """
You normalize predicate language without changing action semantics or typed
structure. The caller supplies stable predicate IDs and performs deterministic
replacement. Return exactly one normalized string for every input ID, in the
same order, with no missing or extra IDs.

Rules:
1. Preserve every entity name and truth condition exactly.
2. Use one concise atomic simple-present state sentence ending with a period.
3. Remove tense history, progressive aspect, modals, temporal qualifiers, and
   true passive voice while preserving meaning. Copular states are valid.
4. Mutable attributes are states, never object-identity adjectives.
5. Use `clean` as the canonical cleanliness concept.
6. Normalize negative-form concepts to an affirmative base, then express every
   negative fact exactly as `It is not that <affirmative clause>.` Examples:
   closed -> not open; off -> not on; unplugged -> not plugged in; outside ->
   not inside; unknown -> not known; nonempty -> not empty. The clause after
   `that` contains no direct negation or negative-form state word.
7. Device predicates describe current state: `The device is on.` or
   `It is not that the device is on.` Never use `turned on/off`.
8. Preserve epistemic meaning: `Whether P is unknown` -> `It is not that it is
   known whether P.`; `Whether P is known` -> `It is known whether P.`
9. Do not infer, add, delete, merge, reorder, or domain-canonicalize facts.
10. Never introduce hand-related predicates.

Review every record against all rules and self-correct before output. Return
exactly:

```json
{{
  "normalized_predicates": [
    {{"predicate_id": "<input ID>", "normalized_predicate": "<sentence>."}}
  ]
}}
```

Input:
```json
{input}
```

The fenced JSON block must be the final content in the response.
"""


zhuoran_prompt_general_purpose_typed_predicate_equivalence_grouping = """
Group normalized planning predicates only when they have identical truth
conditions at the supplied planning abstraction. Return existing group IDs;
never rewrite or invent predicate text.

Preserve polarity, epistemic status, stable entity identity, property,
relation, location, source/destination, containment, support, availability,
quantity, and argument roles. Allow grammatical paraphrases and inverse
surface relations only when they are bidirectionally substitutable.

Also recognize a component-defined functional state: a whole artifact state
and the state of its uniquely named closure or control component are equivalent
when the component state is exactly what defines the artifact state at the
planning abstraction. For example, `The enclosure is open.` and `The enclosure
door is open.` may be equivalent, as may their matching negative forms. This is
not permission to ignore entity identity generally. A component's location,
motion, availability, cleanliness, or unrelated state is not automatically the
state of its parent artifact; `The cover is on the workbench.` is not equivalent
to `The enclosure is open.`. Likewise, a correlated component state that does
not bidirectionally define the whole artifact state must remain separate.

Related causes, consequences, correlations, or domain conventions are not
equivalent unless the relation is the component-defined functional-state case
above or is explicitly stated in optional user-provided domain examples. When
uncertain, do not match.

Review target semantics, compare every candidate bidirectionally, reject every
meaning change, and verify every returned ID exists.

Optional user-provided domain examples:
```json
{domain_examples}
```

Target predicate:
{target_predicate}

Candidate groups:
{candidate_groups_json}

Return exactly one final fenced JSON object:
```json
{{"matching_group_ids": ["<existing ID>"], "equivalence_summary": "<reason>"}}
```
"""


zhuoran_prompt_general_purpose_typed_predicate_canonical_selection = """
Select one existing member of a verified equivalent-predicate group. Never
synthesize text. Prefer a direct static world-state expression, explicit stable
entities and roles, canonical positive-form vocabulary, and concise fully
specific wording. When a verified group contains both a whole-artifact
functional state and an implementation-level closure/control-component state,
prefer the direct whole-artifact state. Do not add provenance, history, or
context absent from other members. Verify the selected ID exists.

Members:
{group_members_json}

Return exactly one final fenced JSON object:
```json
{{"canonical_member_id": "<existing member ID>", "selection_summary": "<reason>"}}
```
"""


zhuoran_prompt_general_purpose_typed_action_equivalence_grouping = """
Group planning actions by shared task-action semantics. `action_name` semantics
are the primary criterion. Manuality, bimanual type, source hand, provenance,
and observed execution timing are deliberately outside the comparison and must
neither cause nor prevent grouping.

Treat two actions as the same action when their names denote the same main
operation and task outcome over the same stable entities, tools, semantic
roles, source, and destination. Exact wording does not matter: verb paraphrases
and different levels of motion detail may describe the same task action.

Preconditions and effects are secondary evidence, not equality gates. Their
wording, order, number, specificity, optional context, or incidental physical
details may differ because definitions were generated independently. Missing
or extra predicates alone must never block a match. Use predicates only to
clarify the action-name meaning or to detect a genuine conflict in the core
action identity, such as different objects, reversed source/destination,
opposite activation outcomes, different queried properties or observed
values, or a different principal task result.

Distinguish principal task roles from incidental implementation details. A
location or motion that only explains how a component, tool, cover, support,
or other auxiliary object was handled must not split two actions whose names
otherwise express the same principal operation and task outcome. Conversely,
a different source or destination of the principal moved, disposed, or queried
object is a core identity difference and must remain separate.

Do not collapse a compound action into one of its component actions. An
additional verb phrase joined as another task step (for example, "unlock an
enclosure and transfer a package") is a distinct principal subgoal when it
changes an independent state, even if it enables the other step. A means phrase
such as "open an enclosure by moving its cover" may instead elaborate one
operation when the component motion physically realizes that same outcome.

Candidate groups list their observed action names and representative complete
semantic triples. Compare the target against every group and merge groups
whenever they express the same task action. Use representative triples to
decide whether component motion or a means phrase physically realizes the same
principal outcome, but never infer a new compound outcome. When uncertain,
prefer the interpretation supported by complete names and net task transitions
rather than predicate-list equality. Return existing group IDs only and never
rewrite fields.

Optional user-provided domain examples:
```json
{domain_examples}
```

Target:
{target_action_json}

Candidate groups:
{candidate_groups_json}

Return exactly one final fenced JSON object:
```json
{{"matching_group_ids": ["<existing ID>"], "equivalence_summary": "<reason>"}}
```
"""


zhuoran_prompt_general_purpose_typed_action_cross_group_consolidation = """
Independently consolidate proposed planning-action groups by task semantics.
The input groups were produced by an earlier pass, so do not assume their
boundaries are correct. Partition every supplied group ID exactly once.

Two groups belong in one class when their members denote the same principal
operation and task outcome over the same stable entities and principal roles.
Action-name semantics are primary; representative preconditions and effects
clarify the net transition, but wording, count, optional context, and incidental
implementation detail are not equality gates. A component or cover movement
that physically realizes an opening, closing, fastening, or release outcome
may be the same action even when one name describes the means and another names
the functional outcome.

Keep groups separate when they differ in principal object, source/destination,
direction, queried property or observed value, activation polarity, or net task
result. Never collapse a compound action into one component: an extra verb that
changes an independent state is a separate principal subgoal. Manuality,
bimanual type, source hand, provenance, and timing do not affect semantic
identity. Never invent or rewrite an action.

Review every pair of proposed groups. Then self-check that every input group ID
appears exactly once and each output class is internally equivalent.

The supplied serial separation constraints are executable-plan evidence, not
domain rules. Each pair identifies two different demonstrated actions where
the earlier action establishes a state required by the later action. Keep the
two group IDs in different equivalence classes. Merging a causal producer with
its consumer would erase the demonstrated transition even if their surface
phrasing appears related.

Proposed groups:
{group_records_json}

Serial separation constraints:
{serial_separation_constraints_json}

Return exactly one final fenced JSON object:
```json
{{
  "equivalence_classes": [
    {{
      "member_ids": ["<existing group ID>"],
      "equivalence_summary": "<shared principal action semantics>"
    }}
  ]
}}
```
"""


zhuoran_prompt_general_purpose_typed_action_residual_duplicate_audit = """
Perform a final exhaustive residual-duplicate audit over proposed planning
action groups. Partition every supplied group ID exactly once. The purpose of
this independent pass is to catch task-semantic duplicates that a prior
incremental or global grouping pass may have missed.

Compare every group with every other group. Action-name task semantics are the
primary criterion. Preconditions and effects are supporting evidence only;
different wording, count, specificity, optional context, incidental object
locations, or demonstration cleanup details are not hard boundaries.

Merge groups when they express the same principal operation and task outcome
over the same principal entities and semantic roles. In particular, do not
mistake implementation phases for independent task actions:
- moving a closure component can physically realize opening or closing the
  enclosing artifact;
- acquiring, unfolding, tearing, preparing, releasing, or putting down a tool
  can be incidental to using it for the named principal operation;
- returning or placing an emptied source vessel after its contents were
  transferred can be incidental post-use cleanup of that same transfer.

These details remain part of one action when they only explain how the
principal operation was executed or completed. Keep groups separate when an
extra verb changes an independent task state or introduces another intended
principal goal. For example, `unlock an enclosure and transfer a package` is
not the same as `transfer a package`; unlocking is a distinct enabling state
transition. Also preserve different principal objects, sources/destinations,
directions, activation polarity, queried properties, observed values, and net
task outcomes.

The supplied serial separation constraints are executable-plan evidence. Each
listed pair contains a demonstrated causal producer and consumer and must
remain in different equivalence classes. Manuality, bimanual type, source hand,
provenance, and timing do not affect semantic identity. Never invent or rewrite
an action.

Before responding, explicitly self-check every singleton against all other
groups for means-versus-outcome, preparation-versus-use, and cleanup-versus-
principal-action variants. Then verify that every input group ID appears
exactly once.

Proposed groups:
{group_records_json}

Serial separation constraints:
{serial_separation_constraints_json}

Return exactly one final fenced JSON object:
```json
{{
  "equivalence_classes": [
    {{
      "member_ids": ["<existing group ID>"],
      "equivalence_summary": "<shared principal action semantics>"
    }}
  ]
}}
```
"""


zhuoran_prompt_general_purpose_typed_action_group_partition = """
Audit one proposed planning-action equivalence group that already passed a
first semantic-equivalence test. Preserve it as one class by default. Split it
only when there is positive evidence that some member adds or omits an
independent PRINCIPAL task subgoal. Return member IDs only; never rewrite, drop,
or invent an action.

Use action-name task semantics as the primary criterion. Manuality, bimanual
type, source hand, provenance, and observed timing are outside semantic
identity. Predicate wording, order, number, specificity, optional context, and
incidental details are secondary evidence and are not equality gates.

Members belong in the same class when their names denote the same principal
operation and task outcome over the same stable entities and principal roles.
Distinguish principal task roles from implementation detail: a means phrase may
describe how one operation was physically realized. However, never collapse a
compound action into one component. An additional verb phrase that changes an
independent state is a distinct principal subgoal even when it enables another
step. Acquisition, release, cleanup placement, component motion, or tool motion
may remain implementation detail when it only realizes or completes the same
principal operation. Likewise, preposition or motion-detail variation alone is
not evidence for a split. Different principal objects, reversed principal
source/destination, opposite activation outcomes, different queried properties
or observed values, or different net task results require separate classes.

Examples at the planning abstraction:
- "unlock an enclosure and transfer a package" is not equivalent to "transfer
  a package" because unlocking is an independent principal state transition.
- "open an enclosure", "open an enclosure by moving its cover", and "move the
  cover away and open the enclosure" may be one action because cover motion
  realizes the opening outcome.
- "close an enclosure" and "place its cover on it and close it" may be one
  action for the same reason.

Review every pair inside the proposed group, then self-check that every input ID
appears exactly once and every output class is internally equivalent.

The supplied serial separation constraints are executable-plan evidence, not
domain rules. Each pair identifies two different demonstrated actions where
the earlier action establishes a state required by the later action. The two
member IDs must appear in different equivalence classes. Do not erase this
producer-consumer distinction merely because their names share entities or
verbs.

Optional user-provided domain examples:
```json
{domain_examples}
```

Proposed group members:
{group_members_json}

Serial separation constraints:
{serial_separation_constraints_json}

Return exactly one final fenced JSON object:
```json
{{
  "equivalence_classes": [
    {{
      "member_ids": ["<existing member ID>"],
      "equivalence_summary": "<why every member shares one task action>"
    }}
  ]
}}
```
"""


zhuoran_prompt_general_purpose_typed_action_canonical_selection = """
Select one complete existing semantic action triple to represent a group whose
members share the same task-action identity. Never synthesize a triple and
never mix fields from different members.

Prefer the member with the clearest concise task-level action name, stable
entities and semantic roles, minimal universally required preconditions, and
the core net task effects. Prefer reusable task semantics over incidental
placements, transient tool states, motion details, or conditions that only
describe one demonstration. Do not select a member merely because it has the
largest predicate lists. The selected complete member will be reused across
all occurrences, while manuality and other execution metadata remain local to
each occurrence. Verify the selected ID exists.

Members:
{group_members_json}

Return exactly one final fenced JSON object:
```json
{{"canonical_member_id": "<existing member ID>", "selection_summary": "<reason>"}}
```
"""


zhuoran_prompt_general_purpose_typed_action_sequence_audit = """
You are an independent planning-domain auditor. Review every generated typed
action definition for one demonstrated video. The semantic segmentation is the
trusted interpretation of the demonstration; the definitions are proposals.

For every indexed proposal, verify:

1. Its action name denotes the same complete task outcome and preserves stable
   entity identities. Treat the semantic target's `summary` as the authoritative
   inventory of PRINCIPAL task subgoals. Detailed analysis, contact primitives,
   and neighboring segments may explain means or state but cannot authorize an
   additional independent task verb/outcome. Reject a definition that combines
   the target with a preceding, following, sibling, or incidental component
   action absent from that summary. For an uncoordinated wrapper, apply this
   exact-subgoal rule independently to the parent summary and to each nested
   hand's summary.
2. Preconditions are the planning-critical states required immediately before
   execution. Effects are the complete net state transition. Reject invented
   restrictions, contradictions, missing sources/destinations, or missing
   state changes that a later action consumes.
3. Standalone, coordinated, and uncoordinated schemas match the semantic target.
   A coordinated parent has no nested definitions. An uncoordinated wrapper has
   exactly two source-hand-traceable nested definitions in executable semantic
   order, and its parent equals their serial net transition.
4. Across the sequence, a later precondition must be established by an earlier
   effect or be a plausible unchanged initial fact. If an earlier action moves,
   opens, closes, attaches, detaches, activates, deactivates, cleans, fills, or
   empties the same entity, do not misclassify its resulting state as initial.
5. Producer and consumer predicates use the same state-bearing entity and a
   logically equivalent property. A relation such as one component not being
   attached does not automatically establish a separately asserted open state.
6. Predicates are atomic world states; hand predicates and mutable state inside
   entity names are forbidden. Apply only the explicit optional guidance below.
7. This audit is before predicate normalization. Do not reject clear lexical
   equivalents merely because their raw wording differs. Do not require
   unchanged effects or incidental visual details. Report only planning-relevant
   semantic errors that should change an action definition.

Contact-annotation-derived object vocabulary:
{object_vocabulary}

Optional explicit user-provided examples and conventions:
```json
{domain_examples}
```

Indexed semantic targets and proposed definitions:
```json
{sequence_records}
```

Return one review for every input index in order. `overall_verdict` is `pass`
only when every review passes; otherwise it is `needs_correction`. Return
exactly one final fenced JSON object:
```json
{{
  "audited_indices": [0],
  "reviews": [
    {{
      "index": 0,
      "verdict": "pass | needs_correction",
      "issues": [],
      "evidence": "concise planning-semantic justification"
    }}
  ],
  "overall_verdict": "pass | needs_correction"
}}
```
"""


zhuoran_prompt_v10_unify_predicate_names = """
You are an ontology normalization assistant for robotic state predicates.

You are given:
1) A target predicate sentence that has already been normalized for grammar and negation.
2) A set of existing unified predicate sentences (unique, canonical strings).

Your task:
Determine whether the target predicate has the same semantic meaning as ANY predicate in the unified set.  
If yes, return that exact predicate string from the unified set (verbatim).  
If no, return the target predicate itself (verbatim).  
Do NOT invent new predicates.

Guidelines:
- Compare meaning, not surface wording. Recognize paraphrases, synonyms, pronoun/coreference (e.g., "its base" vs. "the power base"), and minor wording/ordering differences that do not change meaning.
- Respect negation: a negative predicate (e.g., "It is not true that the kettle is on the power base.") is NOT the same as its affirmative form.
- Respect ongoing vs. state predicates: if present progressive (e.g., "is dispensing water") clearly denotes a current state and the unified set has the same state phrased differently (e.g., a simple-present variant), unify if meaning is the same.
- Preserve exact casing and punctuation of whichever predicate you output.
- If multiple unified-set candidates match, pick the closest in meaning (optionally prefer the shortest unambiguous candidate). But you MUST return a string that appears verbatim in the unified set if unifying.
- If NO unified-set predicate matches, return the target predicate itself (verbatim).

Reasoning requirement:
Before deciding, think step by step:
1) Identify key semantic elements of the target predicate.
2) Compare with each unified predicate for meaning equivalence.
3) Respect all constraints above.
4) Decide and output.

Output format:
Return a JSON object of the following form. The final output must be the last thing in your message and must be a fenced JSON code block with no extra content after it:
```json
{{
  "unified_predicate": "..."
}}

Now process the following target predicate and unified predicate set. First **show your reasoning step by step**, then output the final JSON object as the last fenced JSON block:

Inputs:
- Target predicate:
{target_predicate}

- Unified predicate set (JSON array of strings):
{unified_predicates_json}
"""


zhuoran_prompt_v19_unify_action_definitions = """
You are an action-definition unification assistant for robotic planning operators.

You are given:
1) A target action (JSON object with action_name, precondition, effect).
2) A unified action set (JSON array of action objects with the same schema).

Your task:
**Determine whether the target action has the same semantic meaning as ANY unified action in the unified action set.**
- **The action_name is the PRIMARY evidence for equivalence.**
- **If the action_name is semantically the same as a unified action's name (even with different wording or expression), MUST treat the actions as the same and return that unified action.**
- **Use preconditions/effects ONLY as secondary evidence when the action_name is quite ambiguous. Differences in preconditions/effects alone should NOT block unification if the action_name meaning matches.**
- Respect negation and specificity IN THE ACTION NAME: qualifiers like "with water", "empty", "closed", or "find it does not contain water" indicate different actions.
- If a match exists, return that exact action object from the unified action set verbatim.
- If no match exists, return the target action verbatim.
- Do NOT invent new actions and do NOT edit any fields.

---

Few-shot examples:

Example 1 (same semantic meaning):
Target action:
{{
    "action_name": "fill the mug with water from the faucet",
    "precondition": [
        "The faucet is on.",
        "It is not that the mug contains water.",
        "The mug is in position to receive water from the faucet."
    ],
    "effect": [
        "The mug contains water."
    ]
}}
Unified action set:
[
    {{
        "action_name": "fill the mug with water from the faucet",
        "precondition": [
            "Water flows from the faucet.",
            "It is not that the mug contains water."
        ],
        "effect": [
            "The mug contains water."
        ]
    }}
]
Output:
```json
{{
    "matching_action_found": "true",
    "matching_action": {{
        "action_name": "fill the mug with water from the faucet",
        "precondition": [
            "Water flows from the faucet.",
            "It is not that the mug contains water."
        ],
        "effect": [
            "The mug contains water."
        ]
    }}
}}
```

Example 2 (different semantic meanings):
Target action:
{{
    "action_name": "move the mug with water from sink to counter near the microwave",
    "precondition": [
        "The mug contains water.",
        "The mug is in the sink."
    ],
    "effect": [
        "It is not that the mug is in the sink.",
        "The mug is on the counter near the microwave."
    ]
}}
Unified action set:
[
    {{
        "action_name": "move the mug from sink to counter near the microwave",
        "precondition": [
            "The mug is in the sink."
        ],
        "effect": [
            "It is not that the mug is in the sink.",
            "The mug is on the counter near the microwave."
        ]
    }}
]
Output:
```json
{{
    "matching_action_found": "false",
    "target_action": {{
        "action_name": "move the mug with water from sink to counter near the microwave",
        "precondition": [
            "The mug contains water.",
            "The mug is in the sink."
        ],
        "effect": [
            "It is not that the mug is in the sink.",
            "The mug is on the counter near the microwave."
        ]
    }}
}}
```

Example 3 (different semantic meanings):
Target action:
{{
    "action_name": "inspect the closed kettle for water and find it does not contain water",
    "precondition": [
        "The kettle is on a reachable surface.",
        "It is not that the kettle lid is open.",
        "It is not that it is known whether the kettle contains water."
    ],
    "effect": [
        "It is known whether the kettle contains water.",
        "It is not that the kettle contains water.",
        "The kettle lid is open."
    ]
}}
Unified action set:
[
    {{
        "action_name": "inspect the closed kettle for water and find it contains water",
        "precondition": [
            "The kettle is on a reachable surface.",
            "It is not that the kettle lid is open.",
            "It is not that it is known whether the kettle contains water."
        ],
        "effect": [
            "It is known whether the kettle contains water.",
            "The kettle contains water.",
            "The kettle lid is open."
        ]
    }}
]
Output:
```json
{{
    "matching_action_found": "false",
    "target_action": {{
        "action_name": "inspect the closed kettle for water and find it does not contain water",
        "precondition": [
            "The kettle is on a reachable surface.",
            "It is not that the kettle lid is open.",
            "It is not that it is known whether the kettle contains water."
        ],
        "effect": [
            "It is known whether the kettle contains water.",
            "It is not that the kettle contains water.",
            "The kettle lid is open."
        ]
    }}
}}
```

---

Output format:
Return a JSON object of the following form as a fenced JSON code block.

If the matching action is found:
```json
{{
    "matching_action_found": "true",
    "matching_action": {{"action_name": action_name, "precondition": [predicate1, predicate2, ...], "effect": [predicate1, predicate2, ...]}}
}}
```

If the matching action is not found:
```json
{{
    "matching_action_found": "false",
    "target_action": {{"action_name": action_name, "precondition": [predicate1, predicate2, ...], "effect": [predicate1, predicate2, ...]}}
}}
```

Now process the following target action and unified action set. First show your reasoning step by step, then output the final JSON object as the last fenced JSON block with no extra content after it:

Inputs:
- Target action (JSON object):
{target_action}

- Unified action set (JSON array of action objects):
{unified_action_set}
"""
