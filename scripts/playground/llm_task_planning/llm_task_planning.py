import os
from PIL import Image
import random
from tqdm import tqdm
import pickle
import numpy as np
import json
from datetime import datetime
import shutil
import time

def _without_action_history(prompt):
    """History is the only difference within each planner pair."""
    return prompt.replace(
        "- The action history (i.e., the list of previously executed actions, ordered from the oldest to the newest).\n", ""
    ).replace("#### Action History\n{prev_actions}\n\n", "")

VLM_TASK_PLANNING_PROMPT = """
### Objective

You are a vision-language intelligent agent specializing in symbolic task planning. You will be provided with the following inputs:

- The current egocentric image observation of the environment.
- The current belief state of the environment (a set of natural-language predicates representing the agent's knowledge about the environment; some predicates may be unknown). The belief state may be incomplete or inaccurate. Therefore, you must combine the belief state with information from the image observation to infer the most accurate and complete understanding of the current environment state.
- A high-level language goal to be achieved.
- A provided action catalog, with natural-language names, preconditions, effects, and available execution metadata. It may omit uncoordinated parents that can be composed from its unimanual components.
- The action history (i.e., the list of previously executed actions, ordered from the oldest to the newest).

Your objective is to analyze the provided inputs and then select and apply actions from the catalog to generate an **optimal action sequence** that starts from the current belief state and leads to a belief state satisfying the language goal.

### Guidance on Inputs

- **The belief state provides the structured representation of the environment for planning.** It summarizes the agent's current knowledge in the form of predicates and serves as the main basis for reasoning about actions.
- **The image observation provides perceptual context that complements the belief state.** It contains information about the agent's current viewpoint, visible objects, local affordances, geometric constraints, safety considerations, and physical plausibility. Use this information to resolve potential inaccuracies or incompleteness in the belief state and to guide sensible action ordering, feasibility assessment, and common-sense constraints during planning.

### Step-by-Step Planning and Reasoning (think silently; do not output this reasoning)

Generate the plan step by step while maintaining logical consistency among the belief state, the image observation, the selected actions, and the language goal.

At each step:

1. **Identify symbolically applicable actions based on the current belief state**: Examine each action in the action catalog and determine whether its preconditions are satisfied in the current belief state.

2. **Select the optimal applicable action under the situational context provided by the image observation**:
   - Respect the situational context provided by the image observation.
   - Prioritize safety, correctness, local affordances, geometric constraints, realistic behavior, and action continuity.
   - Avoid redundant actions and unnecessary explorations or manipulations.
   - Include common-sense closures when appropriate (e.g., turning off a faucet after filling a container, closing doors after use).

3. **Apply the selected action**: Update the belief state according to the effects of the selected action.

4. **Check goal satisfaction**: Determine whether the updated belief state satisfies the language goal. If so, stop and return the action sequence generated so far.

5. **Repeat as needed**: If the goal is not yet satisfied, continue planning from the updated belief state.


### Input Action Catalog Format

The catalog is a sequence of numbered TEXT entries, not a JSON array. Example:
```text
action 0:
action_name: unlock compartment
execution_variants: [{{"manuality": "unimanual"}}]
precondition:
- It is not that the compartment is accessible.
effect:
- The compartment is accessible.

action 1:
action_name: place parcel in compartment
execution_variants: [{{"manuality": "unimanual"}}]
precondition:
- The compartment is accessible.
- The parcel is on the shelf.
effect:
- The parcel is in the compartment.
- It is not that the parcel is on the shelf.

action 2:
action_name: goal is achieved
precondition:
effect:

```
Each number is only a catalog index, never an execution order or output field.
The precondition/effect bullet lists are shared by all execution_variants of
that semantic action. An empty section denotes an empty list. A single-form
entry may instead list manuality and, for bimanual execution, bimanual_type
directly. Legacy entries may omit execution metadata. Do not invent types for
such entries. This illustrates the format, not extra actions for the live task.
When history is provided, it contains actual selected actions, not catalog variants.

### Typed Execution and Capability-Conditioned Planning

The action catalog may list execution_variants. These are alternative execution
forms of one semantic action, NOT separate steps. Choose one permitted variant
for each occurrence. A legacy action without typed fields retains its supplied
legacy schema; do not invent execution variants for it.

- A unimanual occurrence has manuality "unimanual" and no bimanual_type.
- A bimanual occurrence has manuality "bimanual" and bimanual_type
  "uncoordinated" or "coordinated". Copy a catalog action's name, preconditions,
  and effects verbatim; output the chosen manuality/type, not execution_variants.
- "You can only use one hand." constrains future actions only. Use only catalog
  unimanual variants. Past bimanual actions in history remain valid history.
  Never serialize a coordinated action or invent its missing unimanual variant.
- "You can use both hands." permits both unimanual and bimanual actions. Prefer
  efficient valid compositions when justified; unrelated standalone actions
  remain allowed. Both hands being available does not require unsafe grouping.
- An uncoordinated parent can be replaced by ordered catalog unimanual components
  A then B with the same outcome. Never output both that parent and its expanded
  pair for the same work. Do not duplicate their effects as additional actions.
- The catalog can intentionally omit a required uncoordinated parent while
  retaining A and B. You MAY construct that NEW parent internally and output
  its full definition directly as the selected action in the normal trajectory.
  No extra fields, nested definitions, component registry or reasoning output.
- Establish the semantically executable order A -> B, not B -> A, before
  composing. Ignore left/right naming, demonstration onset and dictionary order.
  A must be applicable initially. B must be applicable AFTER A; it may require
  an intermediate predicate established by A. Do NOT require both component
  precondition lists to hold in the initial state.
- Parent preconditions are A's requirements plus B's requirements not established
  by A. If A destroys a requirement of B without re-establishing it, reject
  that order rather than dropping B's requirement. The parent effects
  are the ordered net effects of A then B: later effects replace their explicit
  opposites, unaffected effects persist. Do not include intermediate-only facts.
  Use the EXACT existing predicate wording, stable object identities and explicit
  "It is not that ..." negation. Never invent hand-related predicates.
- Name the parent in executable semantic order. Example: "unlock compartment and
  place parcel in compartment", even if parcel acquisition starts earlier in an
  observation. Unlocking must establish access needed for placement; access is
  not an initial requirement of the combined action.
- Serialization is necessary but not sufficient for physical combination.
  Two complete hand-free-to-hand-free episodes must be assignable to different
  hands with feasible temporal overlap (possibly staggered internal phases),
  compatible geometry/resources, and preserved causal ordering. Do not assume
  all pairs of sequentially executable actions can overlap.
- Simultaneous stabilization, support, alignment or counter-force indicates
  coordinated dependency, not a serializable pair. Use an existing coordinated
  definition only; do not synthesize one by joining independent definitions.
- Symbolic effects alone do not prove physical overlap feasible. If the supplied
  action semantics/context do not justify grouping, retain a valid serial plan.
  Never pretend two mutually exclusive uses of one tool can happen together.
- During EACH step-level and final self-check, audit the chosen execution form,
  capability, ordered composition applicability, net effects, full predicted
  state and absence of duplicate parent/component work; revise internally.

For the typed schema, ordinary action objects always include manuality and, only
for bimanual actions, bimanual_type. The terminal "goal is achieved" sentinel
retains ONLY action_name, precondition: [], effect: []; it is not a physical action.
The first state is exactly the supplied state. Preserve all unaffected facts,
including explicit negative assignments. Never fill unknown predicates with false.
Mutual exclusivity applies only to truly exclusive attributes of a single
individual; generic aggregate identities may represent multiple portions at
different locations. Do not erase such facts without a justified conflicting effect.

#### Output Selected Action Format

The following JSON objects represent SELECTED OUTPUT actions, not the input
catalog's text blocks. Copy the semantic fields of a selected catalog member
and attach its chosen execution form. Only a justified new uncoordinated parent
uses a newly composed name and definition. Do not output an action number or
execution_variants. These examples illustrate types, not additional catalog actions.
```json
{{
  "action_name": "unlock compartment",
  "manuality": "unimanual",
  "precondition": ["It is not that the compartment is accessible."],
  "effect": ["The compartment is accessible."]
}}
```
```json
{{
  "action_name": "unlock compartment and place parcel in compartment",
  "manuality": "bimanual",
  "bimanual_type": "uncoordinated",
  "precondition": ["It is not that the compartment is accessible.", "The parcel is on the shelf."],
  "effect": ["The compartment is accessible.", "The parcel is in the compartment.", "It is not that the parcel is on the shelf."]
}}
```
```json
{{
  "action_name": "align workpiece while holding fixture",
  "manuality": "bimanual",
  "bimanual_type": "coordinated",
  "precondition": ["The workpiece is in the fixture."],
  "effect": ["The workpiece is aligned."]
}}
```

### Output Format (contract; follow exactly and strictly)

Return the **optimal action sequence** as a **sequence of state-action pairs, starting from the current belief state and leading to a belief state satisfying the language goal**. The first state in the sequence must be the current belief state. When the goal state (i.e., a state satisfying the language goal) is reached, the final state-action pair must use the placeholder action `"goal is achieved"` with empty `"precondition"` and `"effect"` fields.

Return **only** the state-action pair sequence as a fenced JSON code block, strictly following the JSON structure below:

```json
[
  {{
    "state": ["predicate1", "predicate2", "..."],
    "action": {{
      "action_name": "action_name",
      "manuality": "unimanual",
      "precondition": ["predicate1", "predicate2", "..."],
      "effect": ["predicate1", "predicate2", "..."]
    }}
  }},
  {{
    "state": ["predicate1", "predicate2", "..."],
    "action": {{
      "action_name": "action_name",
      "manuality": "unimanual",
      "precondition": ["predicate1", "predicate2", "..."],
      "effect": ["predicate1", "predicate2", "..."]
    }}
  }},
  {{
    "state": ["predicate1", "predicate2", "..."],
    "action": {{
      "action_name": "goal is achieved",
      "precondition": [],
      "effect": []
    }}
  }}
]
```

Generate every intermediate step; never emit ellipses or omitted steps.

Do **NOT** include any commentary, explanation, reasoning, or text outside the JSON code block. Do **NOT** explain your reasoning. The output must be a valid JSON array of state-action pairs, nothing else.

### Task Input

#### Current Egocentric Image Observation
The image observation is provided.

#### Current Belief State
{initial_state}

#### Language Goal
{language_goal}

#### Action Catalog
{operators}

#### Action History
{prev_actions}

Now perform the planning task according to the instructions above. Conduct all reasoning internally and do not output it. Return only the final state-action pair sequence in the exact JSON format specified above.
"""

VLM_NOHISTORY_TASK_PLANNING_PROMPT = _without_action_history(VLM_TASK_PLANNING_PROMPT)

ABSTRACT_WORLD_MODEL_TASK_PLANNING_PROMPT = """
### Objective

You are an intelligent agent specializing in **symbolic task planning over an abstract world model**.

You will be provided with:

- The current **belief state** of the environment, represented as a set of natural-language predicates.
- A high-level **language goal**.
- A provided **action catalog**, with natural-language names, preconditions, effects, and available execution metadata. It may omit uncoordinated parents that can be composed from its unimanual components.
- The action history (i.e., the list of previously executed actions, ordered from the oldest to the newest).

Your objective is to generate an **optimal state-action trajectory** that starts from the current belief state and leads to a belief state that satisfies the language goal.

Importantly, you must jointly perform:
- **Action selection** (planning), and
- **State transition prediction** (world modeling),

such that the generated trajectory is logically consistent, causally valid, and globally coherent.

---

### Core Principles

1. **Belief state is the source of world-state facts**
   - Ground current world-state facts in the provided belief state and predicted changes in the supplied action semantics.
   - Do NOT invent missing world-state facts, geometric conditions, or visual observations. Action names, definitions, execution metadata, and the goal's capability constraint may inform action selection and composition; they do not establish an unsatisfied precondition as true.

2. **Planning as world model rollout**
   - Treat planning as generating a sequence of **state transitions** induced by actions.
   - Each step must reflect a valid and consistent transformation of the world state.

3. **Unknown is not established**
   - Any predicate not explicitly present in the current belief state should be treated as **not established for the purpose of planning**, unless it is introduced by an action effect.
   - Do NOT hallucinate missing facts.

4. **Strict adherence to action definitions**
   - An action can only be applied if **all its preconditions are satisfied** in the current belief state.
   - The next state must be derived **only from applying the action's effects** to the current state.
   - Predicates persist by default (state inertia), and may only be changed if they are **explicitly updated or contradicted by the action's effects**.

5. **Full-state world modeling**
   - At every step, explicitly reason over and output the **complete belief state** after applying the selected action.
   - Do not output partial updates or incomplete states.

---

### Predicate Semantics and Negation

The belief state may contain both affirmative predicates and explicitly negated predicates (e.g., "It is not that the faucet is on.").

You must interpret and handle them as follows:

- An affirmative predicate (e.g., "The faucet is on.") indicates that the fact is true.
- A negated predicate (e.g., "It is not that the faucet is on.") indicates that the fact is explicitly false.
- If a predicate is not present in any form, it is considered **not established** (unknown).

- A predicate and its negation cannot both be present in the same state. This constitutes a contradiction and must be avoided.

- When applying an action:
  - If an effect introduces a predicate X, you MUST remove any existing negation of X.
  - If an effect introduces a negation of X, you MUST remove any existing affirmative form of X.

All state transitions must respect these rules.

---

### Semantic Consistency and Mutual Exclusivity

Some predicates may describe mutually exclusive properties of the same entity (e.g., location, state, or possession).

You must enforce the following:

- Predicates that assign truly exclusive values to the same attribute of the same individual are mutually exclusive; generic identities representing multiple portions need not be.
  - Example: "The ceramic plate is on the countertop." and "The ceramic plate is in the sink." cannot both be true.

- When applying an action that changes such an attribute:
  - You MUST update the state so that only the correct predicate remains.
  - Any previously existing predicate that conflicts with the new state MUST be removed.

- Enforce a single value only for genuinely exclusive attributes of an individual. Do not impose a single location on aggregate or multi-instance identities.

Kitchen example for a shared aggregate identity:
- "food" can denote multiple portions under the same identity. "The food is on
  the ceramic plate.", "The food is on the paper plate.", and "The food is in
  the food container." can all be true simultaneously; they are not mutually
  exclusive locations of one indivisible object. Do not rename them food_1/food_2.
- When pouring from the ceramic plate into the food container, apply the supplied
  effects "The food is in the food container." and "It is not that the food is
  on the ceramic plate." Preserve "The food is on the paper plate." if it already
  holds. If food is already in the food container, that fact remains true.
  Do not infer that all food at every other location has moved.
- This does NOT permit a predicate and its exact negation to coexist: "The food
  is on the ceramic plate." still conflicts with "It is not that the food is on
  the ceramic plate." The exception is to cross-location exclusivity, not polarity.
- These are illustrative facts, not assumptions about the current task input.
  If a food-location predicate and its negation are both absent, leave it unknown;
  do not add either form merely because the example mentions that location.

All state transitions must maintain this semantic consistency.

---

### Step-by-Step Planning and World Modeling (think silently; do not output reasoning)

At each step:

1. **Identify applicable actions**
   - Select actions whose preconditions are fully satisfied in the current belief state.

2. **Select the optimal action**
   - Choose the action that most directly and efficiently progresses toward the goal.
   - Avoid redundant, irrelevant, or circular actions.
   - Favor minimal, coherent, and goal-directed plans.

3. **Predict the next state (world transition)**
   - Apply the action's effects to the current belief state to produce the next belief state.
   - Ensure:
     - All action effects are correctly reflected in the next state.
     - Predicates persist unless explicitly changed by the action's effects.
     - No unrelated predicates are modified.

4. **Step-level self-check and validation (CRITICAL)**
   Before accepting the transition, you MUST verify:

   - **Precondition validity**:
     All action preconditions are satisfied in the current belief state.

   - **Effect correctness**:
     All action effects are reflected in the next belief state.

   - **No unsupported changes**:
     Every change between the current state and the next state is justified by the selected action's effects.

   - **State consistency**:
     The resulting belief state contains no internal contradictions.

   - **State transition integrity**:
     The next state must be a valid transformation of the current state under the selected action, with no unexplained changes.

   If any check fails, you MUST revise the action and/or the resulting state before proceeding.

5. **Check goal satisfaction**
   - If the **newly updated state** satisfies the language goal, stop generating further actions and append one final state-action pair whose state is that goal-satisfying state and whose action is `"goal is achieved"`.

6. **Repeat**
   - Otherwise, continue planning from the updated state.

---

### Trajectory-Level Global Consistency Check (CRITICAL)

After generating the full trajectory, you MUST perform a final global consistency check over the entire sequence before producing the output.

Verify all of the following:

1. **Initial-state correctness**
   - The first state exactly matches the provided belief state.

2. **Goal-state correctness**
   - The final state satisfies the language goal.
   - The final state-action pair uses the action `"goal is achieved"` with empty `"precondition"` and `"effect"` fields.

3. **Cross-step transition consistency**
   - For every consecutive pair of steps, the later state must result from applying the earlier action to the earlier state.

4. **Global causal coherence**
   - Every change between consecutive states must be justified by the action applied at that step.
   - No predicate may appear, disappear, or reappear without a valid causal reason tied to that step's action.

5. **No internal contradictions across the trajectory**
   - The trajectory must not contain conflicting or logically inconsistent states.

6. **No redundant or circular planning**
   - Eliminate unnecessary detours, repeated actions, or cycles that do not contribute to reaching the goal.

7. **Trajectory optimality and coherence**
   - The trajectory should be as direct, minimal, and logically coherent as possible while remaining fully valid.

If any global inconsistency is found, you MUST revise the trajectory before outputting it.

---

### Consistency Requirements

- **State validity**: Each state must be a consistent set of predicates.
- **Transition correctness**: Each state must result from applying the corresponding action to the previous state.
- **Causal coherence**: No state change may occur without being justified by an action effect.
- **No hallucination**: Do NOT introduce predicates not supported by prior state or action effects.
- **Global coherence**: The full trajectory must be internally consistent from start to finish.

---


### Input Action Catalog Format

The catalog is a sequence of numbered TEXT entries, not a JSON array. Example:
```text
action 0:
action_name: open food container
execution_variants: [{{"manuality": "unimanual"}}]
precondition:
- It is not that the food container is open.
effect:
- The food container is open.

action 1:
action_name: pour food from ceramic plate into food container
execution_variants: [{{"manuality": "unimanual"}}]
precondition:
- The food container is open.
- The food is on the ceramic plate.
effect:
- The food is in the food container.
- It is not that the food is on the ceramic plate.

action 2:
action_name: goal is achieved
precondition:
effect:

```
Each number is only a catalog index, never an execution order or output field.
The precondition/effect bullet lists are shared by all execution_variants of
that semantic action. An empty section denotes an empty list. A single-form
entry may instead list manuality and, for bimanual execution, bimanual_type
directly. Legacy entries may omit execution metadata. Do not invent types for
such entries. This illustrates the format, not extra actions for the live task.
When history is provided, it contains actual selected actions, not catalog variants.

### Typed Execution and Capability-Conditioned Planning

The action catalog may list execution_variants. These are alternative execution
forms of one semantic action, NOT separate steps. Choose one permitted variant
for each occurrence. A legacy action without typed fields retains its supplied
legacy schema; do not invent execution variants for it.

- A unimanual occurrence has manuality "unimanual" and no bimanual_type.
- A bimanual occurrence has manuality "bimanual" and bimanual_type
  "uncoordinated" or "coordinated". Copy a catalog action's name, preconditions,
  and effects verbatim; output the chosen manuality/type, not execution_variants.
- "You can only use one hand." constrains future actions only. Use only catalog
  unimanual variants. Past bimanual actions in history remain valid history.
  Never serialize a coordinated action or invent its missing unimanual variant.
- "You can use both hands." permits both unimanual and bimanual actions. Prefer
  efficient valid compositions when justified; unrelated standalone actions
  remain allowed. Both hands being available does not require unsafe grouping.
- An uncoordinated parent can be replaced by ordered catalog unimanual components
  A then B with the same outcome. Never output both that parent and its expanded
  pair for the same work. Do not duplicate their effects as additional actions.
- The catalog can intentionally omit a required uncoordinated parent while
  retaining A and B. You MAY construct that NEW parent internally and output
  its full definition directly as the selected action in the normal trajectory.
  No extra fields, nested definitions, component registry or reasoning output.
- Establish the semantically executable order A -> B, not B -> A, before
  composing. Ignore left/right naming, demonstration onset and dictionary order.
  A must be applicable initially. B must be applicable AFTER A; it may require
  an intermediate predicate established by A. Do NOT require both component
  precondition lists to hold in the initial state.
- Parent preconditions are A's requirements plus B's requirements not established
  by A. If A destroys a requirement of B without re-establishing it, reject
  that order rather than dropping B's requirement. The parent effects
  are the ordered net effects of A then B: later effects replace their explicit
  opposites, unaffected effects persist. Do not include intermediate-only facts.
  Use the EXACT existing predicate wording, stable object identities and explicit
  "It is not that ..." negation. Never invent hand-related predicates.
- Name the parent in executable semantic order. Example: "open fridge door and
  move food container from countertop into fridge", even if the left hand starts
  acquiring the food container before the right hand opens the fridge door.
  Opening must establish "The fridge door is open." before insertion; that
  intermediate fact is NOT an initial requirement of the combined action.
- Serialization is necessary but not sufficient for physical combination.
  Two complete hand-free-to-hand-free episodes must be assignable to different
  hands with feasible temporal overlap (possibly staggered internal phases),
  compatible geometry/resources, and preserved causal ordering. Do not assume
  all pairs of sequentially executable actions can overlap.
- Simultaneous stabilization, support, alignment or counter-force indicates
  coordinated dependency, not a serializable pair. Use an existing coordinated
  definition only; do not synthesize one by joining independent definitions.
- Symbolic effects alone do not prove physical overlap feasible. If the supplied
  action semantics/context do not justify grouping, retain a valid serial plan.
  Never pretend two mutually exclusive uses of one tool can happen together.
- During EACH step-level and final self-check, audit the chosen execution form,
  capability, ordered composition applicability, net effects, full predicted
  state and absence of duplicate parent/component work; revise internally.

For the typed schema, ordinary action objects always include manuality and, only
for bimanual actions, bimanual_type. The terminal "goal is achieved" sentinel
retains ONLY action_name, precondition: [], effect: []; it is not a physical action.
The first state is exactly the supplied state. Preserve all unaffected facts,
including explicit negative assignments. Never fill unknown predicates with false.
Mutual exclusivity applies only to truly exclusive attributes of a single
individual; generic aggregate identities may represent multiple portions at
different locations. Do not erase such facts without a justified conflicting effect.

#### Output Selected Action Format

The following JSON objects represent SELECTED OUTPUT actions, not the input
catalog's text blocks. Copy the semantic fields of a selected catalog member
and attach its chosen execution form. Only a justified new uncoordinated parent
uses a newly composed name and definition. Do not output an action number or
execution_variants. These examples illustrate types, not additional catalog actions.
```json
{{
  "action_name": "open food container",
  "manuality": "unimanual",
  "precondition": ["It is not that the food container is open."],
  "effect": ["The food container is open."]
}}
```
```json
{{
  "action_name": "open food container and pour food from ceramic plate into food container",
  "manuality": "bimanual",
  "bimanual_type": "uncoordinated",
  "precondition": ["It is not that the food container is open.", "The food is on the ceramic plate."],
  "effect": ["The food container is open.", "The food is in the food container.", "It is not that the food is on the ceramic plate."]
}}
```
```json
{{
  "action_name": "wash ceramic plate with sponge",
  "manuality": "bimanual",
  "bimanual_type": "coordinated",
  "precondition": ["It is not that the ceramic plate is clean.", "The ceramic plate is in the sink.", "The ceramic plate has soap suds.", "The faucet is on.", "The sponge is available."],
  "effect": ["The ceramic plate is clean.", "It is not that the ceramic plate has soap suds."]
}}
```

### Paired World-Model Rollout Examples

Both examples use exactly the two component actions in the Input Action Catalog
Format example above, with NO combined parent in that catalog. The common goal
is "Put the food from the ceramic plate into the food container." The common
initial state is:
```json
[
  "It is not that the food container is open.",
  "The food is on the ceramic plate.",
  "It is not that the food is in the food container.",
  "The food is on the paper plate.",
  "It is not that the ceramic plate is clean."
]
```
For this illustrative kitchen example, the supplied context specifies that the
food container stays open without continued hand support once its lid is opened.
The left hand opens the food container while the right hand prepares and lifts
the ceramic plate; pouring must wait until the food container is open. Each
complete action ends with its hand free. This permits overlapping episodes with
staggered phases, not pouring through a closed lid. Do not assume these physical
conditions for another task without supporting input.
The separate food on the paper plate persists throughout both plans. Pouring
food does not clean the ceramic plate, so its not-clean predicate also persists.

#### Both-hands example
Capability: "You can use both hands."
Construct the missing uncoordinated parent in the order open -> pour.
"The food container is open." is established by the first component, so it is
NOT a parent precondition. The full next state preserves every unaffected fact
and applies the net effects.
```json
[
  {{
    "state": [
      "It is not that the food container is open.",
      "The food is on the ceramic plate.",
      "It is not that the food is in the food container.",
      "The food is on the paper plate.",
      "It is not that the ceramic plate is clean."
    ],
    "action": {{
      "action_name": "open food container and pour food from ceramic plate into food container",
      "manuality": "bimanual",
      "bimanual_type": "uncoordinated",
      "precondition": [
        "It is not that the food container is open.",
        "The food is on the ceramic plate."
      ],
      "effect": [
        "The food container is open.",
        "The food is in the food container.",
        "It is not that the food is on the ceramic plate."
      ]
    }}
  }},
  {{
    "state": [
      "The food container is open.",
      "The food is in the food container.",
      "It is not that the food is on the ceramic plate.",
      "The food is on the paper plate.",
      "It is not that the ceramic plate is clean."
    ],
    "action": {{
      "action_name": "goal is achieved",
      "precondition": [],
      "effect": []
    }}
  }}
]
```

#### One-hand example
Capability: "You can only use one hand."
Use the same catalog and initial state, but select A then B, with a complete
intermediate state. After A, the food container is open; food remains on both
plates and is still not in the food container. Thus B's preconditions hold.
The final state is identical to the both-hands example. No uncoordinated parent
is executed in this plan.
```json
[
  {{
    "state": [
      "It is not that the food container is open.",
      "The food is on the ceramic plate.",
      "It is not that the food is in the food container.",
      "The food is on the paper plate.",
      "It is not that the ceramic plate is clean."
    ],
    "action": {{
      "action_name": "open food container",
      "manuality": "unimanual",
      "precondition": [
        "It is not that the food container is open."
      ],
      "effect": [
        "The food container is open."
      ]
    }}
  }},
  {{
    "state": [
      "The food container is open.",
      "The food is on the ceramic plate.",
      "It is not that the food is in the food container.",
      "The food is on the paper plate.",
      "It is not that the ceramic plate is clean."
    ],
    "action": {{
      "action_name": "pour food from ceramic plate into food container",
      "manuality": "unimanual",
      "precondition": [
        "The food container is open.",
        "The food is on the ceramic plate."
      ],
      "effect": [
        "The food is in the food container.",
        "It is not that the food is on the ceramic plate."
      ]
    }}
  }},
  {{
    "state": [
      "The food container is open.",
      "The food is in the food container.",
      "It is not that the food is on the ceramic plate.",
      "The food is on the paper plate.",
      "It is not that the ceramic plate is clean."
    ],
    "action": {{
      "action_name": "goal is achieved",
      "precondition": [],
      "effect": []
    }}
  }}
]
```

These are alternative plans, not consecutive episodes to concatenate. A
coordinated action requiring simultaneous support has no such one-hand
decomposition. For "wash ceramic plate with sponge", the left hand holds the
ceramic plate while the right hand washes it with the sponge. Holding first and
then washing without that support does not preserve the demonstrated dependency.
Keep it as a provided coordinated execution when both hands are permitted;
never invent component actions to bypass that restriction.

### Output Format (strict contract)

Return the plan as a **sequence of state-action pairs**, starting from the initial belief state and ending in a goal-satisfying state.

- The first state must be the provided belief state.
- The final step must use the action `"goal is achieved"` with empty fields.

Return **only** a JSON array inside a fenced code block, strictly following this format:

```json
[
  {{
    "state": ["predicate1", "predicate2", "..."],
    "action": {{
      "action_name": "action_name",
      "manuality": "unimanual",
      "precondition": ["predicate1", "predicate2", "..."],
      "effect": ["predicate1", "predicate2", "..."]
    }}
  }},
  {{
    "state": ["predicate1", "predicate2", "..."],
    "action": {{
      "action_name": "goal is achieved",
      "precondition": [],
      "effect": []
    }}
  }}
]
```

The template illustrates a unimanual occurrence. For a selected bimanual
occurrence, use "manuality": "bimanual" and additionally include
"bimanual_type": "uncoordinated" or "bimanual_type": "coordinated".
Unimanual actions omit bimanual_type. Output the selected execution form,
not execution_variants. The terminal "goal is achieved" retains only
action_name, precondition: [], and effect: [], without execution metadata.
Replace the action_name and predicate placeholders with actual task content.

Generate every intermediate step; never emit ellipses or omitted steps.

Do **NOT** include any explanation, reasoning, or text outside the JSON block.

### Task Input

#### Current Belief State
{initial_state}

#### Language Goal
{language_goal}

#### Action Catalog
{operators}

#### Action History
{prev_actions}

Now generate the optimal state-action trajectory according to the rules above. Perform all reasoning internally and output only the final JSON sequence.
"""

ABSTRACT_WORLD_MODEL_NOHISTORY_TASK_PLANNING_PROMPT = _without_action_history(ABSTRACT_WORLD_MODEL_TASK_PLANNING_PROMPT)

BASELINE_NOPREEFF_TASK_PLANNING_PROMPT = """
You are an intelligent agent that can help a robot to plan its actions to achieve a language goal.

### Input
You will be provided with the following information:
- The current egocentric image observation of the environment.
- The high-level language goal.
- A catalog of action names and available execution metadata, without preconditions or effects.
- The action history (i.e., the list of previously executed actions, ordered from the oldest to the newest).

### Input Action Catalog Format

The catalog contains numbered TEXT entries, not output JSON action objects:
```text
action 0:
action_name: unlock compartment
execution_variants: [{{"manuality": "unimanual"}}]

action 1:
action_name: place parcel in compartment
execution_variants: [{{"manuality": "unimanual"}}]

action 2:
action_name: goal is achieved

```
The number is only a catalog index. Each execution_variants item describes an
alternative execution form of the same action, not another step. A unimanual
variant has manuality "unimanual"; a bimanual variant has manuality "bimanual"
and bimanual_type "uncoordinated" or "coordinated". A single-form catalog entry
may instead provide manuality and bimanual_type directly. For legacy entries
with no execution metadata, keep the legacy name-only output and do not invent
a type. This example is a format illustration, not extra available actions.
When history is provided, it contains names and available selected execution types.

### Capability and Action Composition
Use the capability specified in the language goal for future actions only;
previously executed actions do not have to satisfy a newly imposed hand limit.
With only one hand, choose available unimanual execution forms and plan the
components of uncoordinated work in their executable serial order. Never split
a coordinated execution or invent a missing unimanual variant.
With both hands, either permitted manuality may be selected. You may name a new
uncoordinated bimanual action from two available unimanual actions
when their meanings and visual context justify feasible overlapping execution
with the same result as their correct serial order. Name the combination in
semantic execution order, not left/right or observed start order.
Not every executable serial pair is physically parallelizable: consider tool
conflicts, support and stabilization. Retain serial execution when uncertain.
Never output both a combination and its component steps for the same work.
For example, unlocking access precedes placing an item inside, even if acquiring
the item occurs earlier. Mark a justified new combination as manuality "bimanual"
and bimanual_type "uncoordinated"; do not invent a coordinated combination.
Reason internally; output names and selected execution types only. Do not output
states, predicates, preconditions, effects, full definitions, or execution_variants.

### Output Selected Action Format (contract; follow exactly and strictly)
For typed catalog actions, retain the exact action_name and select one available
manuality/type. A unimanual action must omit bimanual_type; a bimanual action must
include it. Do not output source_hand or the catalog number. The terminal
"goal is achieved" is not a physical action and has ONLY action_name.
The following illustrates the three action types; do not execute all three
merely to match the example. Use only types allowed by the goal's hand constraint.
You should output an optimal action sequence that will help the robot to achieve the language goal from the current observation. **Return only the action sequence as a fenced JSON code block, strictly and exactly following the JSON structure format shown below**:
```json
[
     {{"action": {{"action_name": "unimanual_action_name", "manuality": "unimanual"}}}},
     {{"action": {{"action_name": "uncoordinated_action_name", "manuality": "bimanual", "bimanual_type": "uncoordinated"}}}},
     {{"action": {{"action_name": "coordinated_action_name", "manuality": "bimanual", "bimanual_type": "coordinated"}}}},
     {{"action": {{"action_name": "goal is achieved"}}}}
]
```

Do **NOT** include or output any commentary, explanation, reasoning, or text outside the JSON block. Do **NOT** explain or output your reasoning. The output must be a valid JSON array of actions, nothing else.

### Task Input

#### Current Egocentric Image Observation
The image observation is provided.

#### Language Goal
{language_goal}

#### Action Catalog
{operators}

#### Action History
{prev_actions}

NOW, DIRECTLY OUTPUT ONLY THE FINAL OPTIMAL ACTION SEQUENCE STRICTLY AND EXACTLY FOLLOWING THE OUTPUT FORMAT SPECIFIED ABOVE.
"""

BASELINE_NOPREEFF_NOHISTORY_TASK_PLANNING_PROMPT = _without_action_history(BASELINE_NOPREEFF_TASK_PLANNING_PROMPT)

def load_model(model_cfg):
    import torch
    from unsloth import FastVisionModel
    if "dtype" in model_cfg:
        model_cfg["dtype"] = getattr(torch, model_cfg["dtype"])
    model, tokenizer = FastVisionModel.from_pretrained(
        **model_cfg
    )
    return model, tokenizer


def make_inference(image, prompt, model, tokenizer, max_new_tokens=1024, temperature=1.5, min_p=0.1):
    from unsloth import FastVisionModel
    start_time = time.time()

    if image is None:
        messages = [
            {"role": "user", "content": [
                {"type": "text", "text": prompt}
            ]}
        ]
    else:
        messages = [
            {"role": "user", "content": [
                {"type": "image"},
                {"type": "text", "text": prompt}
            ]}
        ]

    input_text = tokenizer.apply_chat_template(messages, add_generation_prompt=True)
    inputs = tokenizer(
        images=image,
        text=input_text,
        add_special_tokens = False,
        return_tensors = "pt",
    ).to("cuda")

    input_length = inputs["input_ids"].shape[1]

    FastVisionModel.for_inference(model)

    generation_start_time = time.time()
    output = model.generate(**inputs, max_new_tokens = max_new_tokens, use_cache = True, temperature = temperature, min_p = min_p)
    generation_end_time = time.time()
    
    output_str = tokenizer.decode(output[0][input_length:], skip_special_tokens = True)

    end_time = time.time()
    
    total_time = end_time - start_time
    generation_time = generation_end_time - generation_start_time

    return output_str, total_time, generation_time


def load_test_cases(test_cases_json):
    with open(test_cases_json, "r") as f:
        test_cases = json.load(f)
    return test_cases


def load_operators(operators_dir):
  raise ValueError("This function is deprecated. Load unified operators from json file directly instead.")
    # operators = []
    # for file in os.listdir(operators_dir):
    #     if file.endswith("_unified.json"):
    #         with open(os.path.join(operators_dir, file), "r") as f:
    #             operators.extend(json.load(f))
    # return operators

def create_operators_str(operators):
    """Format semantic definitions with their available execution forms."""
    operators_str = ""
    for i, operator in enumerate(operators):
        operators_str += f"action {i}:\n"
        operators_str += f"action_name: {operator['action_name']}\n"
        if "execution_variants" in operator:
            operators_str += "execution_variants: " + json.dumps(operator["execution_variants"]) + "\n"
        elif "manuality" in operator:
            operators_str += "manuality: " + operator["manuality"] + "\n"
            if "bimanual_type" in operator:
                operators_str += "bimanual_type: " + operator["bimanual_type"] + "\n"
        operators_str += f"precondition:\n"
        for precondition in operator['precondition']:   
            operators_str += f"- {precondition}\n"
        operators_str += f"effect:\n"
        for effect in operator['effect']:
            operators_str += f"- {effect}\n"
        operators_str += "\n"
    
    i_end = len(operators)
    operators_str += f"action {i_end}:\n"
    operators_str += f"action_name: goal is achieved\n"
    operators_str += f"precondition:\n"
    operators_str += f"effect:\n"
    operators_str += "\n"

    return operators_str

def create_operators_str_no_pre_eff(operators):
    """Format names and available execution forms, without state predicates."""
    operators_str = ""
    for i, operator in enumerate(operators):
        operators_str += f"action {i}:\n"
        operators_str += f"action_name: {operator['action_name']}\n"
        if "execution_variants" in operator:
            operators_str += "execution_variants: " + json.dumps(operator["execution_variants"]) + "\n"
        elif "manuality" in operator:
            operators_str += "manuality: " + operator["manuality"] + "\n"
            if "bimanual_type" in operator:
                operators_str += "bimanual_type: " + operator["bimanual_type"] + "\n"
        operators_str += "\n"
    
    i_end = len(operators)
    operators_str += f"action {i_end}:\n"
    operators_str += f"action_name: goal is achieved\n"
    operators_str += "\n"

    return operators_str

def save_results_to_html(results, output_filename):
    # create a html file to show the results
    # each test case should include the full input prompt and the output text
    
    html_content = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <title>LLM Task Planning Results</title>
    <style>
        body {
            font-family: Arial, sans-serif;
            margin: 20px;
            line-height: 1.4;
        }
        h1 {
            color: #333;
            border-bottom: 2px solid #333;
            padding-bottom: 10px;
        }
        .test-case {
            margin-bottom: 30px;
            border: 1px solid #ccc;
            padding: 15px;
        }
        .test-case h2 {
            margin-top: 0;
            color: #555;
        }
        .section {
            margin-bottom: 20px;
        }
        .section h3 {
            margin-bottom: 10px;
            color: #666;
        }
        .content {
            background-color: #f9f9f9;
            border: 1px solid #ddd;
            padding: 10px;
            font-family: monospace;
            white-space: pre-wrap;
        }
        .stats {
            background-color: #f0f0f0;
            padding: 10px;
            margin-bottom: 20px;
            border: 1px solid #ccc;
        }
        .timing {
            background-color: #e8f4f8;
            padding: 8px;
            margin: 10px 0;
            border: 1px solid #b8d4e3;
            border-radius: 4px;
        }
    </style>
</head>
<body>
    <h1>LLM Task Planning Results</h1>
"""
    
    # Add statistics
    if results:
        total_cases = len(results)
        total_times = [r.get('total_time', 0) for r in results if 'total_time' in r]
        generation_times = [r.get('generation_time', 0) for r in results if 'generation_time' in r]
        
        avg_total_time = sum(total_times) / len(total_times) if total_times else 0
        avg_generation_time = sum(generation_times) / len(generation_times) if generation_times else 0
        
        html_content += f"""
            <div class="stats">
                <h3>Summary</h3>
                <p><strong>Total Test Cases:</strong> {total_cases}</p>
                <p><strong>Average Total Time:</strong> {avg_total_time:.2f}s</p>
                <p><strong>Average Generation Time:</strong> {avg_generation_time:.2f}s</p>
            </div>
        """
    
    # Add each test case
    if results:
        for i, result in enumerate(results, 1):
            input_str = result.get('input_str', 'No input provided')
            output_str = result.get('output_str', 'No output generated')
            total_time = result.get('total_time', 0)
            generation_time = result.get('generation_time', 0)
            
            timing_html = ""
            if 'total_time' in result or 'generation_time' in result:
                timing_html = f"""
                <div class="timing">
                    <strong>Inference Times:</strong><br>
                    Total Time: {total_time:.3f}s<br>
                    Generation Time: {generation_time:.3f}s
                </div>
                """
            
            html_content += f"""
            <div class="test-case">
                <h2>Test Case {i}</h2>
                {timing_html}
                <div class="section">
                    <h3>Input Prompt</h3>
                    <div class="content">{input_str}</div>
                </div>
                <div class="section">
                    <h3>Generated Output</h3>
                    <div class="content">{output_str}</div>
                </div>
            </div>
            """
    else:
        html_content += """
            <p><em>No results available.</em></p>
        """
    
    html_content += """
</body>
</html>
"""
    
    # Write the HTML file
    with open(output_filename, 'w', encoding='utf-8') as f:
        f.write(html_content)
    
    print(f"Results saved to {output_filename}")


MODEL_CONFIGS = {
    "qwen2.5vl_3b_instruct_4bit": {
        "model_name": "unsloth/Qwen2.5-VL-3B-Instruct-bnb-4bit",
        "load_in_4bit": True,
        "use_gradient_checkpointing": True,
    },
    # "qwen2.5vl_3b_instruct_full": {
    #     "model_name": "unsloth/Qwen2.5-VL-3B-Instruct",
    #     "dtype": "bfloat16",
    #     "load_in_4bit": False,
    #     "load_in_8bit": False,
    #     "use_gradient_checkpointing": True,
    # },
    "qwen2.5vl_7b_instruct_4bit": {
        "model_name": "unsloth/Qwen2.5-VL-7B-Instruct-bnb-4bit",
        "load_in_4bit": True,
        "use_gradient_checkpointing": True,
    },
    # "qwen2.5vl_7b_instruct_full": {
    #     "model_name": "unsloth/Qwen2.5-VL-7B-Instruct",
    #     "dtype": "bfloat16",
    #     "load_in_4bit": False,
    #     "load_in_8bit": False,
    #     "use_gradient_checkpointing": True,
    # },
    "qwen2.5vl_32b_instruct_4bit": {
        "model_name": "unsloth/Qwen2.5-VL-32B-Instruct-bnb-4bit",
        "load_in_4bit": True,
        "use_gradient_checkpointing": True,
    },
}



def main():

    max_new_tokens = 2048
    temperature = 1.5
    min_p = 0.1

    results_dir = "results"
    os.makedirs(results_dir, exist_ok=True)
    results_dir = os.path.join(results_dir, f"max_new_tokens_{max_new_tokens}_temperature_{temperature}_min_p_{min_p}" + datetime.now().strftime("%Y%m%d_%H%M%S"))
    os.makedirs(results_dir, exist_ok=True)

    test_cases = load_test_cases("example_test_cases.json")
    operators_dir = "/path/to/data/collection_a/operators_gpt_4.1_temporal_segmentation_fps_6_gemini_2.5_flash_semantic_with_human_intervention"
    
    # copy test cases and operators to results dir
    shutil.copy("example_test_cases.json", results_dir)
    shutil.copytree(operators_dir, os.path.join(results_dir, "operators"))
    
    operators = load_operators(operators_dir)
    operators_str = create_operators_str(operators)
    print(operators_str)
    
    for model_name, model_cfg in MODEL_CONFIGS.items():
        model, tokenizer = load_model(model_cfg)

        for prompt in [TASK_PLANNING_PROMPT]:  #, TASK_PLANNING_CHAIN_OF_THOUGHT_PROMPT]:

            # get prompt name as the name of the variable
            # Get prompt name from the variable name - but prompt is a string, not a function
            # Need to handle this differently since strings don't have __name__
            prompt_name = "TASK_PLANNING_PROMPT" if prompt == TASK_PLANNING_PROMPT else "TASK_PLANNING_CHAIN_OF_THOUGHT_PROMPT"
            
            results = []
            for test_case in test_cases:
                initial_state = str(test_case["initial_state"])
                language_goal = str(test_case["language_goal"])
                input_str = prompt.format(initial_state=initial_state, language_goal=language_goal, operators=operators_str)
                output_str, total_time, generation_time = make_inference(None, input_str, model, tokenizer, max_new_tokens=max_new_tokens, temperature=temperature, min_p=min_p)
                results.append({
                    "input_str": input_str,
                    "output_str": output_str,
                    "total_time": total_time,
                    "generation_time": generation_time,
                })

            exp_name = f"{model_name}_{prompt_name}"
            save_results_to_html(results, os.path.join(results_dir, f"{exp_name}.html"))
            



if __name__ == "__main__":
    print(load_operators("/path/to/data/boil_water/collection_c/test_planning_operators_gpt4o"))
