FORWARD_PASS_PROMPT = """
You are an intelligent assistant with strong commonsense reasoning abilities.

# Task
You will be given a sequence of actions that are performed to complete an everyday task.
For each action, you will see its description, precondition, and effect.
Preconditions and effects are expressed as predicates, which are atomic statements that are either true or false.

Your job is to infer a plausible sequence of world states based on the entire action list,
the listed preconditions/effects, and your commonsense knowledge.
Each state is a set of predicates that hold immediately before an action executes;  
one additional state describes the world after the final action.

# Step-by-Step Reasoning (three passes)
1. Overview pass - Read through the whole action list once and write a one-sentence summary of the task.

2. Forward pass  
   a. First State S_1 (before the first action A_1) = all preconditions of the first action.  
   b. For every subsequent state i≥2, construct the state S_i as  
      (1). Effects of action A_{{i-1}}  
      (2). Preconditions of action A_i  
      (3). Copy over predicates from S_{{i-1}} that are not affected by A_{{i-1}}
      (4). Remove or overwrite any predicates that conflict with the new effects, using commonsense where necessary. For example: If a block was "in location 1" in S_{{i-1}}, but is "in location 2" in the effects of A_{{i-1}}, then "in location 1" should be removed from S_i, even when "not in location a" is missing from the effect of the A_{{i-1}}.
   c. After the last action, build the final state by taking  
      (1). Effects of action A_{{i-1}}  
      (2). Copy over predicates from S_{{i-1}} that are not affected by A_{{i-1}}
      (3). Remove or overwrite any predicates that conflict with the new effects, using commonsense where necessary. For example: If a block was "in location 1" in S_{{i-1}}, but is "in location 2" in the effects of A_{{i-1}}, then "in location 1" should be removed from S_i, even when "not in location a" is missing from the effect of the A_{{i-1}}.

# Output Format

```json
[
  {{
    "state": 0,
    "predicates": [
      "on(A, table)",
      "handempty",
      "clear(B)"
    ],
    "action": "Pick up A from table"
  }},
  ...
  {{
    "state": 2,
    "predicates": [
      "on(A, B)",
      "handempty"
    ],
    "action": "final state"
  }}
]
```

# Input
## Action sequence
{operators}

Let's generate the sequence of states one by one starting from the the first action. Strictly follow Reasoning Step 1 and 2. Present your reasoning for each substep of Reasoning Step 2.

Output the state for No.{action_number} action {action_name}.
"""

FORWARD_PASS_PROMPT_CONTINUE = """
Let's continue to generate the sequence of states. Strictly follow Reasoning Step 1 and 2. Present your reasoning for each substep of Reasoning Step 2.

Output the state for No.{action_number} action {action_name}.
"""

FORWARD_PASS_PROMPT_FINAL = """
Let's generate the final state. Strictly follow Reasoning Step 1 and 2. Present your reasoning for each substep of Reasoning Step 2.

Output the final state.
"""

BACKWARD_PASS_PROMPT = """
You are an intelligent assistant with strong commonsense reasoning abilities. You will strictly follow the provided guidelines and be more careful in your reasoning and answer.

# Task
You will be given a sequence of actions that are performed to complete an everyday task.
For each action, you will see its description, precondition, and effect.
Preconditions and effects are expressed as predicates, which are atomic statements that are either true or false.

Your job is to infer a plausible sequence of world states based on the entire action list,
the listed preconditions/effects, and your commonsense knowledge.
Each state is a set of predicates that hold immediately before an action executes;  
one additional state describes the world after the final action.

# Step-by-Step Reasoning (three passes)
1. Overview pass - Read through the whole action list once and write a one-sentence summary of the task.

2. Forward pass  
   a. First State S_1 (before the first action A_1) = all preconditions of the first action.  
   b. For every subsequent state i≥2, construct the state S_i as  
      (1). Effects of action A_{{i-1}}  
      (2). Preconditions of action A_i  
      (3). Copy over predicates from S_{{i-1}} that are not affected by A_{{i-1}}
      (4). Remove or overwrite any predicates that conflict with the new effects, using commonsense where necessary. For example: If a block was "in location 1" in S_{{i-1}}, but is "in location 2" in the effects of A_{{i-1}}, then "in location 1" should be removed from S_i, even when "not in location a" is missing from the effect of the A_{{i-1}}.
   c. After the last action, build the final state by taking  
      (1). Effects of action A_{{i-1}}  
      (2). Copy over predicates from S_{{i-1}} that are not affected by A_{{i-1}}
      (3). Remove or overwrite any predicates that conflict with the new effects, using commonsense where necessary. For example: If a block was "in location 1" in S_{{i-1}}, but is "in location 2" in the effects of A_{{i-1}}, then "in location 1" should be removed from S_i, even when "not in location a" is missing from the effect of the A_{{i-1}}.

3. Backward pass - Starting from the final state, go backward through the sequence of actions. Let's start from the second last state. For each state S_i and action A_i:
   a. Begin with the S_i from the forward pass.
   b. Copy all predicates from S_{{i+1}} from the backward pass (you can find it in the previous round of conversation) that are unaffected by A_i into S_i, if they are not already present.
   c. For any predicate that appears in the effect of A_i but not in S_i, infer that its negation must have been true in S_i and ADD the negation to S_i. A PREDICATE IS ALWAYS AN AFFIRMATIVE STATEMENT, TREATED AS AN INDIVISIBLE UNIT. THE NEGATION OF A PREDICATE MUST ALWAYS BE EXPRESSED AS: "It is not that [predicate]." —- THE NEGATIVE PREFIX "It is not that" PLUS THE PREDICATE AS THE AFFIRMATIVE CLAUSE. PLEASE STRICTLY FOLLOW THIS STEP C.
      (1). Example: If A_i adds "The kettle is powered on.", then S_i SHOULD INCLUDE "It is not that the kettle is powered on."
      (2). Use commonsense defaults and persistence (i.e., assume things do not change unless explicitly affected).
   d. Ensure consistency in each S_i. If a newly added predicate contradicts something already in S_i, resolve the contradiction using the action's effects and commonsense reasoning.

4. At the end of these three passes you should have a complete, self-consistent sequence of states.

# Output Format

```json
[
  {{
    "state": 0,
    "predicates": [
      "on(A, table)",
      "handempty",
      "clear(B)"
    ],
    "action": "Pick up A from table"
  }},
  ...
  {{
    "state": 2,
    "predicates": [
      "on(A, B)",
      "handempty"
    ],
    "action": "final state"
  }}
]
```

# Input
## Action sequence
{operators}

## Sequence of States from Forward Pass
{states_after_forward_pass}

Let's start the backward pass from the last action. Strictly follow Reasoning Step 1 and 3. Present your reasoning for each substep of Reasoning Step 3.

Output the No.{state_number} state.
"""

BACKWARD_PASS_PROMPT_CONTINUE = """
Let's continue the backward pass. Strictly follow Reasoning Step 1 and 3. Present your reasoning for each substep of Reasoning Step 3.

Output the state for No.{state_number} state.
"""