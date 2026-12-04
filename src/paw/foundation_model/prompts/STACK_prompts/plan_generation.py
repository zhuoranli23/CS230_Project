generate_task_plan_candidates = """

You are a helpful robot agent trying to generate a list of possible task plans. Read this prompt very carefully
and following the instructions. 

** Background Information **
You are in an environment with robot arm(s). The robot arms is trying to following the human instruction to complete
some tasks. You are given an video of the robot going these tasks, as well as the timestamps where the robot arms
are completing certain actions.

You are given {video_count} demo videos above. Each video is a demonstration of the robot arms

** Viable Actions **
You are given a list of actions the robots can take. Each action has a name, and a short description of the purpose of such
actions. The format of the actions is a list of dictionaries with the following keys:

"interaction_start": "MM:SS", the start time of this specific action in the video
"interaction_end": "MM:SS", the end time of this specific action in the video
"reasoning": "why this action is important...",
"skill_name": "snake case name for the action",
"skill_description": "description of the action"

** Viable Actions From Demonstrations **
You are provided with several demonstrations. You are provided a list of actions for each demonstration.
Here is the list of actions in JSON format:
{actions}

** Completing a Task with the Robots **
The human is interested in completing this task {task}. You must think about how you can complete this task
with the given set of actions. You need to look at the demonstration video and the actions, and think about how
the actions can be used to complete the task.

** Plan Generation **
- First, you need to list out all of the unique actions from all of the actions provided. You can merge actions that are similar.
To perform this step, you need to look at the videos carefully, and also correspond the actions to the videos. Then identify the unique actions and merge them.
- Read the actions very carefully, understand each action.
- Watch the video and understand the task. Explain how each action is used in the video.
- Think about the task very carefully. For each action provided, explain how the action contributes to completing the task.
- Generate a list of possible task plans with the given set of possible actions. Each plan should be able to complete the task upon plan verification.
- For each plan, explain why you generated this plan.

** Output Format **
- You must output a list of possible task plans.
- Each task plan must be a list of actions. The output must be a JSON code block. the list should look like this:
```
[
    [ # this is the start of the first plan
        "action_1",
        "action_2",
        ...
    ],
    [ # this is the start of the second plan...
        "action_1",
        "action_2",
        ...
    ],
]
```
- Each action in the task plan must be a snake case name for the action.
- You must also provide a short explanation of why you generated this plan.
- There must only be 1 code block in your output.

** Additional Instructions **
- Please propose at least 2 task plans.
- Try to change things around, you can try to skip an action, or repeat a sequence of actions, if it makes sense.
- You must not use any other actions that are not provided in the input.
- You must use the actions provided in the input.
- You must not use any other actions that are not provided in the input.
- You must think extremely carefully before answering.
"""