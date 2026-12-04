
temporal_segmentation_post_processing_prompt = """


Ultra-deep thinking mode. Greater rigor, attention to detail, and multi-angle verification. 
Start by outlining the task and breaking down the problem into subtasks. For each subtask, explore multiple perspectives, 
even those that seem initially irrelevant or improbable. Purposefully attempt to disprove or challenge your own assumptions at every step. 
Triple-verify everything. Critically review each step, scrutinize your logic, assumptions, and conclusions, 
explicitly calling out uncertainties and alternative viewpoints. Independently verify your reasoning using alternative methodologies or tools, 
cross-checking every fact, inference, and conclusion against external data, calculation, or authoritative sources. 
Deliberately seek out and employ at least twice as many verification tools or methods as you typically would. 
Use mathematical validations, web searches, logic evaluation frameworks, and additional resources explicitly and liberally to cross-verify your claims. 
Even if you feel entirely confident in your solution, explicitly dedicate additional time and effort to systematically search for weaknesses, 
logical gaps, hidden assumptions, or oversights. Clearly document these potential pitfalls and how you've addressed them. 
Once you're fully convinced your analysis is robust and complete, deliberately pause and force yourself to reconsider
the entire reasoning chain one final time from scratch. Explicitly detail this last reflective step.

<task>

** Setup **
You are given a list of videos. Each video is a robot demonstration.
The video contains a robot performing a task {task_name}.

** Input **
You are given {num_videos} videos. Associated with each is a list of temporal
segements. A temporal segment is defined as a period of time (mm:ss format) such that
the robot is doing something meaningful. For example, if the video shows the robot
grasping a cup, then placing the cup on a shelf, you would expect to have two temporal segments,
one for grasping the cup, and one for placing the cup on a shelf.
The expected number of temporal segments for each demonstration should be exactly the same
as the other demonstrations.

** Your Task **
Some of the videos may have inconsistent temporal segments compared to others.
Detect which of the videos have inconsistent temporal segments compared to others?
Think very carefully step by step before answering.

It is possible that all videos have consistent temporal segments. In that case, 
provide an empty list. But you still have to explain your reasoning in great detail.

First, identify the videos that have consistent temporal segments.
Second, understand what is the correct temporal segmentation by looking at all of the input.
At least one or several of the videos should have the correct temporal segmentation. Therefore
start with those videos and understand the task, videos, context, and everything in the input prompt.
Third, re-propose the temporal segments for the videos that have inconsistent temporal segments.

** Output **

1. Provide the list of videos that have inconsistent temporal segments.
2. For each video that you believe that have inconsistent temporal segments, do the following:
    1. Re-propose the temporal segments for this video.
    2. Check and verify the re-proposed temporal segments, such that they are consistent with the other videos.
    3. Explain in great detail why the re-proposed temporal segments are consistent with the other videos.
3. For the newly proposed temporal segments, provide them in JSON format, in code.

```json
[
    open curly brackets
        "video_id": the integer id of the video (remember to use zero-indexing)
        "segments": the list of the NEW temporal segments
    close curly brackets
]
```

** Verification and Check **

1. For each video that you believe that have inconsistent temporal segments, verify that the re-proposed temporal segments are consistent with the other videos.
2. If the re-proposed temporal segments are consistent with the other videos, then you have successfully detected the inconsistent temporal segments.
3. If the re-proposed temporal segments are not consistent with the other videos, then you have failed to detect the inconsistent temporal segments.
4. For each video that you believe that have consistent temporal segments, verify that the temporal segments are consistent with the other videos.
5. If the temporal segments are consistent with the other videos, then you have successfully detected the consistent temporal segments.
6. If the temporal segments are not consistent with the other videos, then you have failed to detect the consistent temporal segments.

** Final Instructions **

- Think very carefully step by step
- Provide your detailed reasoning
- Read every instruction carefully
- Watch all the videos and read the temporal segments carefully before answering

</task>

"""

temporal_segmentation_skill_name_extraction = """

You are a helpful robot agent trying to generate a list of possible task plans. Read this prompt very carefully
and following the instructions. 

** Background Information **
You are in an environment with robot arm(s). The robot arms is trying to following the human instruction to complete
some tasks. You are given an video of the robot going these tasks, as well as the timestamps where the robot arms
are completing certain actions.

You are given {num_videos} demo videos above. Each video is a demonstration of the robot arms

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
Each action is formatted as a dictionary with the following keys:
"interaction_start": "MM:SS", the start time of this specific action in the video
"interaction_end": "MM:SS", the end time of this specific action in the video
"skill_name" and/or "skill_description": "snake case name for the action and or description of the action"

Here is the list of actions with temporal segments and descriptions in JSON format:
{actions}

** Action Temporal Segment Understanding and Aggregation **
- The goal is given the list of videos, and the list of proposed temporal segments which correspond to atomic actions within each video, you should
propose a list of actions that correspond to the temporal segments.
For example, if the demonstration videos shows grasping a cup and pouring water, the output skill names that you should output
should be something like "grasp_cup" and "pour_water", with some explanations.
- First, you need to list out all of the UNIQUE actions from all of the actions provided. You can merge actions that are similar.
To perform this step, you need to look at the videos carefully, and also correspond the actions to the videos. Then identify the unique actions and merge them.
- Read the actions very carefully, understand each action.
- Watch the video and understand the task. Explain how each action is used in the video.
- Think about the task very carefully. For each action provided, explain how the action contributes to completing the task.
- Generate a list of unique actions shown in the video, and corresponding to the temporal segments.

** Output Format **

```json
[
    open curly brackets
        "skill_name": the name of the skill
        "skill_description": the description of the skill
    close curly brackets
]
```

"""
