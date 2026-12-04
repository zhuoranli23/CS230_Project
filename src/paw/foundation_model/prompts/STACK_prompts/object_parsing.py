
object_of_interest_context_prompt = """

The videos are provide above. And here are the temporal segments:

{temporal_segments}

"""


object_of_interest_prompt = """

You are given a list of videos of the robot doing a task. These videos are
all demonstrating the same task {task_name}.

You are also given a list of temporal segments. One segment per video. Please focus on the temporal segment, but also
pay attention to the broader context of the video.

Your task is to identify the object of interest in the temporal segment. The object(s) of interest is the object that is
most relevant to the task and the temporal segment. You must also identify the parameters for the object.
Here are some examples with explanations:

** Example 1 **:
Task: Grasping a orange cut that is sitting on the table.
Target object: cup
Target object parameters: orange
Moving object: None
Moving object parameters: None
Explanation: because the robot is just grasping the cup, there is no moving object.
By the end of this segment, the robot is expected to be grasping the mug.

** Example 2 **:
Task: placing a blue bow onto the wooden shelf
Target object: shelf
Target object parameters: wooden color
Moving object: bow
Moving object parameters: blue
Explanation: because the robot is placing the bow onto the shelf, the bow is the moving object.
In this case, the robot should be clearly holding the bow in its hand in the beginning of this segment.

** Example 3 **:
Task: grasping green bow using both robot arms from a countertop before washing it
Target object: bow
Target object parameters: green
Moving object: None
Moving object parameters: None
Explanation: because the two robot arms are both working together to grasp the bow, there is no moving object.
In this case, the robot should be clearly not holding anything in the beginning of the segment. 
By the end of the segment, the robot should be holding something.

** Example 4 **:
Task: washing a black frying pan under the kitchen sink faucet with running water.
Moving object: frying pan
Moving object parameters: black
Target object: sink faucet hand and handles
Target object parameters: silver
Explanation: because the robot is washing the frying pan, the frying pan is the moving object.
We specify the target object as the sink faucet because the robot is washing the frying pan under the faucet.
This is very important. No other object is relevant besides the position of the faucet.

** Additional Instructions **:
- The object of interest names must be as descriptive as possible.
- You must watch all of the videos and the temporal segments before answering.
- For each skill, you must identify the target object, and the moving object. 
- There MUST be a target object.
    - To determine the target object, focus on the object that the position matters the most for the robot to pay attention to. Look at the examples above carefully.
- If the interaction is between the robot arm(s) and an object, then there could
be no moving object. So it's possible that there's no moving object!
- You must consider all of the videos and provide one common proposal for one moving object (possibly none) and one target object.
- The moving and target cannot be the same object. Therefore, if the moving and target are the same, keep the target object
and set the moving object to null.

** Output format **

Output the list of objects as a python code block.

```json
open_curly_bracket
    "moving": "object name",
    "moving_parameters": "something about the object, focus on color, shape position",
    "target": "object name",
    "target_parameters": "something about the object, focus on color, shape position"
close_curly_bracket
```

Watch the videos carefully and think step-by-step. You must also provide your detailed reasoning.

"""