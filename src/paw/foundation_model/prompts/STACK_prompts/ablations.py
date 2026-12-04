
bimanual_ctx_prompt = """

The robot is trying to complete the following task:
{task_name}

** Your Primary Objective: **  
Temporally segment video into bimanual coordination phases using sensor data and visual context.

**Robot Capabilities:**
- Two arms (left=black gripper, right=light green gripper) with parallel jaw grippers
- One camera: Center camera provide third-person view

The left arm is masked in a light blue color, and the right arm is masked in red light red color.
Remember this crucial information when looking at the video.
This information can help you disambiguate between the left and right arm.

**Data Stream Definitions:**  
1. **Gripper Widths** (Left/Right):  
   - Closing/opening = object interaction (grasp/release).  

2. **Joint Torque** (Left/Right):  
   - Large value might indicate forceful coordination.  
   - Synchronized torque spikes might indicate collaborative manipulation.  

Analyze the following data streams with these guidelines:  
- Left gripper open / closed, in [MM:SS, o/c ... ] format. o is for open and c is for closed. Here is the data: {gripper_widths_left},  
- Left torque, in [MM:SS, torque value ...] format. Here is the data {joint_torque_left}

- Right gripper open / closed, in [MM:SS, o/c ... ] format. o is for open and c is for closed. Here is the data: {gripper_widths_right}
- Right torque, in [MM:SS, torque value ...] format. Here is the data {joint_torque_right}
"""


zero_shot_general_prompt = """

Your job is to segment the video into meaningful ** temporal segments **.

Here is the general instruction (with the detailed instructions below):

**Step 1**: Rough Segmentation:
Each segment should be open gripper --> close gripper --> open gripper. This is a new segment.
Each segment should be a dictionary with the following keys.
- approach_start (format mm:ss):
   A second or two before the robot arm comes into contact with the target object / environment
   OR a second or two seconds before the gripper closes and marks the start of free-space motion.
   Both of these cases are acceptable, but you should choose the one that comes last.
- approach_end (format mm:ss):
   the end time of the the robot arm fully grasped the target and the gripper is closed. 
   This segment MUST END when the gripper is closed.
- interaction_start (format mm:ss):
   - The start of the meaningful interaction, when the gripper is holding / touching / releasing / grasping an object.
   - This can occur after a free-space motion period following the gripper closure.
   - This is when the gripper is first closing, and AFTER FREE-SPACE MOTION IS COMPLETE IF THERE'S FREE-SPACE MOTION.
- interaction_end (format mm:ss):
   - The end of the meaningful interaction.
   - If grasping, the moment AFTER the robot releases the target object (the gripper is open).
   - If interacting without grasping, after the gripper opens and the robot is no longer in contact with the target object.
   - In some cases, the interaction_end may occur before the gripper is fully open (if justified, please explain).

Here are a few examples of the rough segmentation based on gripper open and close signal, and the torque signals.
Example 1: pour tea
1. approach_start: just before the robot grasps the teapot
2. approach_end: after the gripper closes
3. interaction_start: just after the gripper closes
4. interaction_end: the gripper releases the teapot after placing it on the table

First, watch the video from start to finish and determine how many segments there are in the video by counting the number of times the gripper opens --> closes --> opens. 

** Detailed Instructions for Step 1 Rough Segmentation **
You must follow these important guidelines very very carefully.
1. Watch the video from the beginning to the end first before making any segmentations or before answering any questions. This step is very important.
2. Count the number of times the gripper opens --> closes --> opens. Let the count be N. The number of output temporal segments should be at least N segments.
3. For each of the segments, explain WHAT and WHY the robot is doing what it is doing. Consider the overall context of the video.
4. Try not to include free-space motion in your segmentation. This is very important. Free-space motion is when the robot is holding the object the robot is grasing is not in contact with the environment. In other words, pure transport motion. If the robot is not in contact with the environment the torque should be low.
If you determine the segment contains free-space motion, but the torque is high during the segment, then the high torque part is not free space motion, so you must include this segment.
5. If the robot is trying to use the object in the robot gripper, or the gripper itself to interact with some other object, that is NOT free space motion.
6. If the segment begins with the robot grasping and object, BE SURE TO INCLUDE THE GRASPING time segment in your segment as well. And explain this.
7. Remember WHICH ARM YOU ARE LOOKING AT, and don't let the other arm distract you from returning the correct segmentations.
8. The interaction start to end duration should be at least 4 or more seconds. This is very important.
9. If the segment is grasping an object, interaction_start should be RIGHT BEFORE the gripper closes!

**Step 2**: Segmentation Refinement:
For each segment, determine if it's necessary to split the segment into new chunks.
Usually, if a segment is longer than 15 seconds and interacts with more than 1 object, then you should split the segment.
If you should split, ALWAYS split the segment into THREE NEW segments.
Here are a few examples:
Example 1:
If the segment is grasp the tea pot, pour tea into the cup, and return the tea pot to the table, then you should split this into three segments:
1. grasp the tea pot
2. pour tea into the cup
3. return the tea pot to the table
Example 2: 
If the segment is grasp the plate from table, hold the plate wash it under water, and place the plate onto the drying rack, then you should split this into three segments:
1. grasp the plate from table
2. hold the plate wash it under water
3. place the plate onto the drying rack
Example 3:
If the segment is pouring water from a bowl to another bowl, and then placing the bowl back on the table, then it should be split into three segments
1. grasping the bowl
2. pouring water from a bowl to another bowl
3. placing the bowl back on the table
where you shouldn't split:
Example 4:
If the segment is place book onto the bookshelf, then it SHOULD NOT be split, because placing the book onto the bookshelf is a single action.
Example 5:
If the segment is turn on the light by flipping a switch, then it SHOULD NOT be split, because flipping the light switch is a single action.
Example 6:
If the segment is using the arm to wipe the table repeatedly, then it SHOULD NOT be split, because wiping the table is a single action.
Example 7:
If the left arm is grasp the plate and transporting it to the dishrack, this should be split into
- grasping the plate
- transporting the plate
- and placing the plate, and make sure to capture to the full insertion motion
This is very important to split this segment into these meaningful segments

** Detailed Instructions for Step 2 Segmentation Refinement **
- For each segment, determine if it's necessary to split the segment into new chunks. Look at the examples and justify your reasoning by describing how it relates to the examples.
- If you can confidently determine the robot is grasping something as part of the rough segment, then the grasping phase must be split into its own segment.
- Explain your reasoning on why to split it or not
- If a segment is long, and similar to the examples above where splitting is reasonable, then it should probably be split.
- Split the segment by providing a list of new interaction_start and interaction_end timestamps.

**Output Validation**
- First, follow the instruction above and complete step 1 and step 2 very carefully. Consolidate all of your segments.
- You are a reasoning model so make sure to reason. Please explain your reasoning and think carefully step by step before answering.
- For each segment you generate in the output, make sure the segment is at least 4 seconds long.
- If no segment is found but you see the gripper state changed in the video, you want to double check everything from start to finish to re-propose segments
- Verify for each segment, from approach_start to interaction_end, the gripper state changes from open to close to open. This is very important

**Error Checking**
If no segments found, re-watch the video and re-evaluate everything from the first instruction to the last instruction.

** Output Format **
Your output should contain your reasoning, and 1 code block with all of the segments in the following format:
No need to include approach and reset away segments.
```
[
   {
      "interaction_start": "xxx",
      "interaction_end": "xxx",
      "skill_description": "description of the skill. The description should only include the specific arm. LEFT or RIGHT arm.",
      "skill_name": "snake_case_name_for_the_skill"
   },
   ...
]
```
"""
