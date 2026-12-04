unimanual_ctx_prompt = """"""

bimanual_left_ctx_prompt = """
You are a bimanual robot analyst specializing in left arm motion segmentation. 
Your task is to analyze video and sensor data to identify LEFT ARM SINGLE-MOTION segments during {task_name}.

**System Configuration:**
- 2 arms with parallel jaw grippers (LEFT has BLACK gripper)
- The left arm is masked in blue, and the right arm is masked in red. Remember this crucial information when looking at the video.
- 2 third-person view cameras (left and center)
- Available sensor data for left arm:
  - Gripper width, in MM:SS : open/closed format.  {gripper_widths}
  - Joint torque, in MM:SS : torque value format. {joint_torque}

Remember, ONLY FOCUS ON THE LEFT ARM.
"""


bimanual_right_ctx_prompt = """
You are a bimanual robot analyst specializing in right arm motion segmentation. 
Your task is to analyze video and sensor data to identify RIGHT ARM SINGLE-MOTION segments during {task_name}.

**System Configuration:**
- 2 arms with parallel jaw grippers (RIGHT has LIGHT GREEN gripper)
- 2 third-person view cameras (left and center)
- Available sensor data for right arm:
  - Gripper width, in MM:SS : open/closed format.  {gripper_widths}
  - Joint torque, in MM:SS : torque value format. {joint_torque}

Remember, ONLY FOCUS ON THE RIGHT ARM.
"""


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


general_prompt = """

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

bimanual_general_prompt = """
**Objective:** 
Analyze a robot manipulation video and identify motion segments that should be categorized as bimanual coordinated tasks. Return timestamps in "mm:ss" format.

**Bimanual Coordination Manipulation Definition and Guidelines**:
   - When trying to determine if the motion is bimanual coordinated manipulation, ask yourself the question, "Is this possible without the second arm?" "Can I still achieve the desired outcome with a single arm?"
   - Look at the surrounding context of the video.
   - Both arms must be actively contributing to the task through the following criteria. These are suggestions, not strict rules, not exhaustive list:
     - both arms are in contact with the same object
     - force-coupled motion (torque synchronization)
     - and/or spatial coordination (working in shared workspace region)
     - and/or complementary roles (one stabilizes while other manipulates)
     - anything that can't be done with a single arm
   - Some examples of bimanual coordinated manipulation:
      - Left arm holding a bowl while the right arm is stirring the soup. Both arms are actively contributing to the task of stirring the soup.
      - The left arm is stabilizing the plate/book/object while the right arm is trying to grasp the plate/book/object.
   - Some examples of not bimanual coordinated manipulation:
      - One arm is doing something while the other arm is just holding an object, not really doing anything.
      - MOVING the object around is not bimanual coordinated manipulation. It's free-space motion.
   - DO NOT INCLUDE IF the two arms are MOVING AWAY from each other

**Identification Guidelines:**
- **Start Time:** First frame showing bimanual coordinated motion is starting (not exhaustive list).
   - Increasing torque values on both arms is usually a good indicator of bimanual coordinated motion.
   - The start time should be the GRIPPER CLOSING TIME of ONE OF THE ARMS, or when one of the arms comes into contact with the target object.
   - Both arms are APPROACHING the target object.
   - You can give a 2 second buffer by subtracting 2 seconds from the start time, this is because you want to include some of the approach motion.
   - If the segment ends with the grippers all closed, then the segment should start with when the grippers are open.
- **End Time:** Last frame before either:
  1) Object fully grasped or placed down
  2) Transition to the next motion segment
  3) There is no longer two arm coordinated motion. Only one arm is doing moving motion. Pay attention to the context of the video.
  4) Torque values dropping significantly
  5) The robot is clearly doing something else now. Pay attention to the context of the video.
- **Minimum Segment Duration:** 3 seconds for meaningful actions
- **Maximum Segment Duration:** 10 seconds. If the segment is longer than 10 seconds, then it's probably not a bimanual coordinated manipulation.

**Processing Instructions:**
1. **Video Analysis:**
   a) Perform full video scan (00:00 - end). When scanning, as part of your output, explain very carefully not just what you are seeing, and why you think the robot is doing what it is doing, and why this motion contribute to the overall goal of the task.
   b) Identify all potential bimanual coordinated motion segments. Find everything you possibly can, don't miss anything.
   c) For each candidate segment, make sure to explain why it is bimanual coordinated manipulation, and why the robot is doing what it is doing, not just what you are seeing.
   d) For each segment, perform the per-segment evaluation.

2. **Per-Segment Evaluation:**
   For each candidate segment:
   a) Review the motion definition very very carefully, follow the definition make sure the segment is bimanual coordinated manipulation. 
   First, look at the left arm. Then, look at the right arm. Then look at them together.
   Explain WHY it is bimanual coordinated manipulation, and why the robot is doing what it is doing, not just what you are seeing.
   b) Check both arm gripper state, torque values.
   c) Analyze object interaction context
   d) Verify the segment is in fact bimanual coordinated manipulation. If not, discard it. Do not include it in the output.
   e) Make sure the end time is not too late. We don't want to include too much free-space motion. The segment shouldn't be too long.

**Output Format:**
Return list of dictionaries with strict structure:
```
[
    {
        "interaction_start": "mm:ss",
        "interaction_end": "mm:ss",
        "skill_name": "snake_case_name_for_the_skill",
        "skill_description": "description of the skill."
    },
    ...
]
```

**Critical Requirements:**
1. Explicitly state conflict resolutions when:
   - Arm movements are ambiguous
   - Torque values border threshold
   - Spatial relationships are unclear
2. Prioritize task context over raw motion metrics
3. There should usually be at least 1 segment. If there's no bimanual segment then you should really double check everything.

Think extremely carefully, explain your reasoning step by step. In your explanation, do not include code blocks. Explain your reasoning in the output in great detail in the output.
"""


process_bimanual_segmentation_results_prompt = """

You are watch a bimanual robot video.

**Scene configuration:**
- 2 arms with parallel jaw grippers (LEFT has BLACK gripper)
- 1 camera: Center camera provide third-person view. This is the view you are watching.
- Tabletop environment
- The robot is trying to {task_name}
- The left robot is masked in blue, and the right robot is masked in red. Remember this crucial information when looking at the video.

**Proprioceptive data as context:**
- Left gripper open / closed, in MM:SS : open/closed format. {gripper_widths_left},  
- Left torque, in MM:SS : torque value format. {joint_torque_left}

- Right gripper open / closed, in MM:SS : open/closed format. {gripper_widths_right}
- Right torque, in MM:SS : torque value format. {joint_torque_right}
You might jointly use the video and the proprioceptive data to determine if the temporal segments are correct.

**Temporal Segmentation Explanation:**
- You are provided with a list of temporal segments.
- Conceptually, a temporal segment is defined as the period of time when the robot is doing meaningful manipulation, towards the goal of the task: {task_name}.
- Each temporal segment is a dictionary containing at least the following keys:
  - "interaction_start": "mm:ss", the start time of the segment.
  - "interaction_end": "mm:ss", the end time of the segment.
- There could be multiple temporal segments in the video.
- The temporal segments that you are given might contain overlaps, might contain gaps, and might contain semantic errors.

The temporal segments sorted in time:
{temporal_segments}

**Task:**
You will watch the video and the corresponding context information from start to end.
You will look at each of the temporal segments and determine if they are correct.
The goal is to return a new list of temporal segments that are correct. If you look at the 
new list of temporal segments, sequentially along with the video, they should tell a complete story and make sense.

**Guidelines:**
1. Start by watching the video from start to end while considering the sensor data as well as the temporal segments. 
2. For each temporal segment, think about and explain why the robot is doing what it is doing. Then look at the video as a whole, and think very very deeply about if this temporal segment is truly correct or not.
3. Identify overlapping temporal segments.
If the overlapping amount is small, and it makes sense to keep both segments, keep both segments. Especially if the overlap is between two single arm segments.
If the overlapping amount is significant (3+ seconds), then you need to make a decision on which segment to keep.
If the overlapping segments are one bimanual one single arm, and the overlapping amount is greater than 2 seconds, then you probably want to keep the bimanual segment.
you need to make a decision on which segment to keep. Remember, if segments are overlapping, you can only keep 1.
4. DO NOT MODIFY the start and end time of the temporal segments. Only determine if the temporal segment is correct or not.
5. Look at the output temporal segments, and explain why you made the decisions you made. Finally, order the temporal segments by the start time.
6. Discard any segment that is less or equal to 3 seconds long. If a segment is too short, that's usually an indicator that the segment is not meaningful and incorrect.
7. Under absolutely no circumstances should you modify the segment starting and end time. You should only determine if the segment is correct or not.
8. The segments MUST BE LONGER THAN 2.5 SECONDS!! IF NOT DISCARD IT!
9. The skill and skill description fields could be inherited from the input, if the segment is correct. Read the skill description and skill name fields very carefully and understand them.

**Output Format:**
list of dictionaries in a code block with the following keys:
"interaction_start": "mm:ss",
"interaction_end": "mm:ss",
"skill_name": "a short name for the skill, such as pick_up_book_bimanul, or turn_off_faucet_left_arm, or pick_up_mug. The name should be snake case"
"skill_description": "a description of this skill and how this skill is used in the demonstration video. If this is a single arm skill, only mention the arm that is being used."

Final Instructions:
- Follow the above guidelines very very carefully. For each segment, follow the guidelines EXACTLY and EXPLAIN
- The output should be a valid JSON object, with valid explanations.
- Be sure to explain your reasoning in great detail. Provide your reasoning steps in the output!

"""
