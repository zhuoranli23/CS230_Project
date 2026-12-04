# Manual Contact Annotation Interface - User Tutorial

## Table of Contents
1. [Overview](#overview)
2. [Prerequisites](#prerequisites)
3. [Quick Start](#quick-start)
4. [Interface Controls Reference](#interface-controls-reference)
5. [Step-by-Step Workflow](#step-by-step-workflow)
6. [Contact Annotation Guide](#contact-annotation-guide)
7. [Best Practices & Tips](#best-practices--tips)
8. [Troubleshooting](#troubleshooting)
9. [Output Format](#output-format)

---

## Overview

The **Manual Contact Annotation Interface** is an interactive video annotation tool designed for annotating hand-object and object-object contacts in egocentric kitchen manipulation videos. This tool supports:

- ✅ **Two contact types**: Hand-object and object-object interactions
- ✅ **Bimanual support**: Differentiate left hand vs. right hand contacts
- ✅ **Tool use actions**: Annotate tool-mediated manipulations (e.g., using spatula to stir eggs)
- ✅ **Full playback controls**: Pause, speed adjustment, seek (rewind/forward)
- ✅ **Flexible editing**: Add, remove (by index), or abort annotations
- ✅ **Automatic sorting**: Annotations sorted chronologically by start time

### What is Contact Annotation?

**Contact annotation** means marking the time periods when contacts occur:
- **Hand-object contact**: When a hand (left or right) physically contacts an object (e.g., hand touching kettle)
- **Object-object contact**: When one object contacts another object (e.g., spatula touching eggs, knife cutting cucumber)

These annotations serve as ground truth for automated temporal segmentation systems.

---

## Prerequisites

### Required Setup

1. **Video files**: Videos must be in the format `{video_name}_fps_{fps}_downsp_{downsample_fps}_compressed_crf_{crf}.mp4`
   - Example: `P01_01_13_to_P01_01_28_fps_20_downsp_3_compressed_crf_30.mp4`

2. **IMPORTANT: Narrations folder**: The `narrations` folder next to the videos provides very important and useful narration information about the human's actions (action annotations/descriptions) in the videos in chronological order. Each video has a corresponding `narrations/{video_name}_narration.json` narration file. WHEN ANNOTATITING CONCACTS FOR A CERTAIN VIDEO, YOU MUST OPEN AND REFER TO ITS CORRESPONDING NARRATION FILE SIDE-BY-SIDE TO MEANINGFULLY UNDERSTAND THE HUMAN ACTIONS AND INFER THE SPECIFIC OBJECTS FOR CONTACT ANNOTATION.

For example, `P01_05_210_P01_05_218_narration.json`:
```json
[
    ...
    {
        "narration_id": "P01_05_214",
        "narration": "heat sausage"
    },
    {
        "narration_id": "P01_05_215",
        "narration": "put down tong"
    },
    {
        "narration_id": "P01_05_216",
        "narration": "take knife"
    },
    ...
]
```

P.S. The narrations are coarse and not perfect. Use your best judgment to infer the object names when the narrations are not clear enough.

3. **Python environment**: Ensure OpenCV (cv2) is installed

### Directory Structure
```
data_dir/
├── video_name_1_fps_20_downsp_3_compressed_crf_30.mp4
├── video_name_2_fps_20_downsp_3_compressed_crf_30.mp4
└── narrations/
    ├── video_name_1_narration.json
    └── video_name_2_narration.json
└── manual_contact_annotation/  (created by the tool)
    ├── video_name_1_contact_manual.json
    └── video_name_2_contact_manual.json
```

---

## Quick Start

### Running the Tool

```python
from manual_contact_annotation import manual_contact_annotation

# Configure parameters, CRF must be 24 for current version
data_dir = "/path/to/your/video_data"
new_fps = 20
downsample_video_fps = 3
compress_video_crf = 24

# Run annotation interface
manual_contact_annotation(
    data_dir=data_dir,
    output_name="manual_contact_annotation",
    new_fps=new_fps,
    downsample_video_fps=downsample_video_fps,
    compress_video_crf=compress_video_crf
)
```

### First-Time User: 5-Minute Tutorial

1. **Launch** the tool - a video window opens (1280px wide)
2. **Watch** the video play at normal speed
3. **Press 's'** when you see a contact start (e.g., hand reaches and touches kettle)
4. **Press 'e'** when the contact ends (e.g., hand releases kettle)
5. **Enter contact info** (3 steps):
   - Step 1: Type `'ho'` for hand-object OR `'oo'` for object-object, press ENTER
   - Step 2: Type object name(s) (e.g., `kettle` or `spatula, eggs`), press ENTER
   - Step 3: If hand-object, type `'l'` for left hand OR `'r'` for right hand, press ENTER
6. **Repeat** for all contacts in the video
7. **Press 'q'** when done to save and proceed to next video

---

## Interface Controls Reference

### Core Annotation Controls

| Key | Function | Description |
|-----|----------|-------------|
| **'s'** | Mark contact **start** | Records current timestamp as contact start time |
| **'e'** | Mark contact **end** | Records current timestamp as contact end time, opens contact info input |
| **'q'** | Quit and save | Save annotations for current video and proceed to next video |

### Video Playback Controls

| Key | Function | Description |
|-----|----------|-------------|
| **SPACE** | Pause/Resume | Toggle video playback |
| **'1'** | Normal speed | Set playback speed to 100% |
| **'2'** | Slow speed | Set playback speed to 50% (for detailed annotation) |
| **'3'** | Fast speed | Set playback speed to 150% (to move through quickly) |
| **LEFT Arrow** | Rewind | Jump backward 2 seconds |
| **RIGHT Arrow** | Fast forward | Jump forward 2 seconds |

### Annotation Management Controls

| Key | Function | Description |
|-----|----------|-------------|
| **'p'** | Print annotations | Display all current annotations in terminal (chronologically sorted) |
| **DELETE** | Remove/Abort | Two functions:<br>1. If in "waiting_for_e" state: abort pending contact<br>2. Otherwise: remove annotation (prompts for index) |

### Contact Information Input Controls

During the 3-step contact information input (after pressing 'e'):

| Key | Function | Description |
|-----|----------|-------------|
| **ENTER** | Confirm | Move to next step or complete input |
| **ESC** | Cancel | Cancel entire contact annotation and return to video |
| **BACKSPACE/DELETE** | Delete character | Remove last typed character |
| **Any printable char** | Type | Add character to current input field |
| **Digits 0-9** | Type | Valid for all input steps |
| **Letters a-z** | Type | Valid for all input steps |
| **Comma ','** | Type | Valid for separating multiple objects in Step 2 |

---

## Step-by-Step Workflow

### Complete Annotation Workflow for One Video

#### Phase 1: Initial Viewing (Optional but Recommended)
1. **Play through once** - watch the entire video to understand the task
2. **Identify key contacts** - mentally note when hands touch objects or when tools contact objects
3. **Press SPACE** to pause and rewind to the beginning

#### Phase 2: Annotating Contacts

**For each contact in the video:**

##### Step A: Mark Contact Time Range
1. **Watch the video** and identify when a contact starts
2. **Press 's'** at the moment contact begins
   - Terminal shows: `Contact starts at MM:SS`
   - State changes to "waiting_for_e"
3. **Continue watching** until the contact ends
4. **Press 'e'** at the moment contact ends
   - Terminal shows: `Contact ends at MM:SS`
   - Video pauses and contact information input begins

**Note**: If you accidentally pressed 's', press **DELETE** to abort the pending contact.

##### Step B: Enter Contact Information (3 Steps)

The video pauses and you enter contact information through 3 steps:

**Step 1: Contact Type**
- On-screen prompt: `"Enter 'ho' for hand-object or 'oo' for object-object"`
- Type **'ho'** for hand-object contact (e.g., hand touching kettle)
- Type **'oo'** for object-object contact (e.g., knife cutting cucumber)
- Press **ENTER** to confirm

**Step 2: Object Names**
- On-screen prompt: `"Enter object name(s) separated by comma"`
- **For hand-object**: Type single object name (e.g., `kettle`, `faucet_handle`)
- **For object-object**: Type both objects separated by comma (e.g., `knife, cucumber`, `spatula, eggs`)
- Press **ENTER** to confirm

**Step 3: Hand Label** (only for hand-object contact)
- On-screen prompt: `"Enter 'l' for left hand or 'r' for right hand"`
- Type **'l'** for left hand
- Type **'r'** for right hand
- Press **ENTER** to confirm
- **Note**: This step is automatically skipped for object-object contacts

**At any step**: Press **ESC** to cancel the entire contact annotation

##### Step C: Verify and Continue
- Contact is saved and automatically sorted by start time
- Terminal shows confirmation: `Contact recorded: MM:SS - MM:SS (type, objects: [...], hand: ...)`
- Video resumes playing
- Repeat for next contact

#### Phase 3: Review and Correction

**Review your annotations:**
1. **Press 'p'** to print all current annotations in terminal
   - Shows chronologically sorted list with 1-based indices
   - Example output:
     ```
     Current contact annotations (5 total):
     1. 00:05 - 00:10 (hand-object, objects: ['kettle'], hand: right)
     2. 00:12 - 00:18 (hand-object, objects: ['faucet_handle'], hand: right)
     3. 00:22 - 00:30 (object-object, objects: ['spatula', 'eggs'])
     4. 00:35 - 00:45 (hand-object, objects: ['pan_handle'], hand: left)
     5. 00:50 - 01:05 (hand-object, objects: ['knife_handle'], hand: right)
     ```

**Remove incorrect annotations:**
1. **Press DELETE**
2. Terminal prints all current annotations with indices
3. On-screen prompt asks for index number
4. **Option A**: Type index number (e.g., `3`) and press ENTER → removes annotation #3
5. **Option B**: Press ENTER without typing → removes most recent annotation
6. **Option C**: Press ESC → cancels deletion

**Navigate to missed contacts:**
1. **Press LEFT arrow** to rewind 2 seconds
2. **Press RIGHT arrow** to fast forward 2 seconds
3. **Press 's'** and **'e'** to add the missed contact

#### Phase 4: Completion

**When video reaches natural end:**
- Video **automatically pauses** at the last frame
- Terminal shows: `"Video reached end - PAUSED (press 'q' to quit and save)"`
- On-screen shows: `"VIDEO END - Press 'q' to save and proceed"` (in light red)
- You can still navigate backward to check for missed contacts

**To finish the video:**
1. **Press 'p'** to do a final review of all annotations
2. **Press 'q'** to save and proceed to next video
   - If file exists, prompts: `"Do you want to overwrite the existing file? (y/n)"`
   - Type 'y' to overwrite or 'n' to keep existing file

---

## Contact Annotation Guide

### What to Annotate

#### Hand-Object Contacts

Annotate when a **hand directly contacts an object** for purposeful manipulation.

**Examples:**
- ✅ Hand grasping kettle handle
- ✅ Hand pressing faucet button
- ✅ Hand holding pan handle
- ✅ Hand opening cabinet door
- ❌ Accidental brush against object (not purposeful)

**Annotation format:**
- Type: `'ho'`
- Objects: Single object name (e.g., `kettle_handle`)
- Hand: `'l'` (left) or `'r'` (right)

#### Object-Object Contacts

Annotate when **one object contacts another object** (typically tool-mediated).

**Examples:**
- ✅ Spatula stirring eggs in pan
- ✅ Knife cutting cucumber on cutting board
- ✅ Spoon scooping soup from pot
- ✅ Sponge scrubbing plate
- ❌ Objects merely adjacent but not in active contact

**Annotation format:**
- Type: `'oo'`
- Objects: Both objects separated by comma (e.g., `spatula, eggs` or `knife, cucumber`)
- Hand: Not asked (skips Step 3)

### Temporal Coverage Guidelines

Each contact annotation should cover the **complete contact sequence**:

1. **Pre-contact stage**: Hand/tool approaching and making initial contact
2. **In-contact stage**: Active manipulation while in contact
3. **Post-contact stage**: Contact breaking and separation

**Example - Hand picking up kettle:**
```
Start time: 00:10  (hand begins moving toward kettle)
End time:   00:15  (hand has grasped kettle and lifted it, contact maintained)
Type:       hand-object
Objects:    kettle_handle
Hand:       right
```

**Example - Stirring eggs with spatula:**
```
Start time: 00:25  (spatula blade touches eggs)
End time:   00:42  (spatula lifts away from eggs)
Type:       object-object
Objects:    spatula, eggs
```

### Tool Use Actions - Special Case

For **tool use actions** (e.g., stirring, cutting, scrubbing), you need **TWO annotations**:

**Example: Using spatula to stir eggs**

**Annotation 1** - Hand-object contact:
```
Start:   00:20  (hand touches spatula handle)
End:     00:45  (hand releases spatula)
Type:    hand-object
Objects: spatula_handle
Hand:    right
```

**Annotation 2** - Object-object contact:
```
Start:   00:25  (spatula blade touches eggs)
End:     00:42  (spatula lifts away from eggs)
Type:    object-object
Objects: spatula, eggs
```

**Note**: The object-object contact timespan should be **contained within** the hand-object contact timespan (temporal overlap indicates tool use).

---

## Best Practices & Tips

### Annotation Accuracy

✅ **DO:**
- Watch the video at normal or slow speed (50%) for accurate timing
- Pause (SPACE) to verify exact contact moments
- Use arrow keys to rewind and double-check timing
- Be consistent with object naming (e.g., always use `kettle_handle`, not sometimes `kettle` and sometimes `handle`)
- Annotate the complete contact sequence (pre-contact + in-contact + post-contact)
- For tool use, annotate BOTH hand-tool AND tool-target contacts

❌ **DON'T:**
- Mark accidental or trivial contacts (unintentional brushes)
- Rush through - take time to be accurate
- Use inconsistent object names
- Forget to specify left vs. right hand for hand-object contacts
- Annotate only one contact for tool use actions (need both hand-object and object-object)

### Efficient Workflow

**Strategy 1: Two-Pass Annotation**
1. **First pass**: Watch at normal speed, mark only obvious contacts
2. **Second pass**: Slow down (50%), rewind as needed, catch missed contacts

**Strategy 2: Segment-by-Segment**
1. Annotate first 30 seconds carefully
2. Press 'p' to review
3. Continue to next segment
4. Repeat until video end

**Strategy 3: Type-Focused**
1. First pass: Annotate all hand-object contacts
2. Second pass: Annotate all object-object contacts (tool use)
3. Press 'p' for final review

### Object Naming Conventions

**Be specific and consistent:**
- ✅ Good: `kettle_handle`, `kettle_lid`, `kettle_base`, `faucet_handle`
- ❌ Avoid: `kettle` (ambiguous - which part?), `handle` (which object's handle?)

**For parts of objects:**
- Use underscore notation: `object_part` (e.g., `microwave_door`, `jar_lid`)

**For food items:**
- Be specific: `eggs`, `cucumber`, `pancake`, `soup`

**For tools:**
- Include type: `kitchen_knife`, `spatula`, `wooden_spoon`, `cutting_board`

### Time Precision

**Recommended approach:**
- Start marking **slightly before** actual contact (include approach)
- End marking **slightly after** contact breaks (include separation)
- Typical contact duration: 5-30 seconds
- Very brief contacts (< 2 seconds) may indicate accidental contact - verify if purposeful

---

## Troubleshooting

### Common Issues and Solutions

#### Issue 1: "Accidentally pressed 's' too early"
**Solution:**
- Press **DELETE** immediately
- This aborts the "waiting_for_e" state
- State returns to "waiting_for_s"
- Press 's' again at the correct moment

#### Issue 2: "Annotation is slightly off in timing"
**Solution:**
- Press **'p'** to see all annotations with indices
- Press **DELETE**
- Type the index number of the incorrect annotation and press ENTER
- Re-annotate with correct timing using 's' and 'e'

#### Issue 3: "Missed a contact that happened earlier"
**Solution:**
- Press **LEFT arrow** repeatedly to rewind to that section
- **SPACE** to pause when you reach it
- **'s'** and **'e'** to annotate the missed contact
- The annotation will be automatically inserted in chronological order

#### Issue 4: "Video window is too small"
**Solution:**
- This is now fixed - window automatically resizes to 1280px width
- If still too small, check your monitor resolution

#### Issue 5: "Entered wrong contact type/object/hand"
**Solution:**
- Press **ESC** during contact information input to cancel
- Or after saving: press **DELETE**, enter the index, and re-annotate

#### Issue 6: "Video ended and I missed some contacts"
**Solution:**
- Video automatically pauses at the end (doesn't quit)
- Press **LEFT arrow** to rewind
- Annotate missed contacts
- Press **'q'** when truly finished

#### Issue 7: "Made multiple annotations, not sure which is wrong"
**Solution:**
- Press **'p'** to print all annotations with indices
- Review the terminal output carefully
- Press **DELETE** and enter the specific index to remove

### Error Messages

| Message | Meaning | Action |
|---------|---------|--------|
| `"Warning: 's' pressed but expecting 'e'..."` | Already marked a start, need to mark end first | Press 'e' to complete current contact |
| `"Warning: 'e' pressed but expecting 's'..."` | No pending contact start | Press 's' first to start a new contact |
| `"Contact type must be 'ho' or 'oo'..."` | Invalid contact type input | Type exactly 'ho' or 'oo' |
| `"Object name(s) cannot be empty..."` | No object name entered | Type at least one object name |
| `"Hand label must be 'l' or 'r'..."` | Invalid hand label | Type exactly 'l' or 'r' |
| `"Invalid index N. Must be between 1 and M."` | Index out of range when deleting | Check 'p' output for valid indices |
| `"Video reached end - PAUSED..."` | Video finished playing | Press 'q' to save and proceed |

---

## Output Format

### Saved JSON Structure

Each video's annotations are saved to `{data_dir}/manual_contact_annotation/{video_name}_contact_manual.json`

**Format:**
```json
[
    {
        "start": "00:05",
        "end": "00:12",
        "type": "hand-object",
        "objects": ["kettle_handle"],
        "hand": "right"
    },
    {
        "start": "00:15",
        "end": "00:35",
        "type": "object-object",
        "objects": ["spatula", "eggs"]
    },
    {
        "start": "00:18",
        "end": "00:33",
        "type": "hand-object",
        "objects": ["spatula_handle"],
        "hand": "right"
    }
]
```

**Note**: The list is automatically sorted by `start` time in chronological order.

### Field Descriptions

| Field | Type | Description | Example |
|-------|------|-------------|---------|
| `start` | string | Contact start time in MM:SS format | `"00:05"` |
| `end` | string | Contact end time in MM:SS format | `"00:12"` |
| `type` | string | Contact type: `"hand-object"` or `"object-object"` | `"hand-object"` |
| `objects` | array | List of object names involved in the contact | `["kettle_handle"]` or `["spatula", "eggs"]` |
| `hand` | string | Which hand: `"left"` or `"right"` (only for hand-object) | `"right"` |

---

## Example Annotation Sessions

### Example 1: Simple Task - Turning on Faucet

**Video description**: Person turns on faucet with right hand (5 seconds)

**Annotations:**
```json
[
    {
        "start": "00:00",
        "end": "00:05",
        "type": "hand-object",
        "objects": ["faucet_handle"],
        "hand": "right"
    }
]
```

**Annotation steps:**
1. Video plays → hand reaches for faucet
2. Press 's' at 00:00 (hand touches handle)
3. Press 'e' at 00:05 (hand releases handle, water flowing)
4. Type `ho` → ENTER
5. Type `faucet_handle` → ENTER
6. Type `r` → ENTER
7. Press 'q' to finish

---

### Example 2: Tool Use - Stirring Eggs with Spatula

**Video description**: Person uses spatula to stir eggs in pan (30 seconds total)

**Annotations:**
```json
[
    {
        "start": "00:05",
        "end": "00:32",
        "type": "hand-object",
        "objects": ["spatula_handle"],
        "hand": "right"
    },
    {
        "start": "00:10",
        "end": "00:28",
        "type": "object-object",
        "objects": ["spatula", "eggs"]
    }
]
```

**Annotation steps:**

**First annotation (hand-spatula):**
1. Press 's' at 00:05 (hand touches spatula handle)
2. Press 'e' at 00:32 (hand releases spatula)
3. Type `ho` → ENTER
4. Type `spatula_handle` → ENTER
5. Type `r` → ENTER

**Second annotation (spatula-eggs):**
6. Rewind to 00:10 (LEFT arrow several times)
7. Press 's' at 00:10 (spatula blade touches eggs)
8. Press 'e' at 00:28 (spatula lifts away from eggs)
9. Type `oo` → ENTER
10. Type `spatula, eggs` → ENTER (Step 3 skipped automatically)
11. Press 'q' to finish

**Note**: The object-object contact (00:10-00:28) is contained within the hand-object contact (00:05-00:32), indicating tool use.

---

### Example 3: Bimanual Action - Opening Jar Lid

**Video description**: Left hand holds jar body, right hand twists lid (15 seconds)

**Annotations:**
```json
[
    {
        "start": "00:02",
        "end": "00:14",
        "type": "hand-object",
        "objects": ["jar_body"],
        "hand": "left"
    },
    {
        "start": "00:03",
        "end": "00:15",
        "type": "hand-object",
        "objects": ["jar_lid"],
        "hand": "right"
    }
]
```

**Annotation steps:**
1. Annotate left hand contact with jar body
2. Annotate right hand contact with jar lid
3. Note the temporal overlap indicates bimanual coordination

---

## Advanced Features

### Speed Control for Different Situations

**Use 50% speed (Press '2') when:**
- Annotating rapid or complex actions
- Determining precise contact start/end moments
- Reviewing difficult-to-see contacts

**Use 100% speed (Press '1') when:**
- Initial viewing to understand the task
- Navigating through already-annotated sections
- General annotation work

**Use 150% speed (Press '3') when:**
- Fast-forwarding through long waiting periods
- Quickly reaching unannotated sections
- Reviewing already-completed sections

### Keyboard Shortcuts Cheat Sheet

Print this for quick reference:

```
┌─────────────────────────────────────────────────┐
│     MANUAL CONTACT ANNOTATION - QUICK REF       │
├─────────────────────────────────────────────────┤
│ ANNOTATION:                                     │
│   s = mark Start    e = mark End   q = Quit     │
│   p = Print list    DELETE = Remove/Abort       │
├─────────────────────────────────────────────────┤
│ PLAYBACK:                                       │
│   SPACE = Pause     1/2/3 = Speed (100/50/150%) │
│   ← = Rewind 2s     → = Forward 2s              │
├─────────────────────────────────────────────────┤
│ INPUT (after 'e'):                              │
│   Step 1: ho or oo                              │
│   Step 2: object1, object2, ...                 │
│   Step 3: l or r (if hand-object)               │
│   ESC = Cancel      ENTER = Confirm             │
└─────────────────────────────────────────────────┘
```

---

## Workflow Integration

This tool is **Step 1** in the complete temporal segmentation pipeline:

```
┌──────────────────────────────────────────────────────────────┐
│ Complete Temporal Segmentation Workflow                      │
├──────────────────────────────────────────────────────────────┤
│                                                               │
│ Step 0: Video Preparation                                    │
│   ├─ generate_video_from_frames() - stretch to target FPS    │
│   ├─ compress_videos() - compress with CRF                   │
│   └─ compress_and_downsample_videos() - downsample           │
│                                                               │
│ ┌─────────────────────────────────────────────────────────┐  │
│ │ Step 1: Manual Contact Annotation (THIS TOOL)           │  │
│ │   → Creates {video}_contact_manual.json                 │  │
│ │   → Contains hand-object AND object-object annotations  │  │
│ └─────────────────────────────────────────────────────────┘  │
│                                                               │
│ Step 2: Automated Temporal Segmentation                      │
│   └─ segment_video_hierarchically()                          │
│      ├─ Contact segmentation (generates primitives)          │
│      └─ Semantic segmentation (groups into actions)          │
│                                                               │
│ Step 3: Visualization & Analysis                             │
│   ├─ visualize_segments()                                    │
│   └─ visualize_operators()                                   │
│                                                               │
└──────────────────────────────────────────────────────────────┘
```

**Your manual annotations** are used as ground truth by the automated segmentation system to generate accurate contact primitives and semantic actions.

---

## Tips for High-Quality Annotations

### 1. Consistency is Key
- Use the same object names throughout all videos
- Always specify parts (e.g., `kettle_handle` not just `kettle`)
- Be consistent with left/right hand labeling

### 2. Think About Tool Use
- When you see someone using a tool (knife, spatula, spoon), annotate BOTH:
  - Hand → Tool contact
  - Tool → Target object contact
- Ensure temporal overlap between these two annotations

### 3. Don't Over-Annotate
- Focus on **purposeful** contacts only
- Skip accidental brushes or incidental touches
- If unsure whether a contact is purposeful, watch the context

### 4. Review Before Finishing
- Always press 'p' for a final review before pressing 'q'
- Check for:
  - Correct chronological order (should be automatic)
  - Reasonable time ranges (not too short/long)
  - Consistent object naming
  - All tool use actions have both contact types

### 5. Use Playback Controls Effectively
- **Slow down (50%)** for complex or fast actions
- **Pause** to think about whether a contact is purposeful
- **Rewind** liberally - better to check twice than miss a contact

---

## Keyboard Layout Recommendations

For optimal efficiency, position your hands:
- **Left hand**: SPACE, arrows, ESC, DELETE, number keys
- **Right hand**: 's', 'e', 'p', 'q', '1', '2', '3'

This allows quick access to all controls without repositioning.

---

## Quality Checklist

Before pressing 'q' to finish a video, verify:

- [ ] All **purposeful** hand-object contacts are annotated
- [ ] All **tool use** actions have BOTH hand-tool AND tool-target annotations
- [ ] All hand-object contacts specify **correct hand** (left/right)
- [ ] All object names are **consistent** and **specific**
- [ ] **No accidental** or trivial contacts are included
- [ ] Annotation **time ranges** are reasonable (include pre/in/post contact stages)
- [ ] Pressed **'p'** to review the complete list
- [ ] All annotations are **chronologically ordered** (automatic, but verify)

---

## Support & Feedback

For issues or questions:
1. Check this tutorial first
2. Review the troubleshooting section
3. Verify your video files are in the correct format
4. Check terminal output for specific error messages

**Happy Annotating! 🎯**

---

## Appendix: Visual Examples

### Hand-Object Contact Timeline
```
Time:     00:03    00:05            00:12    00:14
          |--------|================|---------|
Action:   [approach] [contact/grip]  [release]
Annotate:          ^                ^
                  's'              'e'
                   
Contact: 00:05 - 00:12 (hand-object, kettle_handle, right)
```

### Tool Use Contact Timeline (Overlapping)
```
Time:     00:23    00:25                  00:42    00:44
Hand:     |--------|======================|---------|
          [approach]     [hold spatula]    [release]
Tool:                  |---------------|
                          [stir eggs]      
                       00:28           00:40
Annotate hand-object: 00:25 - 00:42 (hand-object, spatula_handle, right)
Annotate object-object: 00:28 - 00:40 (object-object, spatula, eggs)
```

### Bimanual Contact Timeline
```
Time:     00:02         00:14    00:15
Left:     |=============|---------|
          [hold jar body] [release]
          
Right:       |=============|---------|
             [twist lid]    [release]
             00:03          00:15
             
Annotate left:  00:02 - 00:14 (hand-object, jar_body, left)
Annotate right: 00:03 - 00:15 (hand-object, jar_lid, right)
```

---

  
**Version**: 2.0 (Bimanual + Tool Use Support)

