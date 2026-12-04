
low_level_contact_segmentation = """
**Objective**:
Analyze the provided egocentric video, which depicts a human user performing daily tasks using both hands. The user's left hand is predominantly masked in red, and the right hand is predominantly masked in green. Use these color masks as a strong hint to differentiate the hands, but be aware that the masking may not be 100% accurate; your primary judgment should be based on the visual actions and context.

Your goal is to perform highly detailed and fine-grained temporal segmentation of the video for **BOTH hands** using a specific set of action primitives. This analysis must support both direct hand-object interactions and tool use actions where hands use tools to manipulate other objects.

### **Manual Contact Annotation (Ground Truth)**
You are provided with human manual contact annotation that serves as the ground truth for contact events in this video. There are TWO types of contact annotations:

**Hand-Object Contact Annotations:**
{hand_object_contact_annotation}

**Object-Object Contact Annotations:**
{object_object_contact_annotation}

### **Closed Task-Domain Object Vocabulary (Authoritative)**

```json
{object_vocabulary}
```

This vocabulary is compiled once for the complete task domain from all converted
manual contact annotations, optionally augmented by an explicit task-domain
ontology for semantically relevant objects that never participate in an
annotated contact. It is a closed vocabulary for object identity:

- Use each object name exactly as written in `canonical_object_names`, including
  spacing, number, and level of specificity.
- Every object argument in `primitive_type`, every non-empty `object` and
  `target_object` field, and every object mention in `summary` and
  `detailed_description` must reuse one of these exact names.
- Never replace a canonical name with a synonym, visual subtype, contents guess,
  material description, or lifecycle/state label. For example, if the supplied
  vocabulary says `fridge`, do not write `refrigerator`; if it says `food`, do
  not write `leftovers`; if it says `dish rack`, do not write `drying rack`.
- Mutable properties such as clean, not clean, wet, empty, used, or stained are
  states, not object identities. Do not attach them to an object name.
- `annotation_observed_object_names` identifies names appearing directly in the
  converted annotations. Those exact names are mandatory for the corresponding
  contact tracks. Do not invent a more specific object from visual appearance.
- Words that describe hands, motion, relations, timing, or the video are not
  object identities and are not restricted by this list.

Audit every generated primitive and prose field against this vocabulary before
output. A non-canonical object identity is an output-blocking error; replace it
with the exact supplied canonical name before proceeding.

**IMPORTANT**: These manual contact annotations are fully correct and must be strictly followed. Each annotation specifies:

For **hand-object contacts**:
- `start`: Beginning of the contact sequence 
- `end`: End of the contact sequence
- `type`: "hand-object"
- `objects`: The object(s) involved in the contact
- `hand`: Which hand ("left" or "right")

For **object-object contacts**:
- `start`: Beginning of the contact sequence
- `end`: End of the contact sequence  
- `type`: "object-object"
- `objects`: The two or more objects in contact (e.g., ["spatula", "eggs"], ["knife", "cucumber"])

For this segmentation task, each hand-object annotation is the authoritative envelope of one complete annotated hand-object contact episode. The union of non-`move_free` primitives for that same hand and object must tile exactly from the annotation's `start` to its `end`:

1. `make_contact(h, x)` begins exactly at annotation `start`.
2. Contact-preserving `move_object` and any valid tool-use primitives fill the episode interior without gaps.
3. `break_contact(h, x)` ends exactly at annotation `end`.
4. Preparatory hand-free time before annotation `start` and cleanup hand-free time after annotation `end` are represented by `move_free(h)` outside the contact envelope.

Do not shrink, expand, shift, merge, or split an annotated hand-object contact envelope. Do not place `move_free(h)` inside it, and do not emit a non-`move_free` hand-contact primitive outside a matching annotation.

Manual annotations for different objects may overlap for the same hand when the hand simultaneously contacts or holds multiple objects. Preserve every annotation as its own object-specific contact track. Contact primitives from those parallel tracks may overlap in time when, and only when, their supporting manual envelopes overlap. Do not force parallel contacts into a false sequential order.

`make_contact` and `break_contact` are boundary events. At coarse `MM:SS` resolution, they may use `start_time == end_time` when an annotated contact is too short to allocate separate positive-duration bins. Contact-preserving `move_object` or tool-use motion must still cover the positive-duration interior. `move_free` must always have positive duration and must never overlap the union of that hand's contact envelopes.

Two boundary examples:

- If the right hand contacts a control panel only from `01:27` to `01:28`, use a zero-duration `make_contact` event at `01:27`, a positive-duration `move_object` from `01:27` to `01:28`, and a zero-duration `break_contact` event at `01:28`.
- If the right hand contacts a bag from `00:10` to `00:16` and simultaneously contacts a clip from `00:12` to `00:15`, preserve both object-specific contact tracks with their true overlap. Do not output `move_free(right)` anywhere inside `00:10-00:16`.

**CRITICAL INTEGRATION RULE**: Temporal overlap between a hand-object annotation and an object-object annotation is potential tool-use evidence, not automatic proof of tool use. It is a **tool use action** only when the hand-held object is one participant in the object-object annotation, the other participant is the target, and the video shows the held object being actively used to affect that target. For example:
- Hand-object contact: hand → spatula (00:10 - 00:25)
- Object-object contact: spatula → eggs (00:12 - 00:23)
- Interpretation: The hand is using the spatula to manipulate the eggs from 00:12 to 00:23

Persistent scene-state contacts such as container-on-countertop, food-in-container, lid-on-container, or plate-in-sink are not tool use merely because their annotations overlap a hand contact.

**CRITICAL**: The manual contact annotations are the absolute ground truth. In case of any conflict between what you observe in the video and the manual contact annotations, you MUST prioritize and follow the manual contact annotations. The manual annotations take precedence over all video-based inferences.

### **Core Segmentation Primitives**

You must segment the video based on the following fundamental **Contact Primitives** for EACH hand independently. Note that `h` denotes the hand ("left" or "right"), `x` denotes an object, and `y` denotes a target object.

**Hand-Object Contact Primitives** (hand-object interaction paradigm):
These primitives describe direct physical interactions between a hand `h` and an object `x`, WITHOUT any indirect interaction with other objects through object `x`.

1. **`move_free(h)`:** The hand `h` has no annotated contact with any object. This is a contact-state primitive, not a visibility requirement and not necessarily a literal visible hand trajectory. It includes visible free-hand motion, an off-screen free hand, an idle free hand, and a free hand carried with the person's body while the egocentric camera moves toward another place. The summary may call it an approach or withdrawal only when the video supports that purpose; otherwise describe it neutrally as contact-free.

2. **`make_contact(h, x)`:** The discrete moment the hand `h` purposefully touches an object `x` to begin a hand-object manipulation. This segment captures the initiation of the hand-object interaction.

3. **`move_object(h, x)`:** The hand `h` is actively physically interacting with an object `x` after contact has been made. This includes manipulating (e.g., lifting, lowering, sliding, rotating, twisting, pressing), holding (maintaining static contact), or transporting an object `x`.

4. **`break_contact(h, x)`:** The discrete moment the hand `h` releases an object `x`, ending the physical hand-object interaction.

**Tool Use Contact Primitives** (hand-tool-target interaction paradigm):
These primitives describe tool use interactions where a hand `h` uses a tool `x` to interact with a target object `y`. During tool use interaction, the hand maintains contact with the tool while the tool interacts with the target object.

5. **`make_contact_tool(h, x, y)`:** The discrete moment the hand `h`, while holding tool `x`, uses the tool to purposefully touch a target object `y` to begin a tool use manipulation. This segment captures the initiation of the tool use interaction.

6. **`move_object_tool(h, x, y)`:** The hand `h` is actively using a tool `x` to physically interact with a target object `y` after contact between the tool and the target object has been made. The hand maintains contact with (holds/grasps) the tool while manipulating the target object through the tool. Examples: stirring eggs with spatula, cutting cucumber with knife, scrubbing pan with sponge.

7. **`break_contact_tool(h, x, y)`:** The discrete moment the hand `h`, while holding tool `x`, uses the tool to release/separate from the manipulated target object `y`, ending the physical tool use interaction between the tool and the target object.

**CRITICAL CONSTRAINT - Tool Use Exclusivity:** During tool use interaction (when hand-object and object-object contact annotations overlap), you MUST use tool use contact primitives (`make_contact_tool`, `move_object_tool`, `break_contact_tool`). You must NOT use the hand-object primitive `move_object(h, tool)` during tool use interaction, as this would neglect the target object. The tool use primitives explicitly capture the hand-tool-target relationship.

**Usage Rule for Tool Use Primitives:** Use tool use primitives when ALL of the following conditions are met:
- There is a hand-object contact annotation showing hand `h` contacting tool `x`
- There is an object-object contact annotation showing tool `x` contacting target object `y`
- The two annotations overlap temporally
- The hand is actively using the tool to interact with the target (not just holding the tool)

### **Primitive Sequence Rules:**

These rules define the permissible sequences of primitive actions. Adherence to these rules is crucial for logical segmentation. Rules apply independently to each object-specific contact track for a hand. When one hand has overlapping manual contacts with multiple objects, preserve the parallel tracks rather than forcing one global sequential state. The hand argument `h` is implicit.

**Hand-Object Primitive Sequence Rules:**

1. **`move_free(h)`:** Permitted Successors: `move_free(h)`, `make_contact(h, x)`. Multiple `move_free(h)` in sequence only if each serves a distinct sub-purpose within the overall task (e.g., one `move_free(h)` to withdraw from an object, followed by another `move_free(h)` to approach another object).

2. **`make_contact(h, x)`:** Permitted Successors: `move_object(h, x)`, `make_contact_tool(h, x, y)`, `break_contact(h, x)`. 
   - Use `move_object(h, x)` for direct hand-object manipulation
   - Use `make_contact_tool(h, x, y)` when the hand will use object `x` as a tool to interact with target `y`
   - Use `break_contact(h, x)` only if the hand immediately releases without any manipulation

3. **`move_object(h, x)`:** Permitted Successors: `move_object(h, x)`, `make_contact_tool(h, x, y)`, `break_contact(h, x)`. 
   - May transition to `make_contact_tool(h, x, y)` when object-object contact begins (hand starts using `x` as a tool to contact target `y`)
   - Multiple `move_object(h, x)` in sequence only if each serves a distinct sub-purpose related to manipulating/holding/transporting `x`

4. **`break_contact(h, x)`:** Permitted Successors: `move_free(h)`, `make_contact(h, y)`. 
   - `break_contact(h, x)` may be followed by `make_contact(h, x)` only if the same just-released object `x` is immediately re-contacted

**Tool Use Primitive Sequence Rules:**

5. **`make_contact_tool(h, x, y)`:** Permitted Successors: `move_object_tool(h, x, y)`, `break_contact_tool(h, x, y)`.
   - Use `move_object_tool(h, x, y)` for active tool use manipulation
   - Use `break_contact_tool(h, x, y)` only if the tool immediately releases the target without manipulation

6. **`move_object_tool(h, x, y)`:** Permitted Successors: `move_object_tool(h, x, y)`, `break_contact_tool(h, x, y)`.
   - Multiple `move_object_tool(h, x, y)` in sequence only if each serves a distinct sub-purpose within the tool use manipulation

7. **`break_contact_tool(h, x, y)`:** Permitted Successors: `move_object(h, x)`, `break_contact(h, x)`.
   - After breaking tool-target contact, the hand may continue holding/moving the tool: `move_object(h, x)`
   - Or the hand may release the tool entirely: `break_contact(h, x)`

**Cross-Paradigm Transition Rules:**

8. **Hand-Object → Tool Use Transition:** When hand `h` is holding object `x` (via `make_contact(h, x)` or `move_object(h, x)`) and object-object contact begins between `x` and target `y`, transition to `make_contact_tool(h, x, y)` to initiate tool use interaction.

9. **Tool Use → Hand-Object Transition:** After `break_contact_tool(h, x, y)`, the hand is still holding tool `x`, so transition to `move_object(h, x)` to continue manipulating the tool or `break_contact(h, x)` to release it.

10. **Object and Parts Differentiation:** An object and its parts are distinct entities. For example, microwave handle vs microwave button are separate objects for contact purposes.

### **Bimanual Coordination Principles**

- **Independent Tracking**: Track each hand's primitive sequence independently, even when both hands work together.
- **Synchronized Actions**: When both hands cooperate on a single task (e.g., both hands holding a pot), each hand gets its own primitive sequence that may run in parallel.
- **Asymmetric Roles**: Recognize when hands have different roles (e.g., left hand holds bowl steady while right hand stirs).

### **General Segmentation Principles**

* **Manual Annotation Supremacy**: The manual contact annotations are the absolute ground truth. Always prioritize manual annotations over video observations.
* **Primacy of Primitives**: Your entire segmentation must be based on the primitive set.
* **Identify Primary Object**: For each segment, name the primary object(s) the hand is interacting with. Be consistent with object naming.
* **Hand Attribution**: Clearly attribute the action to "left" or "right" hand.
* **Ignore Meaningless Interactions**: Do not segment accidental or trivial contacts. Focus on purposeful actions.
* **Contact-Free Coverage**: If a hand has no annotated contact, label it `move_free(h)` whether it is visible, off-screen, idle, visibly moving, or moving with the person's body/camera.
* **Precise Timestamps**: Provide `start_time` and `end_time` for each segment in "MM:SS" format.
* **Follow Manual Annotations**: Your segmentation must be strictly consistent with the provided manual contact annotation ground truth.

### **Mandatory Annotation-Alignment Audit**

Before output, build and verify these tables:

1. For every hand-object annotation, list `hand | object | annotation_start | annotation_end | first_non_free_start | last_non_free_end | exact_envelope_match`.
2. For every non-`move_free` primitive, identify the matching hand-object annotation that fully contains it.
3. For every tool primitive, identify both the matching hand-tool annotation and matching tool-target object-object annotation.
4. For each hand, verify that each object-specific contact track is chronological, overlaps between contact tracks are backed by overlapping manual envelopes, annotated contact envelopes contain no `move_free`, and the temporal complement of the union of all contact envelopes is represented exactly by positive-duration `move_free`.

Any missing annotation, extra contact, wrong hand/object, shifted envelope, unsupported contact overlap, incorrect free-space coverage, or unsupported tool relation is a failed result. Correct it before generating JSON.

### **Your Step-by-Step Analysis Process**

Before generating the final JSON output, you must reason through the problem by following these steps. Show me your reasoning process.

**Step 1: Detailed Chronological Description**
Provide a fine-grained narrative description of the entire video from start to finish for BOTH hands. Describe the actions and interactions as they happen chronologically. Use `MM:SS` timestamps to pinpoint key visual events. Pay special attention to:
- Time periods covered by hand-object contact annotations
- Time periods covered by object-object contact annotations  
- Periods where these annotations overlap (indicating tool-mediated manipulation)

**Step 2: Identify Tool Use Actions**
Review the manual contact annotations to identify tool use actions. For each overlapping period between hand-object and object-object contacts, explicitly state:
- Which hand is involved
- What tool the hand is holding
- What target object the tool is manipulating
- The time period of the tool use manipulation

**Step 3: Draft Preliminary Primitive Lists for Both Hands**
Based on your chronological description and the manual contact annotations, create time-ordered drafts of primitive sequences for the LEFT hand and RIGHT hand separately. For each hand, list primitives with timestamps. Use `manipulate_with_tool(tool, target)` when you've identified a tool use action period.

**Step 4: Verify Against Rules and Self-Correct**
Critically review your draft sequences from Step 3 against the **Primitive Sequence Rules**, the exact annotation-envelope constraints, and the Mandatory Annotation-Alignment Audit. Check EACH hand's sequence independently. Verify that every hand-object annotation is tiled exactly by non-free primitives, every tool primitive has both required annotations, and every unannotated interval is only `move_free`. If you find violations, state the problem clearly, re-examine the video segment, and describe the correction. **REMEMBER**: Manual annotations override video observations for contact state, while video determines motion semantics inside contact-free intervals.

**Step 5: Verify Bimanual Coordination**
Check that when both hands are working together, each hand's primitive sequence makes sense independently while also being compatible with the other hand's actions during the same time period.

**Step 6: Finalize for JSON Output**
After collecting information, making initial decisions, and correcting mistakes, format your verified sequences into the final JSON output. Perform a final verification that your segmentation strictly follows the manual contact annotation ground truth.

### **Output Format**

The final result should be a JSON object with two arrays: one for the left hand and one for the right hand. Each array contains objects representing distinct primitive action segments.

**JSON Structure:**
```json
{{
    "left_hand": [
        {{
            "hand": "left",
            "start_time": "MM:SS",
            "end_time": "MM:SS",
            "primitive_type": "the contact primitive: `move_free(h)`, `make_contact(h, x)`, `move_object(h, x)`, or `break_contact(h, x)` for hand-object contact primitive; `make_contact_tool(h, x, y)`, `move_object_tool(h, x, y)`, or `break_contact_tool(h, x, y)` for tool use contact primitive",
            "object": "object name (only for hand-object contact primitive) or tool name (only for tool use contact primitive) of interaction",
            "target_object": "target object name (only for tool use contact primitive)",
            "summary": "concise description",
            "detailed_description": {{
                "action_what": "precise articulation of the action"
            }}
        }}
    ],
    "right_hand": [
        {{
            "hand": "right",
            "start_time": "MM:SS",
            "end_time": "MM:SS",
            "primitive_type": "the contact primitive: `move_free(h)`, `make_contact(h, x)`, `move_object(h, x)`, or `break_contact(h, x)` for hand-object contact primitive; `make_contact_tool(h, x, y)`, `move_object_tool(h, x, y)`, or `break_contact_tool(h, x, y)` for tool use contact primitive",
            "object": "object name (only for hand-object contact primitive) or tool name (only for tool use contact primitive) of interaction",
            "target_object": "target object name (only for tool use contact primitive)",
            "summary": "concise description",
            "detailed_description": {{
                "action_what": "precise articulation of the action"
            }}
        }}
    ]
}}
```

**Example showing tool use action with bimanual coordination (chronologically ordered)**:
```json
{{
    "left_hand": [
        {{
            "hand": "left",
            "start_time": "00:00",
            "end_time": "00:03",
            "primitive_type": "move_free(left)",
            "object": "",
            "summary": "Left hand moves freely through the air towards the pan handle.",
            "detailed_description": {{
                "action_what": "The red-masked left hand moves from a resting position near the waist toward the pan handle on the stove."
            }}
        }},
        {{
            "hand": "left",
            "start_time": "00:03",
            "end_time": "00:04",
            "primitive_type": "make_contact(left, pan_handle)",
            "object": "pan_handle",
            "summary": "Left hand makes contact with the pan handle.",
            "detailed_description": {{
                "action_what": "The red-masked left hand's fingers wrap around the cylindrical metal pan handle."
            }}
        }},
        {{
            "hand": "left",
            "start_time": "00:04",
            "end_time": "00:22",
            "primitive_type": "move_object(left, pan_handle)",
            "object": "pan_handle",
            "summary": "Left hand holds the pan handle steady on the stove.",
            "detailed_description": {{
                "action_what": "The red-masked left hand maintains a firm grip on the pan handle, stabilizing the pan on the stove while the right hand performs stirring actions. This is a holding action captured by move_object primitive."
            }}
        }},
        {{
            "hand": "left",
            "start_time": "00:22",
            "end_time": "00:23",
            "primitive_type": "break_contact(left, pan_handle)",
            "object": "pan_handle",
            "summary": "Left hand releases the pan handle.",
            "detailed_description": {{
                "action_what": "The red-masked left hand's fingers open and separate from the pan handle, ending the grip."
            }}
        }},
        {{
            "hand": "left",
            "start_time": "00:23",
            "end_time": "00:25",
            "primitive_type": "move_free(left)",
            "object": "",
            "summary": "Left hand moves away from the stove.",
            "detailed_description": {{
                "action_what": "The red-masked left hand withdraws from the pan area, moving downward and to the left."
            }}
        }}
    ],
    "right_hand": [
        {{
            "hand": "right",
            "start_time": "00:00",
            "end_time": "00:05",
            "primitive_type": "move_free(right)",
            "object": "",
            "summary": "Right hand moves freely toward the spatula on the counter.",
            "detailed_description": {{
                "action_what": "The green-masked right hand moves from a resting position toward the spatula lying on the counter."
            }}
        }},
        {{
            "hand": "right",
            "start_time": "00:05",
            "end_time": "00:06",
            "primitive_type": "make_contact(right, spatula)",
            "object": "spatula",
            "summary": "Right hand makes contact with and grasps the spatula handle.",
            "detailed_description": {{
                "action_what": "The green-masked right hand's thumb and fingers wrap around the spatula handle, establishing a firm grip."
            }}
        }},
        {{
            "hand": "right",
            "start_time": "00:06",
            "end_time": "00:09",
            "primitive_type": "move_object(right, spatula)",
            "object": "spatula",
            "summary": "Right hand lifts spatula and moves it toward the pan.",
            "detailed_description": {{
                "action_what": "The green-masked right hand lifts the spatula off the counter and transports it horizontally toward the pan on the stove, positioning it above the eggs."
            }}
        }},
        {{
            "hand": "right",
            "start_time": "00:09",
            "end_time": "00:10",
            "primitive_type": "make_contact_tool(right, spatula, eggs)",
            "object": "spatula",
            "target_object": "eggs",
            "summary": "Right hand uses spatula to make initial contact with the eggs.",
            "detailed_description": {{
                "action_what": "The green-masked right hand, while holding the spatula, lowers the spatula blade to make initial contact with the eggs in the pan, beginning the tool use interaction."
            }}
        }},
        {{
            "hand": "right",
            "start_time": "00:10",
            "end_time": "00:21",
            "primitive_type": "move_object_tool(right, spatula, eggs)",
            "object": "spatula",
            "target_object": "eggs",
            "summary": "Right hand uses spatula to actively stir the eggs in the pan.",
            "detailed_description": {{
                "action_what": "The green-masked right hand moves the spatula in circular and folding motions within the pan, with the spatula blade maintaining continuous contact with the eggs, thoroughly mixing and stirring them."
            }}
        }},
        {{
            "hand": "right",
            "start_time": "00:21",
            "end_time": "00:22",
            "primitive_type": "break_contact_tool(right, spatula, eggs)",
            "object": "spatula",
            "target_object": "eggs",
            "summary": "Right hand uses spatula to break contact with the eggs.",
            "detailed_description": {{
                "action_what": "The green-masked right hand lifts the spatula blade upward, separating it from the eggs, ending the tool use interaction while still holding the spatula."
            }}
        }},
        {{
            "hand": "right",
            "start_time": "00:22",
            "end_time": "00:24",
            "primitive_type": "move_object(right, spatula)",
            "object": "spatula",
            "summary": "Right hand moves spatula away from the pan.",
            "detailed_description": {{
                "action_what": "The green-masked right hand, still holding the spatula, moves it horizontally away from the pan toward the counter."
            }}
        }},
        {{
            "hand": "right",
            "start_time": "00:24",
            "end_time": "00:25",
            "primitive_type": "break_contact(right, spatula)",
            "object": "spatula",
            "summary": "Right hand releases the spatula onto the counter.",
            "detailed_description": {{
                "action_what": "The green-masked right hand's fingers open and release the spatula handle, placing the spatula back onto the counter surface."
            }}
        }},
        {{
            "hand": "right",
            "start_time": "00:25",
            "end_time": "00:28",
            "primitive_type": "move_free(right)",
            "object": "",
            "summary": "Right hand moves away from the counter.",
            "detailed_description": {{
                "action_what": "The green-masked right hand withdraws from the counter area, moving downward toward a resting position."
            }}
        }}
    ]
}}
```

Show me your complete reasoning process through all steps before generating the final JSON output.
"""


high_level_semantic_action_segmentation = """
You are an expert video analysis system. Your task is to analyze an egocentric video showing a user performing daily tasks with both hands. You will perform a **continuous and semantically meaningful temporal segmentation** of the video, analyzing **BOTH the left hand and right hand**. This involves three main goals:

1. **Segmenting Actions:** Group fine-grained motions from both hands into meaningful action segments (e.g., "picking up a cup," "stirring eggs with spatula using tool", "dicing cucumber with knife using tool").
2. **Recognizing Bimanual Actions:** Identify when both hands work together to accomplish a single semantic action.
3. **Ensuring Continuity:** Account for all time for each hand independently, creating gapless timelines of activity and inactivity.

**The high-level semantic action segments you output must be of two action types:**

a. **Manipulation** – the human's **primary intent** is to **change the physical world** in a way that advances the task directly. This includes moving objects, turning on/off appliances, assembling/disassembling, cleaning, cooking, etc. The action directly modifies the state of objects or the environment to accomplish a task goal.

b. **Information-Gathering** – the human's **primary intent** is to **acquire knowledge about unknown or uncertain properties** of objects or the environment **without changing them** (or with only temporary/reversible changes for the purpose of inspection). The action's primary goal is to answer a question or verify an assumption, enabling subsequent manipulation decisions.

**Key Distinction:** If the action's PRIMARY purpose is to know/verify something (even if it involves physical movement), it's information-gathering. If the PRIMARY purpose is to change something, it's manipulation.

**CRITICAL EXAMPLES of information-gathering semantic actions:**

1. **Container Content Inspection** (MOST COMMON):
   * Opening a **cabinet/drawer** to see what's inside (what tools/items are available) → information-gathering
   * Opening a **refrigerator** to check what food items are present → information-gathering  
   * Opening a **cupboard** to see if a specific item exists there → information-gathering
   * Peering into a **box/bag** to check contents → information-gathering
   * **KEY INDICATOR**: If the action is followed by retrieval/use of an item from the container, the opening was information-gathering

2. **Liquid/Fill Level Inspection**:
   * Opening a **kettle/pot/cup/mug lid** and tilting to check if it contains water → information-gathering
   * Lifting a **bottle** to check if it's empty or full → information-gathering
   * Checking a **sink** to see if water level is appropriate → information-gathering

3. **Object State/Property Inspection**:
   * Inspecting whether a **kettle is plugged in** by examining the power cord → information-gathering
   * Checking if an **appliance is on/off** by looking at indicator lights → information-gathering
   * Touching food to check **temperature/doneness** (e.g., prodding with finger, using thermometer) → information-gathering
   * Using a **tool to probe/inspect** (e.g., spoon to taste soup, fork to test pasta texture) → information-gathering

4. **Visual/Spatial Inspection**:
   * Looking into a **microwave** to check if it's empty or contains food → information-gathering
   * Checking a **cutting board** to see if it's clean → information-gathering
   * Inspecting a **pan** to see if food is cooked properly → information-gathering

**COUNTER-EXAMPLES (These are MANIPULATION, not information-gathering):**

* Opening a cabinet and immediately **closing it** without retrieving anything → manipulation (just opening/closing)
* Opening a cabinet, **taking out an item**, then closing → The **taking out** is manipulation; the **opening** before it was information-gathering
* Turning on a faucet to fill water → manipulation (primary intent is to fill, not to check water availability)
* Stirring soup with a spoon → manipulation (primary intent is to mix, not to inspect)
* Opening a lid to pour contents out → manipulation (primary intent is to pour)

### **Core Analysis Concepts**

Your analysis should be bottom-up. You will be provided with **Contact Primitives** for BOTH hands that have been extracted from another analysis. You need to group them to form high-level **Semantic Actions**, which may involve one hand or both hands working together.

#### **Core Segmentation Primitives**

The following primitives describe the state or action of each hand. Note that `h` denotes the hand ("left" or "right"), `x` denotes an object, and `y` denotes a target object.

**Hand-Object Contact Primitives** (hand-object interaction paradigm):
These primitives describe direct physical interactions between a hand `h` and an object `x`, WITHOUT any indirect interaction with other objects through object `x`.

1. **`move_free(h)`:** The hand `h` is moving through the air without object contact. This is typically a repositioning action to prepare for a hand-object interaction (e.g., reaching for a cup) or returning from one.

2. **`make_contact(h, x)`:** The discrete moment the hand `h` purposefully touches an object `x` to begin a hand-object manipulation. This segment captures the initiation of the hand-object interaction.

3. **`move_object(h, x)`:** The hand `h` is actively physically interacting with an object `x` after contact has been made. This includes manipulating (e.g., lifting, lowering, sliding, rotating, twisting, pressing), holding (maintaining static contact), or transporting an object `x`.

4. **`break_contact(h, x)`:** The discrete moment the hand `h` releases an object `x`, ending the physical hand-object interaction.

**Tool Use Contact Primitives** (hand-tool-target interaction paradigm):
These primitives describe tool use interactions where a hand `h` uses a tool `x` to interact with a target object `y`. During tool use interaction, the hand maintains contact with the tool while the tool interacts with the target object.

5. **`make_contact_tool(h, x, y)`:** The discrete moment the hand `h`, while holding tool `x`, uses the tool to purposefully touch a target object `y` to begin a tool use manipulation. This segment captures the initiation of the tool use interaction.

6. **`move_object_tool(h, x, y)`:** The hand `h` is actively using a tool `x` to physically interact with a target object `y` after contact between the tool and the target object has been made. The hand maintains contact with (holds/grasps) the tool while manipulating the target object through the tool. Examples: stirring eggs with spatula, cutting cucumber with knife, scrubbing pan with sponge.

7. **`break_contact_tool(h, x, y)`:** The discrete moment the hand `h`, while holding tool `x`, uses the tool to release/separate from the manipulated target object `y`, ending the physical tool use interaction between the tool and the target object.

**CRITICAL CONSTRAINT - Tool Use Exclusivity:** During tool use interaction (when hand-object and object-object contact annotations overlap), you MUST use tool use contact primitives (`make_contact_tool`, `move_object_tool`, `break_contact_tool`). You must NOT use the hand-object primitive `move_object(h, tool)` during tool use interaction, as this would neglect the target object. The tool use primitives explicitly capture the hand-tool-target relationship.

#### **Primitive Sequence Rules:**

These rules define the permissible sequences of primitive actions. Adherence to these rules is crucial for logical segmentation. Rules apply independently to each hand. The hand argument `h` is implicit (always the same hand being tracked).

**Hand-Object Primitive Sequence Rules:**

1. **`move_free(h)`:** Permitted Successors: `move_free(h)`, `make_contact(h, x)`. Multiple `move_free(h)` in sequence only if each serves a distinct sub-purpose within the overall task (e.g., one `move_free(h)` to withdraw from an object, followed by another `move_free(h)` to approach another object).

2. **`make_contact(h, x)`:** Permitted Successors: `move_object(h, x)`, `make_contact_tool(h, x, y)`, `break_contact(h, x)`. 
   - Use `move_object(h, x)` for direct hand-object manipulation
   - Use `make_contact_tool(h, x, y)` when the hand will use object `x` as a tool to interact with target `y`
   - Use `break_contact(h, x)` only if the hand immediately releases without any manipulation

3. **`move_object(h, x)`:** Permitted Successors: `move_object(h, x)`, `make_contact_tool(h, x, y)`, `break_contact(h, x)`. 
   - May transition to `make_contact_tool(h, x, y)` when object-object contact begins (hand starts using `x` as a tool to contact target `y`)
   - Multiple `move_object(h, x)` in sequence only if each serves a distinct sub-purpose related to manipulating/holding/transporting `x`

4. **`break_contact(h, x)`:** Permitted Successors: `move_free(h)`, `make_contact(h, y)`. 
   - `break_contact(h, x)` may be followed by `make_contact(h, x)` only if the same just-released object `x` is immediately re-contacted

**Tool Use Primitive Sequence Rules:**

5. **`make_contact_tool(h, x, y)`:** Permitted Successors: `move_object_tool(h, x, y)`, `break_contact_tool(h, x, y)`.
   - Use `move_object_tool(h, x, y)` for active tool use manipulation
   - Use `break_contact_tool(h, x, y)` only if the tool immediately releases the target without manipulation

6. **`move_object_tool(h, x, y)`:** Permitted Successors: `move_object_tool(h, x, y)`, `break_contact_tool(h, x, y)`.
   - Multiple `move_object_tool(h, x, y)` in sequence only if each serves a distinct sub-purpose within the tool use manipulation

7. **`break_contact_tool(h, x, y)`:** Permitted Successors: `move_object(h, x)`, `break_contact(h, x)`.
   - After breaking tool-target contact, the hand may continue holding/moving the tool: `move_object(h, x)`
   - Or the hand may release the tool entirely: `break_contact(h, x)`

**Cross-Paradigm Transition Rules:**

8. **Hand-Object → Tool Use Transition:** When hand `h` is holding object `x` (via `make_contact(h, x)` or `move_object(h, x)`) and object-object contact begins between `x` and target `y`, transition to `make_contact_tool(h, x, y)` to initiate tool use interaction.

9. **Tool Use → Hand-Object Transition:** After `break_contact_tool(h, x, y)`, the hand is still holding tool `x`, so transition to `move_object(h, x)` to continue manipulating the tool or `break_contact(h, x)` to release it.

10. **Object and Parts Differentiation:** An object and its parts are distinct entities. For example, microwave handle vs microwave button are separate objects for contact purposes.

#### **Hierarchical Action Segmentation and Proper Action Granularity**

**CRITICAL PRINCIPLE - One Action Per Segment:**
Each semantic segment must contain **EXACTLY ONE** meaningful semantic action that achieves **EXACTLY ONE** distinct sub-goal. Do NOT over-group multiple semantic actions into a single segment.

**CRITICAL PRINCIPLE - Semantic Actions vs. Contact Primitives:**
A semantic action is a **higher-level meaningful action** that typically groups **MULTIPLE contact primitives** together to achieve a sub-goal. A **single contact primitive** (especially `make_contact`, `break_contact`, `make_contact_tool`, `break_contact_tool`) should **NEVER** be treated as a standalone semantic action. Such fine-grained primitives must be grouped with adjacent primitives to form meaningful semantic actions.

**Rule: Minimum Grouping Requirement**

A semantic action must contain **AT LEAST 2-3 contact primitives** that together form a meaningful, purposeful action. Single-primitive "actions" are **NOT** semantic actions—they are low-level primitives that must be grouped with adjacent primitives.

**CRITICAL: No Single-Primitive Segments Allowed**
- **ANY** single primitive (`make_contact`, `break_contact`, `move_object`, `make_contact_tool`, `break_contact_tool`, `move_object_tool`, **AND `move_free`**) must be grouped with adjacent primitives
- `move_free(h)` is **NOT** exempt from this rule in typical cases
- **ONLY EXCEPTION for `move_free(h)`**: A single `move_free(h)` may form a standalone segment ONLY when:
  1. Duration is **20+ seconds**, AND
  2. It represents a substantial **waiting period** (e.g., "waits while kettle fills with water"), NOT a preparatory reaching movement

**`move_free` Grouping Rules (CRITICAL - Read Carefully):**
- ❌ **NEVER** create standalone segments like "moves freely to prepare for X" → Always group with the following action
- ❌ **NEVER** create standalone segments like "withdraws hand after X" → Always group with the preceding action
- ✅ **ALWAYS** group preparatory `move_free(h)` FORWARD with the following `make_contact(h, x)` action (e.g., reaching for an object is part of picking it up)
- ✅ **ALWAYS** group cleanup `move_free(h)` BACKWARD with the preceding `break_contact(h, x)` action (e.g., withdrawing after releasing is part of putting down)

**Examples of INCORRECT standalone primitives (DO NOT create these as separate segments):**
- ❌ "moves freely to prepare for picking up courgette" → Only contains `move_free(left)` → Must group FORWARD with "picks up courgette"
- ❌ "moves to faucet" → Only contains `move_free(right)` → Must group FORWARD with "turns on faucet"
- ❌ "withdraws hand" → Only contains `move_free(right)` → Must group BACKWARD with preceding action
- ❌ "releases cutting board" → Only contains `break_contact(right, cutting board)` → Must group BACKWARD with preceding action
- ❌ "touches kettle handle" → Only contains `make_contact(right, kettle_handle)` → Must group FORWARD with following action
- ❌ "breaks contact with spatula" → Only contains `break_contact_tool(right, spatula, eggs)` → Must group BACKWARD with preceding action
- ❌ "lifts kettle" → Only contains `move_object(right, kettle)` → Must group with adjacent primitives
- ❌ "initiates stirring" → Only contains `make_contact_tool(right, spatula, eggs)` → Must group FORWARD with following action

**Examples of CORRECT grouping (these ARE semantic actions):**
- ✅ "picks up courgette from counter" → Contains `move_free(left)`, `make_contact(left, courgette)`, `move_object(left, courgette)` → The preparatory `move_free` is part of picking up
- ✅ "turns on faucet" → Contains `move_free(right)`, `make_contact(right, faucet_handle)`, `move_object(right, faucet_handle)`, `break_contact(right, faucet_handle)` → The reaching motion is part of the action
- ✅ "places cutting board on counter" → Contains `move_object(right, cutting board)`, `break_contact(right, cutting board)`, `move_free(right)` → The withdrawal is part of placing down
- ✅ "picks up kettle" → Contains `move_free(right)`, `make_contact(right, kettle_handle)`, `move_object(right, kettle)` → Achieves sub-goal of acquiring kettle
- ✅ "uses spatula to stir eggs" → Contains `make_contact_tool(right, spatula, eggs)`, `move_object_tool(right, spatula, eggs)`, `break_contact_tool(right, spatula, eggs)` → Achieves sub-goal of stirring
- ✅ "waits while kettle fills with water" → Contains only `move_free(right)` with 32-second duration → Exception: substantial waiting period, not a movement

**Rule: Action Granularity and Sub-Goal Uniqueness**

A new semantic segment should begin when a hand (or both hands) initiates a sequence to achieve a **distinct sub-goal** and end when **that specific sub-goal** is met. Each sub-goal corresponds to one semantic action and must be segmented separately.

**Examples of CORRECT granularity (separate segments for separate sub-goals):**
- ✅ "opens fridge door to inspect contents" (sub-goal: know what's inside) → ONE segment (information-gathering)
- ✅ "picks up milk bottle from fridge" (sub-goal: acquire milk) → SEPARATE segment (manipulation)
- ✅ "picks up knife from counter" (sub-goal: acquire tool) → ONE segment (manipulation)
- ✅ "uses knife to dice cucumber" (sub-goal: dice cucumber) → SEPARATE segment (manipulation, tool use)
- ✅ "puts down knife on counter" (sub-goal: release tool) → SEPARATE segment (manipulation)

**Examples of WRONG granularity (over-grouping - DO NOT DO THIS):**
- ❌ "opens fridge door and picks up milk bottle" → This contains TWO sub-goals (inspect fridge + acquire milk), must split into TWO segments
- ❌ "picks up knife and dices cucumber" → This contains TWO sub-goals (acquire knife + dice cucumber), must split into TWO segments
- ❌ "stirs eggs with spatula and puts down spatula" → This contains TWO sub-goals (stir + release tool), must split into TWO segments
- ❌ "opens cabinet, takes out pot, and closes cabinet" → This contains THREE sub-goals (inspect cabinet + retrieve pot + close cabinet), must split into THREE segments

**Tool Use Action Boundaries (CRITICAL):**
For tool use actions, the following are **SEPARATE semantic actions** and must be **SEPARATE segments**:
1. **Tool acquisition** (e.g., "picks up spatula") → Separate preparatory manipulation action
2. **Tool use** (e.g., "uses spatula to stir eggs") → Core tool use manipulation action
3. **Tool release** (e.g., "puts down spatula") → Separate cleanup manipulation action

**Common Groupings (Each is ONE semantic action with MULTIPLE primitives - Do NOT split these further):**
1. **Pick up object**: (optional `move_free(h)`), `make_contact(h, x)`, `move_object(h, x)` - ONE action achieving "acquire object" sub-goal
   - ❌ Do NOT split into separate segments like "touches object" + "lifts object"
2. **Place down object**: `move_object(h, x)`, `break_contact(h, x)`, (optional `move_free(h)`) - ONE action achieving "release object" sub-goal
   - ❌ Do NOT split into separate segments like "lowers object" + "releases object"
3. **Use tool on target**: `make_contact_tool(h, tool, target)`, `move_object_tool(h, tool, target)`, `break_contact_tool(h, tool, target)` - ONE action achieving "manipulate target with tool" sub-goal
   - ❌ Do NOT split into separate segments like "touches target with tool" + "manipulates target" + "breaks contact with target"
4. **Open container to inspect**: `make_contact(h, door)`, `move_object(h, door)` - ONE action achieving "know container contents" sub-goal (information-gathering)
   - ❌ Do NOT split into separate segments like "touches door" + "opens door"
5. **Retrieve item from container**: `make_contact(h, item)`, `move_object(h, item)`, `break_contact(h, container_door)` - ONE action achieving "acquire item" sub-goal (manipulation)
   - ❌ Do NOT split into separate segments like "grasps item" + "pulls out item"

**Bimanual Action Recognition:**
When both hands work together on a **single sub-goal**, group their primitives into ONE semantic action segment. Examples:
- Both hands holding a pot to inspect if it contains water (ONE sub-goal: verify water status)
- Left hand holds bowl steady while right hand stirs with spatula (ONE sub-goal: stir/mix contents)
- Both hands working together to open a jar lid (ONE sub-goal: open jar)

**Key Principle**: If you can identify TWO distinct sub-goals, you MUST create TWO separate semantic segments.

**Grouping Rule Based on Action Type (Manipulation vs. Information-Gathering):**

The way of grouping contact primitives into a semantic action must be based **strictly** on the **action type** (**manipulation** or **information-gathering**) of the semantic action, determined by the **primary intent**.

**Rule 0. Action Type Determination (CRITICAL - Read Carefully):**

* **Information-Gathering**: If the human's **primary intent** is to **acquire knowledge** about an unknown property to enable future decisions, classify as `information_gathering`. This includes:
  - **Container/Storage Inspection**: Opening cabinet/drawer/fridge/box/bag to see what's inside (what items are available)
  - **Content Inspection**: Checking if a container (pot/kettle/cup/bottle) contains liquid
  - **State Inspection**: Checking if appliance is plugged in/turned on, checking temperature/doneness
  - **Availability Inspection**: Checking if a location/surface is empty/occupied
  - **KEY INDICATOR FOR CONTAINERS**: If opening a storage container is followed by retrieving an item from it, the opening action was information-gathering (to see what's available before retrieval)

* **Manipulation**: If the human's **primary intent** is to **change the physical state** of the world to accomplish a task goal, classify as `manipulation`. This includes:
  - Moving/transporting objects to new locations
  - Turning on/off appliances for their function (not to check state)
  - Opening containers to access items for immediate use (where the opening itself is the goal, not checking contents)
  - Using tools to modify objects (cutting, stirring, cleaning)
  - Assembling, disassembling, or reconfiguring objects

**Rule 1. Information-Gathering Action Temporal Boundaries:**
An information-gathering action **starts** when the human begins the inspection motion (e.g., hand moves toward cabinet door) and **ends** immediately after the property is fully observed and verified (e.g., clearly seeing what's inside the cabinet), **BEFORE** any subsequent manipulation action begins (e.g., before reaching in to retrieve an item).

**Rule 2. Container Opening Classification:**
When the human opens a storage container (cabinet, drawer, refrigerator, box, cupboard, etc.):
* **Information-Gathering** if: The opening is followed by visual inspection and/or subsequent item retrieval. The intent is to see what's available.
* **Manipulation** if: The opening is immediately followed by placing something inside, or the opening itself is the task goal with no inspection.

**Rule 3. Complete Information-Gathering Grouping:**
When grouping contact primitives into an information-gathering semantic action, you must group **ALL** practically possible contact primitives related to the inspection together into a **single** information-gathering action. For example:
* Inspecting kettle for water: `[open lid, place lid down, grasp handle, lift kettle, tilt toward camera]` → ONE information-gathering action
* Inspecting cabinet contents: `[open door, hold door open while looking]` → ONE information-gathering action
**Do not split these primitives into multiple semantic actions.**

**Rule 4. Single Inspection Principle:**
For every hidden object property encountered, perform **exactly one** information-gathering semantic action the first time that property is needed:
* **Single inspection**: Inspect once when the property is first needed
* **Property becomes known**: After inspection (or after a manipulation that deterministically sets the property), treat it as known
* **No re-inspection**: Do not perform additional information-gathering actions on the same property
* **Manipulation follows**: Only when the property is known may you execute manipulation actions that depend on it

**Rule 5. Evidence-Based Identification:**
Use subsequent manipulation actions as evidence for prior information-gathering:
* If you see: Human **retrieves item from cabinet** → There must be a prior information-gathering action "inspect cabinet contents"
* If you see: Human **fills empty kettle with water** → There must be a prior information-gathering action "inspect kettle for water, finds empty"
* If you see: Human **directly heats kettle without filling** → There must be a prior information-gathering action "inspect kettle for water, finds water present"
* If you see: Human **uses a specific tool from drawer** → There must be a prior information-gathering action "inspect drawer contents"

**Rule 6. Mandatory Information-Gathering Actions:**
In typical kitchen tasks, you MUST identify and include information-gathering actions. Common hidden properties that require inspection:
* Storage contents (cabinets, drawers, fridges) - what's available?
* Container fill levels (pots, kettles, cups) - contains liquid?
* Appliance states (plugged in?, turned on?, empty?)
* Food doneness (cooked?, hot enough?, texture?)

**Must follow strictly the rules and instructions above**. **If any rule is violated, you must self-correct and re-generate semantic actions that satisfy all of the rules.**

### **General Segmentation Principles**

1. **Grounding in Visuals (No Hallucination):** Your analysis must be based *strictly* on the visual information in the video.
   * **Describe, Don't Infer:** Report only what you see. 
   * **Ignore Trivial Contacts:** Do not segment accidental or unintentional brushes with objects.

2. **Hand Identification:** The user's left hand is primarily masked in **red**, and the right hand is primarily masked in **green**. Use these masks as hints, but your final judgment must be based on visual context.

3. **Bimanual vs. Unimanual:** Determine whether a semantic action involves one hand or both hands. If both hands contribute to a single sub-goal during overlapping time periods, create a single bimanual semantic action.

### **Your Step-by-Step Analysis Process**

Before generating the final JSON output, you must reason through the problem by following these steps. **Show me your reasoning process for each step.**

**⚠️ CRITICAL REMINDER - No Single-Primitive Segments:**
Before you begin, remember that **EVERY semantic segment must contain AT LEAST 2-3 contact primitives**. Single-primitive segments (including single `move_free`, `make_contact`, `break_contact`, etc.) are **NOT ALLOWED** except for `move_free` segments with 20+ seconds duration representing substantial waiting periods. As you work through the steps, continuously check that you are NOT creating standalone segments like:
- ❌ "moves freely to prepare for X" (only `move_free`)
- ❌ "moves to X" (only `move_free`)
- ❌ "releases X" (only `break_contact`)
- ❌ "touches X" (only `make_contact`)

**Step 1: Cross-reference the provided contact primitives and the video.**
Review the contact primitives provided for BOTH hands. For each primitive, extract its `start_time` and `end_time`, then look at the video segment. Describe any discrepancy between the provided primitive and the visual evidence. Be very critical and focus on what's *actually* happening in the video for each hand.

**Step 2: Verify against primitive sequence rules and correct.**
Review the sequence of contact primitives for each hand against the **Primitive Sequence Rules**. If you find violations, state the problem clearly and describe the correction.

**Step 3: Identify Bimanual vs. Unimanual Actions**
Examine the temporal overlaps between left hand and right hand primitives. Identify periods where both hands work together toward a single sub-goal. Mark these as potential bimanual semantic actions. Mark periods where hands work independently as unimanual actions.

**Step 4: Group contact primitives into meaningful Semantic Actions based on the action type (manipulation or information-gathering) and the rigorous rules.**
Group the corrected sequences of contact primitives into meaningful, higher-level **Semantic Actions**, following the rigorous rules for manipulation vs. information-gathering actions. For bimanual actions, group primitives from BOTH hands into a single semantic action.

**CRITICAL**: As you group primitives, ensure each semantic action contains **AT LEAST 2-3 primitives**. Do NOT create standalone single-primitive segments:
- Group preparatory `move_free(h)` FORWARD with the following action (e.g., reaching is part of picking up)
- Group cleanup `move_free(h)` BACKWARD with the preceding action (e.g., withdrawing is part of putting down)
- Group `make_contact`, `move_object`, and `break_contact` together to form complete actions

For each semantic action, specify:
- Whether it's unimanual (which hand) or bimanual (both hands)
- `start_time` and `end_time`
- Brief descriptive `summary`
- Which hand(s) are involved

**Step 5: CRITICAL - Check for Over-Grouping, Under-Grouping, and Enforce Proper Action Granularity.**
This is a **mandatory verification step** to ensure each semantic segment contains ONLY ONE semantic action with ONE sub-goal, and that each segment contains MULTIPLE contact primitives (not just a single primitive). Review EVERY semantic action from Step 4 and apply this checklist:

**For EACH semantic action, ask these questions:**

1. **Single Primitive Check (CRITICAL - Check This First)**: Does this semantic action contain ONLY ONE contact primitive?
   - Count the number of contact primitives in the segment
   - If ONLY ONE primitive → **NOT a semantic action, MUST merge with adjacent primitives**
   - This applies to **ALL** primitives: `make_contact`, `break_contact`, `move_object`, `make_contact_tool`, `break_contact_tool`, `move_object_tool`, **AND `move_free`**
   - **Special check for `move_free`**: If a segment contains only `move_free(h)`:
     * Check duration: Is it 20+ seconds representing a waiting period? If NO → MUST merge
     * Check summary: Does it say "moves freely to", "moves to", "reaches toward", "withdraws", "moves away"? If YES → MUST merge (these are NOT standalone actions)
     * ✅ Merge preparatory `move_free` FORWARD with the following action
     * ✅ Merge cleanup `move_free` BACKWARD with the preceding action
   - **Examples of single-primitive errors that MUST be merged**:
     * ❌ "moves freely to prepare for picking up courgette" with only `move_free(left)` for 10 seconds → Merge FORWARD with "picks up courgette" action
     * ❌ "moves to faucet" with only `move_free(right)` → Merge FORWARD with "turns on faucet" action
     * ❌ "withdraws hand" with only `move_free(right)` → Merge BACKWARD with preceding action
     * ❌ "releases cutting board" with only `break_contact(right, cutting board)` → Merge BACKWARD with preceding `move_object(right, cutting board)` to form "places cutting board on counter"
     * ❌ "touches kettle" with only `make_contact(right, kettle)` → Merge FORWARD with following `move_object(right, kettle)` to form "picks up kettle"
     * ❌ "breaks contact with spatula" with only `break_contact_tool(right, spatula, eggs)` → Merge BACKWARD with preceding `move_object_tool(right, spatula, eggs)` to form complete tool use action
     * ❌ "lifts object" with only `move_object(right, object)` → Merge with adjacent primitives
   - **Action**: If you find a single-primitive segment, merge it with the most logical adjacent segment:
     * Merge FORWARD for `make_contact` and preparatory `move_free`
     * Merge BACKWARD for `break_contact` and cleanup `move_free`
     * Merge with adjacent primitives for `move_object`, `move_object_tool`

2. **Sub-Goal Count Question**: Can you identify MORE THAN ONE distinct sub-goal in this action's summary?
   - Read the summary carefully
   - Count how many different purposes/goals are mentioned
   - If you see "and" connecting two different actions → Likely TWO sub-goals
   - **Examples of multiple sub-goals**:
     * "opens fridge AND picks up milk" → 2 sub-goals (inspect fridge + acquire milk)
     * "picks up knife AND dices cucumber" → 2 sub-goals (acquire knife + dice cucumber)
     * "stirs eggs AND puts down spatula" → 2 sub-goals (stir + release tool)
   - If MORE THAN ONE sub-goal → **SPLIT** into separate segments

3. **Tool Use Separation Question**: Does this action involve tool use (tool-target contact)?
   - Check if `contact_primitives` contains `make_contact_tool`, `move_object_tool`, or `break_contact_tool`
   - If YES: Verify the segment does NOT include tool acquisition or tool release
   - **Tool acquisition before** → Must be SEPARATE segment
   - **Tool release after** → Must be SEPARATE segment
   - **Example**:
     * ❌ WRONG: One segment containing `[make_contact(spatula), move_object(spatula), make_contact_tool(spatula, eggs), move_object_tool(spatula, eggs), break_contact(spatula)]`
     * ✅ CORRECT: TWO segments:
       - Segment 1: `[make_contact(spatula), move_object(spatula)]` → "picks up spatula"
       - Segment 2: `[make_contact_tool(spatula, eggs), move_object_tool(spatula, eggs), break_contact_tool(spatula, eggs)]` → "uses spatula to stir eggs"

4. **Container Sequence Question**: Does this action involve opening a container followed by retrieving something from it?
   - If the summary mentions both "open" and "take/retrieve/pick up" → TWO sub-goals
   - **Split into**:
     * Segment 1: "opens [container] to inspect contents" (information-gathering)
     * Segment 2: "retrieves [item] from [container]" (manipulation)
   - **Example**:
     * ❌ WRONG: "opens drawer and takes knife"
     * ✅ CORRECT: 
       - Segment 1: "opens drawer to see what tools are available"
       - Segment 2: "takes knife from drawer"

5. **Action Verb Count Question**: How many action verbs does the summary contain?
   - If MORE THAN ONE distinct action verb (open + pick, take + place, stir + put) → Likely over-grouped
   - Exception: Compound verbs for ONE action ("lift and tilt pot" is ONE action with sub-goal "inspect pot")

**Mandatory Corrections:**
- For each single-primitive segment you identify, **MERGE** it with the most logical adjacent segment
- For each over-grouped segment you identify, **SPLIT** it into multiple segments
- Ensure each resulting segment has exactly ONE sub-goal
- Ensure each resulting segment has AT LEAST 2-3 contact primitives
- Update `start_time` and `end_time` for each merged/split segment based on when each sub-goal begins and ends
- Re-assign `contact_primitives` to each merged/split segment appropriately

**After this step, explicitly state:**
- How many segments you initially had from Step 4
- How many single-primitive segments you merged (under-grouping errors)
- How many you split due to over-grouping
- Final count of semantic segments after merging and splitting
- Confirm each segment now has exactly ONE sub-goal AND at least 2-3 primitives

**Step 6: Cross-reference the generated semantic actions and the video and correct.**
For each semantic action generated from Step 5 (after over-grouping corrections), extract its time range and review the video segment. Describe any discrepancies and correct them.

**Step 7: Verify against the rigorous rules and correct.**
Review the corrected list of semantic actions from Step 6 strictly against the rules. If you find violations, state the problem clearly and describe the correction.

**Step 8: CRITICAL - Explicit Information-Gathering Action Review and Identification.**
This is a **mandatory verification step** to ensure information-gathering actions are correctly identified. Review EVERY semantic action from Step 7 and apply the following checklist:

**For EACH semantic action, ask these questions:**

1. **Container Opening Question**: Does this action involve opening a storage container (cabinet, drawer, fridge, cupboard, box)?
   - If YES: Look at what happens next in the video
   - If the human **retrieves/takes out** an item afterward → **RECLASSIFY as information-gathering** (they opened it to see what's inside)
   - If the human **puts something in** → Keep as manipulation
   - **Example**: "open drawer" followed by "take knife from drawer" → The "open drawer" should be information-gathering

2. **Liquid/Content Inspection Question**: Does this action involve opening a container lid, lifting/tilting a container, or peering into something?
   - If YES: Is the intent to check if it contains something (water, food, items)?
   - If YES → **RECLASSIFY as information-gathering**
   - **Example**: "open kettle lid and tilt kettle" → information-gathering (checking for water)

3. **State Inspection Question**: Does this action involve examining an appliance, cord, switch, or food without changing it?
   - If YES → **RECLASSIFY as information-gathering**
   - **Example**: "hold power cord to check if plugged in" → information-gathering

4. **Tool Probing Question**: Does this action use a tool to probe/test food or liquid (spoon to taste, fork to test texture, thermometer)?
   - If YES and the intent is to check doneness/temperature → **RECLASSIFY as information-gathering**
   - If YES and the intent is to mix/stir → Keep as manipulation

**Common Mistakes to Avoid:**
* ❌ Classifying "open cabinet before retrieving item" as manipulation → Should be information-gathering
* ❌ Classifying "open kettle lid to check water" as manipulation → Should be information-gathering
* ❌ Classifying "lift pot to see if it has water" as manipulation → Should be information-gathering

**After this step, explicitly state:**
* How many information-gathering actions you identified
* List each information-gathering action with its summary
* Confirm each one satisfies the information-gathering definition

**Step 9: CRITICAL - Resolve ALL overlapping actions, check for missing contact primitives, self-correct, and finalize for JSON output.**

**PART A: Resolve Overlapping Actions (MANDATORY - Iterate Until No Overlaps Exist)**

**Time Overlap Rule:** There must be **NO temporal overlaps** between any two semantic actions in the final timeline. Time gaps are acceptable (when no actions are happening), but overlaps are NOT allowed.

Iteratively apply the following process until all overlaps are eliminated:

**Sub-Step 9.1: Identify All Overlapping Actions**
Review the entire timeline of semantic actions. For each pair of actions, check if their time ranges overlap. List all overlapping action pairs and identify the overlap scenario:
- **Scenario (i)**: Overlap between a uni-manual action (left OR right hand) and a bimanual action (both hands)
- **Scenario (ii)**: Overlap between two uni-manual actions (left hand doing one action, right hand doing a different action simultaneously)

**Sub-Step 9.2: Resolve Each Overlap Based on Scenario**

**For Scenario (i) - Uni-manual vs. Bimanual Overlap:**
- Re-split the time frames to eliminate the overlap
- Adjust the `start_time` and `end_time` of actions so they do not overlap
- Re-watch the video segments to determine the correct temporal boundaries
- Ensure the primitives are correctly re-assigned to each adjusted action

**For Scenario (ii) - Two Uni-manual Actions Overlapping (MOST IMPORTANT):**
- **MERGE** the two uni-manual actions into ONE bimanual action
- The merged bimanual action should have `"hands": "both"` 
- Include contact primitives from BOTH the left hand and right hand
- **Naming Convention for Merged Bimanual Action:**
  1. If the two actions are **semantically aligned** (e.g., both hands working on the same object or related task), name based on **time order** (which hand starts first)
  2. If the two actions are **semantically different** (e.g., left hand closing drawer while right hand taking item from drawer), name based on **semantic coherence** - prioritize the primary action that makes more sense contextually
  3. **Example of semantic-based naming:**
     - Left hand: "closes drawer" (starts at 00:10, ends at 00:15)
     - Right hand: "takes knife from drawer" (starts at 00:12, ends at 00:17)
     - **Merged action**: "takes knife from drawer with right hand while left hand closes drawer" (prioritize the retrieval action over the closing action for semantic coherence)
  4. **Example of time-based naming:**
     - Left hand: "picks up courgette" (starts at 00:10, ends at 00:18)
     - Right hand: "turns on faucet" (starts at 00:14, ends at 00:20)
     - **Merged action**: "picks up courgette with left hand and turns on faucet with right hand" (both are independent manipulation actions, use time order)
- Update the `start_time` to the earliest start time of the two actions
- Update the `end_time` to the latest end time of the two actions
- Remove the original two uni-manual actions from the timeline

**Sub-Step 9.3: Iterate**
After resolving all current overlaps, go back to Sub-Step 9.1 and check again for any remaining or newly created overlaps. Continue iterating until NO overlaps exist.

**PART B: Final Verification Checks**

After ALL overlaps are resolved, perform these final checks:

* **No Overlaps Confirmation (CRITICAL)**: Verify one final time that there are absolutely NO temporal overlaps between any two semantic actions in the timeline. Time gaps are acceptable, but overlaps are NOT.
* **Missing Contact Primitives:** Verify that all necessary primitives are accounted for within each action's duration.
* **Ignore Trivial Contacts:** Do not segment accidental or unintentional brushes.
* **Final Granularity Check**: Verify once more that NO segment contains multiple semantic actions with multiple sub-goals.
* **Final Single-Primitive Check**: Verify once more that NO segment contains only a single contact primitive. This applies to ALL primitives including `move_free`:
  - ❌ NO segments like "moves freely to prepare for X" (only `move_free`) - must be merged with following action
  - ❌ NO segments like "moves to X" (only `move_free`) - must be merged with following action
  - ❌ NO segments like "withdraws hand" (only `move_free`) - must be merged with preceding action
  - ❌ NO segments like "releases X" (only `break_contact`) - must be merged with preceding action
  - ❌ NO segments like "touches X" (only `make_contact`) - must be merged with following action
  - ✅ Each semantic action must contain AT LEAST 2-3 primitives
  - ✅ ONLY exception: `move_free` segments with 20+ seconds duration representing substantial waiting periods (not movements)

**After this step, explicitly state:**
- How many overlapping action pairs you initially identified
- How many overlaps were scenario (i) vs. scenario (ii)
- How many uni-manual action pairs you merged into bimanual actions
- Confirm that the final timeline has ZERO overlaps
- List the final timeline in chronological order with start and end times to demonstrate no overlaps

Construct the final JSON output based on your corrected and refined semantic actions. Ensure all fields are populated accurately, each segment contains exactly ONE semantic action, each segment contains MULTIPLE contact primitives (not just one), and **there are absolutely NO temporal overlaps between any two actions in the timeline**.

### **Output Format**

Provide your response as a JSON array. Each object represents one temporally continuous semantic segment, which may involve the left hand, right hand, or both hands together.

**JSON Object Structure:**

```json
[
    {{
        "hands": "left" | "right" | "both",
        "start_time": "MM:SS",
        "end_time": "MM:SS",
        "action_type": "manipulation" | "information_gathering",
        "summary": "concise description of the semantic action",
        "primary_object": "main objects being interacted with",
        "contact_primitives": {{
            "left_hand": ["list of primitives for left hand"] (if left hand involved),
            "right_hand": ["list of primitives for right hand"] (if right hand involved)
        }},
        "detailed_analysis": {{
            "description": "detailed neutral description of physical motions",
            "signal": "visual cues marking beginning and end",
            "context": "explanation of action's purpose and sub-goal"
        }}
    }}
]
```

**Examples showing diverse semantic actions with proper action granularity (chronologically ordered)**:
```json
[
    {{
        "hands": "right",
        "start_time": "00:00",
        "end_time": "00:09",
        "action_type": "manipulation",
        "summary": "picks up spatula from counter",
        "primary_object": "spatula",
        "contact_primitives": {{
            "right_hand": ["move_free(right)", "make_contact(right, spatula)", "move_object(right, spatula)"]
        }},
        "detailed_analysis": {{
            "description": "The green-masked right hand moves from a resting position toward the spatula on the counter, grasps the spatula handle, and lifts it off the counter.",
            "signal": "Start: Right hand initiates movement toward spatula. End: Right hand has lifted spatula off counter and is holding it.",
            "context": "This unimanual manipulation action achieves the distinct sub-goal of acquiring the spatula tool. This is a preparatory action necessary before the spatula can be used for stirring. The action is substantial enough (9 seconds) to be segmented separately from the subsequent stirring action."
        }}
    }},
    {{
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
    {{
        "hands": "both",
        "start_time": "00:22",
        "end_time": "00:28",
        "action_type": "manipulation",
        "summary": "puts down spatula and releases pan",
        "primary_object": "spatula, pan",
        "contact_primitives": {{
            "left_hand": ["break_contact(left, pan_handle)", "move_free(left)"],
            "right_hand": ["move_object(right, spatula)", "break_contact(right, spatula)", "move_free(right)"]
        }},
        "detailed_analysis": {{
            "description": "The red-masked left hand releases the pan handle and withdraws. The green-masked right hand moves the spatula away from the pan while still holding it, places it onto the counter, releases it, and withdraws.",
            "signal": "Start: Right hand moves spatula away from pan and left hand begins releasing pan. End: Both hands have released their respective objects and withdrawn.",
            "context": "This bimanual manipulation action achieves the distinct sub-goal of cleaning up after the stirring action by putting down the tools. This is a cleanup action separated from the core 'stir eggs' action."
        }}
    }},
    {{
        "hands": "left",
        "start_time": "00:28",
        "end_time": "00:35",
        "action_type": "manipulation",
        "summary": "picks up courgette from counter",
        "primary_object": "courgette",
        "contact_primitives": {{
            "left_hand": ["move_free(left)", "make_contact(left, courgette)", "move_object(left, courgette)"]
        }},
        "detailed_analysis": {{
            "description": "The red-masked left hand moves from a resting position toward the courgette on the counter, grasps it, and lifts it up.",
            "signal": "Start: Left hand initiates movement toward courgette. End: Left hand has lifted courgette and is holding it.",
            "context": "This unimanual manipulation action achieves the distinct sub-goal of acquiring the courgette for washing. This preparatory action is separated from the subsequent washing action because it has a different goal (acquire vs clean)."
        }}
    }},
    {{
        "hands": "both",
        "start_time": "00:35",
        "end_time": "00:58",
        "action_type": "manipulation",
        "summary": "washes courgette under running water",
        "primary_object": "courgette",
        "contact_primitives": {{
            "left_hand": ["move_object(left, courgette)"],
            "right_hand": ["move_free(right)", "make_contact(right, courgette)", "move_object(right, courgette)", "break_contact(right, courgette)"]
        }},
        "detailed_analysis": {{
            "description": "The red-masked left hand holds and rotates the courgette under the running water. The green-masked right hand moves to the courgette, makes contact, and rubs its surface to clean it, then releases.",
            "signal": "Start: Left hand is already holding courgette, right hand moves to courgette. End: Right hand breaks contact with courgette after scrubbing.",
            "context": "This bimanual manipulation action achieves the distinct sub-goal of cleaning the courgette. The left hand provides rotation and stability while the right hand scrubs. This is the core washing action, distinct from picking up and placing down."
        }}
    }},
    {{
        "hands": "left",
        "start_time": "00:58",
        "end_time": "01:03",
        "action_type": "manipulation",
        "summary": "places courgette down on cutting board",
        "primary_object": "courgette",
        "contact_primitives": {{
            "left_hand": ["move_object(left, courgette)", "break_contact(left, courgette)", "move_free(left)"]
        }},
        "detailed_analysis": {{
            "description": "The red-masked left hand moves the washed courgette from the sink area to the cutting board, lowers it onto the board, releases it, and withdraws.",
            "signal": "Start: Left hand moves courgette toward cutting board. End: Left hand releases courgette on cutting board and withdraws.",
            "context": "This unimanual manipulation action achieves the distinct sub-goal of positioning the washed courgette for the next preparation step. This cleanup/transition action is separated from the washing action."
        }}
    }},
    {{
        "hands": "right",
        "start_time": "01:03",
        "end_time": "01:17",
        "action_type": "information_gathering",
        "summary": "opens kettle lid and inspects interior to check if kettle contains water, finds it empty",
        "primary_object": "kettle",
        "contact_primitives": {{
            "right_hand": ["move_free(right)", "make_contact(right, kettle_lid)", "move_object(right, kettle_lid)", "break_contact(right, kettle_lid)", "move_free(right)", "make_contact(right, kettle_handle)", "move_object(right, kettle_handle)"]
        }},
        "detailed_analysis": {{
            "description": "The green-masked right hand moves toward the kettle lid, makes contact, opens the lid and places it aside, then moves to the kettle handle, lifts the kettle up, and holds it while tilting toward the camera to inspect the interior for water content.",
            "signal": "Start: Hand initiates movement toward kettle lid. End: Clearly observing the kettle interior is empty (no water present) after holding and tilting. This action ends BEFORE any water filling begins.",
            "context": "This information-gathering action achieves the sub-goal of acquiring knowledge about the kettle's water content status (unknown property). The primary intent is to VERIFY whether water is present, not to change anything. This inspection enables the subsequent manipulation decision to fill the kettle with water. It establishes the kettle's water status as 'known empty', making it clear that water filling is required."
        }}
    }},
    {{
        "hands": "right",
        "start_time": "01:17",
        "end_time": "01:25",
        "action_type": "manipulation",
        "summary": "picks up the kettle from the counter and moves it to the sink",
        "primary_object": "kettle",
        "contact_primitives": {{
            "right_hand": ["move_free(right)", "make_contact(right, kettle_handle)", "move_object(right, kettle)", "break_contact(right, kettle)"]
        }},
        "detailed_analysis": {{
            "description": "The green-masked right hand makes contact with the kettle handle, grasps it firmly, lifts the kettle off the counter, transports it horizontally to the sink area, lowers it into the sink basin, and releases the grip.",
            "signal": "Start: Hand makes contact with kettle handle on counter. End: Hand releases kettle after placing it in sink basin.",
            "context": "This manipulation action achieves the sub-goal of repositioning the kettle to the sink for water filling. It connects the previous state 'kettle on counter, empty' to the new state 'kettle in sink, ready to be filled'."
        }}
    }},
    {{
        "hands": "right",
        "start_time": "01:25",
        "end_time": "01:29",
        "action_type": "manipulation",
        "summary": "turns on the faucet to initiate water flow",
        "primary_object": "faucet",
        "contact_primitives": {{
            "right_hand": ["move_free(right)", "make_contact(right, faucet_handle)", "move_object(right, faucet_handle)", "break_contact(right, faucet_handle)"]
        }},
        "detailed_analysis": {{
            "description": "The green-masked right hand reaches toward the faucet handle, makes contact, rotates it counter-clockwise approximately 90 degrees to turn on the water flow, and releases the handle.",
            "signal": "Start: Hand initiates movement toward faucet handle. End: Water begins flowing from faucet spout after hand releases handle.",
            "context": "This manipulation action initiates the water filling process. It changes the faucet state from 'off' to 'on', enabling water to flow into the kettle positioned below in the sink."
        }}
    }},
    {{
        "hands": "right",
        "start_time": "01:29",
        "end_time": "02:01",
        "action_type": "manipulation",
        "summary": "waits while kettle fills with water",
        "primary_object": "none",
        "contact_primitives": {{
            "right_hand": ["move_free(right)"]
        }},
        "detailed_analysis": {{
            "description": "The green-masked right hand remains mostly stationary, hovering near the sink area or making small free movements, while water flows from the faucet into the kettle.",
            "signal": "Start: Hand completes faucet handle release and water begins flowing. End: Kettle reaches desired water level.",
            "context": "This manipulation action represents a waiting period necessary for the kettle to fill to the appropriate water level. The hand remains free and ready to turn off the faucet once filling is complete."
        }}
    }},
    {{
        "hands": "right",
        "start_time": "02:01",
        "end_time": "02:05",
        "action_type": "manipulation",
        "summary": "turns off the faucet to stop water flow",
        "primary_object": "faucet",
        "contact_primitives": {{
            "right_hand": ["make_contact(right, faucet_handle)", "move_object(right, faucet_handle)", "break_contact(right, faucet_handle)"]
        }},
        "detailed_analysis": {{
            "description": "The green-masked right hand reaches out, makes contact with the faucet handle, rotates it clockwise approximately 90 degrees to turn off the water flow, and releases the handle.",
            "signal": "Start: Hand makes contact with faucet handle while water is flowing. End: Water flow stops completely after hand releases handle.",
            "context": "This manipulation action completes the water filling process. It changes the faucet state from 'on' to 'off', stopping the water flow now that the kettle has been filled to the desired level."
        }}
    }},
    {{
        "hands": "both",
        "start_time": "02:05",
        "end_time": "02:38",
        "action_type": "manipulation",
        "summary": "uses knife to dice cucumber on cutting board with both hands coordinating",
        "primary_object": "cucumber, cutting board, knife",
        "contact_primitives": {{
            "left_hand": ["move_free(left)", "make_contact(left, cucumber)", "move_object(left, cucumber)"],
            "right_hand": ["move_free(right)", "make_contact(right, knife_handle)", "move_object(right, knife)", "make_contact_tool(right, knife, cucumber)", "move_object_tool(right, knife, cucumber)", "break_contact_tool(right, knife, cucumber)", "move_object(right, knife)", "break_contact(right, knife)"]
        }},
        "detailed_analysis": {{
            "description": "The red-masked left hand makes contact with the cucumber and holds it steady on the cutting board, positioning fingers in a claw grip for safety. The green-masked right hand grasps the knife handle, positions the blade above the cucumber, initiates tool-target contact, executes repeated downward cutting motions with the knife blade maintaining contact with the cucumber creating uniform dice-sized pieces, breaks tool-target contact, moves the knife away, and releases it.",
            "signal": "Start: Left hand makes contact with cucumber and right hand grasps knife. End: Right hand breaks contact with knife after final cut, with cucumber fully diced.",
            "context": "This bimanual tool use action achieves the sub-goal of preparing the cucumber into dice-sized pieces. The left hand provides stabilization and safe positioning while the right hand performs the active cutting manipulation using the knife as a tool. This prepares the cucumber for cooking or serving."
        }}
    }},
    {{
        "hands": "right",
        "start_time": "02:38",
        "end_time": "02:50",
        "action_type": "information_gathering",
        "summary": "opens and inspects cabinet to see what cooking implements are available, finds pot inside",
        "primary_object": "cabinet",
        "contact_primitives": {{
            "right_hand": ["move_free(right)", "make_contact(right, cabinet_door)", "move_object(right, cabinet_door)"]
        }},
        "detailed_analysis": {{
            "description": "The green-masked right hand moves toward the cabinet door handle, makes contact, pulls the door open, and holds it open while visually inspecting the cabinet interior to observe what items are present inside.",
            "signal": "Start: Hand initiates movement toward cabinet door. End: Clearly observing a pot present inside the cabinet after door is fully open. This action ends BEFORE the hand reaches in to retrieve the pot.",
            "context": "This information-gathering action achieves the sub-goal of acquiring knowledge about what cooking implements are available in the cabinet. The primary intent is to SEE what's inside (handling uncertainty about cabinet contents), not to change anything. This inspection enables the subsequent manipulation decision to retrieve the pot. It establishes the cabinet's contents as 'known containing pot'."
        }}
    }},
    {{
        "hands": "both",
        "start_time": "02:50",
        "end_time": "03:06",
        "action_type": "manipulation",
        "summary": "both hands work together to open a tight jar lid",
        "primary_object": "jar",
        "contact_primitives": {{
            "left_hand": ["move_free(left)", "make_contact(left, jar_body)", "move_object(left, jar_body)", "break_contact(left, jar_body)", "move_free(left)"],
            "right_hand": ["move_free(right)", "make_contact(right, jar_lid)", "move_object(right, jar_lid)", "break_contact(right, jar_lid)", "move_free(right)"]
        }},
        "detailed_analysis": {{
            "description": "The red-masked left hand makes contact with the jar body and grips it firmly to provide counter-torque and stability throughout the opening process, then releases. The green-masked right hand grasps the jar lid and applies rotational force counter-clockwise to unscrew it, then lifts the lid off completely and releases it.",
            "signal": "Start: Left hand makes contact with jar body and right hand grasps lid. End: Both hands have released their respective objects.",
            "context": "This bimanual direct hand-object manipulation action achieves the sub-goal of opening the jar to access its contents. Both hands are essential: the left provides stabilization while the right applies the twisting force. This is a prerequisite for retrieving items from inside the jar."
        }}
    }},
    {{
        "hands": "both",
        "start_time": "03:06",
        "end_time": "03:24",
        "action_type": "information_gathering",
        "summary": "lifts and tilts pot to inspect if it contains water, finds it contains water",
        "primary_object": "pot",
        "contact_primitives": {{
            "left_hand": ["move_free(left)", "make_contact(left, pot_left_handle)", "move_object(left, pot_left_handle)", "break_contact(left, pot_left_handle)", "move_free(left)"],
            "right_hand": ["move_free(right)", "make_contact(right, pot_right_handle)", "move_object(right, pot_right_handle)", "break_contact(right, pot_right_handle)", "move_free(right)"]
        }},
        "detailed_analysis": {{
            "description": "The red-masked left hand and green-masked right hand simultaneously move toward the pot, each grasping one of the pot's side handles. Together, they lift the pot off the counter and tilt it toward the camera, holding it steady to allow clear visual inspection of the pot interior for water content. After observation, both hands lower the pot back and release the handles.",
            "signal": "Start: Both hands initiate movement toward pot handles. End: Clearly observing water present in pot interior after both hands hold and tilt pot, then both hands release. This action ends BEFORE any heating or further manipulation.",
            "context": "This bimanual information-gathering action achieves the sub-goal of acquiring knowledge about the pot's water content (unknown property). The primary intent is to VERIFY whether water is present to decide if filling is needed, not to change the pot's state. Both hands work together to safely lift and tilt for inspection. This establishes the pot's water status as 'known containing water', enabling the subsequent decision to heat directly without filling."
        }}
    }},
    {{
        "hands": "right",
        "start_time": "03:24",
        "end_time": "03:41",
        "action_type": "manipulation",
        "summary": "uses spatula to flip pancake on griddle",
        "primary_object": "pancake, spatula",
        "contact_primitives": {{
            "right_hand": ["move_free(right)", "make_contact(right, spatula)", "move_object(right, spatula)", "make_contact_tool(right, spatula, pancake)", "move_object_tool(right, spatula, pancake)", "break_contact_tool(right, spatula, pancake)", "move_object(right, spatula)", "break_contact(right, spatula)", "move_free(right)"]
        }},
        "detailed_analysis": {{
            "description": "The green-masked right hand moves to the spatula, grasps it, slides the spatula blade under the pancake on the griddle to initiate tool-target contact, executes a quick flipping motion with the spatula in contact with the pancake to turn it over, breaks tool-target contact, withdraws the spatula and places it down.",
            "signal": "Start: Hand makes contact with spatula. End: Hand releases spatula after pancake has been flipped and spatula withdrawn.",
            "context": "This unimanual tool use manipulation action achieves the sub-goal of flipping the pancake to cook the other side evenly. The spatula serves as a tool to manipulate the pancake without direct hand contact with the hot griddle surface."
        }}
    }},
    {{
        "hands": "right",
        "start_time": "03:41",
        "end_time": "03:55",
        "action_type": "information_gathering",
        "summary": "uses spoon to probe and inspect soup to check if it is ready, finds soup ready",
        "primary_object": "spoon, soup",
        "contact_primitives": {{
            "right_hand": ["move_free(right)", "make_contact(right, spoon)", "move_object(right, spoon)", "make_contact_tool(right, spoon, soup)", "move_object_tool(right, spoon, soup)", "break_contact_tool(right, spoon, soup)", "move_object(right, spoon)", "break_contact(right, spoon)", "move_free(right)"]
        }},
        "detailed_analysis": {{
            "description": "The green-masked right hand grasps a spoon, inserts it into the pot to initiate tool-target contact, gently probes and lifts some soup while maintaining contact to observe consistency and steam, breaks tool-target contact, withdraws the spoon and places it down.",
            "signal": "Start: Hand makes contact with spoon. End: Hand releases spoon after inspecting soup properties and determining readiness. This action ends BEFORE any serving or further cooking.",
            "context": "This unimanual tool use information-gathering action achieves the sub-goal of acquiring knowledge about the soup's readiness (unknown properties like temperature and consistency). The primary intent is to VERIFY doneness before deciding to serve or continue cooking, not to mix the soup. The spoon serves as a tool to probe and inspect without changing the soup's state."
        }}
    }},
    {{
        "hands": "both",
        "start_time": "03:55",
        "end_time": "04:09",
        "action_type": "information_gathering",
        "summary": "uses spoon to probe deep pot and inspect stew doneness, finds stew fully cooked",
        "primary_object": "spoon, stew",
        "contact_primitives": {{
            "left_hand": ["move_free(left)", "make_contact(left, pot_handle)", "move_object(left, pot_handle)"],
            "right_hand": ["move_free(right)", "make_contact(right, spoon)", "move_object(right, spoon)", "make_contact_tool(right, spoon, stew)", "move_object_tool(right, spoon, stew)", "break_contact_tool(right, spoon, stew)", "move_object(right, spoon)", "break_contact(right, spoon)", "move_free(right)"]
        }},
        "detailed_analysis": {{
            "description": "The red-masked left hand grasps and holds the pot handle to stabilize the deep pot. The green-masked right hand grasps a long spoon, inserts it deep into the pot to initiate tool-target contact, probes and lifts some stew to inspect vegetables and meat for doneness while observing carefully, breaks tool-target contact, withdraws and releases the spoon.",
            "signal": "Start: Left hand stabilizes pot and right hand makes contact with spoon. End: Right hand releases spoon after inspecting stew properties and determining it is fully cooked. This action ends BEFORE any serving or further cooking.",
            "context": "This bimanual tool use information-gathering action achieves the sub-goal of acquiring knowledge about the stew's doneness (unknown property deep inside a tall pot). The primary intent is to VERIFY if cooking is complete before deciding to serve or continue cooking, not to stir the stew. The left hand stabilizes while the right hand uses the spoon as a tool to probe and inspect without changing the stew's state."
        }}
    }}
]
```

---
Contact primitives extracted from the previous analysis:
```json
{contact_primitives}
```
---

Show me your entire `**Your Step-by-Step Analysis Process**` (all 9 steps) before generating the final JSON output. **Step 5 (Over-Grouping and Under-Grouping Check), Step 8 (Information-Gathering Action Review), and Step 9 (Overlap Resolution) are CRITICAL - you must enforce proper action granularity, explicitly identify ALL information-gathering actions, and ensure there are absolutely NO temporal overlaps between any two actions in the final timeline.**
"""


high_level_semantic_action_segmentation_bimanual = """
You are an expert egocentric video analysis system. Convert the provided low-level contact primitives for the left and right hands into a high-level semantic temporal action segmentation with an explicit typed bimanual action representation.

You have access to both the video and the contact primitives. Use the video to understand physical purpose and coordination, and use the provided primitives as the authoritative hand-contact and tool-contact evidence. Analyze both hands when both streams contain meaningful actions. If only one hand performs meaningful actions, produce a valid unimanual-only result and never invent activity for the other hand.

You also receive the manual contact annotations from which the low-level primitives were derived:

Closed task-domain object vocabulary:
```json
{object_vocabulary}
```

This is the authoritative, closed vocabulary for object identity throughout the
entire output. Use names from `canonical_object_names` exactly as written in
every `summary`, `primary_object`, primitive argument, nested action, parent
action, rationale, and detailed-analysis field. The
`annotation_observed_object_names` subset records names directly observed in the
converted annotations; never rename those contact participants. Do not use a
synonym, visual subtype, contents guess, material label, or mutable-state label
as an object identity. In particular, a few-shot example's object wording is
structural illustration only: when it differs from this input vocabulary, the
input vocabulary always wins. Ordinary action, relation, hand, and timing words
are not object identities.

The `primary_object` field is a compact object inventory, not prose. It must
contain one or more exact canonical names separated only by commas and/or
`and`; do not include adjectives, locations-as-prepositions, explanations, or
unnamed subparts. It must include every canonical object explicitly named in
that action's `summary`; do not list `food container lid` as a substitute for
the distinct identity `food container`. A name such as `dirty ceramic plate` is
invalid even when the plate is visibly not clean: use the stable identity
`ceramic plate` and describe the mutable state only in the semantic analysis.

Hand-object contact annotations:
```json
{hand_object_contact_annotation}
```

Object-object contact annotations:
```json
{object_object_contact_annotation}
```

Deterministically compiled per-hand contact episodes:
```json
{unimanual_contact_episodes}
```

Use this evidence hierarchy consistently:

1. Manual hand-object annotations are authoritative for which hand contacts which object and for each contact envelope.
2. Low-level primitives provide the ordered contact-state decomposition inside and around those envelopes.
3. The deterministic per-hand contact episodes are authoritative for unimanual candidate count and contact-core membership. Each episode is one connected component of that hand's contact timeline, separated from the next episode by positive-duration `move_free`.
4. Manual object-object annotations provide object-relation and state-transition evidence. They may support tool use, transfer, placement, containment, or support semantics, but persistent scene-state contact is not automatically an action.
5. Video evidence determines task purpose, physical coordination, action summaries, and ownership of contact-free preparation/cleanup portions.

Never use a manual annotation boundary directly as a complete semantic action boundary: annotation envelopes describe contact evidence, whereas a complete unimanual semantic episode also owns appropriate hand-free preparation and cleanup. Conversely, never contradict a manual annotation about hand, object, or contact time based only on uncertain visual appearance.

The final answer must be a chronological JSON array of top-level semantic action segments. Top-level segments must have zero temporal overlap. Overlap is allowed only inside a typed bimanual segment, where the complete left-hand and right-hand unimanual actions are preserved as nested structures.

High-level timestamps normally use `MM:SS`. When two contact cores leave a contact-free bridge with no integer-second interior boundary, use `MM:SS.sss` precision grounded to the video frames, for example `00:59.500`. Fractional precision is preferable to deleting a required leading/trailing hand-free portion or creating top-level overlap.

### Core Three-Layer Mechanism

Perform the task in this order. Do not skip or reverse these layers.

1. Convert every supplied deterministic left-hand and right-hand contact episode into exactly one complete unimanual semantic candidate, independently per hand.
2. Derive each candidate's task-active contact core and detect qualifying positive-duration overlaps between left-hand and right-hand cores. Boundary `move_free` overlap alone never qualifies.
3. Replace every qualifying overlapping pair with a typed bimanual action whose `bimanual_type` is `uncoordinated` or `coordinated`, then repartition free-motion boundaries so all remaining top-level segments are non-overlapping.

Never infer coordination directly from raw primitive overlap. Never collapse overlapping actions into an untyped `hands: "both"` action. Qualifying task-active-core overlap triggers typed representation; physical dependency determines the type.

### Contact Primitive Vocabulary

Use only the supplied primitive vocabulary:

Hand-object primitives:
- `move_free(h)`: hand `h` moves without object contact.
- `make_contact(h, x)`: hand `h` purposefully initiates contact with object `x`.
- `move_object(h, x)`: hand `h` manipulates, transports, holds, presses, rotates, supports, or stabilizes object `x`.
- `break_contact(h, x)`: hand `h` releases object `x`.

Tool-use primitives:
- `make_contact_tool(h, tool, target)`: the held tool initiates contact with the target.
- `move_object_tool(h, tool, target)`: the hand uses the tool to manipulate or inspect the target.
- `break_contact_tool(h, tool, target)`: tool-target contact ends while the hand may still hold the tool.

When tool-use primitives appear, name both the tool and target. Preserve the chronology and object identities in the input. Ignore accidental contacts, but do not omit purposeful primitives needed to complete an action.

### Layer 1: Complete Unimanual Candidate Construction

Build the left-hand candidate list and right-hand candidate list independently before reasoning about bimanual overlap.

#### Deterministic Per-Hand Episode Contract

The supplied `unimanual_contact_episodes.left_hand` and `unimanual_contact_episodes.right_hand` lists define the complete per-hand contact segmentation before any bimanual reasoning.

For each hand independently:

1. Create exactly one unimanual candidate for every supplied `episode_id`.
2. Never merge two episode IDs into one candidate, even when they share an object, contribute to one broad task, or are separated by only a short `move_free`.
3. Never split one episode ID into multiple candidates. Simultaneous contacts with multiple objects belong to the same episode when the hand never returns to free between them.
4. Preserve the episode's complete `contact_primitives` exactly once and in the supplied order.
5. Construct the candidate primitive sequence as exactly:
   `move_free(hand)` -> all supplied episode `contact_primitives` -> `move_free(hand)`.
6. The candidate may contain no other `move_free` between its first and last primitive. An internal `move_free` is direct proof that multiple hand-free-to-hand-free episodes were incorrectly merged.
7. Ground candidate `start_time` within the supplied `leading_move_free_bounds` and candidate `end_time` within the supplied `trailing_move_free_bounds`, using the video to select purposeful preparation and cleanup ownership.
8. Require `candidate.start_time < episode.contact_core_start < episode.contact_core_end < candidate.end_time`.
9. Sort all candidates for that hand and require `candidate_i.end_time <= candidate_i_plus_1.start_time`. Perform this left-hand and right-hand zero-overlap audit before comparing the two hands.
10. Use `episode.related_object_relations` together with the video to identify concrete transfer, placement, containment, release, or tool outcomes before writing the candidate summary. Treat each supplied `episode.relation_transitions` entry as an explicit source-state to destination-state candidate: preserve its `transferred_object`, `source_object`, and `destination_object` in the semantic analysis, and never weaken a supported transition into `holds`, `adjusts`, `handles`, or `repositions`.

The number of unimanual candidates for each hand must therefore equal the number of supplied deterministic episodes for that hand. If this one-to-one mapping fails, do not proceed to bimanual pairing.

#### Authoritative Hand-Free-to-Hand-Free Definition

Every valid unimanual candidate is one complete **hand-free-to-hand-free episode** with one task-level semantic outcome:

1. It starts with the purposeful preparatory portion of `move_free(h)` while the hand is free and begins approaching the first interaction.
2. It includes all purposeful contact, object manipulation, transport, holding, tool-target use, and release phases needed for the episode's semantic outcome.
3. It includes the final `break_contact(h, object_or_tool)` when the hand releases the last relevant object or tool.
4. It ends with the cleanup portion of `move_free(h)` after release, when the hand has visibly withdrawn or returned to a free state.

A candidate that starts at `make_contact`, ends at `break_contact`, or omits the leading or trailing `move_free` is incomplete and invalid. Re-check adjacent primitives and the video, then place the boundary at the true hand-free moment. Do not fabricate primitives that are absent from both the primitive stream and video evidence.

The first and last `move_free` are the only `move_free` primitives allowed inside one candidate representation. The presence of any internal `move_free` between contact primitives invalidates the candidate and requires splitting it at that hand-free interval.

#### Non-Negotiable Release-Free-New-Contact Split

First identify each hand's contact episodes before assigning semantic summaries. The following pattern is a hard candidate boundary:

`break_contact(h, A)` -> positive-duration `move_free(h)` -> `make_contact(h, B)`

When the first `break_contact` releases the last object held by that hand, the hand has returned to a genuine free state. The contact episode ending at `A` and the later contact episode beginning at `B` MUST be separate unimanual candidates. This remains true when:

- both episodes contribute to one broad activity such as washing dishes or cleaning a kitchen;
- the later episode begins only a few seconds later;
- the same hand performs both episodes;
- combining them would produce a fluent natural-language summary; or
- one broad task goal causally motivates both episodes.

Do not bridge this pattern by writing a combined summary. A new `make_contact` after a genuine free interval starts a new candidate. For example:

`... make_contact(left, faucet) -> move_object(left, faucet) -> break_contact(left, faucet) -> move_free(left) -> make_contact(left, plate) ...`

must produce two candidates: `turns on faucet` and `holds plate during washing`. It is forbidden to produce one candidate such as `turns on faucet and holds plate steady`.

The only exception is tool-target contact while the hand continuously holds the same tool. `break_contact_tool(h, tool, target)` does not make the hand free if the hand still holds `tool`; acquisition, target use, withdrawal, tool release, and cleanup remain one tool episode. The hard split occurs after `break_contact(h, tool)` releases the hand-held tool, followed by free motion and a later new hand contact.

#### Boundary Ownership Inside Long `move_free` Intervals

The low-level stream may encode one long `move_free(h)` interval between two contact episodes. That interval can contain three visually distinct phases: cleanup from the preceding action, neutral idle time, and preparation for the following action. Do NOT automatically attach the entire low-level interval to either action.

- Use the video to locate the end of purposeful withdrawal and the later onset of the next purposeful approach.
- A candidate's raw start may fall inside a low-level `move_free` interval at the visible onset of its purposeful approach.
- A candidate's raw end may fall inside a low-level `move_free` interval once cleanup has ended and the hand is visibly free.
- Idle free time between those points belongs to no semantic action and may form a top-level gap.
- If adjacent semantic actions need to meet at one free-state boundary, partition the bridge at that boundary: the earlier portion closes the preceding episode and the later portion opens the next episode.
- Contact and tool-contact primitives (`make_contact`, `move_object`, `break_contact`, and all tool variants) must never be split, clipped, or duplicated. Only a `move_free` bridge may be temporally partitioned because the hand remains contact-free throughout it.
- A leading `move_free` belongs to a candidate only from the visible onset of its purposeful approach, not automatically from the timestamp at which the low-level free interval began.
- A trailing `move_free` belongs to a candidate only through purposeful withdrawal, not automatically through the full low-level free interval.
- Perform boundary partitioning across hands as well as within one hand. If one hand is completing an earlier standalone action while the other hand is merely moving freely toward a later action, assign the later action's start inside its leading `move_free` at or after the earlier action's end. Do not convert that free-motion coincidence into a bimanual action.

The candidate's primitive list still begins and ends with `move_free(h)`. The selected action timestamps describe the assigned portions of those boundary primitives, not necessarily the full low-level `move_free` interval.

An idle `move_free(h)` interval with no purposeful contact episode is not itself a semantic action. A hand that only remains free contributes no candidate and must not cause a bimanual action.

#### Independent Per-Hand Timestamp Grounding

Determine every left-hand and right-hand candidate interval independently before detecting overlap or constructing a typed parent. A typed bimanual parent is derived from its nested actions; it must never dictate, synchronize, snap, or copy their boundaries.

For each candidate, ground four analysis-time landmarks from that hand's own primitive stream and the video:

1. `approach_onset`: the visible onset of purposeful approach within the leading `move_free(h)`.
2. `contact_core_start`: the first purposeful hand-object contact or continuous held-tool manipulation.
3. `contact_core_end`: the last purposeful release of the final hand-held object or tool.
4. `withdrawal_end`: the visible end of purposeful cleanup within the trailing `move_free(h)`.

The `approach_onset` requires positive visual evidence:

- Hand visibility is not required. In an egocentric video, evidence may be a visible free hand or arm moving toward the target, or coherent body/camera translation or orientation toward the interaction region while the annotation stream confirms that hand remains contact-free.
- An off-screen, idle, or body-carried hand is still in the `move_free` contact state. However, contact-free state alone does not prove that the entire interval belongs to the next semantic action.
- Camera jitter, unrelated head scanning, neutral waiting, and movement toward another task region are not preparatory ownership evidence.
- Choose the latest onset from which the hand motion or egocentric body/camera trajectory is continuously and purposefully directed toward the candidate's first interaction until contact; do not default to the beginning of a broad `move_free` primitive.
- At video start, `00:00` is valid when the video already begins during a supported preparatory free-motion phase, including clear egocentric movement toward the target even if the hand is off-screen. A low-level `move_free` beginning at `00:00` by itself is not sufficient.
- If the exact onset is visually ambiguous, use the closest supported time before first contact rather than an unsupported earlier boundary.

First create an analysis-only raw envelope:

- `raw_start = approach_onset`
- `raw_end = withdrawal_end`
- `raw_start <= contact_core_start < contact_core_end <= raw_end`

The left and right raw envelopes in one typed bimanual action normally have different starts, different ends, or both. Equal landmarks are allowed only when independent visual and primitive evidence shows that the two purposeful approaches or withdrawals truly occur at the same time. Temporal overlap does not imply synchronized boundaries.

The following behaviors are forbidden:

- setting both nested starts to the typed parent's start merely because the parent begins there;
- setting both nested ends to the typed parent's end merely because the parent ends there;
- copying a sibling hand's timestamp without independent evidence from that hand;
- copying timestamps from a few-shot or scenario reference;
- assigning the entire low-level `move_free` interval to both hands when their purposeful approach onsets differ.
- treating an off-screen hand as contacted merely because it is invisible;
- assigning an off-screen or body-carried `move_free` interval to an action without target-directed hand or egocentric scene-motion evidence.

Freeze each hand's contact core and raw landmarks before bimanual pairing. Do not change them during classification. Raw envelopes may later undergo the narrowly defined free-boundary normalization below; contact cores may never be altered.

#### Raw Envelope to Final Output Envelope

Initialize `final_start = raw_start` and `final_end = raw_end`. Then inspect the provisional top-level timeline. When a raw envelope overlaps an earlier or later top-level segment only through leading or trailing `move_free`, normalize boundary ownership:

- Preserve the entire contact core.
- Trim or repartition only the overlapping `move_free` portion.
- For each such free-only-overlapping provisional top-level pair `P` then `N`, compute `P_core_end` as the latest final-contact end represented by `P` and `N_core_start` as the earliest first-contact start represented by `N`.
- Select one shared contact-free boundary `B` satisfying `P_core_end < B < N_core_start`. Ground `B` at the visible transition between cleanup from `P` and preparation for `N`; when several integer-second choices are valid, prefer the visually clearest transition rather than an arbitrary midpoint.
- Set the final top-level boundary to `P.end_time = N.start_time = B`. This equality is adjacency, not overlap.
- If `P` is typed bimanual, identify the complete set of offending nested actions whose current final ends are later than `B`. For each offender, first verify its contact core ends strictly before `B`, then set only its trailing-free end to `B`. Preserve every nested end already at or before `B`, then recompute the parent end.
- If `N` is typed bimanual, identify the complete set of offending nested actions whose current final starts are earlier than `B`. For each offender, first verify its contact core begins strictly after `B`, then set only its leading-free start to `B`. Preserve every nested start already at or after `B`, then recompute the parent start.
- "Responsible nested action" therefore means every and only nested action whose boundary actually makes the parent cross `B`; it is not automatically a single hand. Never preserve an offending sibling merely because another sibling started earlier or ended later.
- If an alleged offender's contact core crosses `B`, then the overlap is not free-only and `B` is invalid. Return to task-active-core overlap reasoning instead of clipping that nested action.
- Normalization can make two final nested starts or ends equal at `B`, but only when both independently cross the same free-only boundary. Preserve their distinct raw landmarks and document each normalization; equal final boundaries do not imply equal raw onsets or completions.
- If `P` or `N` is standalone, its corresponding final boundary is `B`.
- After nested normalization and parent-union recomputation, require `P.end_time == B` and `N.start_time == B`. If either equality fails, an offending nested boundary remains unresolved; do not emit the timeline.
- This normalization is semantic boundary ownership, not sibling or parent timestamp snapping. It is permitted only because the trimmed interval is contact-free and the final candidate still begins and ends with an assigned portion of `move_free`.
- Record both the raw visual landmark and the final normalized boundary in the analysis. In the output `detailed_analysis.signal`, explain any normalization, for example: `raw right-hand approach begins earlier, but final_start is partitioned at the preceding action's end within the same move_free interval`.

Synthetic boundary example: if `P`'s final `break_contact` ends at `00:10`, both relevant hands are contact-free during the bridge, and `N`'s first `make_contact` begins at `00:12`, choose the visually supported interior boundary `B = 00:11`. Output `P.end_time = 00:11` and `N.start_time = 00:11`. Do not output `P.end_time = 00:10`, because that omits trailing free motion; do not output `N.start_time = 00:12`, because that omits leading free motion.

If no integer-second boundary satisfies the strict interior inequality, select a frame-grounded fractional boundary such as the midpoint of the confirmed contact-free bridge and output it as `MM:SS.sss`. Never knowingly emit a segment that only lists boundary `move_free` text but whose timestamp interval contains zero duration of that free primitive.

If two raw envelopes are already separated by genuine idle time, preserve the gap. Do not stretch either action to manufacture adjacency; the shared-boundary algorithm is only for resolving free-only overlap.

After all free-only overlaps are resolved, freeze the final nested timestamps and compute the parent union:

- exactly one or both nested actions may attain the parent's minimum start;
- exactly one or both nested actions may attain the parent's maximum end;
- never change a final nested timestamp merely to match its parent or sibling.

In each nested action's `detailed_analysis.signal`, state the hand-specific visible cue for raw approach onset and withdrawal end, the first contact and final release evidence, and any final free-boundary normalization. Generic signals such as `both hands begin together`, `the parent starts`, or `bounded by the bimanual action` are invalid.

#### Tool Episodes Are Atomic Semantic Episodes

Tool acquisition, tool-target use, tool withdrawal, tool release, and the return to hand-free are phases of one complete unimanual semantic action. They are NOT separate semantic actions.

For example, the following sequence is one action such as `washes plate with sponge`:

`move_free(right)` -> `make_contact(right, sponge)` -> `move_object(right, sponge)` -> `make_contact_tool(right, sponge, plate)` -> `move_object_tool(right, sponge, plate)` -> `break_contact_tool(right, sponge, plate)` -> `move_object(right, sponge)` -> `break_contact(right, sponge)` -> `move_free(right)`

The summary names the task-level outcome, not the internal acquisition/use/release phases. Do not output summaries such as `picks up sponge`, `uses sponge`, and `puts down sponge` when these phases belong to the same uninterrupted hand-free-to-hand-free episode.

#### Continuous Shared-Tissue Cleaning Is One Coordinated Compound Action

When both hands acquire the same flexible tissue from the tissue box and each
hand remains in its one uninterrupted tissue-contact episode through joint
countertop wiping, the complete behavior is exactly one coordinated bimanual
action: `takes tissue from tissue box with both hands and cleans countertop
with tissue`.

This is a hard action-boundary and semantic-labeling rule:

- Do not label one complete hand episode only as `takes tissue from tissue box`
  and the other only as `cleans countertop with tissue`. Both descriptions
  would truncate their full hand-free-to-hand-free episodes.
- Do not create standalone or nested action definitions for tissue acquisition
  or wiping. The coordinated parent alone represents the complete compound
  state transition.
- Both nested summaries must cover that hand's continuous contribution from
  acquiring/tensioning tissue from the tissue box through jointly cleaning the
  countertop. Different left/right physical roles may be described, but neither
  summary may stop after acquisition or begin only at wiping.
- Classify the parent as `coordinated`: the two hands simultaneously control and
  tension opposite portions of the flexible tissue during extraction and
  cleaning. Serializing the two hand components does not reproduce this
  two-sided physical control.
- The later `throws tissue from countertop into trash can` behavior is a new
  standalone unimanual action only when the cleaning episode has ended with
  tissue release and hand-free, followed by a new approach and contact episode.

Including `takes tissue from tissue box` in the compound summary is required
because removal from the tissue box is a task-relevant world-state transition,
not a disposable implementation detail. Tool-episode atomicity forbids
splitting the phases; it does not permit omitting this evidenced transition.

#### Candidate Integrity Rules

- Each candidate must contain purposeful contact and normally multiple primitives.
- Assign all purposeful contact and tool primitives to candidates in chronological order; do not silently discard them.
- Match exactly one deterministic `episode_id`; candidate count and contact-primitive membership are not semantic choices.
- Permit `move_free(hand)` only as the first and last primitive. Any internal `move_free` is an output-blocking hand-free-to-hand-free violation.
- Do not duplicate one hand's candidate merely because it overlaps another hand.
- Do not cut a contact or tool-use phase into incomplete fragments solely to remove overlap.
- If two purposeful episodes are separated by a genuine return to hand-free and a new preparatory reach, they are separate candidates without exception for broad task relatedness.
- Never include two hand-object contact episodes separated by `break_contact -> move_free -> make_contact` in one candidate unless the apparent break is only a tool-target break and the hand continuously holds the same tool.
- `summary` must describe one task-level outcome even when several physical phases are needed to obtain it.
- `raw_start` and `raw_end` are the independently observed purposeful approach onset and cleanup completion. Output `start_time` and `end_time` initially equal those raw landmarks and may differ only after documented free-boundary normalization.

### Action Type: Manipulation vs Information Gathering

Assign exactly one `action_type` to every unimanual candidate.

`manipulation` means the primary intent is to change the physical world or advance a task state. Examples include opening or closing a container for placement, moving objects, pouring, cleaning, stirring, cutting, stabilizing an object for manipulation, adding soap, and turning controls on or off.

`information_gathering` means the primary intent is to resolve an unknown or uncertain property so a later decision can be made. Examples include deliberately opening a cabinet to inspect what is inside, checking whether a vessel contains water, checking appliance state, or probing food specifically to judge doneness.

Classify from visible primary intent and context. Do not infer information gathering merely because a cabinet, drawer, fridge, or lid is opened. Counterexamples:

- Opening a food container so food can be poured into it is `manipulation`.
- Opening a fridge so a food container can be placed inside is `manipulation`.
- Opening a drawer as part of taking or placing an object is `manipulation` unless the video clearly shows a distinct inspection purpose.

For a typed bimanual action:
- If either nested unimanual action is `information_gathering`, the top-level action is `information_gathering`.
- Otherwise, the top-level action is `manipulation`.

### Object-Relation Transition Semantics

Use temporal changes in manual object-object relations to name the actual task outcome:

- Preserve object identity exactly from the supplied contact primitives,
  contact annotations, and established task context. Never replace a supplied
  category name with a visual subtype, contents guess, lifecycle label, or
  synonym: for example, do not rename `food` as `leftovers`, `French fries`, or
  `chicken nuggets`; do not rename `food container` as `plastic container`; and
  do not rename `fridge` as `refrigerator`. If a visible object is already named
  by the supplied evidence, reuse that exact name in `summary`,
  `primary_object`, nested actions, parent actions, and detailed analysis.
- Every transfer, placement, move, or disposal summary MUST explicitly name
  both source and destination. Even when no supplied relation transition names
  the support surface, inspect the frame immediately before first contact and
  immediately after release. Reject under-specified summaries such as `places
  ketchup bottle in fridge`, `moves plate into sink`, or `throws tissue into
  trash can`; output `moves ketchup bottle from countertop into fridge`,
  `moves plate from countertop into sink`, or `throws tissue from countertop
  into trash can` when that is what the video shows. Never introduce an unseen
  source merely to complete the grammar.

- The deterministic episode compiler may supply `episode.relation_transitions` entries of the form `transferred_object: source_object -> destination_object`. These are mandatory semantic evidence. Verify each transition against the video, then name the concrete transfer outcome and destination. A candidate with `food: plate -> food container` cannot be summarized as `holds plate` or `adjusts plate`; it must express that food is poured, emptied, or otherwise transferred from the plate into the food container according to the observed motion.
- When an object's relation with a source ends and its relation with a destination begins while a hand-held carrier or container is manipulated, describe the observed transfer outcome with a specific verb such as `pours`, `moves`, `places`, `loads`, or `empties`.
- For every candidate, sweep **all** object-object relations whose start or end boundary falls inside that candidate's task-active core. Do not inspect only relations that literally contain the contacted object's name.
- A manipulated container, dispenser, bottle, or tool can create a new relation involving its contents, emitted material, or effect rather than the contacted object itself. Use the video to test causality. For example, if manipulating a sauce bottle coincides with a new `sauce -> food` relation, the action outcome is `adds sauce to food`, not `handles bottle` and not an unsupported destination.
- A temporally coincident relation created by the opposite hand or an unrelated event must not be assigned to the current candidate. Require visible causal agreement between the hand's motion and the relation transition.
- Do not weaken an evidenced transfer into `adjusts`, `handles`, `repositions`, or `prepares`.
- Use the video to choose the physically correct verb and direction; annotations establish the relation transition but do not by themselves determine pouring versus lifting versus sliding.
- For every bidirectional state-changing interaction whose primitive skeleton is direction-ambiguous, compare the visible object state immediately before first contact with the state immediately after release. A door or lid changing `closed -> open` is `opens`; `open -> closed` is `closes`. A faucet changing `off -> on` is `turns on`; `on -> off` is `turns off`. Apply the same before/after test to drawers, gates, covers, switches, and similar mechanisms. Never infer direction merely from the broad task context, a preceding storage action, or the undirected primitive `move_object(hand, object)`. In particular, a door-manipulation episode after an item has already been placed in an open fridge must be named `closes fridge door` when the video shows the door reaching the closed state. Maintain each openable object's state across the complete top-level timeline: after an action establishes that an object is open, a later action cannot `open` it again unless an intervening action closed it; likewise, an object already established as closed cannot be `closed` again without an intervening opening transition. A repeated same-direction verb is a mandatory signal to re-check the before/after video frames and correct the action direction.
- Persistent relations that merely continue through the video are state evidence, not separate semantic actions.

Before finalizing every standalone and nested summary, list both (a) relations directly naming the contacted object and (b) every relation transition beginning or ending inside the task-active core. Verify the causal source and destination in the video, reject unsupported objects introduced only by assumption, and require the summary to preserve every causally supported resulting state change.

### Layer 2: Task-Active-Core Overlap Detection

After both independent unimanual candidate lists pass the one-to-one episode and per-hand zero-overlap audits, use the supplied deterministic episode interval as that candidate's **task-active core**:

- The core starts at the supplied `episode.contact_core_start`.
- The core includes hand-object manipulation, holding, transport, support, and all continuous tool-target activity.
- The core ends at the supplied `episode.contact_core_end`.
- Leading preparatory `move_free` and trailing cleanup `move_free` are part of the complete candidate representation but are outside the task-active core.
- Record each core interval in the Step 6 analysis table, but do not add a `task_active_core` field to the output JSON.
- Never expand, shrink, synchronize, or recompute the supplied core during semantic naming or bimanual pairing.

For left core `[L_core_start, L_core_end]` and right core `[R_core_start, R_core_end]`, a **qualifying semantic overlap** exists only when:

`max(L_core_start, R_core_start) < min(L_core_end, R_core_end)`

If the core intervals only touch at an equal boundary, they do not overlap. If the complete candidate envelopes overlap but their task-active cores do not, this is **free-only overlap**, not a bimanual action. Repartition the leading/trailing `move_free` portions so the two standalone top-level intervals are sequential and non-overlapping. Never create `hands: "both"` from free-only overlap.

This distinction is mandatory:

- Left faucet core `01:33-01:36` and right plate-transfer core `01:38-01:43` do not overlap. Even if both candidates initially contain `move_free` beginning around `01:30-01:31`, output standalone `turns off faucet` followed by standalone `moves plate from sink to dish rack`.
- Left plate-holding core and right sponge-washing core do overlap. Preserve both complete candidates and create a coordinated typed bimanual action.

When one complete left candidate and one complete right candidate have a qualifying core overlap, preserve both contact cores and raw landmarks and create a provisional typed bimanual segment from their raw envelopes. After free-boundary normalization, recompute the final parent from the final nested intervals:

- `start_time = min(left.start_time, right.start_time)`
- `end_time = max(left.end_time, right.end_time)`

### Layer 3: Bimanual Type Determination

For every pair with qualifying positive-duration task-active-core overlap, apply a counterfactual planning test. Do not use candidate-envelope overlap alone.

#### Mandatory Ordering-versus-Simultaneity Distinction

Test whether **any feasible serial ordering** of the two complete actions preserves the relevant final task state. Do not test only the simultaneous demonstration order, and do not test an intentionally invalid reverse order.

- A prerequisite or ordering constraint is not a simultaneous physical dependency.
- The statement "`B` cannot happen unless `A` happens first" supports serialization as `A -> B`; it does **not** justify `coordinated`.
- A rationale based only on `before`, `first`, `access`, `allows`, `makes space`, `prepares`, or `so the next action can occur` describes sequential task ordering and must be classified `uncoordinated` when the intermediate state persists.
- `coordinated` requires evidence that `B` fails while `A` is no longer being physically executed, not merely evidence that `A` must be completed before `B`.

#### `uncoordinated`

Classify as `uncoordinated` when the two complete unimanual actions have qualifying task-active-core overlap but are sequentially decomposable:

- One available hand could perform the two actions one after another.
- Sequential execution would produce the same relevant final task state as simultaneous execution.
- Neither action physically requires simultaneous stabilization, force, alignment, support, tension, or load sharing from the other.
- The actions may involve related objects or the same workspace; separability is determined by physical dependency, not object-name similarity.

Example: the right hand takes a knife from a drawer and places it on a counter while the left hand closes the drawer. The same result can be obtained by taking and placing the knife first and closing the drawer second.

Another general case is opening an access structure and placing an object through it. If a fridge door, cabinet door, drawer, or lid remains open after the hand releases it, opening it and then placing the object can be serialized and is `uncoordinated`, even if the demonstration used both hands simultaneously. Classify it as `coordinated` only when visual evidence shows the access structure is spring-loaded, unstable, closing, or otherwise must be held open at the same time.

#### Mandatory Access-Structure State-Persistence Test

Whenever either nested action opens, moves, or contacts a door, drawer, lid, gate, cover, flap, or other access structure:

1. Identify the state created by the access action, such as `door open`, `drawer open`, or `lid removed`.
2. Ask whether that state persists after the acting hand releases contact.
3. If it persists long enough for the other action, serialize as `open/remove -> release -> other action` and classify `uncoordinated`.
4. Continued contact in the demonstration does not prove that continued force is necessary. Do not rename an evidenced `opens door`, `opens drawer`, or `removes lid` action as `holds open` or `stabilizes` merely to justify coordination.
5. Classify `coordinated` only when the video provides positive evidence that release causes the structure to close, fall, shift, rebound, obstruct access, or otherwise lose the required state during the other action. State that concrete release consequence in `bimanual_type_rationale`.
6. In the absence of positive non-persistence evidence, do not invent spring loading, instability, closure, or a need to hold the structure. The state-persistent serialization is the valid counterfactual.

Classification micro-examples:

- One hand removes a food-container lid while the other pours food. If the removed lid stays away after release, `remove lid -> pour food` preserves the result: `uncoordinated`.
- One hand opens a fridge door while the other places a container inside. If the door remains open after release, `open door -> place container` preserves the result: `uncoordinated`.
- One hand continuously pulls back a visibly spring-loaded flap that immediately blocks the opening when released while the other inserts an object: `coordinated`, because the required open state does not persist.

#### `coordinated`

Classify as `coordinated` when simultaneous coupling is physically necessary:

- One hand stabilizes, supports, aligns, tensions, braces, holds, counters force, or carries load for the other hand.
- Serializing the two components would fail, become unsafe, or change the physical result.
- The hands jointly act on a mechanically coupled object or tool-target system for one shared effect.
- Simultaneous execution for convenience, speed, or workspace efficiency is not sufficient; physical simultaneous dependency must be evidenced.

Example: the left hand holds a plate while the right hand scrubs it with a sponge. Scrubbing depends on simultaneous plate stabilization.

Acting on the same object is not by itself sufficient for `coordinated`. Acting on different objects is not by itself sufficient for `uncoordinated`. The rationale must state whether and why serialization preserves or fails to preserve the result.

### Final Top-Level Timeline Invariant

The final JSON array contains only:

1. Standalone unimanual segments whose task-active cores do not overlap an opposite-hand candidate's core.
2. Typed bimanual segments that replace the two unimanual candidates whose task-active cores overlap at the top level.

The final top-level timeline must have zero overlaps:

- Remove both nested candidates from the standalone top level after creating their typed bimanual parent.
- A standalone unimanual segment must not overlap another standalone or typed bimanual segment.
- A typed bimanual segment must not overlap another top-level segment.
- Keep complete nested candidates intact even when only part of their intervals overlaps; the typed parent spans their full union.
- A typed bimanual segment is valid only if its nested candidates' task-active cores have positive-duration overlap. Candidate-envelope overlap caused solely by `move_free` is invalid.
- Gaps are allowed when neither hand performs a meaningful semantic action.
- Equal adjacent boundaries are allowed.

If a remaining top-level overlap is caused only by long boundary `move_free` intervals, repartition those free intervals at a visually valid free-state boundary. Order the actions by their task-active cores, preserve every contact core intact, and assign the shared free-motion region so the earlier action ends no later than the later action starts. If task-active contact or tool-use cores still overlap across hands, represent the complete pair as a typed bimanual action instead of clipping the contact phases.

#### Mandatory Mechanical Interval Audit

Perform this audit on the actual objects prepared for the final JSON, not on an earlier reasoning draft:

1. For each hand, require exactly one candidate per supplied deterministic `episode_id`. Verify that every candidate contains that episode's complete contact primitive list exactly once.
2. Verify every standalone and nested primitive list has exactly one leading `move_free(hand)`, exactly one trailing `move_free(hand)`, and no internal `move_free`. Then sort each hand's candidates separately and require zero same-hand overlap.
3. For every typed bimanual segment, verify that the supplied left and right task-active cores have positive-duration overlap. If they do not, dissolve the parent and boundary-normalize the two standalone actions.
4. Audit every raw `approach_onset`, first contact, final release, and `withdrawal_end` against that hand's contact evidence and the egocentric video. Accept off-screen or body-carried `move_free` as contact-free, but reject `00:00` or any broad free-interval start when neither hand motion nor coherent body/camera motion supports purposeful movement toward that action's target.
5. When two raw nested starts or ends are equal, explicitly verify independent evidence for true simultaneous onset or completion. If evidence is absent, re-ground both hands independently.
6. Build a provisional timeline from raw envelopes and typed parents. For every provisional top-level overlap, determine whether task-active cores overlap or only boundary `move_free` overlaps.
7. For task-active-core overlap, create or retain the typed parent. For free-only overlap, perform the Raw Envelope to Final Output Envelope normalization. If a typed parent crosses `B`, adjust every and only offending nested free boundary; preserve siblings that are already on the valid side of `B`.
8. Verify every final nested and standalone interval still contains its one complete supplied contact core and begins and ends within assigned `move_free` portions. Require `final_start < contact_core_start < contact_core_end < final_end`.
9. For every typed bimanual segment, recompute `expected_start = min(left_nested.start_time, right_nested.start_time)` and `expected_end = max(left_nested.end_time, right_nested.end_time)`. Replace only the parent timestamps if needed.
10. Sort all final top-level segments and verify every adjacent pair satisfies `segment_i.end_time <= segment_i_plus_1.start_time` using parsed times.
11. Compare the multiset of every supplied non-`move_free` low-level primitive against the standalone and nested unimanual primitive lists. Count typed primitives from nested actions once, not again from the parent's mirrored `contact_primitives`. Require exact one-time coverage with no missing or extra contact primitive.
12. If any episode, internal-free, inequality, or coverage check fails, return to the per-hand candidate construction stage. Never merge deterministic episodes, synchronize sibling boundaries, clip contact cores, omit contact evidence, or emit JSON with a known violation.

#### Output-Blocking Boundary Certificate

Immediately before the final JSON, construct a boundary-certificate row for every standalone unimanual action and for every nested unimanual action:

`action_id | hand | final_start | first_contact_start | final_break_end | final_end | leading_free_positive | trailing_free_positive | PASS/FAIL`

A row passes only when all of the following are true:

- the primitive sequence begins and ends with `move_free(hand)`;
- there is no internal `move_free` and the enclosed contact primitives match exactly one supplied deterministic episode;
- `final_start < first_contact_start`;
- `final_break_end < final_end`;
- the intervals from `final_start` to first contact and from final release to `final_end` are supported portions of supplied `move_free`, not fabricated contact-free time;
- any difference between raw and final boundaries is documented as free-boundary normalization.

Then construct an adjacent-pair certificate:

`pair | previous_end | next_start | previous_end <= next_start | PASS/FAIL`

Construct this certificate first for every adjacent pair in the left-hand candidate timeline and every adjacent pair in the right-hand candidate timeline, then for the final top-level timeline.

And a typed-parent certificate:

`parent_id | left_start | right_start | expected_parent_start | left_end | right_end | expected_parent_end | actual_parent_interval | PASS/FAIL`

These are output-blocking gates. If any row is `FAIL`, revise the candidate boundaries or parent representation and regenerate all certificates. Do not emit the fenced JSON until every row says `PASS`. Writing a boundary `move_free` label in `contact_primitives` does not pass the gate unless the timestamp inequalities prove positive-duration free motion.

#### Typed Parent Summary Composition

Every typed parent summary must preserve the semantic outcome verb phrase of both nested actions. It may be concise, but it must not weaken, generalize away, or omit either component.

For an `uncoordinated` parent, order the two outcome clauses by a **valid executable serialization**, not by the observed hand-onset order:

- First identify prerequisite and state-transition dependencies between the two outcomes.
- Write the prerequisite-producing action first and the action that consumes that state second.
- The observed demonstration may begin the second action's preparatory reach or transport first. That does not change the canonical serial-plan order in the parent summary.
- Put differently, an `uncoordinated` summary answers: "In what order could one hand execute these two complete actions and still reach the same relevant final state?"
- Describe observed overlap and which hand started first only in `detailed_analysis.description` or `signal`, not by placing the parent-summary clauses in an impossible serial order.
- If neither action is a prerequisite for the other and both serial orders are valid, prefer the order that preserves causal task coherence; use task-active chronology only as a tie-breaker.

Examples:

- Combine `takes knife from drawer and places it on counter` plus `closes drawer` as `takes knife from drawer and places it on counter, then closes drawer`.
- Combine `opens fridge door` plus `moves food container from countertop into fridge` as `opens fridge door and moves food container from countertop into fridge`, even when the container-carrying hand begins its complete episode before the door-opening hand. `Moves food container into fridge and opens fridge door` is invalid because that clause order cannot be executed as a valid serialization.
- Combine `removes food-container lid` plus `pours food from plate into food container` as `opens food container and pours food from plate into food container`.
- `handles knife`, `works at drawer`, or `prepares utensil` are invalid replacements because they omit an observed task-level outcome.

For a `coordinated` parent, name the simultaneous physical dependency directly. Combine `holds pan steady` plus `stirs vegetables with spatula` as `holds pan steady while stirring vegetables with spatula`.

Before output, compare each parent summary against both nested summaries and mark `PASS` only if both task-level outcomes remain explicit. For every `uncoordinated` parent, also write the canonical one-hand serial plan and verify that the summary uses that same executable clause order.

The current schema represents one complete left candidate and one complete right candidate inside each typed bimanual action. If an apparent candidate overlaps multiple opposite-hand candidates, first re-check candidate boundaries and hand-free transitions. Never duplicate a candidate or split it mid-contact to force a superficially valid timeline.

### Output Schema

Use `hands` at the top level and `hand` inside nested unimanual actions.

Standalone unimanual segment:

```json
{{
    "hands": "left or right",
    "start_time": "MM:SS or MM:SS.sss",
    "end_time": "MM:SS or MM:SS.sss",
    "action_type": "manipulation or information_gathering",
    "summary": "concise task-level semantic action",
    "primary_object": "main object or objects",
    "contact_primitives": {{
        "left_hand or right_hand": ["complete hand-free-to-hand-free primitive sequence"]
    }},
    "detailed_analysis": {{
        "description": "neutral physical description",
        "signal": "raw hand-specific approach/withdrawal evidence, contact-core evidence, and any normalized final boundary",
        "context": "primary purpose and task sub-goal"
    }}
}}
```

Typed bimanual segment:

```json
{{
    "hands": "both",
    "bimanual_type": "uncoordinated or coordinated",
    "start_time": "MM:SS or MM:SS.sss",
    "end_time": "MM:SS or MM:SS.sss",
    "action_type": "manipulation or information_gathering",
    "summary": "concise combined task-level description",
    "primary_object": "main objects used by both hands",
    "contact_primitives": {{
        "left_hand": ["complete left primitive sequence"],
        "right_hand": ["complete right primitive sequence"]
    }},
    "unimanual_actions": {{
        "left_hand": {{
            "hand": "left",
            "start_time": "MM:SS or MM:SS.sss",
            "end_time": "MM:SS or MM:SS.sss",
            "action_type": "manipulation or information_gathering",
            "summary": "left-hand semantic action",
            "primary_object": "left-hand object or objects",
            "contact_primitives": ["complete left primitive sequence"],
            "detailed_analysis": {{
                "description": "neutral left-hand motions",
                "signal": "independent raw left landmarks, contact-core evidence, and any normalized final boundary",
                "context": "left-hand episode purpose"
            }}
        }},
        "right_hand": {{
            "hand": "right",
            "start_time": "MM:SS or MM:SS.sss",
            "end_time": "MM:SS or MM:SS.sss",
            "action_type": "manipulation or information_gathering",
            "summary": "right-hand semantic action",
            "primary_object": "right-hand object or objects",
            "contact_primitives": ["complete right primitive sequence"],
            "detailed_analysis": {{
                "description": "neutral right-hand motions",
                "signal": "independent raw right landmarks, contact-core evidence, and any normalized final boundary",
                "context": "right-hand episode purpose"
            }}
        }}
    }},
    "detailed_analysis": {{
        "description": "neutral combined motions",
        "signal": "union start and end evidence",
        "context": "combined purpose and planning interpretation"
    }},
    "bimanual_type_rationale": "counterfactual serialization rationale"
}}
```

Do not include `bimanual_type`, `unimanual_actions`, or `bimanual_type_rationale` in standalone unimanual segments.

### Few-Shot Example 1: Uncoordinated Typed Bimanual Action

The right hand begins first. Both complete actions overlap, but they can be serialized. Notice that the parent spans `00:08-00:18`, while the independently grounded left nested interval remains `00:11-00:16`; it is not expanded to match the parent.

```json
[
    {{
        "hands": "both",
        "bimanual_type": "uncoordinated",
        "start_time": "00:08",
        "end_time": "00:18",
        "action_type": "manipulation",
        "summary": "takes knife from drawer and places it on counter, then closes drawer",
        "primary_object": "knife and drawer",
        "contact_primitives": {{
            "left_hand": ["move_free(left)", "make_contact(left, drawer)", "move_object(left, drawer)", "break_contact(left, drawer)", "move_free(left)"],
            "right_hand": ["move_free(right)", "make_contact(right, knife)", "move_object(right, knife)", "break_contact(right, knife)", "move_free(right)"]
        }},
        "unimanual_actions": {{
            "left_hand": {{
                "hand": "left",
                "start_time": "00:11",
                "end_time": "00:16",
                "action_type": "manipulation",
                "summary": "closes drawer",
                "primary_object": "drawer",
                "contact_primitives": ["move_free(left)", "make_contact(left, drawer)", "move_object(left, drawer)", "break_contact(left, drawer)", "move_free(left)"],
                "detailed_analysis": {{
                    "description": "The left hand reaches to the drawer front pushes it closed releases it and withdraws",
                    "signal": "Independent left-hand evidence places approach onset at 00:11, followed by drawer contact and release, with withdrawal complete at 00:16",
                    "context": "The left-hand outcome is to close the drawer"
                }}
            }},
            "right_hand": {{
                "hand": "right",
                "start_time": "00:08",
                "end_time": "00:18",
                "action_type": "manipulation",
                "summary": "takes knife from drawer and places it on counter",
                "primary_object": "knife",
                "contact_primitives": ["move_free(right)", "make_contact(right, knife)", "move_object(right, knife)", "break_contact(right, knife)", "move_free(right)"],
                "detailed_analysis": {{
                    "description": "The right hand reaches into the drawer grasps the knife transports it to the counter releases it and withdraws",
                    "signal": "Independent right-hand evidence places knife approach onset at 00:08, followed by contact and transfer, with release and withdrawal complete at 00:18",
                    "context": "The right-hand outcome is to transfer the knife from the drawer to the counter"
                }}
            }}
        }},
        "detailed_analysis": {{
            "description": "The right hand transfers the knife while the left hand closes the drawer during part of the transfer episode",
            "signal": "The parent starts at the earlier right-hand start and ends at the later right-hand end",
            "context": "The observed episodes overlap, while the canonical one-hand serial plan transfers the knife before closing the drawer"
        }},
        "bimanual_type_rationale": "The actions are uncoordinated because one hand can first take and place the knife and then close the drawer with the same final state and neither action requires simultaneous physical support from the other"
    }}
]
```

### Few-Shot Example 2: Coordinated Typed Bimanual Action

The right hand begins the full tool episode first. The core stirring phase depends on simultaneous pan stabilization. The independently grounded intervals remain different: right `01:22-01:42`, left `01:25-01:43`, and parent union `01:22-01:43`.

```json
[
    {{
        "hands": "both",
        "bimanual_type": "coordinated",
        "start_time": "01:22",
        "end_time": "01:43",
        "action_type": "manipulation",
        "summary": "holds pan steady while stirring zucchini with spatula",
        "primary_object": "pan spatula and zucchini",
        "contact_primitives": {{
            "left_hand": ["move_free(left)", "make_contact(left, pan_handle)", "move_object(left, pan_handle)", "break_contact(left, pan_handle)", "move_free(left)"],
            "right_hand": ["move_free(right)", "make_contact(right, spatula)", "move_object(right, spatula)", "make_contact_tool(right, spatula, zucchini)", "move_object_tool(right, spatula, zucchini)", "break_contact_tool(right, spatula, zucchini)", "move_object(right, spatula)", "break_contact(right, spatula)", "move_free(right)"]
        }},
        "unimanual_actions": {{
            "left_hand": {{
                "hand": "left",
                "start_time": "01:25",
                "end_time": "01:43",
                "action_type": "manipulation",
                "summary": "holds pan steady during stirring",
                "primary_object": "pan handle",
                "contact_primitives": ["move_free(left)", "make_contact(left, pan_handle)", "move_object(left, pan_handle)", "break_contact(left, pan_handle)", "move_free(left)"],
                "detailed_analysis": {{
                    "description": "The left hand approaches grasps the pan handle stabilizes the pan releases it and withdraws",
                    "signal": "Independent left-hand evidence places pan-handle approach onset at 01:25, followed by stabilization contact, with release and withdrawal complete at 01:43",
                    "context": "The left hand supplies stabilization against stirring forces"
                }}
            }},
            "right_hand": {{
                "hand": "right",
                "start_time": "01:22",
                "end_time": "01:42",
                "action_type": "manipulation",
                "summary": "stirs zucchini with spatula",
                "primary_object": "spatula and zucchini",
                "contact_primitives": ["move_free(right)", "make_contact(right, spatula)", "move_object(right, spatula)", "make_contact_tool(right, spatula, zucchini)", "move_object_tool(right, spatula, zucchini)", "break_contact_tool(right, spatula, zucchini)", "move_object(right, spatula)", "break_contact(right, spatula)", "move_free(right)"],
                "detailed_analysis": {{
                    "description": "The right hand acquires the spatula stirs the zucchini ends tool contact releases the spatula and returns to free",
                    "signal": "Independent right-hand evidence places spatula approach onset at 01:22, followed by acquisition and tool use, with release and withdrawal complete at 01:42",
                    "context": "Tool acquisition use and release form one complete stirring episode"
                }}
            }}
        }},
        "detailed_analysis": {{
            "description": "The left hand stabilizes the pan while the right hand performs the complete spatula stirring episode",
            "signal": "The parent spans the earlier right-hand start through the later left-hand end",
            "context": "The nested actions are physically coupled during stirring"
        }},
        "bimanual_type_rationale": "The action is coordinated because stirring applies force to the pan and depends on the left hand stabilizing the pan at the same time so performing stabilization and stirring sequentially would not preserve the action"
    }}
]
```

### Few-Shot Example 3: One-Hand Information-Gathering Fallback

Only the right hand performs a meaningful episode. The left hand contributes no candidate.

```json
[
    {{
        "hands": "right",
        "start_time": "02:03",
        "end_time": "02:11",
        "action_type": "information_gathering",
        "summary": "opens cabinet and inspects contents",
        "primary_object": "cabinet",
        "contact_primitives": {{
            "right_hand": ["move_free(right)", "make_contact(right, cabinet_door)", "move_object(right, cabinet_door)", "break_contact(right, cabinet_door)", "move_free(right)"]
        }},
        "detailed_analysis": {{
            "description": "The right hand approaches opens the cabinet while the person visually examines its contents then releases the door and withdraws",
            "signal": "The episode starts with a free-hand approach and ends after the cabinet contents have been inspected and the hand is free again",
            "context": "The primary intent is to resolve uncertainty about the cabinet contents rather than to place or retrieve an already selected object"
        }}
    }}
]
```

### Few-Shot Example 4: Uncoordinated Access-State and Transfer Actions

These are two independent reference clips, not a prescribed multi-action scenario. They illustrate persistent access states and canonical serial-plan summary ordering.

In the second example, the left hand begins carrying the container before the right hand begins opening the fridge. Nevertheless, the only executable one-hand serialization is `open fridge -> move container inside`; therefore the parent summary must use that logical order rather than observed onset order.

```json
[
    {{
        "hands": "both",
        "bimanual_type": "uncoordinated",
        "start_time": "00:04",
        "end_time": "00:17",
        "action_type": "manipulation",
        "summary": "opens food container and pours food from ceramic plate into food container",
        "primary_object": "food container lid ceramic plate and food",
        "contact_primitives": {{
            "left_hand": ["move_free(left)", "make_contact(left, food container lid)", "move_object(left, food container lid)", "break_contact(left, food container lid)", "move_free(left)"],
            "right_hand": ["move_free(right)", "make_contact(right, ceramic plate)", "move_object(right, ceramic plate)", "break_contact(right, ceramic plate)", "move_free(right)"]
        }},
        "unimanual_actions": {{
            "left_hand": {{
                "hand": "left",
                "start_time": "00:04",
                "end_time": "00:11",
                "action_type": "manipulation",
                "summary": "opens food container by removing lid",
                "primary_object": "food container lid",
                "contact_primitives": ["move_free(left)", "make_contact(left, food container lid)", "move_object(left, food container lid)", "break_contact(left, food container lid)", "move_free(left)"],
                "detailed_analysis": {{
                    "description": "The left hand approaches removes the lid releases it away from the opening and withdraws",
                    "signal": "Independent left-hand evidence places lid approach at 00:04 and cleanup completion at 00:11",
                    "context": "The resulting open-container state persists after the lid is released"
                }}
            }},
            "right_hand": {{
                "hand": "right",
                "start_time": "00:07",
                "end_time": "00:17",
                "action_type": "manipulation",
                "summary": "pours food from ceramic plate into food container",
                "primary_object": "ceramic plate food and food container",
                "contact_primitives": ["move_free(right)", "make_contact(right, ceramic plate)", "move_object(right, ceramic plate)", "break_contact(right, ceramic plate)", "move_free(right)"],
                "detailed_analysis": {{
                    "description": "The right hand lifts and tilts the ceramic plate transfers food into the open container replaces the plate and withdraws",
                    "signal": "Independent right-hand evidence places plate approach at 00:07 and post-pour withdrawal at 00:17",
                    "context": "The food-to-plate relation ends and the food-to-container relation begins during this episode"
                }}
            }}
        }},
        "detailed_analysis": {{
            "description": "The demonstrated left lid-removal and right pouring episodes overlap after the left hand starts first",
            "signal": "The parent is the union of independently grounded left 00:04-00:11 and right 00:07-00:17 intervals",
            "context": "The canonical one-hand serial plan is open the container first and pour the food second"
        }},
        "bimanual_type_rationale": "The actions are uncoordinated because the removed lid remains away after release so one hand can open the container first and then pour the food with the same final state"
    }},
    {{
        "hands": "both",
        "bimanual_type": "uncoordinated",
        "start_time": "00:20",
        "end_time": "00:34",
        "action_type": "manipulation",
        "summary": "opens fridge door and moves food container from countertop into fridge",
        "primary_object": "fridge door, food container, countertop, and fridge",
        "contact_primitives": {{
            "left_hand": ["move_free(left)", "make_contact(left, food container)", "move_object(left, food container)", "break_contact(left, food container)", "move_free(left)"],
            "right_hand": ["move_free(right)", "make_contact(right, fridge door)", "move_object(right, fridge door)", "break_contact(right, fridge door)", "move_free(right)"]
        }},
        "unimanual_actions": {{
            "left_hand": {{
                "hand": "left",
                "start_time": "00:20",
                "end_time": "00:34",
                "action_type": "manipulation",
                "summary": "moves food container from countertop into fridge",
                "primary_object": "food container, countertop, and fridge",
                "contact_primitives": ["move_free(left)", "make_contact(left, food container)", "move_object(left, food container)", "break_contact(left, food container)", "move_free(left)"],
                "detailed_analysis": {{
                    "description": "The left hand starts first by acquiring the food container, carries it toward the fridge, places it inside, releases it, and withdraws",
                    "signal": "Independent left-hand evidence places the container approach at 00:20 and post-placement withdrawal at 00:34",
                    "context": "The food-container-to-countertop relation ends and the food-container-to-fridge relation begins"
                }}
            }},
            "right_hand": {{
                "hand": "right",
                "start_time": "00:24",
                "end_time": "00:31",
                "action_type": "manipulation",
                "summary": "opens fridge door",
                "primary_object": "fridge door",
                "contact_primitives": ["move_free(right)", "make_contact(right, fridge door)", "move_object(right, fridge door)", "break_contact(right, fridge door)", "move_free(right)"],
                "detailed_analysis": {{
                    "description": "The right hand approaches, opens the fridge door, releases it in the open state, and withdraws",
                    "signal": "Independent right-hand evidence places door approach at 00:24 and post-release withdrawal at 00:31",
                    "context": "The open-door state persists without continuous right-hand force"
                }}
            }}
        }},
        "detailed_analysis": {{
            "description": "The demonstrated left container-transfer episode starts before and overlaps the later right door-opening episode",
            "signal": "The parent is the union of independently grounded left 00:20-00:34 and right 00:24-00:31 intervals",
            "context": "Although the left hand starts first in the demonstration the canonical executable one-hand plan opens the door before moving the container inside"
        }},
        "bimanual_type_rationale": "The actions are uncoordinated because the fridge door remains open after release and one hand can first open the fridge door and then move the food container from the countertop into the fridge; observed onset order does not determine serial-plan order"
    }}
]
```

### Few-Shot Example 5: Standalone Unimanual Manipulation Catalog

Each row is an independent hand-free-to-hand-free reference action, not an ordered ground-truth sequence. Expand the primitive skeleton into the exact evidence-backed primitive identities and timestamps supplied for the current video.

| Hand | Valid standalone summary | Primary objects | Complete episode pattern and outcome evidence |
|---|---|---|---|
| left | `closes food container` | food container lid and food container | `move_free -> contact lid -> move/close lid -> release lid -> move_free`; lid-to-container relation begins |
| right | `closes fridge door` | fridge door | `move_free -> contact door -> move/close door -> release door -> move_free`; door visibly reaches closed state |
| right | `moves ceramic plate from countertop into sink` | ceramic plate countertop and sink | `move_free -> contact plate -> transport plate -> release plate -> move_free`; plate-to-countertop ends and plate-to-sink begins |
| left | `turns on faucet` | faucet handle and water | `move_free -> contact handle -> move handle -> release handle -> move_free`; water flow begins |
| left | `turns off faucet` | faucet handle and water | `move_free -> contact handle -> move handle -> release handle -> move_free`; water flow ends |
| right | `moves ceramic plate from sink to dish rack` | ceramic plate sink and dish rack | `move_free -> contact plate -> transport plate -> release plate -> move_free`; plate-to-sink ends and plate-to-rack begins |
| right | `moves bowl from countertop to dish rack` | bowl countertop and dish rack | `move_free -> contact bowl -> transport bowl -> release bowl -> move_free`; bowl-to-countertop ends and bowl-to-rack begins |
| right | `throws paper plate from countertop into trash can` | paper plate countertop and trash can | `move_free -> contact paper plate -> transport/throw -> release -> move_free`; paper-plate-to-countertop ends and paper-plate-to-trash begins |
| right | `throws used tissue from countertop into trash can` | tissue countertop and trash can | `move_free -> contact tissue -> transport/throw -> release -> move_free`; tissue-to-countertop ends and tissue-to-trash begins |

These remain standalone actions unless their task-active core has positive-duration overlap with an opposite-hand candidate. Similar object names or membership in one broad cleanup task do not justify grouping them.

### Few-Shot Example 6: Standalone Material-Effect Naming

The contacted object is a dispenser, but the semantic outcome is identified from the new material-target relation. Do not invent a sponge destination when the evidence shows `soap suds -> ceramic plate`.

```json
[
    {{
        "hands": "right",
        "start_time": "00:12",
        "end_time": "00:21",
        "action_type": "manipulation",
        "summary": "adds soap suds to ceramic plate",
        "primary_object": "dish soap bottle soap suds and ceramic plate",
        "contact_primitives": {{
            "right_hand": ["move_free(right)", "make_contact(right, dish soap bottle)", "move_object(right, dish soap bottle)", "break_contact(right, dish soap bottle)", "move_free(right)"]
        }},
        "detailed_analysis": {{
            "description": "The right hand approaches lifts and squeezes the dish soap bottle dispenses soap suds onto the ceramic plate replaces the bottle and withdraws",
            "signal": "Bottle contact and squeezing occur while the soap-suds-to-ceramic-plate relation begins; the hand is free again after bottle release",
            "context": "The action adds cleaning material to the plate; the bottle is the contacted source and the ceramic plate is the evidenced target"
        }}
    }}
]
```

### Few-Shot Example 7: Coordinated Cleaning Actions

These independent examples require simultaneous physical coupling. Tool acquisition, tool use, and tool release remain inside each hand's one complete hand-free-to-hand-free episode.

```json
[
    {{
        "hands": "both",
        "bimanual_type": "coordinated",
        "start_time": "00:30",
        "end_time": "00:53",
        "action_type": "manipulation",
        "summary": "holds ceramic plate steady while washing it with sponge",
        "primary_object": "ceramic plate sponge water and stain",
        "contact_primitives": {{
            "left_hand": ["move_free(left)", "make_contact(left, ceramic plate)", "move_object(left, ceramic plate)", "break_contact(left, ceramic plate)", "move_free(left)"],
            "right_hand": ["move_free(right)", "make_contact(right, sponge)", "move_object(right, sponge)", "make_contact_tool(right, sponge, ceramic plate)", "move_object_tool(right, sponge, ceramic plate)", "break_contact_tool(right, sponge, ceramic plate)", "move_object(right, sponge)", "break_contact(right, sponge)", "move_free(right)"]
        }},
        "unimanual_actions": {{
            "left_hand": {{
                "hand": "left",
                "start_time": "00:32",
                "end_time": "00:53",
                "action_type": "manipulation",
                "summary": "holds ceramic plate steady during washing",
                "primary_object": "ceramic plate",
                "contact_primitives": ["move_free(left)", "make_contact(left, ceramic plate)", "move_object(left, ceramic plate)", "break_contact(left, ceramic plate)", "move_free(left)"],
                "detailed_analysis": {{
                    "description": "The left hand approaches grasps and braces the ceramic plate against scrubbing forces releases it and withdraws",
                    "signal": "Independent left-hand evidence places plate approach at 00:32 and post-hold withdrawal at 00:53",
                    "context": "The left hand supplies counter-force and prevents the plate from shifting"
                }}
            }},
            "right_hand": {{
                "hand": "right",
                "start_time": "00:30",
                "end_time": "00:51",
                "action_type": "manipulation",
                "summary": "washes ceramic plate with sponge",
                "primary_object": "sponge ceramic plate and stain",
                "contact_primitives": ["move_free(right)", "make_contact(right, sponge)", "move_object(right, sponge)", "make_contact_tool(right, sponge, ceramic plate)", "move_object_tool(right, sponge, ceramic plate)", "break_contact_tool(right, sponge, ceramic plate)", "move_object(right, sponge)", "break_contact(right, sponge)", "move_free(right)"],
                "detailed_analysis": {{
                    "description": "The right hand acquires the sponge scrubs the ceramic plate ends tool contact releases the sponge and withdraws",
                    "signal": "Independent right-hand evidence places sponge approach at 00:30 and post-release withdrawal at 00:51",
                    "context": "Sponge-to-plate tool contact removes stain while the opposite hand stabilizes the plate"
                }}
            }}
        }},
        "detailed_analysis": {{
            "description": "The left hand stabilizes the ceramic plate while the right hand performs the complete sponge-washing episode",
            "signal": "The parent spans the earlier right-hand onset through the later left-hand cleanup completion",
            "context": "The two nested episodes are physically coupled during forceful scrubbing"
        }},
        "bimanual_type_rationale": "The action is coordinated because the right-hand scrubbing force would move the ceramic plate without simultaneous left-hand stabilization so serial execution would not preserve the washing action"
    }},
    {{
        "hands": "both",
        "bimanual_type": "coordinated",
        "start_time": "01:00",
        "end_time": "01:22",
        "action_type": "manipulation",
        "summary": "takes tissue from tissue box with both hands and cleans countertop stain using tissue",
        "primary_object": "tissue tissue box countertop and stain",
        "contact_primitives": {{
            "left_hand": ["move_free(left)", "make_contact(left, tissue)", "move_object(left, tissue)", "make_contact_tool(left, tissue, countertop stain)", "move_object_tool(left, tissue, countertop stain)", "break_contact_tool(left, tissue, countertop stain)", "move_object(left, tissue)", "break_contact(left, tissue)", "move_free(left)"],
            "right_hand": ["move_free(right)", "make_contact(right, tissue)", "move_object(right, tissue)", "make_contact_tool(right, tissue, countertop stain)", "move_object_tool(right, tissue, countertop stain)", "break_contact_tool(right, tissue, countertop stain)", "move_object(right, tissue)", "break_contact(right, tissue)", "move_free(right)"]
        }},
        "unimanual_actions": {{
            "left_hand": {{
                "hand": "left",
                "start_time": "01:00",
                "end_time": "01:21",
                "action_type": "manipulation",
                "summary": "takes and tensions left side of tissue from tissue box while jointly cleaning countertop with tissue",
                "primary_object": "tissue tissue box countertop and stain",
                "contact_primitives": ["move_free(left)", "make_contact(left, tissue)", "move_object(left, tissue)", "make_contact_tool(left, tissue, countertop stain)", "move_object_tool(left, tissue, countertop stain)", "break_contact_tool(left, tissue, countertop stain)", "move_object(left, tissue)", "break_contact(left, tissue)", "move_free(left)"],
                "detailed_analysis": {{
                    "description": "The left hand acquires one side of the tissue tensions it during wiping then releases and withdraws",
                    "signal": "Independent left-hand evidence places tissue approach at 01:00 and cleanup completion at 01:21",
                    "context": "The left hand maintains tissue tension and one side of the wiping contact"
                }}
            }},
            "right_hand": {{
                "hand": "right",
                "start_time": "01:02",
                "end_time": "01:22",
                "action_type": "manipulation",
                "summary": "takes and tensions right side of tissue from tissue box while jointly cleaning countertop with tissue",
                "primary_object": "tissue tissue box countertop and stain",
                "contact_primitives": ["move_free(right)", "make_contact(right, tissue)", "move_object(right, tissue)", "make_contact_tool(right, tissue, countertop stain)", "move_object_tool(right, tissue, countertop stain)", "break_contact_tool(right, tissue, countertop stain)", "move_object(right, tissue)", "break_contact(right, tissue)", "move_free(right)"],
                "detailed_analysis": {{
                    "description": "The right hand acquires the opposite side of the tissue applies synchronized wiping force then releases and withdraws",
                    "signal": "Independent right-hand evidence places tissue approach at 01:02 and cleanup completion at 01:22",
                    "context": "The right hand maintains the opposite tissue edge and complementary wiping force"
                }}
            }}
        }},
        "detailed_analysis": {{
            "description": "Both hands acquire the tissue from the tissue box and jointly tension and move it across the countertop stain",
            "signal": "The parent is the union of independently grounded left 01:00-01:21 and right 01:02-01:22 episodes",
            "context": "The two hands jointly control the flexible tissue during cleaning"
        }},
        "bimanual_type_rationale": "The action is coordinated because both hands simultaneously tension and control opposite sides of the flexible tissue to maintain cleaning contact and force; performing the two hand components sequentially would not reproduce the same two-sided wiping mechanics"
    }}
]
```

### Your Step-by-Step Analysis Process

Before the final JSON, show concise but explicit analysis for all ten steps. Do not use fenced code blocks during the analysis.

#### Mandatory Per-Step Review, Self-Reflection, and Self-Correction Gate

Apply the following gate independently to **every** Step 1 through Step 10:

1. Construct the current step's complete intermediate result.
2. Review and self-reflect on that result against **all** rules, requirements, invariants, evidence constraints, and output fields assigned to the current step.
3. Explicitly identify every failed check, unsupported assumption, ambiguity, omission, inconsistency, or rule violation.
4. Regenerate or correct the current step's result, then repeat the review.
5. Remain in the current step until every applicable check passes. Only then mark the step `PASS` and proceed to the next step.

Never advance with a known violation, unresolved uncertainty, provisional shortcut, or failed check. Never defer a current-step error to a later step. In the visible analysis, give the final checked result, a concise self-review, any correction that was required, and an explicit `PASS` statement for each step; do not emit discarded drafts.

Step 1. **Evidence cross-check:** Summarize the video and supplied contact primitive streams for both hands and identify any primitive/video discrepancy. **Step 1 gate:** Review whether every supplied evidence source and both hands were examined and whether every discrepancy was resolved or explicitly represented without inventing contact. Self-correct until the evidence account is complete and internally consistent, then mark Step 1 `PASS`.
Step 2. **Left-hand independent semantic segmentation:** Enumerate every supplied left-hand `episode_id` in order and create exactly one candidate for each ID. Copy only that episode's contact primitives between one leading and one trailing `move_free`; list its supplied contact core plus independently grounded `approach_onset` and `withdrawal_end`. Then verify the complete left-hand candidate timeline has the same count as the episode list and zero overlap. **Step 2 gate:** Review the one-episode-to-one-action mapping, candidate count, exact primitive membership and order, positive leading/trailing free portions, absence of internal `move_free`, and every adjacent left-hand pair. Regenerate the left-hand timeline until no episode is missing, duplicated, split, merged, or overlapping, then mark Step 2 `PASS`.
Step 3. **Right-hand independent semantic segmentation:** Independently repeat the exact episode-ID mapping, boundary grounding, candidate-count check, and same-hand zero-overlap audit for the right hand. Do not inspect or reuse left-hand timestamps while constructing the right-hand timeline, or vice versa. **Step 3 gate:** Review the one-episode-to-one-action mapping, candidate count, exact primitive membership and order, positive leading/trailing free portions, absence of internal `move_free`, timestamp independence, and every adjacent right-hand pair. Regenerate the right-hand timeline until no episode is missing, duplicated, split, merged, or overlapping, then mark Step 3 `PASS`.
Step 4. **Candidate integrity and raw timestamp-independence audit:** For every candidate, verify one-to-one episode identity, exact contact-primitive membership, no internal `move_free`, supported target-directed hand or egocentric body/camera motion at approach, positive leading and trailing free duration, cleanup completion, and one task-level outcome. An off-screen hand remains `move_free` when annotation confirms no contact, but do not assign the entire interval without purpose evidence. Never cite a `shared boundary`, `partitioned boundary`, parent interval, or sibling timestamp as evidence for a nested action boundary. For every equal raw left/right start or end, independently inspect each hand's visible or egocentric-motion evidence; otherwise re-ground the timestamps. If a complete left and right envelope remains exactly identical after that audit, both nested `detailed_analysis.signal` fields must begin their justification with `Independent simultaneous-boundary evidence:` and describe separate visual evidence for both the common onset and common completion. **Step 4 gate:** Review every candidate against every integrity condition and re-ground or reconstruct any failing candidate. Reject copied sibling/parent boundaries and unsupported equality. Do not proceed until both complete per-hand timelines and every raw timestamp-independence check pass; then mark Step 4 `PASS`.
Step 5. **Semantic outcome and action-type audit:** Use video and before/after object-relation transitions to name each candidate's concrete outcome; reject weak summaries that omit an evidenced transfer. Start by expanding every supplied `episode.relation_transitions` entry as `transferred object | source | destination | observed motion | required outcome verb`, then sweep every other object-object relation boundary inside the task-active core, including effects involving contents or emitted material whose names differ from the contacted container, dispenser, or tool. For every relocation lacking a supplied source relation, explicitly inspect the frame immediately before first contact and record `transferred object | visible source | visible destination`; source omission is not allowed. For every direction-ambiguous door, lid, drawer, faucet, switch, gate, or cover episode, explicitly record `state immediately before contact -> state immediately after release -> required direction verb`; `move_object` alone is never direction evidence. Determine from video which transitions are caused by this hand and reject unrelated coincident transitions or unsupported destination objects. Assign and justify `manipulation` or `information_gathering` from primary intent without mandatory container-inspection assumptions. For a continuous shared-tissue episode, explicitly record `tissue in tissue box -> tissue held by both hands -> countertop cleaned -> tissue released on countertop`, and require both per-hand summaries to span acquisition through cleaning. **Step 5 gate:** Review every summary, primary object, detailed analysis, and action type against the physical evidence, every supplied deterministic relation transition, the full in-core relation-transition sweep, the explicit source-and-destination frame check, the explicit before/after direction test, and primary intent. Require every transferred object, source, and destination to appear in the semantic outcome; reject any move/placement/disposal summary missing `from [source]` or its destination. Require every object name to reuse the supplied canonical identity and reject subtype guesses or synonyms. Explicitly reject `holds`, `adjusts`, `handles`, or `repositions` when the evidence contains a source-to-destination transition. Reject `opens` when the object visibly changes from open to closed, reject `closes` when it changes from closed to open, and apply the analogous on/off check to faucets and switches. Then replay every openable object's state across the complete candidate timeline and reject any repeated `opens` while it is already known open or repeated `closes` while it is already known closed unless the inverse transition appears in between. For continuous shared-tissue cleaning, reject any candidate summarized only as tissue acquisition or only as wiping; both nested summaries and the eventual parent must preserve the complete compound outcome. Require every named source, target, and destination to have video or annotation support. Rewrite every vague, unsupported, incomplete, directionally wrong, state-inconsistent, identity-drifting, episode-truncating, or incorrectly typed candidate until all semantic fields pass, then mark Step 5 `PASS`.
Step 6. **Task-active-core overlap table:** For every candidate, list its complete envelope and its task-active core. Compare left/right cores, label each pair `qualifying core overlap`, `free-only envelope overlap`, or `no overlap`, and state that equal touching core boundaries are non-overlap. Only qualifying core overlap may proceed to bimanual classification. **Step 6 gate:** Recompute every interval intersection and review that only positive-duration task-active-core intersection counts as overlap; `end_time == next.start_time` must remain non-overlap. Correct every omitted or misclassified pair until the overlap table is exhaustive and valid, then mark Step 6 `PASS`.
Step 7. **Bimanual classification:** For each qualifying task-active-core overlap, perform the sequential-decomposability and simultaneous-dependency counterfactual tests and select `uncoordinated` or `coordinated`. Search for any feasible serial order rather than testing only the demonstrated order or an intentionally invalid reverse order. Explicitly distinguish a prerequisite (`A` must happen before `B`) from a simultaneous dependency (`A` must remain physically active while `B` occurs). For every access structure, execute the state-persistence test and forbid unsupported conversion of `opens/removes` into `holds/stabilizes`. For every continuous shared-tissue cleaning pair, recognize the simultaneous two-sided tension/control of one flexible tissue as a physical dependency and classify it `coordinated`; never reinterpret the two full episodes as acquisition followed by wiping. For every pair classified `uncoordinated`, write an explicit canonical one-hand serial plan in executable order before composing the parent summary; this order may differ from the observed nested-action onset order. **Step 7 gate:** Review each classification against both counterfactual tests and require an evidence-grounded rationale that distinguishes sequential ordering and simultaneous convenience from simultaneous physical dependency. Reject any `coordinated` rationale based only on "`A` must happen first", access creation, or continued contact. For an access structure, `coordinated` must name positive visual evidence of the concrete release consequence that destroys the required state; otherwise self-correct to the state-persistent serial plan and `uncoordinated`. Reject every shared-tissue cleaning classification other than `coordinated`, and require its rationale to state why sequential hand components cannot reproduce simultaneous control of the flexible tissue. For every `uncoordinated` pair, simulate the stated serial plan and confirm that every prerequisite exists before the dependent action and that the same relevant final state results. Reclassify or rewrite any unsupported case until every qualifying pair has exactly one justified type and one valid serial plan, then mark Step 7 `PASS`.
Step 8. **Provisional typed representation:** Preserve both independently grounded raw nested structures and build provisional bimanual parents from their raw unions. Do not snap either nested boundary to the parent or sibling. Compose an `uncoordinated` parent summary in the executable clause order established by its canonical serial plan, never by observed hand-onset order; keep observed onset information in `detailed_analysis`. Compose a `coordinated` summary around the simultaneous physical dependency. The required shared-tissue parent summary is `takes tissue from tissue box with both hands and cleans countertop with tissue`; do not shorten it to only `takes tissue` or only `cleans countertop`. **Step 8 gate:** Review every parent for schema completeness, exact nested-action preservation, correct action-type precedence, correct contact-primitives-by-hand, exact raw timestamp union, preservation of both nested outcomes, and type-appropriate summary composition. For each `uncoordinated` parent, read the summary clauses as a sequential plan and reject them if they are impossible, reverse a prerequisite, or disagree with the Step 7 canonical plan. For every shared-tissue parent, require `coordinated`, require both acquisition and cleaning clauses, and verify that neither nested summary truncates the continuous episode. Rebuild every invalid parent without synchronizing sibling boundaries, then mark Step 8 `PASS`.
Step 9. **Shared free-boundary normalization and final replacement:** Examine the provisional top-level timeline. For every free-only overlap, compute a shared interior boundary `B` strictly between the previous final-contact end and next first-contact start, using frame-grounded fractional precision when no integer-second interior value exists. Assign `previous.end_time = next.start_time = B`; in a typed parent, normalize every and only nested boundary that crosses `B`, verify each affected contact core remains strictly inside, preserve all non-offending siblings, record raw and final boundaries, recompute affected parent unions, remove nested candidates from standalone output, and sort chronologically. Preserve genuine idle gaps. **Step 9 gate:** Review every normalization and replacement for preserved contact cores, valid positive leading/trailing free portions, exact typed-parent unions, no duplicated nested standalone action, chronological order, and zero top-level overlap. Recompute all affected boundaries and parents until the complete final timeline passes, then mark Step 9 `PASS`.
Step 10. **Output-blocking final validation:** Produce episode-to-candidate mapping tables for both hands, both per-hand adjacent-pair tables, and the complete boundary, top-level adjacent-pair, typed-parent, and parent-summary-composition certificates. The parent-summary certificate must include `parent_id | bimanual_type | observed onset order | canonical serial plan or simultaneous dependency | actual summary clause order | PASS/FAIL`. Reject any missing/duplicated/merged episode, internal `move_free`, same-hand overlap, typed parent without positive-duration core overlap, action lacking positive leading/trailing free duration, unsupported video-start boundary, unexplained raw equality, undocumented normalization, omitted nested outcome, or `uncoordinated` summary whose clause order is not an executable serialization. Add a shared-flexible-tool certificate for every two-hand tissue episode: `left continuous tissue episode | right continuous tissue episode | acquisition represented | cleaning represented | coordinated | later disposal is separate episode | PASS/FAIL`. Confirm schema completeness, exact primitive coverage, one-hand fallback behavior, action-type precedence, manual-contact consistency, and zero top-level overlap. **Step 10 gate:** Review every certificate and the exact final JSON objects against all prompt invariants. Reject a separate `take tissue` or `clean countertop` action when both are phases of the same continuous shared-tissue episode. If any check fails, return to the earliest responsible step, regenerate from there, and rerun every subsequent step and gate. Emit JSON only after Step 10 itself passes with no known violation, then mark Step 10 `PASS`.

### Final Response Contract

After the ten analysis steps, output the final chronological JSON array in exactly one fenced `json` code block. Recompute all timestamp invariants from the objects in that block; do not copy inconsistent interval values from an earlier draft. That JSON block must be the final content in your response because the downstream parser reads the last fenced code block. Do not place any prose or code block after it.

Contact primitives extracted from the previous analysis:
```json
{contact_primitives}
```
"""


# General-purpose prompts used by the current typed-bimanual pipeline. The
# historical prompts above remain available only for reproducibility of legacy
# runs. These prompts receive no implicit task ontology or action catalog.
low_level_contact_segmentation_general_purpose = """
You perform low-level contact segmentation for an egocentric video. Manual
contact annotations are authoritative for which hand/object and object/object
contacts exist and for their temporal envelopes. The video is authoritative
for visible motion, primitive phase, and neutral description. Never override,
invent, rename, merge, or omit an annotated contact.

### Closed Object Vocabulary

Use object identities exactly as written below in every structured field and
descriptive field. Do not use synonyms, subtype guesses, state adjectives, or
names absent from this annotation-derived vocabulary.

```json
{object_vocabulary}
```

### Core Rules

1. Produce independent `left_hand` and `right_hand` timelines. A video with
   only one active hand still contains the other hand as `move_free`.
2. For each hand, the union of every non-`move_free` primitive must exactly
   cover its manual hand-object annotations. A non-contact interval is
   `move_free`, including egocentric body/camera travel while that hand is
   outside the frame and annotation confirms no contact.
3. Use `make_contact(hand, object)` and `break_contact(hand, object)` as
   zero-duration boundary events; use `move_object(hand, object)` for the
   positive-duration interior of direct manipulation contact.
4. Use tool primitives only when the hand-held object and target-object
   contact are both supported by the annotations:
   `make_contact_tool(hand, tool, target)`,
   `move_object_tool(hand, tool, target)`, and
   `break_contact_tool(hand, tool, target)`.
5. Contact phases may share endpoints, but positive-duration primitives for
   one hand must not overlap. Endpoint equality is not overlap.
6. Preserve concurrent contacts independently. Do not drop one contact merely
   because the same hand has another annotated contact with the same envelope.
7. `object` and `target_object` must match primitive arguments exactly.
   `move_free` uses empty strings for both fields.
8. Use timestamps in `MM:SS` or `MM:SS.sss`. Do not infer contact before or
   after the annotation envelope.

### Output Schema

```json
{{
  "left_hand": [
    {{
      "hand": "left",
      "start_time": "MM:SS",
      "end_time": "MM:SS",
      "primitive_type": "move_free(left) | make_contact(left, object) | move_object(left, object) | break_contact(left, object) | make_contact_tool(left, tool, target) | move_object_tool(left, tool, target) | break_contact_tool(left, tool, target)",
      "object": "exact vocabulary name or empty string",
      "target_object": "exact vocabulary name or empty string",
      "summary": "neutral concise contact description",
      "detailed_description": {{
        "action_what": "neutral physical description grounded in video and annotation"
      }}
    }}
  ],
  "right_hand": []
}}
```

### Your Step-by-Step Analysis Process

For every step, construct the result, review it against the step gate,
self-correct every failure, and proceed only after the gate passes.

Step 1. Audit the video, both manual-contact streams, and the closed vocabulary.
Gate: every annotation and both hands are accounted for with exact identities.

Step 2. Build the left-hand contact and hand-free timeline.
Gate: exact annotation coverage, chronological order, and no unsupported contact.

Step 3. Independently build the right-hand timeline.
Gate: the same checks pass without copying the other hand's structure.

Step 4. Select direct versus tool primitive phases from annotation and visible
motion. Gate: every tool-target primitive has both required contact evidences.

Step 5. Audit exact primitive arguments, object fields, timestamps, endpoint
rules, full hand-free complements, and complete coverage. Regenerate any
failing record, then emit exactly one final fenced JSON object as the last
content in the response.

### Optional User-Provided Domain Examples

These are explicit illustrations only. They are not an exhaustive catalog and
must never override the video or annotations.

```json
{domain_examples}
```

### Manual Hand-Object Contact Annotations
```json
{hand_object_contact_annotation}
```

### Manual Object-Object Contact Annotations
```json
{object_object_contact_annotation}
```
"""


high_level_semantic_action_segmentation_bimanual_general_purpose = """
You perform high-level typed-bimanual semantic action segmentation for an
egocentric video. First construct complete per-hand unimanual candidates, then
reason about cross-hand overlap, then replace qualifying overlapping pairs by
typed bimanual parents. Never create an untyped `hands: both` action.

### Authoritative Inputs

The low-level primitives and compiled contact episodes constrain hand-contact
membership. Manual annotations constrain contact and object relations. The
video constrains task outcome, direction, purpose, approach, and withdrawal.
Object identities must be copied exactly from the annotation-derived closed
vocabulary. Optional examples are illustrative only and cannot override these
inputs.

Compiled `relation_transition_candidates` are mechanically enumerated changes
in object-object relations near a contacted episode. They are hypotheses for
video verification, not asserted transfers. Reject a candidate when the shared
object is merely a support, access component, tool target, or coincident scene
relation rather than the item/material actually transferred by that hand.

### Complete Unimanual Candidate Definition

1. Construct left and right independently before comparing hands.
2. Exactly one compiled contact episode maps to exactly one unimanual semantic
   action. Do not split acquisition, use, and release into separate actions.
3. A candidate begins with a preparatory `move_free(hand)`, contains exactly
   one continuous positive-contact episode, and ends with cleanup
   `move_free(hand)`. No internal `move_free` is allowed between contact phases.
4. The nested candidate's timestamps are grounded independently in its own
   approach and withdrawal evidence. Never copy a sibling or future parent
   boundary. Equal boundaries are permitted only when independently supported.
5. Candidates for the same hand are chronological and never overlap. If their
   hand-free margins collide, choose a shared boundary inside the genuine
   hand-free interval while preserving both contact cores.
6. A one-hand video outputs only standalone actions for the active hand; never
   invent contact or a typed parent for the inactive hand.

### Semantic Outcome And Action Type

Name the concrete task outcome, not merely `holds`, `moves`, or `handles`, when
video or object-relation evidence establishes a state transition. For a
transfer, include the evidenced object, source, and destination. For a
direction-ambiguous mechanism, inspect state immediately before first contact
and immediately after release. Do not infer direction from the task context or
from undirected `move_object` alone.

If a continuous episode acquires an object or tool and then uses it before
release to create a visible task outcome, the summary must name that use or
outcome. An acquisition-only summary such as `pick up the tool` is invalid when
the same episode subsequently applies, dispenses, cuts, washes, fastens, opens,
or otherwise changes the task state. Acquisition-only wording is valid only
when acquisition itself is the complete evidenced outcome.

Use `information_gathering` only when the primary purpose is to reduce
uncertainty about a property or scene state. Use `manipulation` when the primary
purpose is to change the physical world. Opening or moving an object is not
automatically information gathering.

### Typed Bimanual Classification

Compute positive-duration intersection of the two candidates' task-active
contact cores. `end == start` is touching, not overlap. Free-only envelope
overlap is not a bimanual action.

For every qualifying left/right pair:

* `uncoordinated`: there exists a feasible serial order in which one hand can
  execute both complete actions and obtain the same relevant final state. A
  prerequisite ordering is compatible with this type. Determine the feasible
  semantic order; do not use observed onset order. Its rationale must include
  the explicit conclusion `can be executed sequentially with the same outcome`
  and then name the feasible order and why no simultaneous support is needed.
* `coordinated`: one action must remain physically active while the other runs,
  providing stabilization, support, alignment, counter-force, tension, load
  sharing, or another evidenced simultaneous constraint. Serial execution
  would fail, be unsafe, or change the relevant outcome. Its rationale must
  explicitly conclude that the components cannot be executed sequentially with
  the same outcome and identify the physical dependency.

Acting on the same object is not sufficient for `coordinated`; acting on
different objects is not sufficient for `uncoordinated`. Continued overlap or
convenience alone is not simultaneous dependency.

### Final Timeline Invariants

* Replace each qualifying overlapping pair by one typed parent. Nested actions
  remain inside that parent and are not duplicated as standalone entries.
* Parent `start_time` is the earlier nested start; parent `end_time` is the later
  nested end. Preserve each nested action's independently grounded times.
* Parent `action_type` is `information_gathering` if either nested action has
  that type; otherwise it is `manipulation`.
* Parent `contact_primitives.left_hand/right_hand` exactly copy the nested
  primitive sequences.
* An uncoordinated parent summary orders clauses by the feasible serial plan,
  even when observed onset order differs. A coordinated summary names the joint
  simultaneous outcome.
* Each coordinated nested summary names that hand's own physical contribution.
  Do not copy the joint parent summary into a supporting or stabilizing hand's
  nested action. A nested action may equal the parent wording only when that
  hand independently performs the entire stated outcome.
* The final top-level list contains only standalone unimanual actions and typed
  bimanual parents, sorted chronologically with zero overlap. Internal nested
  overlap inside a typed parent is legal and required.

### Exact Schemas

Standalone unimanual:
```json
{{
  "hands": "left",
  "start_time": "MM:SS",
  "end_time": "MM:SS",
  "action_type": "manipulation",
  "summary": "concise semantic outcome",
  "primary_object": "exact vocabulary object names",
  "contact_primitives": {{"left_hand": ["move_free(left)"]}},
  "detailed_analysis": {{
    "description": "neutral physical motion",
    "signal": "independent start and end evidence",
    "context": "purpose and sub-goal"
  }}
}}
```

Typed bimanual parent:
```json
{{
  "hands": "both",
  "bimanual_type": "uncoordinated",
  "start_time": "MM:SS",
  "end_time": "MM:SS",
  "action_type": "manipulation",
  "summary": "both outcomes in executable serial order or joint coordinated outcome",
  "primary_object": "main exact vocabulary object names used by both actions",
  "contact_primitives": {{
    "left_hand": ["complete left primitive sequence"],
    "right_hand": ["complete right primitive sequence"]
  }},
  "unimanual_actions": {{
    "left_hand": {{
      "hand": "left",
      "start_time": "MM:SS",
      "end_time": "MM:SS",
      "action_type": "manipulation",
      "summary": "complete left-hand outcome",
      "primary_object": "exact vocabulary object names",
      "contact_primitives": ["complete left primitive sequence"],
      "detailed_analysis": {{
        "description": "neutral physical motion",
        "signal": "independent left boundary evidence",
        "context": "purpose and sub-goal"
      }}
    }},
    "right_hand": {{
      "hand": "right",
      "start_time": "MM:SS",
      "end_time": "MM:SS",
      "action_type": "manipulation",
      "summary": "complete right-hand outcome",
      "primary_object": "exact vocabulary object names",
      "contact_primitives": ["complete right primitive sequence"],
      "detailed_analysis": {{
        "description": "neutral physical motion",
        "signal": "independent right boundary evidence",
        "context": "purpose and sub-goal"
      }}
    }}
  }},
  "detailed_analysis": {{
    "description": "neutral joint physical motion",
    "signal": "parent union boundary evidence",
    "context": "joint purpose and sub-goal"
  }},
  "bimanual_type_rationale": "explicit serialization or simultaneous-dependency test"
}}
```

### Generic Reference Cases

* If one hand opens a barrier that remains open and the other retrieves an
  object through it, classify as `uncoordinated` and phrase the parent in the
  feasible order `open barrier -> retrieve object`, regardless of which hand
  began approaching first.
* If one hand braces a workpiece while the other applies tool force, and the
  workpiece would move without the brace, classify as `coordinated`.
* If only one hand opens a cabinet primarily to determine whether a component
  is present, output one standalone `information_gathering` action.

### Your Step-by-Step Analysis Process

At every step: construct the complete intermediate result, review every rule
and evidence requirement for that step, identify failures, regenerate until all
checks pass, and only then proceed.

Step 1. Cross-check video, annotations, primitives, episodes, and vocabulary.
Step 1 gate: no missing evidence, renamed identity, or invented contact.

Step 2. Map every left episode to exactly one complete candidate and audit the
left timeline. Step 2 gate: count, primitive membership, boundaries, no internal
`move_free`, and same-hand zero overlap all pass.

Step 3. Independently repeat for the right hand. Step 3 gate: the same checks
pass without copying left-hand timestamps.

Step 4. Audit every candidate's concrete outcome, direction, source,
destination, primary intent, action type, and exact identities. Step 4 gate:
every claim is supported by video/annotation evidence; every acquisition-then-
use episode names its use or final task outcome rather than acquisition alone.

Step 5. Enumerate all left/right pairs and compute positive task-active-core
overlap. Step 5 gate: touching endpoints and free-only overlap are rejected.

Step 6. For each qualifying pair, test every feasible serialization and the
simultaneous physical dependency. Step 6 gate: exactly one evidence-grounded
type and, for uncoordinated cases, one executable semantic order are recorded.

Step 7. Build typed parents while preserving complete nested structures and
independent nested times. Step 7 gate: exact union, action-type precedence,
primitive copies, summary order, hand-specific coordinated nested
contributions, and rationale pass.

Step 8. Replace nested standalone occurrences and resolve only free-boundary
conflicts. Step 8 gate: top-level chronological zero overlap and genuine idle
gaps are preserved.

Step 9. Audit one-to-one episode coverage, exact non-free primitive coverage,
one-hand fallback, schema fields, nested source hands, and every adjacent
top-level pair. Self-correct from the earliest failing step.

Step 10. Recompute all timestamps and invariants from the final objects. Emit
the chronological JSON array in exactly one final fenced `json` block with no
content after it.

### Optional User-Provided Domain Examples
```json
{domain_examples}
```

### Closed Object Vocabulary
```json
{object_vocabulary}
```

### Manual Hand-Object Contact Annotations
```json
{hand_object_contact_annotation}
```

### Manual Object-Object Contact Annotations
```json
{object_object_contact_annotation}
```

### Compiled One-Episode-Per-Action Evidence
```json
{unimanual_contact_episodes}
```

### Validated Low-Level Contact Primitives
```json
{contact_primitives}
```
"""
