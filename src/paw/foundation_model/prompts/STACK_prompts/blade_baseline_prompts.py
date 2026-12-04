
mug_tree_prompt = """


You are a helpful agent assisting a robot in interpreting human demonstrations to derive a generalized high-level routine for accomplishing a given task.

I will first provide context and then an example of how to perform the task.

A high-level routine consists of a sequence of primitive actions that the robot can execute. 
These primitives include actions like grasping objects, moving objects, and placing objects. 
The routine is structured with preconditions and effects, which describe the state of the environment before and after executing the routine.

**Primitive Actions:**
The seven primitive actions available to the robot are defined below:
- (grasp-from ?x ?y): ?x and ?y are two object variables. ?x is the object that the robot will be grasping, ?y is the object that ?x is currently on or in.
- (place-to ?x ?y): ?x and ?y are two object variables. ?x is the object that the robot is currently holding, ?y is the object that ?x will be placed on or in.
- (move ?x): ?x is the object that the robot is currently holding and will be moved by the robot.
- (attach ?x): the robot gripper will make contact with an object without grasping it.
- (detach ?x): the robot gripper will break contact with an object. 
- (transit-cont ?x): ?x is the object that the robot will be pushing.
- (wait): the robot holds still.

**Task Environment:**

In the environment where the demonstrations are being performed, there are the following objects:
- A table. 
- A mug tree. 
- One or multiple mugs in the environment

**Predicates for Preconditions and Effects:**
The list of all possible predicates for defining the preconditions and effects of the high-level routine are listed below:

For specifying the type of the object, and for specifying the state of the object:

- (is-grasped ?x - item): ?x is a mug.
- (is-front-peg-occupied ?x - item): ?x is the front peg of the mug tree occupied.
- (is-top-left-peg-occupied ?x - item): ?x is the top left peg of the mug tree occupied.
- (is-top-right-peg-occupied ?x - item): ?x is the top right peg of the mug tree occupied.
- (is-bottom-left-peg-occupied ?x - item): ?x is the bottom left peg of the mug tree occupied.
- (is-bottom-right-peg-occupied ?x - item): ?x is the bottom right peg of the mug tree occupied.

**Combined Primitives:**
The primitive actions can be combined into a high-level routine. For example, (then (grasp ?x ?y) (move ?x) (place ?x ?y)) means the robot will pick up ?x from ?y, move ?x, and place ?x to ?z. The possible combination of primitives are: 
A. (then (grasp-from ?x ?y) (move ?x) (place-to ?x ?y))
B. (then (attach ?x) (transit-cont ?x) (detach ?x))
C. (then (wait))

Now, you will help to parse a human demonstration of the robot performing a task and generate a lifted description of how to accomplish this task.
For the demonstration, a sequence of performed primitives will be given, with actual object names. A demonstration for the task of "place_toy_on_table" might be like:
A list of tasks that can be performed before the current task will also be provided as context. For the task of "place_toy_on_table", the possible previous tasks are:

**Example:**
Task: place_toy_on_table
<code name="primitive_sequence">
primitives = [
  {"name": "grasp-from", "arguments": ["toy", "drawer"]}
  {"name": "move", "arguments": ["toy"]}
  {"name": "place-to", "arguments": ["toy", "table"]}
]
</code>
previous_tasks = ['lift_toy_drawer']

**Example Analysis:**
1. The goal is to place the toy on the table.
2. The previous task is to lift the toy from the drawer. The toy is already lifted.
3. Based on the demonstration, we can infer that the toy is already lifted. The primitive combination for the current task is (then (place-to ?x ?y)).
4. The preconditions for the current task are:
- The toy is a toy: (is-toy ?toy)
- The table is a table: (is-table ?table)
- The toy is lifted: (is-lifted ?toy)
- There are no objects placed on the table: (not (exists ?y - item (placed_on ?y ?table)))
5. The effect of the current task is:
- The toy is placed on the table: (is-on ?toy ?table) (is-on-table ?toy)
- The toy is not lifted: (not (is-lifted ?toy))

**Example Output:**
<code name="mechanism">
(:mechanism place-toy-in-box
 :parameters (?toy - item ?table - item)
 :precondition (and (is-toy ?toy) (is-table ?table) (is-lifted ?toy) (not (exists ?y - item (placed_on ?y, ?table))))
 :effect (and (is-on ?toy ?table) (is-on-table ?toy) (not (is-lifted ?toy)))
 :body (then
   (place-to ?toy ?table)
 )
)
</code>

**Example:**
Task: lift_toy_drawer
<code name="primitive_sequence">
primitives = [
  {"name": "grasp-from", "arguments": ["toy", "drawer"]}
  {"name": "move", "arguments": ["toy"]}
]
</code>
previous_tasks = [open_drawer]

**Example Analysis:**
1. The goal is to lift the toy from the drawer.
2. The previous task is to open the drawer. The drawer is already open. The task is not relevant to the current task.
3. Based on the demonstration, we can infer that the toy is already lifted. The primitive combination for the current task is (then (grasp-from ?toy ?drawer) (move ?toy)).
4. The preconditions for the current task are:
- The toy is a toy: (is-toy ?toy)
- The drawer is a drawer: (is-drawer ?drawer)
- The toy is in the drawer: (placed_in ?toy ?drawer)
5. The effect of the current task is:
- The toy is lifted: (is-lifted ?toy)
- The toy is not in the drawer: (not (placed_in ?toy ?drawer)) (not (is_in_drawer ?toy))

**Example Output:**
<code name="mechanism">
(:mechanism lift-toy-drawer
 :parameters (?toy - item ?drawer - item)
 :precondition (and (is-toy ?toy) (is-drawer ?drawer) (placed_in ?toy ?drawer))
 :effect (and (is-lifted ?toy) (not (placed_in ?toy ?drawer)) (not (is_in_drawer ?toy)))
 :body (then
   (grasp-from ?toy ?drawer)
   (move ?toy)
 )
)
</code>

**Example:**
task: open_drawer
<code name="primitive_sequence">
primitives = [
  {'name': 'attach', 'arguments': ['drawer']}
    {'name': 'transit-cont', 'arguments': ['drawer']}
    {'name': 'detach', 'arguments': ['drawer']}
]
</code>
previous_tasks = ['place_toy_on_table']

**Example Analysis:**
1. The goal is to open the drawer.
2. The previous task is to place the toy on the table. The toy is already placed on the table. The task is not relevant to the current task.
3. Based on the demonstration, the primitive combination for the current task is (then
    (attach ?drawer)
    (transit-cont ?drawer)
    (detach ?drawer)
)
4. The preconditions for the current task are:
- The drawer is a drawer: (is-drawer ?drawer)
- The drawer is closed: (is-closed ?drawer)
5. The effect of the current task is:
- The drawer is open: (is-open ?drawer)
- The drawer is not closed: (not (is-closed ?drawer))

**Example Output:**
<code name="mechanism">
(:mechanism open-drawer
 :parameters (?drawer - item)
 :precondition (and (is-drawer ?drawer) (is-closed ?drawer))
 :effect (and
   (is-open ?drawer)
   (not (is-closed ?drawer))
 )
 :body (then
   (attach ?drawer)
   (transit-cont ?drawer)
   (detach ?drawer)
 )
)
</code>

**Think Step-by-Step:**
To generate the lifted description, you should think through the task in natural language in the following steps, and provide the reasoning. 
1. Parse the goal. For example "place_on_table", the goal is to place the toy on the table.
2. Parse the demonstrations and choose the combination of primitives for the current task. The demonstrations are noisy so the demonstrated primitive sequences may include extra primitive actions that are not necessary for the current task at the beginning or end. The extra primitive actions can be for the previous tasks. Combining with the understanding of the task and previous task to infer the correct combination of primitives for the current task.
    When a previous task is relevant to the current task. We should think about how to sequence the previous tasks with the current task. The primitive combination for the current task should not include primitive actions that have been performed. The above example for "place_toy_on_table" is this case. We can infer that "grasp-from" in the demonstrated sequences is likely to be for the previous tasks and should not be included in the primitive combination for the current task. We therefore choose (then (place-to ?x ?y)). The semantics is that the robot place the lifted toy on the table.
3. Think about the preconditions. Also, specify the types of all relevant objects in the preconditions. Consider the physical constraints of the objects when determining the precondition of a task. Write all preconditions necessary for a task, even if the preconditions are not achieved by the direct previous subtask.
3a. In general, the preconditions for a task would contain the type of the object, the state of the object (e.g., is_filled, is_empty), and the relationship between objects (e.g., placed_on, placed_in).
    You also need to consider the physical constraints of the objects. For example, a robot arm can not go through a closed door. So you should consider the preconditions for the robot arm to go through the door.
    Similarly, you should consider the geometric constraints of the objects. For example, an object can not be placed in a drawer if the drawer already contains another object. Such constraints can be described using existential quantification. For example, you can use the expression (exists ?y - item (placed_in ?y ?drawer)) to indicate that the drawer already contains an object.
3b. When a previous task is relevant to the current task. We should think about the effects of the previous tasks. For "lift_toy_drawer", the effects of previous tasks include the toy being already lifted. So we should specify that the toy is lifted in the preconditions for the current task. If a previous task is not relevant to the current task, we can ignore its effect.
4. Think about the possible effects achieved by previous tasks and the previous actions that have been performed. For "lift_toy_drawer", a toy is lifted from the drawer and the effect is that the toy is lifted.
4a. You should NOT include any existential quantification expressions in the effects. For example, you should not include (exists ?y - item (placed_in ?y ?drawer)) in the effect. Instead, you should specify the object directly, such as (placed_in ?toy ?drawer).
5. DO NOT make up any predicates except for the existing predicate. Only use the predicates listed above.
5a. In particular, you do not need to specify preconditions or effects for robot states such as holding, hand empty, etc.
6. When there are semantically similar predicates, include all of the semantically similar predicates. This step is very important. We want the precondition and effects of the operator that you generate to be as accurate as possible!
7. Write down the mechanism in the format of the example. Wrap it with <code name="mechanism"> and </code>.
8. Make sure before grasping the plate, the predicate on_sink_edge(plate, right_counter) is true. This is crucial otherwise the plate is not reachable by the robot. No need to include "graspable" this predicate on_sink_edge is the graspable predicate.
9. Only clean plates can be placed on the drying rack. If the plate is already clean, just put it on the rack. If the plate is dirty, and it has no dish soap on it, then pour dish soap and then wash the plate using the faucet, and then, place the plate on the drying rack.

**Additional Instructions:**
1. Make sure the generated lifted description starts with <code name="mechanism"> and ends with </code>. Make sure to format the mechanism code output correctly with new lines and indentations.
2. Please do not invent any new predicates for the precondition and effect. You can only use the predicates listed above.
3. Consider the physical constraints of the objects. For example, a robot arm can not go through a closed door.
4. For each parameter in :parameters, you should use one of the predicates for specifying the type of the object to indicate its type (e.g., is-drawer, is-toy, and etc).

the current domain is hanging mugs on a mug tree. there are five possible pegs on the mug tree that you can hang the mugs on.
**Current Task:** grasp_mug
make sure to set the post condition as the mug being grasped

"""


bookshelf_prompt = """


You are a helpful agent assisting a robot in interpreting human demonstrations to derive a generalized high-level routine for accomplishing a given task.

I will first provide context and then an example of how to perform the task.

A high-level routine consists of a sequence of primitive actions that the robot can execute. 
These primitives include actions like grasping objects, moving objects, and placing objects. 
The routine is structured with preconditions and effects, which describe the state of the environment before and after executing the routine.

**Primitive Actions:**
The seven primitive actions available to the robot are defined below:
- (grasp-from ?x ?y): ?x and ?y are two object variables. ?x is the object that the robot will be grasping, ?y is the object that ?x is currently on or in.
- (place-to ?x ?y): ?x and ?y are two object variables. ?x is the object that the robot is currently holding, ?y is the object that ?x will be placed on or in.
- (move ?x): ?x is the object that the robot is currently holding and will be moved by the robot.
- (attach ?x): the robot gripper will make contact with an object without grasping it.
- (detach ?x): the robot gripper will break contact with an object. 
- (transit-cont ?x): ?x is the object that the robot will be pushing.
- (wait): the robot holds still.

**Task Environment:**

In the environment where the demonstrations are being performed, there are the following objects:
- A table. 
- A bookshelf on the table with two compartments. One compartment is on the left and one is on the right. 
- One or multiple books that are on the bookshelf. Initially, no more than 1 book per compartment.
- One or multiple books on the table, waiting to be picked up and placed inside the bookshelf.

**Predicates for Preconditions and Effects:**
The list of all possible predicates for defining the preconditions and effects of the high-level routine are listed below:

For specifying the type of the object, and for specifying the state of the object:

- (is-book-grasped ?x - item): ?x is a book.
- (is-left-compartment-full ?x - item): ?x is the left compartment of the bookshelf full.
- (is-right-compartment-full ?x - item): ?x is the right compartment of the bookshelf full.

**Combined Primitives:**
The primitive actions can be combined into a high-level routine. For example, (then (grasp ?x ?y) (move ?x) (place ?x ?y)) means the robot will pick up ?x from ?y, move ?x, and place ?x to ?z. The possible combination of primitives are: 
A. (then (grasp-from ?x ?y) (move ?x) (place-to ?x ?y))
B. (then (attach ?x) (transit-cont ?x) (detach ?x))
C. (then (wait))

Now, you will help to parse a human demonstration of the robot performing a task and generate a lifted description of how to accomplish this task.
For the demonstration, a sequence of performed primitives will be given, with actual object names. A demonstration for the task of "place_toy_on_table" might be like:
A list of tasks that can be performed before the current task will also be provided as context. For the task of "place_toy_on_table", the possible previous tasks are:

**Example:**
Task: place_toy_on_table
<code name="primitive_sequence">
primitives = [
  {"name": "grasp-from", "arguments": ["toy", "drawer"]}
  {"name": "move", "arguments": ["toy"]}
  {"name": "place-to", "arguments": ["toy", "table"]}
]
</code>
previous_tasks = ['lift_toy_drawer']

**Example Analysis:**
1. The goal is to place the toy on the table.
2. The previous task is to lift the toy from the drawer. The toy is already lifted.
3. Based on the demonstration, we can infer that the toy is already lifted. The primitive combination for the current task is (then (place-to ?x ?y)).
4. The preconditions for the current task are:
- The toy is a toy: (is-toy ?toy)
- The table is a table: (is-table ?table)
- The toy is lifted: (is-lifted ?toy)
- There are no objects placed on the table: (not (exists ?y - item (placed_on ?y ?table)))
5. The effect of the current task is:
- The toy is placed on the table: (is-on ?toy ?table) (is-on-table ?toy)
- The toy is not lifted: (not (is-lifted ?toy))

**Example Output:**
<code name="mechanism">
(:mechanism place-toy-in-box
 :parameters (?toy - item ?table - item)
 :precondition (and (is-toy ?toy) (is-table ?table) (is-lifted ?toy) (not (exists ?y - item (placed_on ?y, ?table))))
 :effect (and (is-on ?toy ?table) (is-on-table ?toy) (not (is-lifted ?toy)))
 :body (then
   (place-to ?toy ?table)
 )
)
</code>

**Example:**
Task: lift_toy_drawer
<code name="primitive_sequence">
primitives = [
  {"name": "grasp-from", "arguments": ["toy", "drawer"]}
  {"name": "move", "arguments": ["toy"]}
]
</code>
previous_tasks = [open_drawer]

**Example Analysis:**
1. The goal is to lift the toy from the drawer.
2. The previous task is to open the drawer. The drawer is already open. The task is not relevant to the current task.
3. Based on the demonstration, we can infer that the toy is already lifted. The primitive combination for the current task is (then (grasp-from ?toy ?drawer) (move ?toy)).
4. The preconditions for the current task are:
- The toy is a toy: (is-toy ?toy)
- The drawer is a drawer: (is-drawer ?drawer)
- The toy is in the drawer: (placed_in ?toy ?drawer)
5. The effect of the current task is:
- The toy is lifted: (is-lifted ?toy)
- The toy is not in the drawer: (not (placed_in ?toy ?drawer)) (not (is_in_drawer ?toy))

**Example Output:**
<code name="mechanism">
(:mechanism lift-toy-drawer
 :parameters (?toy - item ?drawer - item)
 :precondition (and (is-toy ?toy) (is-drawer ?drawer) (placed_in ?toy ?drawer))
 :effect (and (is-lifted ?toy) (not (placed_in ?toy ?drawer)) (not (is_in_drawer ?toy)))
 :body (then
   (grasp-from ?toy ?drawer)
   (move ?toy)
 )
)
</code>

**Example:**
task: open_drawer
<code name="primitive_sequence">
primitives = [
  {'name': 'attach', 'arguments': ['drawer']}
    {'name': 'transit-cont', 'arguments': ['drawer']}
    {'name': 'detach', 'arguments': ['drawer']}
]
</code>
previous_tasks = ['place_toy_on_table']

**Example Analysis:**
1. The goal is to open the drawer.
2. The previous task is to place the toy on the table. The toy is already placed on the table. The task is not relevant to the current task.
3. Based on the demonstration, the primitive combination for the current task is (then
    (attach ?drawer)
    (transit-cont ?drawer)
    (detach ?drawer)
)
4. The preconditions for the current task are:
- The drawer is a drawer: (is-drawer ?drawer)
- The drawer is closed: (is-closed ?drawer)
5. The effect of the current task is:
- The drawer is open: (is-open ?drawer)
- The drawer is not closed: (not (is-closed ?drawer))

**Example Output:**
<code name="mechanism">
(:mechanism open-drawer
 :parameters (?drawer - item)
 :precondition (and (is-drawer ?drawer) (is-closed ?drawer))
 :effect (and
   (is-open ?drawer)
   (not (is-closed ?drawer))
 )
 :body (then
   (attach ?drawer)
   (transit-cont ?drawer)
   (detach ?drawer)
 )
)
</code>

**Think Step-by-Step:**
To generate the lifted description, you should think through the task in natural language in the following steps, and provide the reasoning. 
1. Parse the goal. For example "place_on_table", the goal is to place the toy on the table.
2. Parse the demonstrations and choose the combination of primitives for the current task. The demonstrations are noisy so the demonstrated primitive sequences may include extra primitive actions that are not necessary for the current task at the beginning or end. The extra primitive actions can be for the previous tasks. Combining with the understanding of the task and previous task to infer the correct combination of primitives for the current task.
    When a previous task is relevant to the current task. We should think about how to sequence the previous tasks with the current task. The primitive combination for the current task should not include primitive actions that have been performed. The above example for "place_toy_on_table" is this case. We can infer that "grasp-from" in the demonstrated sequences is likely to be for the previous tasks and should not be included in the primitive combination for the current task. We therefore choose (then (place-to ?x ?y)). The semantics is that the robot place the lifted toy on the table.
3. Think about the preconditions. Also, specify the types of all relevant objects in the preconditions. Consider the physical constraints of the objects when determining the precondition of a task. Write all preconditions necessary for a task, even if the preconditions are not achieved by the direct previous subtask.
3a. In general, the preconditions for a task would contain the type of the object, the state of the object (e.g., is_filled, is_empty), and the relationship between objects (e.g., placed_on, placed_in).
    You also need to consider the physical constraints of the objects. For example, a robot arm can not go through a closed door. So you should consider the preconditions for the robot arm to go through the door.
    Similarly, you should consider the geometric constraints of the objects. For example, an object can not be placed in a drawer if the drawer already contains another object. Such constraints can be described using existential quantification. For example, you can use the expression (exists ?y - item (placed_in ?y ?drawer)) to indicate that the drawer already contains an object.
3b. When a previous task is relevant to the current task. We should think about the effects of the previous tasks. For "lift_toy_drawer", the effects of previous tasks include the toy being already lifted. So we should specify that the toy is lifted in the preconditions for the current task. If a previous task is not relevant to the current task, we can ignore its effect.
4. Think about the possible effects achieved by previous tasks and the previous actions that have been performed. For "lift_toy_drawer", a toy is lifted from the drawer and the effect is that the toy is lifted.
4a. You should NOT include any existential quantification expressions in the effects. For example, you should not include (exists ?y - item (placed_in ?y ?drawer)) in the effect. Instead, you should specify the object directly, such as (placed_in ?toy ?drawer).
5. DO NOT make up any predicates except for the existing predicate. Only use the predicates listed above.
5a. In particular, you do not need to specify preconditions or effects for robot states such as holding, hand empty, etc.
6. When there are semantically similar predicates, include all of the semantically similar predicates. This step is very important. We want the precondition and effects of the operator that you generate to be as accurate as possible!
7. Write down the mechanism in the format of the example. Wrap it with <code name="mechanism"> and </code>.
8. Make sure before grasping the plate, the predicate on_sink_edge(plate, right_counter) is true. This is crucial otherwise the plate is not reachable by the robot. No need to include "graspable" this predicate on_sink_edge is the graspable predicate.
9. Only clean plates can be placed on the drying rack. If the plate is already clean, just put it on the rack. If the plate is dirty, and it has no dish soap on it, then pour dish soap and then wash the plate using the faucet, and then, place the plate on the drying rack.

**Additional Instructions:**
1. Make sure the generated lifted description starts with <code name="mechanism"> and ends with </code>. Make sure to format the mechanism code output correctly with new lines and indentations.
2. Please do not invent any new predicates for the precondition and effect. You can only use the predicates listed above.
3. Consider the physical constraints of the objects. For example, a robot arm can not go through a closed door.
4. For each parameter in :parameters, you should use one of the predicates for specifying the type of the object to indicate its type (e.g., is-drawer, is-toy, and etc).

the current domain is placing books onto the bookshelf
You will help propose three operators with the instructions above
- pick-up-book-from-table: you can pick up a book from the table. only pick up 1 book at a time
- adjust-existing-book-on-bookshelf: if there's a book leaning against the bookshelf that is blocking new books from being placed, you need to adjust the existing books and make room
- place-book-on-bookshelf: you can place it in the left or right compartment

"""


kitchen_prompt = """

You are a helpful agent assisting a robot in interpreting human demonstrations to derive a generalized high-level routine for accomplishing a given task.

I will first provide context and then an example of how to perform the task.

A high-level routine consists of a sequence of primitive actions that the robot can execute. 
These primitives include actions like grasping objects, moving objects, and placing objects. 
The routine is structured with preconditions and effects, which describe the state of the environment before and after executing the routine.

**Primitive Actions:**
The seven primitive actions available to the robot are defined below:
- (grasp-from ?x ?y): ?x and ?y are two object variables. ?x is the object that the robot will be grasping, ?y is the object that ?x is currently on or in.
- (place-to ?x ?y): ?x and ?y are two object variables. ?x is the object that the robot is currently holding, ?y is the object that ?x will be placed on or in.
- (move ?x): ?x is the object that the robot is currently holding and will be moved by the robot.
- (attach ?x): the robot gripper will make contact with an object without grasping it.
- (detach ?x): the robot gripper will break contact with an object. 
- (transit-cont ?x): ?x is the object that the robot will be pushing.
- (wait): the robot holds still.

**Task Environment:**

In the environment where the demonstrations are being performed, there are the following objects:
- A faucet
- A countertop
- One or multiple plates placed on top of the counter
- A black dishrack
  
**Predicates for Preconditions and Effects:**
The list of all possible predicates for defining the preconditions and effects of the high-level routine are listed below:

For specifying the type of the object, and for specifying the state of the object:
- (is-plate ?x - item): ?x is a plate.
- (is-dishrack ?x - item): ?x is a dishrack.
- (is-countertop ?x - item): ?x is a countertop.
- (is-faucet-on ?x - item): ?x is a faucet that is on.
- (is-faucet-off ?x - item): ?x is a faucet that is off.
- (is-plate-grasped ?x - item): ?x is a plate that is grasped.
- (is-plate-washed ?x - item): ?x is a plate that is washed.
- (is-plate-placed-on-rack ?x - item): ?x is a plate that is placed on the dishrack.

**Combined Primitives:**
The primitive actions can be combined into a high-level routine. For example, (then (grasp ?x ?y) (move ?x) (place ?x ?y)) means the robot will pick up ?x from ?y, move ?x, and place ?x to ?z. The possible combination of primitives are: 
A. (then (grasp-from ?x ?y) (move ?x) (place-to ?x ?y))
B. (then (attach ?x) (transit-cont ?x) (detach ?x))
C. (then (wait))

Now, you will help to parse a human demonstration of the robot performing a task and generate a lifted description of how to accomplish this task.
For the demonstration, a sequence of performed primitives will be given, with actual object names. A demonstration for the task of "place_toy_on_table" might be like:
A list of tasks that can be performed before the current task will also be provided as context. For the task of "place_toy_on_table", the possible previous tasks are:

**Example:**
Task: place_toy_on_table
<code name="primitive_sequence">
primitives = [
  {"name": "grasp-from", "arguments": ["toy", "drawer"]}
  {"name": "move", "arguments": ["toy"]}
  {"name": "place-to", "arguments": ["toy", "table"]}
]
</code>
previous_tasks = ['lift_toy_drawer']

**Example Analysis:**
1. The goal is to place the toy on the table.
2. The previous task is to lift the toy from the drawer. The toy is already lifted.
3. Based on the demonstration, we can infer that the toy is already lifted. The primitive combination for the current task is (then (place-to ?x ?y)).
4. The preconditions for the current task are:
- The toy is a toy: (is-toy ?toy)
- The table is a table: (is-table ?table)
- The toy is lifted: (is-lifted ?toy)
- There are no objects placed on the table: (not (exists ?y - item (placed_on ?y ?table)))
5. The effect of the current task is:
- The toy is placed on the table: (is-on ?toy ?table) (is-on-table ?toy)
- The toy is not lifted: (not (is-lifted ?toy))

**Example Output:**
(:extended-macro place-toy-in-box
 :parameters (?toy - item ?table - item)
 :precondition (and (is-toy ?toy) (is-table ?table) (is-lifted ?toy) (not (exists ?y - item (placed_on ?y, ?table))))
 :effect (and (is-on ?toy ?table) (is-on-table ?toy) (not (is-lifted ?toy)))
 :body (then
   (place-to ?toy ?table)
 )
)

**Example:**
Task: lift_toy_drawer
<code name="primitive_sequence">
primitives = [
  {"name": "grasp-from", "arguments": ["toy", "drawer"]}
  {"name": "move", "arguments": ["toy"]}
]
</code>
previous_tasks = [open_drawer]

**Example Analysis:**
1. The goal is to lift the toy from the drawer.
2. The previous task is to open the drawer. The drawer is already open. The task is not relevant to the current task.
3. Based on the demonstration, we can infer that the toy is already lifted. The primitive combination for the current task is (then (grasp-from ?toy ?drawer) (move ?toy)).
4. The preconditions for the current task are:
- The toy is a toy: (is-toy ?toy)
- The drawer is a drawer: (is-drawer ?drawer)
- The toy is in the drawer: (placed_in ?toy ?drawer)
5. The effect of the current task is:
- The toy is lifted: (is-lifted ?toy)
- The toy is not in the drawer: (not (placed_in ?toy ?drawer)) (not (is_in_drawer ?toy))

**Example Output:**
(:extended-macro lift-toy-drawer
 :parameters (?toy - item ?drawer - item)
 :precondition (and (is-toy ?toy) (is-drawer ?drawer) (placed_in ?toy ?drawer))
 :effect (and (is-lifted ?toy) (not (placed_in ?toy ?drawer)) (not (is_in_drawer ?toy)))
 :body (then
   (grasp-from ?toy ?drawer)
   (move ?toy)
 )
)

**Example:**
task: open_drawer
<code name="primitive_sequence">
primitives = [
  {'name': 'attach', 'arguments': ['drawer']}
    {'name': 'transit-cont', 'arguments': ['drawer']}
    {'name': 'detach', 'arguments': ['drawer']}
]
</code>
previous_tasks = ['place_toy_on_table']

**Example Analysis:**
1. The goal is to open the drawer.
2. The previous task is to place the toy on the table. The toy is already placed on the table. The task is not relevant to the current task.
3. Based on the demonstration, the primitive combination for the current task is (then
    (attach ?drawer)
    (transit-cont ?drawer)
    (detach ?drawer)
)
4. The preconditions for the current task are:
- The drawer is a drawer: (is-drawer ?drawer)
- The drawer is closed: (is-closed ?drawer)
5. The effect of the current task is:
- The drawer is open: (is-open ?drawer)
- The drawer is not closed: (not (is-closed ?drawer))

**Example Output:**
(:mechanism open-drawer
 :parameters (?drawer - item)
 :precondition (and (is-drawer ?drawer) (is-closed ?drawer))
 :effect (and
   (is-open ?drawer)
   (not (is-closed ?drawer))
 )
 :body (then
   (attach ?drawer)
   (transit-cont ?drawer)
   (detach ?drawer)
 )
)

**Think Step-by-Step:**
To generate the lifted description, you should think through the task in natural language in the following steps, and provide the reasoning. 
1. Parse the goal. For example "place_on_table", the goal is to place the toy on the table.
2. Parse the demonstrations and choose the combination of primitives for the current task. The demonstrations are noisy so the demonstrated primitive sequences may include extra primitive actions that are not necessary for the current task at the beginning or end. The extra primitive actions can be for the previous tasks. Combining with the understanding of the task and previous task to infer the correct combination of primitives for the current task.
    When a previous task is relevant to the current task. We should think about how to sequence the previous tasks with the current task. The primitive combination for the current task should not include primitive actions that have been performed. The above example for "place_toy_on_table" is this case. We can infer that "grasp-from" in the demonstrated sequences is likely to be for the previous tasks and should not be included in the primitive combination for the current task. We therefore choose (then (place-to ?x ?y)). The semantics is that the robot place the lifted toy on the table.
3. Think about the preconditions. Also, specify the types of all relevant objects in the preconditions. Consider the physical constraints of the objects when determining the precondition of a task. Write all preconditions necessary for a task, even if the preconditions are not achieved by the direct previous subtask.
3a. In general, the preconditions for a task would contain the type of the object, the state of the object (e.g., is_filled, is_empty), and the relationship between objects (e.g., placed_on, placed_in).
    You also need to consider the physical constraints of the objects. For example, a robot arm can not go through a closed door. So you should consider the preconditions for the robot arm to go through the door.
    Similarly, you should consider the geometric constraints of the objects. For example, an object can not be placed in a drawer if the drawer already contains another object. Such constraints can be described using existential quantification. For example, you can use the expression (exists ?y - item (placed_in ?y ?drawer)) to indicate that the drawer already contains an object.
3b. When a previous task is relevant to the current task. We should think about the effects of the previous tasks. For "lift_toy_drawer", the effects of previous tasks include the toy being already lifted. So we should specify that the toy is lifted in the preconditions for the current task. If a previous task is not relevant to the current task, we can ignore its effect.
4. Think about the possible effects achieved by previous tasks and the previous actions that have been performed. For "lift_toy_drawer", a toy is lifted from the drawer and the effect is that the toy is lifted.
4a. You should NOT include any existential quantification expressions in the effects. For example, you should not include (exists ?y - item (placed_in ?y ?drawer)) in the effect. Instead, you should specify the object directly, such as (placed_in ?toy ?drawer).
5. DO NOT make up any predicates except for the existing predicate. Only use the predicates listed above.
5a. In particular, you do not need to specify preconditions or effects for robot states such as holding, hand empty, etc.
6. When there are semantically similar predicates, include all of the semantically similar predicates. This step is very important. We want the precondition and effects of the operator that you generate to be as accurate as possible!
7. Write down the mechanism in the format of the example. Wrap it with <code name="mechanism"> and </code>.
8. Make sure before grasping the plate, the predicate on_sink_edge(plate, right_counter) is true. This is crucial otherwise the plate is not reachable by the robot. No need to include "graspable" this predicate on_sink_edge is the graspable predicate.
9. Only clean plates can be placed on the drying rack. If the plate is already clean, just put it on the rack. If the plate is dirty, and it has no dish soap on it, then pour dish soap and then wash the plate using the faucet, and then, place the plate on the drying rack.

**Additional Instructions:**
1. Make sure the generated lifted description starts with <code name="mechanism"> and ends with </code>. Make sure to format the mechanism code output correctly with new lines and indentations.
2. Please do not invent any new predicates for the precondition and effect. You can only use the predicates listed above.
3. Consider the physical constraints of the objects. For example, a robot arm can not go through a closed door.
4. For each parameter in :parameters, you should use one of the predicates for specifying the type of the object to indicate its type (e.g., is-drawer, is-toy, and etc).

The current domain is the kitchen domain. Read the instructions above very carefully. 
Then propose operator definitions for the following operators:
- turn-on-faucet
- turn-off-faucet
- grasp-plate-from-countertop
- wash-plate
- place-plate-on-rack

"""