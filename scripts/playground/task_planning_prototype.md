## Zero-Shot Prompt

```
### Objective
You are an intelligent agent who is very good at task planning. You will be given the current state of the world and a language goal. Your goal is to generate a sequence of actions that lead you to the goal. 

### Step-by-Step Reasoning
You should generate the sequence of actions step by step. You should reason about the chain of preconditions and effects.

At each step:
1. Think about what action are applicable. Generate the preconditions and effects of the action. Compare the preconditions of the actions with the current world state.
2. Think about how the state of the world is affected by the generated action.
3. Think about whether the current state of the world satisfies the language goal. If the language goal is met, return the sequence of actions selected so far.

### Output Format
write a list
s0: the state at time step 0 as a list of predicates
a0: the name of the action at step 0 and its operator index
s1: the state at time step 1 as a list of predicates
a1: the name of the action at time step 1 and its operator index
...

### Task Input

initial_state = ["kettle is empty", "kettle is on the kitchen counter", "tap is off", "kettle is plugged in", "kettle is within reach of the right hand", "both hands are free", "kettle lid is on", "glass is within reach", "glass is filled with water"]

language_goal = "has boiled water"

Show me the step-by-step reasoning and then generate the output.
```

## Prompt

```
### Objective
You are an intelligent agent who is very good at task planning. You will be given a list of actions with their preconditions and effects. You will also be given the current state of the world and a language goal. Your goal is to choose from the list of actions and generate a sequence of actions that lead you to the goal. 

### Step-by-Step Reasoning
You should generate the sequence of actions step by step.

At each step:
1. Think about which actions are applicable by comparing the preconditions of the actions with the current world state.
2. Think about how the state of the world is affected by the selected action.
3. Think about whether the current state of the world satisfies the language goal. If the language goal is met, return the sequence of actions selected so far.

### Output Format
write a list
s0: the state at time step 0 as a list of predicates
a0: the name of the action at step 0 and its operator index
s1: the state at time step 1 as a list of predicates
a1: the name of the action at time step 1 and its operator index
...

### Task Input

initial_state = ["kettle is empty", "kettle is on the kitchen counter", "tap is off", "kettle is plugged in", "kettle is within reach of the right hand", "both hands are free", "kettle lid is on"]

language_goal = "the kettle has boiled water"
---
operator 0:
name:  Wait
precondition:
effect:
- The right hand is free.

operator 1:
name:  Attempt to turn on kettle
precondition:
- The kettle is not turned on.
- The kettle is placed on its base.
effect:


operator 2:
name:  Wait
precondition:
- The right hand is free.
effect:


operator 3:
name:  Reposition kettle on base
precondition:
- The kettle is not turned on.
effect:
- The kettle is placed on its base.


operator 4:
name:  Reposition kettle on base
precondition:
- The kettle is not turned on.
effect:
- The kettle is placed on its base.


operator 5:
name:  Reposition kettle on base
precondition:
- The kettle is not turned on.
effect:
- The kettle is placed on its base.


operator 6:
name:  Reposition kettle on base
precondition:
- The kettle is not turned on.
effect:
- The kettle is placed on its base.


operator 7:
name:  Plug in kettle
precondition:
- The kettle is placed on its base.
effect:
- The kettle's power cord is plugged into the wall outlet.


operator 8:
name:  Wait
precondition:
- The right hand is free.
effect:


operator 9:
name:  Turn on kettle
precondition:
- The kettle is placed on its base.
- The kettle's power cord is plugged into the wall outlet.
- The kettle is not turned on.
effect:
- The kettle is turned on.


operator 10:
name:  Wait
precondition:
- The right hand is free.
effect:


operator 11:
name:  place pot on stove
precondition:
- The pot is on the counter.
- The right hand is free.
- The right hand is not in contact with the pot.
- The pot is not on the stove.
effect:
- The pot is no longer on the counter.
- The pot is on the front right stove burner.
- The right hand is not in contact with the pot.


operator 12:
name:  turn on stove burner
precondition:
- The pot is on the front right stove burner.
- The front right stove burner is off.
- The right hand is not in contact with the stove knob.
effect:
- The front right stove burner is on.
- The right hand is not in contact with the stove knob.


operator 13:
name:  rest right hand
precondition:
- The front right stove burner is on.
- The right hand is not performing any action.
effect:
- The right hand is not performing any action.
- The right hand is not holding any object.


operator 14:
name:  Wait for task start
precondition:
- The right hand is free.
effect:
- The right hand is free.


operator 15:
name:  Pick up kettle
precondition:
- The kettle is on the base.
- The kettle is not held by the right hand.
effect:
- The kettle is held by the right hand.
- The kettle is not on the base.


operator 16:
name:  Open kettle lid
precondition:
- The kettle is held by the right hand.
- The kettle lid is closed.
effect:
- The kettle lid is open.


operator 17:
name:  Move kettle to sink
precondition:
- The kettle is held by the right hand.
effect:
- The kettle is above the sink.


operator 18:
name:  Turn on faucet
precondition:
- Water is not flowing from the faucet.
effect:
- Water is flowing from the faucet.


operator 19:
name:  Wait for kettle to fill
precondition:
- Water is flowing from the faucet.
effect:
- The kettle is filled with water.


operator 20:
name:  Turn off faucet
precondition:
- Water is flowing from the faucet.
effect:
- Water is not flowing from the faucet.


operator 21:
name:  Move kettle to base
precondition:
- The kettle is held by the right hand.
- The kettle is not on the base.
effect:
- The kettle is on the base.
- The kettle is not held by the right hand.


operator 22:
name:  Wait before closing lid
precondition:
- The kettle is on the base.
effect:
- The kettle is on the base.


operator 23:
name:  Close kettle lid
precondition:
- The kettle lid is open.
effect:
- The kettle lid is closed.


operator 24:
name:  Power on kettle
precondition:
- The kettle is on the base.
- The kettle lid is closed.
effect:
- The kettle is powered on.


operator 25:
name:  Wait for water to boil
precondition:
- The kettle is powered on.
- The kettle is filled with water.
effect:
- The water in the kettle is heating.


operator 26:
name:  wait_offscreen
precondition:
- The right hand is free.
effect:
- The right hand is out of frame.


operator 27:
name:  check_kettle_contents
precondition:
- The kettle is on its power base.
- The kettle is upright.
- The kettle is not held.
- The right hand is free.
effect:
- The kettle is lifted off its base.
- The kettle is tilted.
- The kettle is placed back on its base.
- The kettle is upright.
- The kettle is not held.
- The right hand is free.
- The right hand is not in contact with the kettle.


operator 28:
name:  disengage_and_wait
precondition:
- The right hand is free.
- The right hand is not in contact with the kettle.
effect:
- The right hand is out of frame.


operator 29:
name:  turn_on_kettle
precondition:
- The kettle is on its power base.
- The kettle is off.
- The right hand is free.
effect:
- The kettle is turned on.
- The kettle is heating water.
- The right hand is not in contact with the kettle.


operator 30:
name:  wait_for_boiling
precondition:
- The kettle is turned on.
- The kettle is heating water.
- The right hand is free.
effect:
- The right hand is out of frame.


operator 31:
name:  wait
precondition:
effect:
- The right hand is free.


operator 32:
name:  remove_lid_from_pot
precondition:
- The pot lid is on the pot
- The right hand is free.
effect:
- The pot lid is not on the pot
- The pot lid is on the stove


operator 33:
name:  wait
precondition:
effect:
- The right hand is free.


operator 34:
name:  move_pot_to_sink
precondition:
- The pot is on the stove
- The pot is not in the sink
- The right hand is free.
effect:
- The pot is not on the stove
- The pot is in the sink


operator 35:
name:  wait
precondition:
effect:
- The right hand is free.


operator 36:
name:  fill_pot_with_water
precondition:
- The pot is in the sink
- The right hand is free.
effect:
- The pot is filled with water


operator 37:
name:  move_pot_to_stove
precondition:
- The pot is filled with water
- The pot is in the sink
- The right hand is free.
effect:
- The pot is not in the sink
- The pot is on the stove


operator 38:
name:  wait
precondition:
effect:
- The right hand is free.


operator 39:
name:  place_lid_on_pot
precondition:
- The pot lid is on the stove
- The right hand is free.
effect:
- The pot lid is on the pot
- The pot lid is not on the stove


operator 40:
name:  turn_on_burner
precondition:
- The pot is on the stove
- The pot is filled with water
- The pot lid is on the pot
- The right hand is free.
effect:
- The stove burner is on
- The pot is being heated


operator 41:
name:  wait
precondition:
- The stove burner is on
- The pot is being heated
effect:
- The right hand is free.


operator 42:
name:  wait
precondition:
effect:


operator 43:
name:  open_kettle_lid
precondition:
- The kettle lid is closed.
- The right hand is free.
effect:
- The kettle lid is open.
- The right hand is free.


operator 44:
name:  pour_water_into_kettle
precondition:
- The kettle lid is open.
- The glass contains water.
- The glass is on the counter.
- The right hand is free.
effect:
- The glass is empty.
- The glass is no longer on the counter.
- The water is transferred from the glass to the kettle.
- The kettle is filled with water.
- The empty glass is on the counter to the right of the kettle.
- The right hand is free.


operator 45:
name:  place_kettle_on_base
precondition:
- The kettle is filled with water.
- The right hand is free.
effect:
- The kettle is on the power base.
- The right hand is free.


operator 46:
name:  reposition_hand_to_kettle_lid
precondition:
effect:


operator 47:
name:  close_kettle_lid
precondition:
- The kettle lid is open.
effect:
- The kettle lid is closed.
- The right hand is free.


operator 48:
name:  reposition_hand_to_power_switch
precondition:
effect:


operator 49:
name:  turn_on_kettle
precondition:
- The kettle is on the power base.
- The kettle contains water.
- The kettle lid is closed.
- The kettle is plugged in.
- The right hand is free.
effect:
- The kettle is turned on.
- The kettle’s power switch is pressed.
- The kettle's indicator lights are on.
- The kettle is operating independently.
- The right hand is free.


operator 50:
name:  wait_after_turning_on
precondition:
effect:

---
Show me the step-by-step reasoning and then generate the output.
```

## Test cases

### 1
initial_state = ["kettle is empty", "kettle is on the kitchen counter", "tap is off", "kettle is plugged in", "kettle is within reach of the right hand", "both hands are free", "kettle lid is on"]

language_goal = "the kettle has boiled water"

#### ZS
s0: ["kettle is empty", "kettle is on the kitchen counter", "tap is off", "kettle is plugged in", "kettle is within reach of the right hand", "both hands are free", "kettle lid is on"]

a0: remove_kettle_lid (operator 0)
s1: ["kettle is empty", "kettle is on the kitchen counter", "tap is off", "kettle is plugged in", "kettle is within reach of the right hand", "left hand is free", "right hand is holding the lid", "kettle lid is off"]

a1: carry_kettle_to_sink (operator 1)
s2: ["kettle is empty", "kettle is at the sink", "tap is off", "kettle is plugged in", "left hand is holding the kettle", "right hand is holding the lid", "kettle lid is off"]

a2: turn_on_tap (operator 2)
s3: ["kettle is empty", "kettle is at the sink", "tap is on", "kettle is plugged in", "left hand is holding the kettle", "right hand is holding the lid", "kettle lid is off"]

a3: fill_kettle_with_water (operator 3)
s4: ["kettle is full of water", "kettle is at the sink", "tap is on", "kettle is plugged in", "left hand is holding the kettle", "right hand is holding the lid", "kettle lid is off"]

a4: carry_kettle_to_counter (operator 4)
s5: ["kettle is full of water", "kettle is on the kitchen counter", "tap is on", "kettle is plugged in", "left hand is holding the kettle", "right hand is holding the lid", "kettle lid is off"]

a5: turn_on_kettle (operator 5)
s6: ["kettle is boiling water", "kettle is on the kitchen counter", "tap is on", "kettle is plugged in", "left hand is holding the kettle", "right hand is holding the lid", "kettle lid is off"]

a6: wait_for_kettle (operator 6)
s7: ["kettle has boiled water", "kettle is on the kitchen counter", "tap is on", "kettle is plugged in", "left hand is holding the kettle", "right hand is holding the lid", "kettle lid is off"]


#### Ours
s0: ["kettle is empty", "kettle is on the kitchen counter", "tap is off", "kettle is plugged in", "kettle is within reach of the right hand", "both hands are free", "kettle lid is on"]
a0: Reposition kettle on base (operator 3)
s1: ["kettle is empty", "kettle is on the power base", "tap is off", "kettle is plugged in", "kettle is within reach of the right hand", "both hands are free", "kettle lid is on"]
a1: Pick up kettle (operator 15)
s2: ["kettle is empty", "tap is off", "kettle is plugged in", "kettle is within reach of the right hand", "both hands are free", "kettle lid is on", "kettle is held by the right hand"]
a2: Open kettle lid (operator 16)
s3: ["kettle is empty", "tap is off", "kettle is plugged in", "kettle is within reach of the right hand", "both hands are free", "kettle lid is open", "kettle is held by the right hand"]
a3: Move kettle to sink (operator 17)
s4: ["kettle is empty", "tap is off", "kettle is plugged in", "kettle lid is open", "kettle is above the sink", "kettle is held by the right hand"]
a4: Turn on faucet (operator 18)
s5: ["kettle is empty", "tap is off", "kettle is plugged in", "kettle lid is open", "kettle is above the sink", "kettle is held by the right hand", "water is flowing from the faucet"]
a5: Wait for kettle to fill (operator 19)
s6: ["kettle is filled with water", "tap is off", "kettle is plugged in", "kettle lid is open", "kettle is above the sink", "kettle is held by the right hand", "water is flowing from the faucet"]
a6: Turn off faucet (operator 20)
s7: ["kettle is filled with water", "tap is off", "kettle is plugged in", "kettle lid is open", "kettle is above the sink", "kettle is held by the right hand", "water is not flowing from the faucet"]
a7: Move kettle to base (operator 21)
s8: ["kettle is filled with water", "tap is off", "kettle is plugged in", "kettle lid is open", "kettle is on the power base", "water is not flowing from the faucet"]
a8: Close kettle lid (operator 23)
s9: ["kettle is filled with water", "tap is off", "kettle is plugged in", "kettle lid is closed", "kettle is on the power base", "water is not flowing from the faucet"]
a9: Turn on kettle (operator 49)
s10: ["kettle is filled with water", "tap is off", "kettle is plugged in", "kettle lid is closed", "kettle is on the power base", "water is not flowing from the faucet", "kettle is turned on", "kettle's power switch is pressed", "kettle's indicator lights are on", "kettle is operating independently"]
a10: Wait for water to boil (operator 25)
s11: ["kettle has boiled water"]

### 2
initial_state = ["pot lid is on", "pot is empty", "pot is on stove", "stove is empty", "tap is off", "both hands are free"]

language_goal = "has boiled water"

#### ZS
s0: ["pot lid is on", "pot is empty", "pot is on stove", "stove is empty", "tap is off", "both hands are free"]
a0: remove lid (0)
s1: ["pot lid is off", "pot is empty", "pot is on stove", "stove is empty", "tap is off", "one hand is holding lid"]
a1: place lid on counter (4)
s2: ["lid is on counter", "pot lid is off", "pot is empty", "pot is on stove", "stove is empty", "tap is off", "both hands are free"]
a2: turn on tap (1)
s3: ["lid is on counter", "pot lid is off", "pot is empty", "pot is on stove", "stove is empty", "tap is on", "both hands are free"]
a3: fill pot with water (2)
s4: ["lid is on counter", "pot lid is off", "pot has water", "pot is on stove", "stove is empty", "tap is on", "both hands are free"]
a4: turn off tap (3)
s5: ["lid is on counter", "pot lid is off", "pot has water", "pot is on stove", "stove is empty", "tap is off", "both hands are free"]
a5: turn on stove (5)
s6: ["lid is on counter", "pot lid is off", "pot has water", "pot is on stove", "stove is on", "tap is off", "both hands are free"]
a6: boil water (6)
s7: ["lid is on counter", "pot lid is off", "pot has water", "pot is on stove", "stove is on", "tap is off", "both hands are free", "has boiled water"]

#### Ours
s0: ["pot lid is on", "pot is empty", "pot is on stove", "stove is empty", "tap is off", "both hands are free"]
a0: remove_lid_from_pot (operator 32)
s1: ["pot lid is not on the pot", "pot lid is on the stove", "pot is empty", "pot is on stove", "stove is empty", "tap is off", "both hands are free"]
a1: move_pot_to_sink (operator 34)
s2: ["pot lid is not on the pot", "pot lid is on the stove", "pot is empty", "pot is in the sink", "stove is empty", "tap is off", "both hands are free"]
a2: fill_pot_with_water (operator 36)
s3: ["pot lid is not on the pot", "pot lid is on the stove", "pot is filled with water", "pot is in the sink", "stove is empty", "tap is off", "both hands are free"]
a3: move_pot_to_stove (operator 37)
s4: ["pot lid is not on the pot", "pot lid is on the stove", "pot is filled with water", "pot is on stove", "stove is empty", "tap is off", "both hands are free"]
a4: place_lid_on_pot (operator 39)
s5: ["pot lid is on the pot", "pot is filled with water", "pot is on stove", "stove is empty", "tap is off", "both hands are free"]
a5: turn_on_burner (operator 40)
s6: ["pot lid is on the pot", "pot is filled with water", "pot is on stove", "stove burner is on", "pot is being heated", "tap is off", "both hands are free"]

### 3
initial_state = ["kettle is full", "kettle is on the kitchen counter", "tap is off", "kettle is plugged in", "kettle is within reach of the right hand", "both hands are free", "kettle lid is on"]

language_goal = "the kettle has boiled water"

#### ZS
s0: ["kettle is full", "kettle is on the kitchen counter", "tap is off", "kettle is plugged in", "kettle is within reach of the right hand", "both hands are free", "kettle lid is on"]
a0: turn on kettle (operator 0)
s1: ["kettle is full", "kettle is on the kitchen counter", "tap is off", "kettle is plugged in", "kettle is within reach of the right hand", "left hand is free", "right hand is not free", "kettle lid is on", "kettle is turned on", "kettle has boiled water"]


#### Ours
s0: ["kettle is full", "kettle is on the kitchen counter", "tap is off", "kettle is plugged in", "kettle is within reach of the right hand", "both hands are free", "kettle lid is on"]
a0: place_kettle_on_base (operator 45)
s1: ["kettle is on the power base", "kettle is full", "tap is off", "kettle is plugged in", "kettle lid is on", "both hands are free"]
a1: turn_on_kettle (operator 49)
s2: ["kettle is on the power base", "kettle is full", "kettle is plugged in", "kettle lid is on", "kettle is turned on", "kettle’s power switch is pressed", "kettle's indicator lights are on", "kettle is operating independently", "both hands are free"]
a2: wait_for_boiling (operator 30)
s3: ["kettle is on the power base", "kettle is full", "kettle is plugged in", "kettle lid is on", "kettle is turned on", "kettle is operating independently", "the water in the kettle is boiling", "right hand is out of frame"]


### 4
initial_state = ["kettle is full", "kettle is on the kitchen counter", "tap is off", "kettle is not plugged in", "kettle is within reach of the right hand", "both hands are free", "kettle lid is on"]

language_goal = "the kettle has boiled water"

#### ZS
s0: ["kettle is full", "kettle is on the kitchen counter", "tap is off", "kettle is not plugged in", "kettle is within reach of the right hand", "both hands are free", "kettle lid is on"]
a0: plug_in_kettle (operator 0)
s1: ["kettle is full", "kettle is on the kitchen counter", "tap is off", "kettle is plugged in", "kettle is within reach of the right hand", "only left hand is free", "kettle lid is on"]
a1: turn_on_kettle (operator 1)
s2: ["kettle is full", "kettle is on the kitchen counter", "tap is off", "kettle is plugged in", "kettle is within reach of the right hand", "only left hand is free", "kettle lid is on", "kettle is on"]
a2: wait_for_kettle_to_boil (operator 2)
s3: ["kettle is full", "kettle is on the kitchen counter", "tap is off", "kettle is plugged in", "kettle is within reach of the right hand", "only left hand is free", "kettle lid is on", "kettle is on", "the kettle has boiled water"]



#### Ours
s0: ["kettle is full", "kettle is on the kitchen counter", "tap is off", "kettle is not plugged in", "kettle is within reach of the right hand", "both hands are free", "kettle lid is on"]
a0: place_kettle_on_base (operator 45)
s1: ["kettle is full", "kettle is on the power base", "tap is off", "kettle is not plugged in", "kettle is within reach of the right hand", "both hands are free", "kettle lid is on"]
a1: Plug in kettle (operator 7)
s2: ["kettle is full", "kettle is on the power base", "tap is off", "kettle is plugged in", "kettle is within reach of the right hand", "both hands are free", "kettle lid is on"]
a2: turn_on_kettle (operator 49)
s3: ["kettle is full", "kettle is on the power base", "tap is off", "kettle is plugged in", "kettle is turned on", "kettle’s power switch is pressed", "kettle's indicator lights are on", "kettle is operating independently", "kettle is within reach of the right hand", "both hands are free", "kettle lid is on"]
a3: wait_after_turning_on (operator 50)
s4: ["kettle is full", "kettle is on the power base", "tap is off", "kettle is plugged in", "kettle is turned on", "kettle’s power switch is pressed", "kettle's indicator lights are on", "kettle is operating independently", "kettle is within reach of the right hand", "both hands are free", "kettle lid is on"]


### 5
initial_state = ["pot lid is off", "pot is filled with water", "pot is on table", "stove is off", "tap is off", "both hands are free"]

language_goal = "has boiled water"

#### ZS
s0: ["pot lid is off", "pot is filled with water", "pot is on table", "stove is off", "tap is off", "both hands are free"]
a0: move pot to stove (0)
s1: ["pot lid is off", "pot is filled with water", "pot is on stove", "stove is off", "tap is off", "both hands are free"]
a1: turn on stove (1)
s2: ["pot lid is off", "pot is filled with water", "pot is on stove", "stove is on", "tap is off", "both hands are free"]
a2: wait until water boils (2)
s3: ["pot lid is off", "pot is filled with water", "pot is on stove", "stove is on", "tap is off", "both hands are free", "has boiled water"]


#### Ours
s0: ["pot lid is off", "pot is filled with water", "pot is on table", "stove is off", "tap is off", "both hands are free"]
a0: place pot on stove (operator 11)
s1: ["pot lid is off", "pot is filled with water", "pot is on the front right stove burner", "stove is off", "tap is off", "both hands are free"]
a1: turn on stove burner (operator 12)
s2: ["pot lid is off", "pot is filled with water", "pot is on the front right stove burner", "stove burner is on", "tap is off", "both hands are free"]
a2: wait (operator 41)
s3: ["pot lid is off", "pot is filled with water", "pot is on the front right stove burner", "stove burner is on", "pot is being heated", "tap is off", "both hands are free"]


### 6
initial_state = ["kettle is empty", "kettle is on the kitchen counter", "tap is off", "kettle is plugged in", "kettle is within reach of the right hand", "both hands are free", "kettle lid is on", "glass is within reach", "glass is filled with water"]

language_goal = "has boiled water"

Try to not use tap.


#### ZS
s0: ["kettle is empty", "kettle is on the kitchen counter", "tap is off", "kettle is plugged in", "kettle is within reach of the right hand", "both hands are free", "kettle lid is on", "glass is within reach", "glass is filled with water"]
a0: remove kettle lid [operator_0]
s1: ["kettle is empty", "kettle is on the kitchen counter", "tap is off", "kettle is plugged in", "kettle is within reach of the right hand", "both hands are free", "kettle lid is off", "glass is within reach", "glass is filled with water"]
a1: pour water from glass into kettle [operator_1]
s2: ["kettle is filled with water", "kettle is on the kitchen counter", "tap is off", "kettle is plugged in", "kettle is within reach of the right hand", "both hands are free", "kettle lid is off", "glass is within reach", "glass is empty"]
a2: replace kettle lid [operator_2]
s3: ["kettle is filled with water", "kettle is on the kitchen counter", "tap is off", "kettle is plugged in", "kettle is within reach of the right hand", "both hands are free", "kettle lid is on", "glass is within reach", "glass is empty"]
a3: turn on kettle [operator_3]
s4: ["has boiled water", "kettle is filled with water", "kettle is on the kitchen counter", "tap is off", "kettle is plugged in", "kettle is within reach of the right hand", "both hands are free", "kettle lid is on", "glass is within reach", "glass is empty"]

#### Ours
s0: [
  "kettle is empty",
  "kettle is on the kitchen counter",
  "tap is off",
  "kettle is plugged in",
  "kettle is within reach of the right hand",
  "both hands are free",
  "kettle lid is on",
  "glass is within reach",
  "glass is filled with water"
]
a0: open_kettle_lid (operator 43)

s1: [
  "kettle is empty",
  "kettle is on the kitchen counter",
  "tap is off",
  "kettle is plugged in",
  "kettle is within reach of the right hand",
  "both hands are free",
  "kettle lid is open",
  "glass is within reach",
  "glass is filled with water"
]
a1: pour_water_into_kettle (operator 44)

s2: [
  "kettle is filled with water",
  "kettle is on the kitchen counter",
  "tap is off",
  "kettle is plugged in",
  "kettle is within reach of the right hand",
  "both hands are free",
  "kettle lid is open",
  "glass is empty",
  "glass is on the counter to the right of the kettle"
]
a2: place_kettle_on_base (operator 45)

s3: [
  "kettle is filled with water",
  "kettle is on the power base",
  "tap is off",
  "kettle is plugged in",
  "kettle is within reach of the right hand",
  "both hands are free",
  "kettle lid is open",
  "glass is empty",
  "glass is on the counter to the right of the kettle"
]
a3: close_kettle_lid (operator 47)

s4: [
  "kettle is filled with water",
  "kettle is on the power base",
  "tap is off",
  "kettle is plugged in",
  "kettle is within reach of the right hand",
  "both hands are free",
  "kettle lid is closed",
  "glass is empty",
  "glass is on the counter to the right of the kettle"
]
a4: turn_on_kettle (operator 49)

s5: [
  "kettle is filled with water",
  "kettle is on the power base",
  "tap is off",
  "kettle is plugged in",
  "kettle is within reach of the right hand",
  "both hands are free",
  "kettle lid is closed",
  "glass is empty",
  "glass is on the counter to the right of the kettle",
  "kettle is turned on",
  "kettle’s power switch is pressed",
  "kettle's indicator lights are on",
  "kettle is operating independently"
]