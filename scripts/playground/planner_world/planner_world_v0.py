from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Tuple, Union
from dataclasses import dataclass
import numpy as np
import copy

@dataclass
class Observation:
    """Low-level observation at time t"""
    data: Dict[str, Any]
    timestamp: float
    metadata: Optional[Dict[str, Any]] = None

    def __str__(self):
        data_keys = "[" + ", ".join(list(self.data.keys())) + "]"
        return f"Observation(keys={data_keys}, timestamp={self.timestamp})"

@dataclass
class LowLevelAction:
    """Low-level robot action u_t"""
    action: Dict[str, Any]
    timestamp: float
    metadata: Optional[Dict[str, Any]] = None

    def __str__(self):
        action_keys = "[" + ", ".join(list(self.action.keys())) + "]"
        return f"LowLevelAction(keys={action_keys}, timestamp={self.timestamp})"

@dataclass
class HighLevelObservation:
    """High-level observation o^i that groups low-level observations"""
    data: Dict[str, Any]
    timestamp: float
    step_index: int
    metadata: Optional[Dict[str, Any]] = None

    def __str__(self):
        return f"HighLevelObservation(data={self.data}, timestamp={self.timestamp}, step_index={self.step_index})"

@dataclass
class HighLevelAction:
    """
    High-level action a^i (language-based)
    The high-level action is a dictionary of the form:
    {
        "action": "action_name",
        "precondition": ["...", "..."],
        "effect": ["...", "..."],
    }
    """
    action: Dict[str, Any]
    timestamp_start: float
    step_index: int
    timestamp_end: Optional[float] = None
    metadata: Optional[Dict[str, Any]] = None

    # pointers to the low-level observations and actions that happen during this high-level action
    observations_low: Optional[List[Observation]] = None
    actions_low: Optional[List[LowLevelAction]] = None

    def __str__(self):
        return f"HighLevelAction(action={self.action}, step_index={self.step_index}, timestamp_start={self.timestamp_start}, timestamp_end={self.timestamp_end})"

class HistoryBuffer:
    """Manages the history of high-level and low-level observation and action"""
    
    def __init__(self, config: Dict[str, Any]):

        self.config = config

        self.observation_low_history_length = config.get("observation_low_history_length", 1)
        self.observation_high_history_length = config.get("observation_high_history_length", 1)
        self.action_low_history_length = config.get("action_low_history_length", 1)
        self.action_high_history_length = config.get("action_high_history_length", 1)

        self.observations_low: List[Observation] = []
        self.observations_high: List[HighLevelObservation] = []
        self.actions_low: List[LowLevelAction] = []
        self.actions_high: List[HighLevelAction] = []
    
    def create_and_add_observation_low(self, data: Dict[str, Any], timestamp: float, metadata: Optional[Dict[str, Any]] = None):
        """Add a low-level observation from an image"""
        self.observations_low.append(Observation(data=data, timestamp=timestamp, metadata=metadata))

    def create_and_add_action_low(self, action: Dict[str, Any], timestamp: float, metadata: Optional[Dict[str, Any]] = None):
        """Add a low-level action from a control"""
        self.actions_low.append(LowLevelAction(action=action, timestamp=timestamp, metadata=metadata))

    def create_and_add_observation_high(self, data: Dict[str, Any], timestamp: float, metadata: Optional[Dict[str, Any]] = None):

        step_index = 0 if len(self.observations_high) == 0 else self.observations_high[-1].step_index + 1

        self.observations_high.append(HighLevelObservation(data=data, timestamp=timestamp, step_index=step_index, metadata=metadata))

    def create_and_add_action_high(self, action: Dict[str, Any], timestamp_start: float, timestamp_end: Optional[float] = None, metadata: Optional[Dict[str, Any]] = None):
        """
        timestamp_end is optional. If it is not provided, the timestamp_end of the high-level action is set to the start time of the next high-level action when it's created.
        """

        if len(self.actions_high) == 0:
            step_index = 0
        else:
            step_index = self.actions_high[-1].step_index + 1
            # update the timestamp_end of the last high-level action if it is not set
            if self.actions_high[-1].timestamp_end is None:   
                self.actions_high[-1].timestamp_end = timestamp_start
            self.update_action_high_pointers(self.actions_high[-1])

        self.actions_high.append(HighLevelAction(action=action, timestamp_start=timestamp_start, step_index=step_index, metadata=metadata))

        if timestamp_end is not None:
            self.actions_high[-1].timestamp_end = timestamp_end

    def update_action_high_pointers(self, action_high: HighLevelAction):
        """Initialize the pointers to the low-level observations and actions that happen during this high-level action"""

        if action_high.observations_low is not None:
            raise ValueError("High-level action already has pointers to low-level observations")

        if action_high.actions_low is not None:
            raise ValueError("High-level action already has pointers to low-level actions")
        
        action_high.observations_low = []
        action_high.actions_low = []

        for observation_low in self.observations_low:
            if observation_low.timestamp >= action_high.timestamp_start and observation_low.timestamp <= action_high.timestamp_end:
                action_high.observations_low.append(observation_low)
        
        for action_low in self.actions_low:
            if action_low.timestamp >= action_high.timestamp_start and action_low.timestamp <= action_high.timestamp_end:
                action_high.actions_low.append(action_low)

    def get_observation_history(self):

        observation_low_history = self.observations_low[-self.observation_low_history_length:]
        observation_high_history = self.observations_high[-self.observation_high_history_length:]
        action_low_history = self.actions_low[-self.action_low_history_length:]
        action_high_history = self.actions_high[-self.action_high_history_length:]

        for action_high in action_high_history[:-1]:
            assert action_high.timestamp_end is not None, f"Action high {action_high} has no timestamp_end"
            assert action_high.observations_low is not None, f"Action high {action_high} has no observations_low"
            assert action_high.actions_low is not None, f"Action high {action_high} has no actions_low"

        if len(action_high_history) > 0:
            last_action_high = action_high_history[-1]
            if last_action_high.timestamp_end is None:
                last_action_high_temporary = copy.deepcopy(last_action_high)
                last_action_high_temporary.timestamp_end = 1e10 # really large number
                self.update_action_high_pointers(last_action_high_temporary)
                last_action_high_temporary.timestamp_end = None
                action_high_history[-1] = last_action_high_temporary
            else:
                self.update_action_high_pointers(last_action_high)

        observation_history = {
            "obs_low": observation_low_history,
            "obs_high": observation_high_history,
            "action_low": action_low_history,
            "action_high": action_high_history
        }

        return observation_history


class Environment(ABC):
    """Abstract environment interface"""
    
    @abstractmethod
    def execute_low_level_action(self, action: LowLevelAction) -> Observation:
        """Execute a low-level action and return new observation"""
        pass
    
    @abstractmethod
    def get_current_observation(self) -> Observation:
        """Get current observation without taking action"""
        pass
    
    @abstractmethod
    def reset(self) -> Optional[Observation]:
        """Reset environment and return initial observation"""
        pass

class BasePolicy(ABC):
    """Converts high-level language actions to low-level robot actions"""
    
    @abstractmethod
    def get_next_low_level_action(self, 
                                 high_level_action: HighLevelAction,
                                 current_obs: Observation) -> Optional[LowLevelAction]:
        """
        Get the next low-level action for the current high-level action
        
        Returns:
            Next low-level action, or None if high-level action is complete
        """
        pass
    
    def reset_action(self):
        """Reset executor state for new high-level action"""
        pass

# class BasePlanner(ABC):
#     """Base planner focused on planning decisions"""
    
#     def __init__(self, config: Dict[str, Any]):
#         self.config = config
        
#         # Observation management
#         self.observation_history_length = config.get("observation_history_length", 1)
#         buffer_size = max(1000, self.observation_history_length * 10)
#         self.obs_buffer = ObservationBuffer(max_size=buffer_size)
        
#         # Planning state
#         self.high_level_step = 0
#         self.language_goal: Optional[str] = None
#         self.current_high_level_action: Optional[HighLevelAction] = None
        
#         # Planner-specific internal state
#         self.internal_state: Any = None
    
#     def reset(self, language_goal: str):
#         """Reset planner with new language goal"""
#         self.language_goal = language_goal
#         self.high_level_step = 0
#         self.current_high_level_action = None
#         self.internal_state = None
        
#         # Reset observation buffer
#         self.obs_buffer = ObservationBuffer(max_size=self.obs_buffer.max_size)
    
#     def add_observation(self, obs: Observation):
#         """Add a new observation to the planner's buffer"""
#         self.obs_buffer.add_observation(obs)
    
#     def update_high_level_observation(self, metadata: Optional[Dict[str, Any]] = None) -> HighLevelObservation:
#         """
#         Create a new high-level observation from all new low-level observations
#         since the last high-level observation. This groups recent low-level 
#         observations into a single high-level observation o^i.
        
#         Args:
#             metadata: Optional metadata to attach to the high-level observation
            
#         Returns:
#             The newly created high-level observation
#         """
#         high_obs = self.obs_buffer.create_high_level_observation(
#             step_index=self.high_level_step,
#             metadata=metadata
#         )
#         return high_obs
    
#     def get_low_level_observations_for_high_level(self, high_obs: HighLevelObservation) -> List[Observation]:
#         """Get the low-level observations that make up a high-level observation"""
#         return self.obs_buffer.get_observations_for_high_level(high_obs)
    
#     def get_pending_low_level_observations(self) -> List[Observation]:
#         """Get low-level observations that haven't been grouped into a high-level observation yet"""
#         return self.obs_buffer.get_observations_since_last_high_level()
    
#     @abstractmethod
#     def should_plan_new_action(self) -> bool:
#         """Decide if a new high-level action should be planned"""
#         pass
    
#     @abstractmethod
#     def plan_new_high_level_action(self) -> Optional[HighLevelAction]:
#         """Plan a new high-level action and return it"""
#         pass
    
#     def get_current_high_level_action(self) -> Optional[HighLevelAction]:
#         """Get the current high-level action"""
#         return self.current_high_level_action
    
#     def set_current_high_level_action(self, action: HighLevelAction):
#         """Set the current high-level action (called by execution system)"""
#         self.current_high_level_action = action
#         self.current_high_level_action.step_index = self.high_level_step
#         self.high_level_step += 1
    
#     def is_goal_achieved(self) -> bool:
#         """Check if the language goal has been achieved"""
#         # Default implementation - subclasses can override
#         return False
    
#     def get_current_state(self) -> Dict[str, Any]:
#         """Get current planner state for debugging"""
#         return {
#             "high_level_step": self.high_level_step,
#             "language_goal": self.language_goal,
#             "current_high_level_action": self.current_high_level_action,
#             "observation_buffer_size": len(self.obs_buffer.observations),
#             "high_level_observations_count": len(self.obs_buffer.high_level_observations),
#             "pending_low_level_observations": len(self.get_pending_low_level_observations()),
#             "internal_state": self.internal_state
#         }


# class SimulationEnvironment(Environment):
#     """Simple simulation environment for testing"""
    
#     def __init__(self):
#         self.step_count = 0
    
#     def execute_low_level_action(self, action: LowLevelAction) -> Observation:
#         self.step_count += 1
        
#         # Generate dummy observation
#         dummy_image = np.random.randint(0, 255, (64, 64, 3), dtype=np.uint8)
#         return Observation(
#             image=dummy_image,
#             timestamp=action.timestamp + 0.1
#         )
    
#     def get_current_observation(self) -> Observation:
#         import time
#         dummy_image = np.random.randint(0, 255, (64, 64, 3), dtype=np.uint8)
#         return Observation(
#             image=dummy_image,
#             timestamp=time.time()
#         )
    
#     def reset(self) -> Observation:
#         self.step_count = 0
#         return self.get_current_observation()


# class VideoEnvironment_0728(Environment):

#     def __init__(self, observations_low: List[Observation], observations_high: List[HighLevelObservation], actions_high: List[HighLevelAction], language_goal: str):

#         self.observations_low = observations_low
#         self.observations_high = observations_high
#         self.actions_high = actions_high
#         self.language_goal = language_goal
        
#         self.current_step_idx = 0
#         self.current_frame_idx = 0

#         print(f"Loaded {len(self.observations_low)} frames")
#         print(f"Loaded {len(self.observations_high)} high-level observations")
#         print(f"Loaded {len(self.actions_high)} high-level actions")
#         print(f"the start index and end index of the last high-level observation: {self.observations_high[-1].start_index} and {self.observations_high[-1].end_index}")

#         # edge case: sometimes the last high-level action ends before the last frame
#         if len(self.observations_low) > self.observations_high[-1].end_index:
#             # add a dummy high-level observation and action
#             self.observations_high.append(HighLevelObservation(start_index=self.observations_high[-1].end_index, end_index=len(self.observations_low), step_index=len(self.observations_high)))
#             self.actions_high.append(HighLevelAction(action="finishing up", step_index=len(self.observations_high)))

#     def execute_low_level_action(self, action: Optional[LowLevelAction] = None) -> Observation:
#         """Execute a low-level action and return new observation"""
#         self.current_frame_idx += 1

#         if self.current_frame_idx >= len(self.observations_low):
#             return None
        
#         if self.current_frame_idx > self.observations_high[self.current_step_idx].end_index:
#             self.current_step_idx += 1
        
#         obs_low = self.observations_low[self.current_frame_idx]
#         return obs_low
    
#     def get_current_observation(self) -> Observation:
#         """Get current observation without taking action"""
#         obs_low = self.observations_low[self.current_frame_idx]
#         return obs_low
    
#     def reset(self) -> Observation:
#         """Reset environment and return initial observation"""
#         self.current_step_idx = 0
#         self.current_frame_idx = 0
#         obs_low = self.observations_low[0]
#         return obs_low

#     def execute_high_level_action(self, action: Optional[HighLevelAction] = None) -> Observation:
#         # we don't execute anything, simply step the observation
#         self.current_step_idx += 1
#         self.current_frame_idx = self.observations_high[self.current_step_idx].start_index
        
#         if self.current_step_idx >= len(self.observations_high):
#             return None
        
#         obs_high = self.observations_high[self.current_step_idx]
#         obs_low_idx = obs_high.start_index
#         obs_low = self.observations_low[obs_low_idx]
#         return obs_low
    
#     def get_current_gt_plan(self) -> List[HighLevelAction]:
#         return self.actions_high[self.current_step_idx:]


class VideoEnvironment(Environment):

    def __init__(self, observations_low: List[Observation], actions_high: List[HighLevelAction], language_goal: str, video_name: Optional[str] = None):

        self.observations_low = observations_low
        self.actions_high = actions_high
        self.language_goal = language_goal

        self.video_name = video_name

        self.current_obs_idx = 0
        self.current_step_idx = 0

        print(f"Loaded {len(self.observations_low)} frames")
        print(f"Loaded {len(self.actions_high)} high-level actions")
        print(f"the start and end timestamp of the last high-level action: {self.actions_high[-1].timestamp_start} and {self.actions_high[-1].timestamp_end}")

        self.action_high_start_obs_idx = self.compute_action_high_start_obs_idx()
        print(f"The observation indices that correspond to the start of each high-level action: {self.action_high_start_obs_idx}")

    def compute_action_high_start_obs_idx(self):
        action_high_start_obs_idx = []
        start_step_idx = 0
        for oi, obs in enumerate(self.observations_low):
            if obs.timestamp >= self.actions_high[start_step_idx].timestamp_start:
                start_step_idx += 1
                action_high_start_obs_idx.append(oi)
                if start_step_idx >= len(self.actions_high):
                    break
        return action_high_start_obs_idx


    def execute_low_level_action(self, action: Optional[LowLevelAction] = None) -> Observation:
        """Execute a low-level action and return new observation"""
        self.current_obs_idx += 1

        if self.current_obs_idx >= len(self.observations_low):
            return None

        if self.current_step_idx >= len(self.action_high_start_obs_idx):
            return None
        
        if self.observations_low[self.current_obs_idx].timestamp > self.actions_high[self.current_step_idx].timestamp_end:
            self.current_step_idx += 1
        
        obs_low = self.observations_low[self.current_obs_idx]
        return obs_low
    
    def get_current_observation(self) -> Observation:
        """Get current observation without taking action"""
        obs_low = self.observations_low[self.current_obs_idx]
        return obs_low
    
    def reset(self) -> Observation:
        """Reset environment and return initial observation"""
        self.current_obs_idx = 0
        self.current_step_idx = 0
        obs_low = self.observations_low[0]
        return obs_low

    def execute_high_level_action(self, action: Optional[HighLevelAction] = None) -> Observation:
        # we don't execute anything, simply step the observation
        self.current_step_idx += 1
        
        if self.current_step_idx >= len(self.action_high_start_obs_idx):
            return None
        
        self.current_obs_idx = self.action_high_start_obs_idx[self.current_step_idx]
        
        if self.current_obs_idx >= len(self.observations_low):
            return None
        
        obs_low = self.observations_low[self.current_obs_idx]
        return obs_low
    
    def get_current_gt_plan(self) -> List[HighLevelAction]:
        return self.actions_high[self.current_step_idx:]


# class VisionLanguageModelPlanner(BasePlanner):
    
#     def __init__(self, config: Dict[str, Any]):
#         super().__init__(config)
        
#         # VLM typically needs more observation history
#         self.observation_history_length = config.get("observation_history_length", 5)
        
#         # VLM-specific state
#         self.steps_since_last_plan = 0
#         self.replan_frequency = config.get("replan_frequency", 3)
#         self.model_name = config.get("model_name", "gemini")
    
#     def should_plan_new_action(self) -> bool:
#         """VLM replans at fixed frequency"""
#         if self.current_high_level_action is None:
#             return True
        
#         self.steps_since_last_plan += 1
#         return self.steps_since_last_plan >= self.replan_frequency
    
#     def plan_new_high_level_action(self) -> Optional[HighLevelAction]:
#         """Plan new action using VLM"""
#         # Create high-level observation from recent low-level observations
#         high_obs = self.update_high_level_observation(
#             metadata={"planner": "vlm", "model": self.model_name}
#         )
        
#         # Get the low-level observations for this high-level observation
#         low_level_obs = self.get_low_level_observations_for_high_level(high_obs)
        
#         # Also get previous high-level observations for context
#         prev_high_obs = self.obs_buffer.get_high_level_sequence(self.observation_history_length)
        
#         # Call VLM API
#         new_action = self._call_vlm_api(self.language_goal, low_level_obs, high_obs, prev_high_obs)
        
#         # Reset steps counter
#         self.steps_since_last_plan = 0
        
#         return new_action
    
#     def _call_vlm_api(self, language_goal: str, observations: List[Observation], 
#                      current_high_obs: HighLevelObservation,
#                      prev_high_obs: List[HighLevelObservation]) -> HighLevelAction:
#         """Call VLM API to generate high-level action"""
#         # Placeholder - implement actual VLM API call
#         action_text = f"VLM planned action for '{language_goal}' using {len(observations)} frames at step {current_high_obs.step_index}"
        
#         return HighLevelAction(
#             action=action_text,
#             step_index=current_high_obs.step_index
#         )


# # Concrete planner implementations
# class GPTPlanner(BasePlanner):
#     """GPT-based planner"""
    
#     def __init__(self, config: Dict[str, Any]):
#         super().__init__(config)
        
#         # GPT-specific state
#         self.action_duration = 0
#         self.max_action_duration = config.get("max_action_duration", 10)
#         self.api_key = config.get("api_key", "")
    
#     def should_plan_new_action(self) -> bool:
#         """GPT replans when current action duration exceeds threshold"""
#         if self.current_high_level_action is None:
#             return True
        
#         self.action_duration += 1
#         return self.action_duration >= self.max_action_duration
    
#     def plan_new_high_level_action(self) -> Optional[HighLevelAction]:
#         """Plan new action using GPT"""
#         # Create high-level observation from recent low-level observations
#         high_obs = self.update_high_level_observation(
#             metadata={"planner": "gpt", "action_duration": self.action_duration}
#         )
        
#         # Get the low-level observations for this high-level observation
#         low_level_obs = self.get_low_level_observations_for_high_level(high_obs)
        
#         # In real implementation, this would call GPT API
#         new_action = self._call_gpt_api(self.language_goal, low_level_obs, high_obs)
        
#         # Reset action duration
#         self.action_duration = 0
        
#         return new_action
    
#     def _call_gpt_api(self, language_goal: str, observations: List[Observation], 
#                      high_obs: HighLevelObservation) -> HighLevelAction:
#         """Call GPT API to generate high-level action"""
#         # Placeholder - implement actual GPT API call
#         action_text = f"GPT planned action for: {language_goal} (using {len(observations)} observations from step {high_obs.step_index})"
        
#         return HighLevelAction(
#             action=action_text,
#             step_index=high_obs.step_index
#         )

# class BLADEPlanner(BasePlanner):
#     """BLADE planner that combines VLM with LLM"""
    
#     def __init__(self, config: Dict[str, Any]):
#         super().__init__(config)
        
#         # BLADE-specific configuration
#         self.vlm_model = config.get("vlm_model", "gemini")
#         self.llm_model = config.get("llm_model", "gpt-4")
#         self.state_description_frequency = config.get("state_description_frequency", 5)
        
#         # Internal state
#         self.steps_since_state_update = 0
#         self.current_state_description = ""
#         self.action_plan: List[str] = []
#         self.current_plan_step = 0
    
#     def should_plan_new_action(self) -> bool:
#         """BLADE replans when current plan is exhausted or at intervals"""
#         if self.current_high_level_action is None:
#             return True
        
#         # Check if we need to update state description
#         if self.steps_since_state_update >= self.state_description_frequency:
#             self._update_state_description()
        
#         # Replan if current plan step is complete
#         return self.current_plan_step >= len(self.action_plan)
    
#     def plan_new_high_level_action(self) -> Optional[HighLevelAction]:
#         """BLADE planning: VLM for state description, LLM for action planning"""
#         if not self.action_plan or self.current_plan_step >= len(self.action_plan):
#             # Generate new action plan
#             self.action_plan = self._generate_action_plan()
#             self.current_plan_step = 0
        
#         # Create high-level observation
#         high_obs = self.update_high_level_observation(
#             metadata={"planner": "blade", "plan_step": self.current_plan_step}
#         )
        
#         # Get next action from plan
#         if self.current_plan_step < len(self.action_plan):
#             action_text = self.action_plan[self.current_plan_step]
#             new_action = HighLevelAction(
#                 action=action_text,
#                 step_index=high_obs.step_index
#             )
#             self.current_plan_step += 1
#             return new_action
        
#         return None
    
#     def _update_state_description(self):
#         """Use VLM to get current state description"""
#         # Create a high-level observation for state description
#         high_obs = self.update_high_level_observation(
#             metadata={"purpose": "state_description"}
#         )
        
#         # Get observations for state description
#         low_level_obs = self.get_low_level_observations_for_high_level(high_obs)
        
#         # Call VLM to describe current state
#         self.current_state_description = self._call_vlm_for_state(low_level_obs, high_obs)
#         self.steps_since_state_update = 0
    
#     def _generate_action_plan(self) -> List[str]:
#         """Use LLM to generate sequence of actions"""
#         # Call LLM with goal and current state description
#         return self._call_llm_for_planning(self.language_goal, self.current_state_description)
    
#     def _call_vlm_for_state(self, observations: List[Observation], 
#                            high_obs: HighLevelObservation) -> str:
#         """Call VLM to get state description"""
#         # Placeholder - implement actual VLM call
#         return f"Current state based on {len(observations)} observations at step {high_obs.step_index}"
    
#     def _call_llm_for_planning(self, goal: str, state: str) -> List[str]:
#         """Call LLM to get action sequence"""
#         # Placeholder - implement actual LLM call
#         return [
#             f"Step 1 towards {goal} from state: {state}",
#             f"Step 2 towards {goal}",
#             f"Step 3 towards {goal}"
#         ]

# # Executive system that orchestrates planner, environment, and action executor
# class ExecutionSystem:
#     """Main execution system that orchestrates planner, environment, and action executor"""
    
#     def __init__(self, 
#                  planner: BasePlanner,
#                  environment: Environment,
#                  action_executor: ActionExecutor,
#                  max_steps: int = 1000):
        
#         self.planner = planner
#         self.environment = environment
#         self.action_executor = action_executor
#         self.max_steps = max_steps
        
#         self.current_step = 0
    
#     def reset(self, language_goal: str) -> Observation:
#         """Reset the system with a new language goal"""
#         self.current_step = 0
        
#         # Reset components
#         self.planner.reset(language_goal)
#         self.action_executor.reset_action()
        
#         # Reset environment and add initial observation to planner
#         initial_obs = self.environment.reset()
#         self.planner.add_observation(initial_obs)
        
#         return initial_obs
    
#     def step(self) -> Tuple[Observation, bool]:
#         """Execute one low-level timestep"""
#         # Check if planner wants to plan a new high-level action
#         if self.planner.should_plan_new_action():
#             new_high_action = self.planner.plan_new_high_level_action()
#             if new_high_action:
#                 self.planner.set_current_high_level_action(new_high_action)
#                 self.action_executor.reset_action()
        
#         # Get next low-level action
#         low_level_action = None
#         current_high_action = self.planner.get_current_high_level_action()
#         if current_high_action:
#             current_obs = self.planner.obs_buffer.get_latest_observation()
#             low_level_action = self.action_executor.get_next_low_level_action(
#                 current_high_action, current_obs
#             )
        
#         # Execute action in environment
#         if low_level_action:
#             new_obs = self.environment.execute_low_level_action(low_level_action)
#         else:
#             new_obs = self.environment.get_current_observation()
        
#         # Add new observation to planner
#         self.planner.add_observation(new_obs)
#         self.current_step += 1
        
#         # Check termination
#         done = (self.current_step >= self.max_steps or 
#                 self.planner.is_goal_achieved())
        
#         return new_obs, done
    
#     def run_episode(self, language_goal: str) -> List[Observation]:
#         """Run complete episode"""
#         observations = [self.reset(language_goal)]
        
#         done = False
#         while not done:
#             obs, done = self.step()
#             observations.append(obs)
        
#         return observations
    
#     def get_current_state(self) -> Dict[str, Any]:
#         """Get current system state for debugging"""
#         return {
#             "execution_step": self.current_step,
#             "planner_state": self.planner.get_current_state(),
#             "current_high_level_action": self.planner.get_current_high_level_action()
#         }


# class SimpleActionExecutor(ActionExecutor):
#     """Simple action executor for testing"""
    
#     def __init__(self, config: Dict[str, Any] = None):
#         self.config = config or {}
#         self.execution_step = 0
#         self.max_execution_steps = self.config.get("max_execution_steps", 5)
    
#     def get_next_low_level_action(self, 
#                                  high_level_action: HighLevelAction,
#                                  current_obs: Observation) -> Optional[LowLevelAction]:
        
#         if self.execution_step >= self.max_execution_steps:
#             return None  # Action complete
        
#         # Simple conversion - move forward
#         action_array = np.array([0.1, 0.0, 0.0])
#         low_action = LowLevelAction(
#             action=action_array,
#             timestamp=current_obs.timestamp
#         )
        
#         self.execution_step += 1
#         return low_action
    
#     def reset_action(self):
#         self.execution_step = 0

# # Test harnesses for open-loop and closed-loop evaluation
# class PlanningEvaluator:
#     """Evaluates planning performance in different modes"""
    
#     def __init__(self, 
#                  planner: PlanningPlanner,
#                  video_env: VideoEnvironment):
#         self.planner = planner
#         self.video_env = video_env
    
#     def evaluate_open_loop(self) -> Dict[str, Any]:
#         """
#         Test 1: Open-loop planning
#         Call planner once at the beginning and compare with groundtruth
#         """
#         # Reset environment and planner
#         initial_obs = self.video_env.reset()
#         self.planner.reset(self.video_env.language_goal)
#         self.planner.add_observation(initial_obs)
        
#         # Generate full plan from initial state
#         predicted_plan = self.planner.plan_full_sequence()
        
#         # Get groundtruth plan
#         groundtruth_plan = self.video_env.get_groundtruth_plan_at_step(0)
        
#         # Evaluate
#         results = self._evaluate_plans(predicted_plan, groundtruth_plan, "open_loop")
        
#         return results
    
#     def evaluate_closed_loop(self) -> Dict[str, Any]:
#         """
#         Test 2: Closed-loop planning
#         Call planner at each groundtruth high-level observation point
#         """
#         # Reset environment and planner
#         self.video_env.reset()
#         self.planner.reset(self.video_env.language_goal)
        
#         # Get groundtruth high-level observations
#         gt_high_obs = self.video_env.get_groundtruth_high_level_observations()
        
#         all_predictions = []
#         all_groundtruths = []
#         step_results = []
        
#         for i, gt_high_ob in enumerate(gt_high_obs):
#             # Jump to the observation point for this high-level action
#             self.video_env.jump_to_observation(gt_high_ob.start_index)
#             current_obs = self.video_env.get_current_observation()
            
#             # Add observations to planner (simulate the observations up to this point)
#             self._add_observations_up_to_step(gt_high_ob.start_index)
            
#             # Generate plan from current state
#             predicted_plan = self.planner.plan_from_current_state()
            
#             # Get remaining groundtruth plan
#             groundtruth_plan = self.video_env.get_groundtruth_plan_at_step(gt_high_ob.start_index)
            
#             # Evaluate this step
#             step_result = self._evaluate_plans(
#                 predicted_plan, 
#                 groundtruth_plan, 
#                 f"closed_loop_step_{i}"
#             )
#             step_result["step_index"] = i
#             step_result["observation_index"] = gt_high_ob.start_index
            
#             step_results.append(step_result)
#             all_predictions.extend(predicted_plan)
#             all_groundtruths.extend(groundtruth_plan)
        
#         # Overall closed-loop evaluation
#         overall_results = self._evaluate_plans(
#             all_predictions, 
#             all_groundtruths, 
#             "closed_loop_overall"
#         )
#         overall_results["step_results"] = step_results
        
#         return overall_results
    
#     def _add_observations_up_to_step(self, step: int):
#         """Add video observations up to specified step to planner"""
#         # Clear planner observations and add up to current step
#         self.planner.obs_buffer = ObservationBuffer(max_size=self.planner.obs_buffer.max_size)
        
#         for i in range(min(step + 1, len(self.video_env.video_observations))):
#             self.planner.add_observation(self.video_env.video_observations[i])
    
#     def _evaluate_plans(self, predicted: List[HighLevelAction], 
#                        groundtruth: List[HighLevelAction], 
#                        test_type: str) -> Dict[str, Any]:
#         """Compare predicted and groundtruth action sequences"""
        
#         # Basic metrics
#         pred_length = len(predicted)
#         gt_length = len(groundtruth)
        
#         # Action similarity (exact match)
#         exact_matches = 0
#         min_length = min(pred_length, gt_length)
        
#         for i in range(min_length):
#             if predicted[i].action == groundtruth[i].action:
#                 exact_matches += 1
        
#         # Calculate metrics
#         exact_accuracy = exact_matches / max(min_length, 1)
#         length_ratio = pred_length / max(gt_length, 1)
        
#         # Semantic similarity (placeholder - could implement actual similarity)
#         semantic_similarity = self._calculate_semantic_similarity(predicted, groundtruth)
        
#         results = {
#             "test_type": test_type,
#             "predicted_length": pred_length,
#             "groundtruth_length": gt_length,
#             "exact_matches": exact_matches,
#             "exact_accuracy": exact_accuracy,
#             "length_ratio": length_ratio,
#             "semantic_similarity": semantic_similarity,
#             "predicted_actions": [a.action for a in predicted],
#             "groundtruth_actions": [a.action for a in groundtruth]
#         }
        
#         return results
    
#     def _calculate_semantic_similarity(self, predicted: List[HighLevelAction], 
#                                      groundtruth: List[HighLevelAction]) -> float:
#         """Calculate semantic similarity between action sequences"""
#         # Placeholder - implement actual semantic similarity
#         # Could use embeddings, edit distance, etc.
        
#         if not predicted or not groundtruth:
#             return 0.0
        
#         # Simple word overlap as placeholder
#         pred_words = set()
#         gt_words = set()
        
#         for action in predicted:
#             pred_words.update(action.action.lower().split())
        
#         for action in groundtruth:
#             gt_words.update(action.action.lower().split())
        
#         if not gt_words:
#             return 0.0
        
#         overlap = len(pred_words.intersection(gt_words))
#         return overlap / len(gt_words)

# # Factory function for creating test data
# def create_test_video_data(video_name: str) -> Tuple[VideoEnvironment, Dict[str, Any]]:
#     """Create test video data (placeholder - replace with actual data loading)"""
    
#     if video_name == "example_video":
#         # Create example video data
#         video_observations = []
#         for i in range(20):  # 20 frame video
#             dummy_image = np.random.randint(0, 255, (64, 64, 3), dtype=np.uint8)
#             obs = Observation(
#                 image=dummy_image,
#                 timestamp=i * 0.5,  # 0.5 seconds per frame
#                 metadata={"frame": i}
#             )
#             video_observations.append(obs)
        
#         # Define groundtruth actions and timestamps
#         groundtruth_actions = [
#             HighLevelAction(action="approach the table", step_index=0),
#             HighLevelAction(action="reach for the red cup", step_index=1),
#             HighLevelAction(action="grasp the red cup", step_index=2),
#             HighLevelAction(action="lift the red cup", step_index=3),
#             HighLevelAction(action="move to the counter", step_index=4)
#         ]
        
#         action_timestamps = [0.0, 2.0, 5.0, 7.0, 9.0]  # When each action starts
#         language_goal = "pick up the red cup and place it on the counter"
        
#         video_env = VideoEnvironment(
#             video_observations=video_observations,
#             groundtruth_actions=groundtruth_actions,
#             action_timestamps=action_timestamps,
#             language_goal=language_goal
#         )
        
#         metadata = {
#             "video_name": video_name,
#             "duration": 10.0,
#             "num_frames": len(video_observations),
#             "num_actions": len(groundtruth_actions),
#             "goal": language_goal
#         }
        
#         return video_env, metadata
    
#     else:
#         raise ValueError(f"Unknown video: {video_name}")

# # Update factory function to include planning planner
# def create_planner(planner_type: str, config: Dict[str, Any]) -> BasePlanner:
#     """Factory function to create planners"""
    
#     if planner_type == "gpt":
#         return GPTPlanner(config)
#     elif planner_type == "vlm":
#         return VLMPlanner(config)
#     elif planner_type == "blade":
#         return BLADEPlanner(config)
#     elif planner_type == "planning":
#         return PlanningPlanner(config)
#     else:
#         raise ValueError(f"Unknown planner type: {planner_type}")

# def load_config(config_path: str) -> Dict[str, Any]:
#     """Load configuration from file"""
#     import json
#     with open(config_path, 'r') as f:
#         return json.load(f)

# # Test runner functions
# def run_planning_tests():
#     """Run both open-loop and closed-loop planning tests"""
    
#     print("=== Running Planning Evaluation Tests ===\n")
    
#     # Create test data
#     video_env, metadata = create_test_video_data("example_video")
#     print(f"Loaded test video: {metadata['video_name']}")
#     print(f"Goal: {metadata['goal']}")
#     print(f"Frames: {metadata['num_frames']}, Actions: {metadata['num_actions']}\n")
    
#     # Create planning planner
#     planner_config = {
#         "type": "planning",
#         "planning_horizon": 5,
#         "model_name": "gpt-4",
#         "observation_history_length": 3
#     }
    
#     planner = create_planner("planning", planner_config)
#     evaluator = PlanningEvaluator(planner, video_env)
    
#     # Test 1: Open-loop planning
#     print("--- Test 1: Open-Loop Planning ---")
#     open_loop_results = evaluator.evaluate_open_loop()
#     print(f"Predicted {open_loop_results['predicted_length']} actions vs {open_loop_results['groundtruth_length']} groundtruth")
#     print(f"Exact accuracy: {open_loop_results['exact_accuracy']:.2f}")
#     print(f"Semantic similarity: {open_loop_results['semantic_similarity']:.2f}")
#     print(f"Predicted: {open_loop_results['predicted_actions'][:3]}...")  # Show first 3
#     print(f"Groundtruth: {open_loop_results['groundtruth_actions']}")
#     print()
    
#     # Test 2: Closed-loop planning
#     print("--- Test 2: Closed-Loop Planning ---")
#     closed_loop_results = evaluator.evaluate_closed_loop()
#     print(f"Overall exact accuracy: {closed_loop_results['exact_accuracy']:.2f}")
#     print(f"Overall semantic similarity: {closed_loop_results['semantic_similarity']:.2f}")
    
#     print("\nStep-by-step results:")
#     for step_result in closed_loop_results['step_results']:
#         step_idx = step_result['step_index']
#         obs_idx = step_result['observation_index']
#         accuracy = step_result['exact_accuracy']
#         print(f"  Step {step_idx} (obs {obs_idx}): accuracy={accuracy:.2f}")
    
#     print("\n=== Test Summary ===")
#     print(f"Open-loop accuracy: {open_loop_results['exact_accuracy']:.2f}")
#     print(f"Closed-loop accuracy: {closed_loop_results['exact_accuracy']:.2f}")
    
#     return {
#         "open_loop": open_loop_results,
#         "closed_loop": closed_loop_results,
#         "metadata": metadata
#     }

# # Example usage
# def main():
#     """Example usage of the planning interface with tests"""
    
#     print("Choose test mode:")
#     print("1. Original execution system demo")
#     print("2. Planning evaluation tests")
    
#     # For demo purposes, just run planning tests
#     test_mode = 2
    
#     if test_mode == 1:
#         # Original demo
#         config = {
#             "type": "vlm",
#             "observation_history_length": 3,
#             "replan_frequency": 5,
#             "max_steps": 50
#         }
        
#         planner = create_planner("vlm", config)
#         environment = SimulationEnvironment()
#         action_executor = SimpleActionExecutor()
        
#         execution_system = ExecutionSystem(
#             planner=planner,
#             environment=environment,
#             action_executor=action_executor,
#             max_steps=config.get("max_steps", 100)
#         )
        
#         observations = execution_system.run_episode("pick up the red cup")
        
#         print(f"Episode completed with {len(observations)} low-level observations")
#         print(f"Final state: {execution_system.get_current_state()}")
    
#     elif test_mode == 2:
#         # Planning evaluation tests
#         results = run_planning_tests()
        
#         # Could save results to file, generate plots, etc.
#         print(f"\nTest results available for further analysis.")
    