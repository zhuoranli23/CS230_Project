import json
import os
from PIL import Image
import numpy as np
from tqdm import tqdm
import cv2
import time
from datetime import datetime
import copy
from omegaconf import OmegaConf

from planner_world_v0 import *
from planners import VisionLanguageModelPlanner, IntuitivePlanner
from evaluation import get_selfrevision_evaluation

from paw.utils.log import log_output_to_file


def from_mmss_to_seconds(mmss: str):
    return int(mmss.split(":")[0]) * 60 + int(mmss.split(":")[1])


def get_frame_indices_from_start_and_end_seconds(start_seconds: int, end_seconds: int, fps: int):
    if start_seconds == end_seconds:
        start_seconds = start_seconds - 1
    elif start_seconds > end_seconds:
        raise ValueError(f"Start time is greater than end time for video {video_base_name} segment {si}")

    # get the start and end frame index
    start_frame_index = int(start_seconds * fps)
    end_frame_index = int(end_seconds * fps)

    return start_frame_index, end_frame_index


def print_current_observation(obs_hist, current_timestamp, step_index, title):
    print("\n\n" + "=" * 100)
    print(title)
    print(f"Current timestamp: {current_timestamp}")
    print(f"Current step index: {step_index}")
    for obs_type in ["obs_low", "obs_high", "action_low", "action_high"]:
        print("\n" + "-" * 50)
        print(f"Observation Type: {obs_type}")
        for obs in obs_hist[obs_type]:
            print(obs)
        print()
    print("=" * 100)
    

def get_video_env():

    temporal_segmentation_json = "/path/to/data/collection_a/temporal_segmentation_fps_6_gemini_2.5_flash_semantic_with_human_intervention/IMG_4353.json"

    operator_json = "/path/to/data/collection_a/operators_gpt_4.1_temporal_segmentation_fps_6_gemini_2.5_flash_semantic_with_human_intervention/IMG_4353.json"

    frames = "/path/to/data/collection_a/IMG_4353_frames"

    fps = 6

    temporal_segmentation_data = json.load(open(temporal_segmentation_json))
    operator_data = json.load(open(operator_json))

    actions_high = []
    # observations_high = []
    for oi, (temporal_segmentation, operator) in enumerate(zip(temporal_segmentation_data, operator_data)):
        action = operator["action_name"]
        # actions_high.append(HighLevelAction(action=action, step_index=oi))

        start_time = temporal_segmentation["start_time"]
        end_time = temporal_segmentation["end_time"]
        start_time = from_mmss_to_seconds(start_time)
        end_time = from_mmss_to_seconds(end_time)
        # start_idx, end_idx = get_frame_indices_from_start_and_end_seconds(start_time, end_time, fps)
        # observations_high.append(HighLevelObservation(start_index=start_idx, end_index=end_idx, step_index=oi))

        actions_high.append(HighLevelAction(action={"action": action}, timestamp_start=start_time, timestamp_end=end_time, step_index=oi))

    observations_low = []
    for fi, frame_name in enumerate(tqdm(sorted(os.listdir(frames)), desc="Loading frames")):
        frame_path = os.path.join(frames, frame_name)
        image = Image.open(frame_path)
        image = np.array(image)
        observations_low.append(Observation(data={"rgb": image}, timestamp=fi * 1.0 / fps))

    video_env = VideoEnvironment(
        observations_low=observations_low,
        actions_high=actions_high,
        language_goal="fill the kettle with water"
    )

    return video_env


def get_video_envs(data_dir=None, segmentation_version_name="temporal_segmentation_gemini_2.5_fps_20_hierarchical_semantic", operator_version_name="operators_gpt4o", new_fps=20, language_goal="have some hot water") -> List[VideoEnvironment]:

    temporal_segmentation_dir = os.path.join(data_dir, segmentation_version_name)
    operator_dir = os.path.join(data_dir, operator_version_name)

    fps = new_fps
    
    video_envs = []
    for video_name_file in os.listdir(temporal_segmentation_dir):
        video_name = video_name_file.split(".")[0]
        temporal_segmentation_json = os.path.join(temporal_segmentation_dir, video_name_file)
        operator_json = os.path.join(operator_dir, video_name_file)
        frames = os.path.join(data_dir, video_name + "_processed")

        temporal_segmentation_data = json.load(open(temporal_segmentation_json))
        operator_data = json.load(open(operator_json))

        actions_high = []
        # observations_high = []
        for oi, (temporal_segmentation, operator) in enumerate(zip(temporal_segmentation_data, operator_data)):
            action_name = operator["action_name"]
            precondition = operator["precondition"]
            effect = operator["effect"]
            # actions_high.append(HighLevelAction(action=action, step_index=oi))

            start_time = temporal_segmentation["start_time"]
            end_time = temporal_segmentation["end_time"]
            start_time = from_mmss_to_seconds(start_time)
            end_time = from_mmss_to_seconds(end_time)
            # start_idx, end_idx = get_frame_indices_from_start_and_end_seconds(start_time, end_time, fps)
            # observations_high.append(HighLevelObservation(start_index=start_idx, end_index=end_idx, step_index=oi))

            actions_high.append(HighLevelAction(action={"action_name": action_name, "precondition": precondition, "effect": effect}, timestamp_start=start_time, timestamp_end=end_time, step_index=oi))

        observations_low = []
        for fi, frame_name in enumerate(tqdm(sorted(os.listdir(frames)), desc="Loading frames")):
            frame_path = os.path.join(frames, frame_name)
            image = Image.open(frame_path)
            image = np.array(image)
            observations_low.append(Observation(data={"rgb": image}, timestamp=fi * 1.0 / fps))

        video_env = VideoEnvironment(
            observations_low=observations_low,
            actions_high=actions_high,
            language_goal=language_goal,
            video_name=video_name
        )

        video_envs.append(video_env)

    return video_envs


def test_video_env_high():
    """"
    Test stepping the video environment with high-level actions.
    """

    test_output_dir = f"/path/to/paw/outputs/test_planner_world_v0/test_video_env/{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    os.makedirs(test_output_dir, exist_ok=True)

    video_env = get_video_env()
    obs = video_env.reset()

    plans = []
    while obs is not None:
        
        img = obs.data["rgb"]
        Image.fromarray(img).save(os.path.join(test_output_dir, f"{video_env.current_step_idx}.png"))
        plans.append(video_env.get_current_gt_plan())
        
        obs = video_env.execute_high_level_action()

    with open(os.path.join(test_output_dir, "plans.txt"), "w") as f:
        for plan_step, plan in enumerate(plans):
            f.write(f"Step {plan_step}: " + ", ".join([str(p) for p in plan]) + "\n")


def test_video_env_low():
    """
    Test stepping the video environment with low-level actions.
    """

    test_output_dir = f"/path/to/paw/outputs/test_planner_world_v0/test_video_env/{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    os.makedirs(test_output_dir, exist_ok=True)

    video_env = get_video_env()
    obs = video_env.reset()

    plans = []
    counter = 0
    tqdm_iter = tqdm(range(len(video_env.observations_low)), desc="Executing low-level actions")
    while obs is not None:
        tqdm_iter.update(1)
        
        img = obs.data["rgb"]
        if counter % 10 == 0:
            Image.fromarray(img).save(os.path.join(test_output_dir, f"{counter}.png"))
            plans.append([counter, video_env.get_current_gt_plan()])
        
        obs = video_env.execute_low_level_action()
        counter += 1
    
    with open(os.path.join(test_output_dir, "plans.txt"), "w") as f:
        for counter, plan in enumerate(plans):
            f.write(f"Time step {counter}: " + ", ".join([str(p) for p in plan]) + "\n")
    

def test_history_buffer():
    """
    Test the observation buffer. Test if the observation buffer can correctly group the low-level observations into high-level observations.
    """

    test_output_dir = f"/path/to/paw/outputs/test_planner_world_v0/test_video_env/{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    os.makedirs(test_output_dir, exist_ok=True)
    temporal_segmentation_json = "/path/to/data/collection_a/temporal_segmentation_fps_6_gemini_2.5_flash_semantic_with_human_intervention/IMG_4353.json"
    operator_json = "/path/to/data/collection_a/operators_gpt_4.1_temporal_segmentation_fps_6_gemini_2.5_flash_semantic_with_human_intervention/IMG_4353.json"
    frames_path = "/path/to/data/collection_a/IMG_4353_frames"

    fps = 6

    obs_config = {"observation_low_history_length": 3, "observation_high_history_length": 3, "action_low_history_length": 3, "action_high_history_length": 3}

    temporal_segmentation_data = json.load(open(temporal_segmentation_json))
    operator_data = json.load(open(operator_json))
    frames = sorted(os.listdir(frames_path))

    actions_high_name_and_timestamp_start = []
    end_time = 0
    for temporal_segmentation, operator in zip(temporal_segmentation_data, operator_data):
        action = operator["action_name"]
        start_time = temporal_segmentation["start_time"]
        end_time = temporal_segmentation["end_time"]
        start_time = from_mmss_to_seconds(start_time)
        end_time = from_mmss_to_seconds(end_time)
        actions_high_name_and_timestamp_start.append((action, start_time))
    # add a dummy action at the end
    actions_high_name_and_timestamp_start.append(("dummy", end_time))

    print("=" * 100)
    print("actions_high_name_and_timestamp_start")
    print(f"len(actions_high_name_and_timestamp_start): {len(actions_high_name_and_timestamp_start)}")
    for action, timestamp in actions_high_name_and_timestamp_start:
        print(f"Action: {action}, Timestamp: {timestamp:.2f}")
    print("=" * 100)

    import pdb; pdb.set_trace()
    
    history_buffer = HistoryBuffer(obs_config)

    # create the history buffer based on the video
    step_index = 0  # for bookkeeping
    for fi, frame_name in enumerate(frames):
        frame_path = os.path.join(frames_path, frame_name)
        image = Image.open(frame_path)
        image = np.array(image)
        
        # pretend that the robot is interacting with the environment

        current_timestamp = fi * 1.0 / fps

        # first make the observation
        history_buffer.create_and_add_observation_low(data={"rgb": image}, timestamp=current_timestamp)

        # do the following when we need to replan
        if current_timestamp > actions_high_name_and_timestamp_start[step_index][1]:

            # then create a high-level observation
            history_buffer.create_and_add_observation_high(data={"frame_index": fi}, timestamp=current_timestamp)

            obs_hist = history_buffer.get_observation_history()
            print_current_observation(obs_hist, current_timestamp, step_index, title="Replan Step")

            # then create a high-level action
            history_buffer.create_and_add_action_high(action={"action": actions_high_name_and_timestamp_start[step_index][0]}, timestamp_start=current_timestamp)
            
            # bookkeeping stuff
            step_index += 1
            if step_index >= len(actions_high_name_and_timestamp_start):
                break

            obs_hist = history_buffer.get_observation_history()
            print_current_observation(obs_hist, current_timestamp, step_index, title="After Replan Step")

            import pdb; pdb.set_trace()

        # create a dummy low-level action
        # in practice, this is computed based on the current high-level action and observation history

        obs_hist = history_buffer.get_observation_history()
        print_current_observation(obs_hist, current_timestamp, step_index, title="Low-level Action Step")

        history_buffer.create_and_add_action_low(action={"frame_index": fi}, timestamp=current_timestamp)


def test_video_env_low_with_history_buffer():

    """
    This is close to the real-world setting, when using the recorded video as the environment.

    The main catch is that we assume that we know WHEN to replan.
    """

    test_output_dir = f"/path/to/paw/outputs/test_planner_world_v0/test_video_env/{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    os.makedirs(test_output_dir, exist_ok=True)

    obs_config = {"observation_low_history_length": 3, "observation_high_history_length": 0, "action_low_history_length": 3, "action_high_history_length": 3}

    video_env = get_video_env()
    history_buffer = HistoryBuffer(obs_config)

    # make the first observation in a new environment
    obs = video_env.reset()
    
    frame_index = 0  # for bookkeeping
    gt_plan = []  # for bookkeeping
    while obs is not None:

        # add the current observation to the history buffer
        rgb = obs.data["rgb"]
        current_timestamp = obs.timestamp
        history_buffer.create_and_add_observation_low(data={"rgb": rgb}, timestamp=current_timestamp)

        # WHEN we need to replan
        # now we assume we know WHEN
        # print(f"gt plan is {video_env.get_current_gt_plan()}")
        if gt_plan != video_env.get_current_gt_plan():
            
            # call the planner
            obs_hist = history_buffer.get_observation_history()
            print_current_observation(obs_hist, current_timestamp, "N/A", title="Replan Step")
            # planner makes a plan based on the history buffer
            # plan = planner.plan(obs_hist)

            # get gt plan
            gt_plan = video_env.get_current_gt_plan()

            # compute metrics

            # add the gt plan to the history buffer
            # TODO: use the predicted plan instead
            if len(gt_plan) > 0:
                history_buffer.create_and_add_action_high(action={"action": gt_plan[0].action["action"]}, timestamp_start=current_timestamp)
            else:
                history_buffer.create_and_add_action_high(action={"action": "dummy"}, timestamp_start=current_timestamp)
            
            # we should be able to see the newest high-level action in the history buffer, which will be used by the policy
            obs_hist = history_buffer.get_observation_history()
            print_current_observation(obs_hist, current_timestamp, "N/A", title="After Replan Step")

        # call the policy using the history buffer
        obs_hist = history_buffer.get_observation_history()
        print_current_observation(obs_hist, current_timestamp, "N/A", title="Low Level Action Step")
        # action_low = policy.predict(obs_hist, plan)
        
        # execute the low-level action
        obs = video_env.execute_low_level_action()
        # add the low-level action to the history buffer
        history_buffer.create_and_add_action_low(action={"frame_index": frame_index}, timestamp=current_timestamp)

        frame_index += 1


def test_vlm_planner_on_video_env(output_dir=None, data_dir=None, segmentation_version_name="temporal_segmentation_gemini_2.5_fps_20_hierarchical_semantic", operator_version_name="operators_gpt4o", new_fps=20, language_goal="have some hot water"):

    """
    This is close to the real-world setting, when using the recorded video as the environment.

    The main catch is that we assume that we know WHEN to replan.
    """

    test_output_dir = f"{output_dir}/test_vlm_planner/{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    os.makedirs(test_output_dir, exist_ok=True)

    # obs_config = {"observation_low_history_length": 1, "observation_high_history_length": 0, "action_low_history_length": 0, "action_high_history_length": 5}

    # planner_config = {"HISTORY_BUFFER": obs_config}

    obs_config = {"observation_low_history_length": 1, "observation_high_history_length": 1, "action_low_history_length": 0, "action_high_history_length": 5}
    # obs_config = {"observation_low_history_length": 1, "observation_high_history_length": 1, "action_low_history_length": 0, "action_high_history_length": 0}
    planner_cfg = {"model_type": "vlm_baseline_gpt", "operators_dir": os.path.join(data_dir, operator_version_name)}
    config = {"HISTORY_BUFFER": obs_config, "PLANNER": planner_cfg}

    planner = VisionLanguageModelPlanner(config)
    # save planner config to a file
    with open(os.path.join(test_output_dir, "planner_config.json"), "w") as f:
        json.dump(config, f)

    video_envs = get_video_envs(data_dir=data_dir, segmentation_version_name=segmentation_version_name, operator_version_name=operator_version_name, new_fps=new_fps, language_goal=language_goal)

    for video_env in video_envs:

        video_test_output_dir = os.path.join(test_output_dir, video_env.video_name)
        os.makedirs(video_test_output_dir, exist_ok=True)

        planner.reset(language_goal=video_env.language_goal)

        # make the first observation in a new environment
        obs = video_env.reset()
        
        frame_index = 0  # for bookkeeping
        gt_plan = []  # for bookkeeping
        while obs is not None:

            # add the current observation to the history buffer
            rgb = obs.data["rgb"]
            current_timestamp = obs.timestamp
            planner.history_buffer.create_and_add_observation_low(data={"rgb": rgb}, timestamp=current_timestamp)

            # WHEN we need to replan
            # now we assume we know WHEN
            # print(f"gt plan is {video_env.get_current_gt_plan()}")
            if gt_plan != video_env.get_current_gt_plan():
                
                # call the planner
                plan, plan_step_dir = planner.plan(verbose=True, log_dir=video_test_output_dir)

                # get gt plan
                gt_plan = video_env.get_current_gt_plan()
                gt_plan_list = [a.action["action_name"] for a in gt_plan]

                # compute metrics
                evaluation_without_gt_plan = get_selfrevision_evaluation(rgb, video_env.language_goal, plan, gt_plan_list)
                evaluation_with_gt_plan = get_selfrevision_evaluation(rgb, video_env.language_goal, plan, gt_plan_list)

                # save the predicated plan, gt plan, and evaluation
                with open(os.path.join(plan_step_dir, "predicted_plan.txt"), "w") as f:
                    json.dump(plan, f, indent=4)
                with open(os.path.join(plan_step_dir, "gt_plan.txt"), "w") as f:
                    json.dump(gt_plan_list, f, indent=4)
                with open(os.path.join(plan_step_dir, "evaluation_without_gt_plan.json"), "w") as f:
                    json.dump(evaluation_without_gt_plan, f, indent=4)
                with open(os.path.join(plan_step_dir, "evaluation_with_gt_plan.txt"), "w") as f:
                    json.dump(evaluation_with_gt_plan, f, indent=4)

                # add the gt plan to the history buffer
                # TODO: use the predicted plan instead
                if len(gt_plan) > 0:
                    planner.history_buffer.create_and_add_action_high(action={"action_name": gt_plan[0].action["action_name"], "precondition": gt_plan[0].action["precondition"], "effect": gt_plan[0].action["effect"]}, timestamp_start=current_timestamp)
                else:
                    planner.history_buffer.create_and_add_action_high(action={"action_name": "dummy", "precondition": [], "effect": []}, timestamp_start=current_timestamp)

            # call the policy using the history buffer
            # action_low = policy.predict(obs_hist, plan)
            
            # execute the low-level action
            obs = video_env.execute_low_level_action()
            # add the low-level action to the history buffer
            planner.history_buffer.create_and_add_action_low(action={"frame_index": frame_index}, timestamp=current_timestamp)

            frame_index += 1
        

def test_intuitive_planner_gpt4o_on_video_env(base_cfg_path=None, predictor_cfg_path=None, output_dir=None, data_dir=None, segmentation_version_name="temporal_segmentation_gemini_2.5_fps_20_hierarchical_semantic", operator_version_name="operators_gpt4o", new_fps=20, language_goal="have some hot water"):

    """
    This is close to the real-world setting, when using the recorded video as the environment.

    The main catch is that we assume that we know WHEN to replan.
    """

    test_output_dir = f"{output_dir}/test_intuitive_planner_gpt4o/{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    os.makedirs(test_output_dir, exist_ok=True)

    base_cfg = OmegaConf.load(base_cfg_path)
    predictor_cfg = OmegaConf.load(predictor_cfg_path)
    predictor_cfg = OmegaConf.merge(base_cfg, predictor_cfg)

    obs_config = {"observation_low_history_length": 1, "observation_high_history_length": 1, "action_low_history_length": 0, "action_high_history_length": 5}
    # obs_config = {"observation_low_history_length": 1, "observation_high_history_length": 1, "action_low_history_length": 0, "action_high_history_length": 0}
    planner_cfg = {"model_type": "gpt", "operators_dir": os.path.join(data_dir, operator_version_name)}
    config = {"HISTORY_BUFFER": obs_config, "PLANNER": planner_cfg} 
    planner = IntuitivePlanner(config, predictor_cfg)

    # save planner config to a file
    with open(os.path.join(test_output_dir, "config.json"), "w") as f:
        json.dump(config, f)
    OmegaConf.save(predictor_cfg, os.path.join(test_output_dir, "predictor_cfg.yaml"))

    video_envs = get_video_envs(data_dir=data_dir, segmentation_version_name=segmentation_version_name, operator_version_name=operator_version_name, new_fps=new_fps, language_goal=language_goal)

    for video_env in video_envs:

        # if video_env.video_name != "IMG_5910":
        #     continue

        video_test_output_dir = os.path.join(test_output_dir, video_env.video_name)
        os.makedirs(video_test_output_dir, exist_ok=True)

        planner.reset(language_goal=video_env.language_goal)

        # make the first observation in a new environment
        obs = video_env.reset()
        
        frame_index = 0  # for bookkeeping
        gt_plan = []  # for bookkeeping
        while obs is not None:

            # add the current observation to the history buffer
            rgb = obs.data["rgb"]
            current_timestamp = obs.timestamp
            planner.history_buffer.create_and_add_observation_low(data={"rgb": rgb}, timestamp=current_timestamp)

            # WHEN we need to replan
            # now we assume we know WHEN
            # print(f"gt plan is {video_env.get_current_gt_plan()}")
            if gt_plan != video_env.get_current_gt_plan():

                planner.classify_state(verbose=True, log_dir=video_test_output_dir)
                
                # call the planner
                plan, plan_step_dir = planner.plan(verbose=True, log_dir=video_test_output_dir)

                # get gt plan
                gt_plan = video_env.get_current_gt_plan()
                gt_plan_list = [a.action["action_name"] for a in gt_plan]

                # compute metrics
                evaluation_without_gt_plan = get_selfrevision_evaluation(rgb, video_env.language_goal, plan, gt_plan_list)
                evaluation_with_gt_plan = get_selfrevision_evaluation(rgb, video_env.language_goal, plan, gt_plan_list)

                # save the predicated plan, gt plan, and evaluation
                with open(os.path.join(plan_step_dir, "predicted_plan.txt"), "w") as f:
                    json.dump(plan, f, indent=4)
                with open(os.path.join(plan_step_dir, "gt_plan.txt"), "w") as f:
                    json.dump(gt_plan_list, f, indent=4)
                with open(os.path.join(plan_step_dir, "evaluation_without_gt_plan.json"), "w") as f:
                    json.dump(evaluation_without_gt_plan, f, indent=4)
                with open(os.path.join(plan_step_dir, "evaluation_with_gt_plan.txt"), "w") as f:
                    json.dump(evaluation_with_gt_plan, f, indent=4)

                # add the gt plan to the history buffer
                # TODO: use the predicted plan instead
                if len(gt_plan) > 0:
                    planner.history_buffer.create_and_add_action_high(action={"action_name": gt_plan[0].action["action_name"], "precondition": gt_plan[0].action["precondition"], "effect": gt_plan[0].action["effect"]}, timestamp_start=current_timestamp)
                else:
                    planner.history_buffer.create_and_add_action_high(action={"action_name": "dummy", "precondition": [], "effect": []}, timestamp_start=current_timestamp)

            # call the policy using the history buffer
            # action_low = policy.predict(obs_hist, plan)
            
            # execute the low-level action
            obs = video_env.execute_low_level_action()
            # add the low-level action to the history buffer
            planner.history_buffer.create_and_add_action_low(action={"frame_index": frame_index}, timestamp=current_timestamp)

            frame_index += 1

def test_intuitive_planner_gpt4o_on_video_env_new(base_cfg_path=None, predictor_cfg_path=None, output_dir=None, data_dir=None, segmentation_version_name="temporal_segmentation_gemini_2.5_fps_20_hierarchical_semantic", operator_version_name="operators_gpt4o", new_fps=20, language_goal="have some hot water"):
    """
    Closed-loop planning and execution per the new framework design:
    - Initial exploration: use first observation as bootstrap and run belief update
    - Loop: plan_generation -> execute (use GT action to step environment) -> belief_state_update

    We follow the same configs, env loading, and saving patterns as the legacy function.
    The GT plan is used for execution to ensure alignment with the video; predicted plan is saved for evaluation.
    """

    test_output_dir = f"{output_dir}/test_intuitive_planner_gpt4o_new/{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    os.makedirs(test_output_dir, exist_ok=True)

    base_cfg = OmegaConf.load(base_cfg_path)
    predictor_cfg = OmegaConf.load(predictor_cfg_path)
    predictor_cfg = OmegaConf.merge(base_cfg, predictor_cfg)

    obs_config = {"observation_low_history_length": 1, "observation_high_history_length": 1, "action_low_history_length": 0, "action_high_history_length": 5}
    # obs_config = {"observation_low_history_length": 1, "observation_high_history_length": 1, "action_low_history_length": 0, "action_high_history_length": 0}
    planner_cfg = {"model_type": "gpt", "operators_dir": os.path.join(data_dir, operator_version_name)}
    config = {"HISTORY_BUFFER": obs_config, "PLANNER": planner_cfg} 
    planner = IntuitivePlanner(config, predictor_cfg)

    # save planner config to a file
    with open(os.path.join(test_output_dir, "config.json"), "w") as f:
        json.dump(config, f)
    OmegaConf.save(predictor_cfg, os.path.join(test_output_dir, "predictor_cfg.yaml"))

    video_envs = get_video_envs(data_dir=data_dir, segmentation_version_name=segmentation_version_name, operator_version_name=operator_version_name, new_fps=new_fps, language_goal=language_goal)

    for video_env in video_envs:

        # if video_env.video_name != "IMG_5910" or video_env.video_name != "IMG_5866" or video_env.video_name != "IMG_5900":
        #     continue
        # if video_env.video_name not in ["IMG_5866", "IMG_5900", "IMG_5910"]:
        #    continue

        video_test_output_dir = os.path.join(test_output_dir, video_env.video_name)
        os.makedirs(video_test_output_dir, exist_ok=True)

        # if video_env.video_name == "IMG_5910":
        #     relevant_objects = ["mug", "microwave", "cabinet", "faucet"]
        # elif video_env.video_name == "IMG_5900" or video_env.video_name == "IMG_5893":
        #     relevant_objects = ["pot", "induction cooker", "cabinet", "faucet"]
        # elif video_env.video_name == "IMG_5866" or video_env.video_name == "IMG_5864":
        #     relevant_objects = ["kettle", "outlet", "cabinet", "faucet"]
        # else:
        #     relevant_objects = None
        
        # planner.reset(language_goal=video_env.language_goal, relevant_objects=relevant_objects)
        planner.reset(language_goal=video_env.language_goal)

        # make the first observation in a new environment
        obs = video_env.reset()
        
        frame_index = 0  # for bookkeeping
        gt_plan = []  # for bookkeeping
        while obs is not None:

            # add the current observation to the history buffer
            rgb = obs.data["rgb"]
            current_timestamp = obs.timestamp
            planner.history_buffer.create_and_add_observation_low(data={"rgb": rgb}, timestamp=current_timestamp)

            # WHEN we need to replan
            # now we assume we know WHEN
            # print(f"gt plan is {video_env.get_current_gt_plan()}")
            if gt_plan != video_env.get_current_gt_plan():

                if frame_index == 0:
                    # Run belief update with a pseudo exploration action WITHOUT adding it to the history buffer
                    class _PseudoAction: pass
                    pseudo = _PseudoAction()
                    pseudo.action = {"action_name": "camera_sweep", "precondition": [], "effect": []}
                    planner.belief_state_update(action_high=pseudo, verbose=True, log_dir=video_test_output_dir)
                else:
                    # Fetch the last executed high-level action via history buffer and run belief update
                    obs_hist = planner.history_buffer.get_observation_history()
                    action_high_hist = obs_hist["action_high"]
                    last_executed_action_high = action_high_hist[-1] if len(action_high_hist) > 0 else None
                    planner.belief_state_update(action_high=last_executed_action_high, verbose=True, log_dir=video_test_output_dir)
                
                # Plan from current belief
                plan, plan_step_dir = planner.plan_generation(language_goal=video_env.language_goal, verbose=True, log_dir=video_test_output_dir)

                # get gt plan
                gt_plan = video_env.get_current_gt_plan()
                gt_plan_list = [a.action["action_name"] for a in gt_plan]

                # compute metrics
                evaluation_without_gt_plan = get_selfrevision_evaluation(rgb, video_env.language_goal, plan, gt_plan_list)
                evaluation_with_gt_plan = get_selfrevision_evaluation(rgb, video_env.language_goal, plan, gt_plan_list)

                # save the predicated plan, gt plan, and evaluation
                with open(os.path.join(plan_step_dir, "predicted_plan.txt"), "w") as f:
                    json.dump(plan, f, indent=4)
                with open(os.path.join(plan_step_dir, "gt_plan.txt"), "w") as f:
                    json.dump(gt_plan_list, f, indent=4)
                with open(os.path.join(plan_step_dir, "evaluation_without_gt_plan.json"), "w") as f:
                    json.dump(evaluation_without_gt_plan, f, indent=4)
                with open(os.path.join(plan_step_dir, "evaluation_with_gt_plan.txt"), "w") as f:
                    json.dump(evaluation_with_gt_plan, f, indent=4)

                # add the gt plan to the history buffer
                # TODO: use the predicted plan instead
                if len(gt_plan) > 0:
                    planner.history_buffer.create_and_add_action_high(action={"action_name": gt_plan[0].action["action_name"], "precondition": gt_plan[0].action["precondition"], "effect": gt_plan[0].action["effect"]}, timestamp_start=current_timestamp)
                else:
                    planner.history_buffer.create_and_add_action_high(action={"action_name": "dummy", "precondition": [], "effect": []}, timestamp_start=current_timestamp)

            # call the policy using the history buffer
            # action_low = policy.predict(obs_hist, plan)
            
            # execute the low-level action
            obs = video_env.execute_low_level_action()
            # add the low-level action to the history buffer
            planner.history_buffer.create_and_add_action_low(action={"frame_index": frame_index}, timestamp=current_timestamp)

            frame_index += 1


def test_intuitive_planner_gpt4o_state_qwen_zs_plan(base_cfg_path=None, predictor_cfg_path=None, sft_checkpoint_path:Optional[str]=None, output_dir=None, data_dir=None, segmentation_version_name="temporal_segmentation_gemini_2.5_fps_20_hierarchical_semantic", operator_version_name="operators_gpt4o", new_fps=20, language_goal="have some hot water"):

    """
    This is close to the real-world setting, when using the recorded video as the environment.

    The main catch is that we assume that we know WHEN to replan.
    """

    test_output_dir = f"{output_dir}/test_intuitive_planner_gpt4o_state_qwen_zs_plan/{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    os.makedirs(test_output_dir, exist_ok=True)

    base_cfg = OmegaConf.load(base_cfg_path)
    predictor_cfg = OmegaConf.load(predictor_cfg_path)
    predictor_cfg = OmegaConf.merge(base_cfg, predictor_cfg)

    obs_config = {"observation_low_history_length": 1, "observation_high_history_length": 1, "action_low_history_length": 0, "action_high_history_length": 5}
    planner_cfg = {"model_type": "qwen", 
                  "MODEL": {
                    "model_name": "unsloth/Qwen2.5-VL-7B-Instruct-bnb-4bit",
                    "load_in_4bit": True,
                    "use_gradient_checkpointing": True
                    },
                  "INFERENCE": {"max_new_tokens": 2048, "temperature": 1.5, "min_p": 0.1},
                  "operators_dir": os.path.join(data_dir, operator_version_name)}
    config = {"HISTORY_BUFFER": obs_config, "PLANNER": planner_cfg} 
    planner = IntuitivePlanner(config, predictor_cfg)

    # save planner config to a file
    with open(os.path.join(test_output_dir, "config.json"), "w") as f:
        json.dump(config, f)
    OmegaConf.save(predictor_cfg, os.path.join(test_output_dir, "predictor_cfg.yaml"))

    video_envs = get_video_envs(data_dir=data_dir, segmentation_version_name=segmentation_version_name, operator_version_name=operator_version_name, new_fps=new_fps, language_goal=language_goal)

    for video_env in video_envs:

        video_test_output_dir = os.path.join(test_output_dir, video_env.video_name)
        os.makedirs(video_test_output_dir, exist_ok=True)

        planner.reset(language_goal=video_env.language_goal)

        # make the first observation in a new environment
        obs = video_env.reset()
        
        frame_index = 0  # for bookkeeping
        gt_plan = []  # for bookkeeping
        while obs is not None:

            # add the current observation to the history buffer
            rgb = obs.data["rgb"]
            current_timestamp = obs.timestamp
            planner.history_buffer.create_and_add_observation_low(data={"rgb": rgb}, timestamp=current_timestamp)

            # WHEN we need to replan
            # now we assume we know WHEN
            # print(f"gt plan is {video_env.get_current_gt_plan()}")
            if gt_plan != video_env.get_current_gt_plan():

                planner.classify_state(verbose=True, log_dir=video_test_output_dir)
                
                # call the planner
                plan, plan_step_dir = planner.plan(verbose=True, log_dir=video_test_output_dir)

                # get gt plan
                gt_plan = video_env.get_current_gt_plan()
                gt_plan_list = [a.action["action_name"] for a in gt_plan]

                # compute metrics
                evaluation_without_gt_plan = get_selfrevision_evaluation(rgb, video_env.language_goal, plan, gt_plan_list)
                evaluation_with_gt_plan = get_selfrevision_evaluation(rgb, video_env.language_goal, plan, gt_plan_list)

                # save the predicated plan, gt plan, and evaluation
                with open(os.path.join(plan_step_dir, "predicted_plan.txt"), "w") as f:
                    json.dump(plan, f, indent=4)
                with open(os.path.join(plan_step_dir, "gt_plan.txt"), "w") as f:
                    json.dump(gt_plan_list, f, indent=4)
                with open(os.path.join(plan_step_dir, "evaluation_without_gt_plan.json"), "w") as f:
                    json.dump(evaluation_without_gt_plan, f, indent=4)
                with open(os.path.join(plan_step_dir, "evaluation_with_gt_plan.txt"), "w") as f:
                    json.dump(evaluation_with_gt_plan, f, indent=4)

                # add the gt plan to the history buffer
                # TODO: use the predicted plan instead
                if len(gt_plan) > 0:
                    planner.history_buffer.create_and_add_action_high(action={"action_name": gt_plan[0].action["action_name"], "precondition": gt_plan[0].action["precondition"], "effect": gt_plan[0].action["effect"]}, timestamp_start=current_timestamp)
                else:
                    planner.history_buffer.create_and_add_action_high(action={"action_name": "dummy", "precondition": [], "effect": []}, timestamp_start=current_timestamp)

            # call the policy using the history buffer
            # action_low = policy.predict(obs_hist, plan)
            
            # execute the low-level action
            obs = video_env.execute_low_level_action()
            # add the low-level action to the history buffer
            planner.history_buffer.create_and_add_action_low(action={"frame_index": frame_index}, timestamp=current_timestamp)

            frame_index += 1


def test_intuitive_planner_qwen_state_gpt4o_plan(base_cfg_path=None, predictor_cfg_path=None, sft_checkpoint_path:Optional[str]=None, output_dir=None, data_dir=None, segmentation_version_name="temporal_segmentation_gemini_2.5_fps_20_hierarchical_semantic", operator_version_name="operators_gpt4o", new_fps=20, language_goal="have some hot water"):

    """
    This is close to the real-world setting, when using the recorded video as the environment.

    The main catch is that we assume that we know WHEN to replan.
    """


    base_cfg = OmegaConf.load(base_cfg_path)
    predictor_cfg = OmegaConf.load(predictor_cfg_path)
    predictor_cfg = OmegaConf.merge(base_cfg, predictor_cfg)

    if sft_checkpoint_path is not None:
        predictor_cfg.MODEL.sft_checkpoint_path = sft_checkpoint_path
        checkpoint_name = os.path.basename(sft_checkpoint_path)
        test_output_dir = f"{output_dir}/test_intuitive_planner_qwen_state_ft_{checkpoint_name}_gpt4o_plan/{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    else:
        test_output_dir = f"{output_dir}/test_intuitive_planner_qwen_state_gpt4o_plan/{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    os.makedirs(test_output_dir, exist_ok=True)

    obs_config = {"observation_low_history_length": 1, "observation_high_history_length": 1, "action_low_history_length": 0, "action_high_history_length": 5}
    planner_cfg = {"model_type": "gpt", "operators_dir": os.path.join(data_dir, operator_version_name)}
    config = {"HISTORY_BUFFER": obs_config, "PLANNER": planner_cfg} 
    planner = IntuitivePlanner(config, predictor_cfg)

    # save planner config to a file
    with open(os.path.join(test_output_dir, "config.json"), "w") as f:
        json.dump(config, f)
    OmegaConf.save(predictor_cfg, os.path.join(test_output_dir, "predictor_cfg.yaml"))

    video_envs = get_video_envs(data_dir=data_dir, segmentation_version_name=segmentation_version_name, operator_version_name=operator_version_name, new_fps=new_fps, language_goal=language_goal)

    for video_env in video_envs:

        video_test_output_dir = os.path.join(test_output_dir, video_env.video_name)
        os.makedirs(video_test_output_dir, exist_ok=True)

        planner.reset(language_goal=video_env.language_goal)

        # make the first observation in a new environment
        obs = video_env.reset()
        
        frame_index = 0  # for bookkeeping
        gt_plan = []  # for bookkeeping
        while obs is not None:

            # add the current observation to the history buffer
            rgb = obs.data["rgb"]
            current_timestamp = obs.timestamp
            planner.history_buffer.create_and_add_observation_low(data={"rgb": rgb}, timestamp=current_timestamp)

            # WHEN we need to replan
            # now we assume we know WHEN
            # print(f"gt plan is {video_env.get_current_gt_plan()}")
            if gt_plan != video_env.get_current_gt_plan():

                planner.classify_state(verbose=True, log_dir=video_test_output_dir)
                
                # call the planner
                plan, plan_step_dir = planner.plan(verbose=True, log_dir=video_test_output_dir)

                # get gt plan
                gt_plan = video_env.get_current_gt_plan()
                gt_plan_list = [a.action["action_name"] for a in gt_plan]

                # compute metrics
                evaluation_without_gt_plan = get_selfrevision_evaluation(rgb, video_env.language_goal, plan, gt_plan_list)
                evaluation_with_gt_plan = get_selfrevision_evaluation(rgb, video_env.language_goal, plan, gt_plan_list)

                # save the predicated plan, gt plan, and evaluation
                with open(os.path.join(plan_step_dir, "predicted_plan.txt"), "w") as f:
                    json.dump(plan, f, indent=4)
                with open(os.path.join(plan_step_dir, "gt_plan.txt"), "w") as f:
                    json.dump(gt_plan_list, f, indent=4)
                with open(os.path.join(plan_step_dir, "evaluation_without_gt_plan.json"), "w") as f:
                    json.dump(evaluation_without_gt_plan, f, indent=4)
                with open(os.path.join(plan_step_dir, "evaluation_with_gt_plan.txt"), "w") as f:
                    json.dump(evaluation_with_gt_plan, f, indent=4)

                # add the gt plan to the history buffer
                # TODO: use the predicted plan instead
                if len(gt_plan) > 0:
                    planner.history_buffer.create_and_add_action_high(action={"action_name": gt_plan[0].action["action_name"], "precondition": gt_plan[0].action["precondition"], "effect": gt_plan[0].action["effect"]}, timestamp_start=current_timestamp)
                else:
                    planner.history_buffer.create_and_add_action_high(action={"action_name": "dummy", "precondition": [], "effect": []}, timestamp_start=current_timestamp)

            # call the policy using the history buffer
            # action_low = policy.predict(obs_hist, plan)
            
            # execute the low-level action
            obs = video_env.execute_low_level_action()
            # add the low-level action to the history buffer
            planner.history_buffer.create_and_add_action_low(action={"frame_index": frame_index}, timestamp=current_timestamp)

            frame_index += 1


def test_intuitive_planner_qwen_state_gpt4o_plan_new(base_cfg_path=None, predictor_cfg_path=None, sft_checkpoint_path:Optional[str]=None, output_dir=None, data_dir=None, segmentation_version_name="temporal_segmentation_gemini_2.5_fps_20_hierarchical_semantic", operator_version_name="operators_gpt4o", new_fps=20, language_goal="have some hot water"):
    """
    Closed-loop planning and execution per the new framework design:
    - Initial exploration: use first observation as bootstrap and run belief update
    - Loop: plan_generation -> execute (use GT action to step environment) -> belief_state_update

    We follow the same configs, env loading, and saving patterns as the legacy function.
    The GT plan is used for execution to ensure alignment with the video; predicted plan is saved for evaluation.
    """


    base_cfg = OmegaConf.load(base_cfg_path)
    predictor_cfg = OmegaConf.load(predictor_cfg_path)
    predictor_cfg = OmegaConf.merge(base_cfg, predictor_cfg)

    if sft_checkpoint_path is not None:
        predictor_cfg.MODEL.sft_checkpoint_path = sft_checkpoint_path
        checkpoint_name = os.path.basename(sft_checkpoint_path)
        test_output_dir = f"{output_dir}/test_intuitive_planner_qwen_state_ft_{checkpoint_name}_gpt4o_plan_new/{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    else:
        test_output_dir = f"{output_dir}/test_intuitive_planner_qwen_state_gpt4o_plan_new/{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    os.makedirs(test_output_dir, exist_ok=True)

    obs_config = {"observation_low_history_length": 1, "observation_high_history_length": 1, "action_low_history_length": 0, "action_high_history_length": 5}
    # obs_config = {"observation_low_history_length": 1, "observation_high_history_length": 1, "action_low_history_length": 0, "action_high_history_length": 0}
    planner_cfg = {"model_type": "gpt", "operators_dir": os.path.join(data_dir, operator_version_name)}
    config = {"HISTORY_BUFFER": obs_config, "PLANNER": planner_cfg} 
    planner = IntuitivePlanner(config, predictor_cfg)

    # save planner config to a file
    with open(os.path.join(test_output_dir, "config.json"), "w") as f:
        json.dump(config, f)
    OmegaConf.save(predictor_cfg, os.path.join(test_output_dir, "predictor_cfg.yaml"))

    video_envs = get_video_envs(data_dir=data_dir, segmentation_version_name=segmentation_version_name, operator_version_name=operator_version_name, new_fps=new_fps, language_goal=language_goal)

    for video_env in video_envs:

        video_test_output_dir = os.path.join(test_output_dir, video_env.video_name)
        os.makedirs(video_test_output_dir, exist_ok=True)

        planner.reset(language_goal=video_env.language_goal)

        # make the first observation in a new environment
        obs = video_env.reset()
        
        frame_index = 0  # for bookkeeping
        gt_plan = []  # for bookkeeping
        while obs is not None:

            # add the current observation to the history buffer
            rgb = obs.data["rgb"]
            current_timestamp = obs.timestamp
            planner.history_buffer.create_and_add_observation_low(data={"rgb": rgb}, timestamp=current_timestamp)

            # WHEN we need to replan
            # now we assume we know WHEN
            # print(f"gt plan is {video_env.get_current_gt_plan()}")
            if gt_plan != video_env.get_current_gt_plan():

                if frame_index == 0:
                    # Run belief update with a pseudo exploration action WITHOUT adding it to the history buffer
                    class _PseudoAction: pass
                    pseudo = _PseudoAction()
                    pseudo.action = {"action_name": "camera_sweep", "precondition": [], "effect": []}
                    planner.belief_state_update(action_high=pseudo, verbose=True, log_dir=video_test_output_dir)
                else:
                    # Fetch the last executed high-level action via history buffer and run belief update
                    obs_hist = planner.history_buffer.get_observation_history()
                    action_high_hist = obs_hist["action_high"]
                    last_executed_action_high = action_high_hist[-1] if len(action_high_hist) > 0 else None
                    planner.belief_state_update(action_high=last_executed_action_high, verbose=True, log_dir=video_test_output_dir)
                
                # Plan from current belief
                plan, plan_step_dir = planner.plan_generation(language_goal=video_env.language_goal, verbose=True, log_dir=video_test_output_dir)

                # get gt plan
                gt_plan = video_env.get_current_gt_plan()
                gt_plan_list = [a.action["action_name"] for a in gt_plan]

                # compute metrics
                evaluation_without_gt_plan = get_selfrevision_evaluation(rgb, video_env.language_goal, plan, gt_plan_list)
                evaluation_with_gt_plan = get_selfrevision_evaluation(rgb, video_env.language_goal, plan, gt_plan_list)

                # save the predicated plan, gt plan, and evaluation
                with open(os.path.join(plan_step_dir, "predicted_plan.txt"), "w") as f:
                    json.dump(plan, f, indent=4)
                with open(os.path.join(plan_step_dir, "gt_plan.txt"), "w") as f:
                    json.dump(gt_plan_list, f, indent=4)
                with open(os.path.join(plan_step_dir, "evaluation_without_gt_plan.json"), "w") as f:
                    json.dump(evaluation_without_gt_plan, f, indent=4)
                with open(os.path.join(plan_step_dir, "evaluation_with_gt_plan.txt"), "w") as f:
                    json.dump(evaluation_with_gt_plan, f, indent=4)

                # add the gt plan to the history buffer
                # TODO: use the predicted plan instead
                if len(gt_plan) > 0:
                    planner.history_buffer.create_and_add_action_high(action={"action_name": gt_plan[0].action["action_name"], "precondition": gt_plan[0].action["precondition"], "effect": gt_plan[0].action["effect"]}, timestamp_start=current_timestamp)
                else:
                    planner.history_buffer.create_and_add_action_high(action={"action_name": "dummy", "precondition": [], "effect": []}, timestamp_start=current_timestamp)

            # call the policy using the history buffer
            # action_low = policy.predict(obs_hist, plan)
            
            # execute the low-level action
            obs = video_env.execute_low_level_action()
            # add the low-level action to the history buffer
            planner.history_buffer.create_and_add_action_low(action={"frame_index": frame_index}, timestamp=current_timestamp)

            frame_index += 1

if __name__ == "__main__":
    
    
    base_dir = "/path/to/data"
    base_cfg_path = os.path.join(base_dir, "configs/base.yaml")
    output_dir = "/path/to/data/boil_water/experiments/test_planner_world_v0"
    data_dir = "/path/to/data/boil_water/collection_c"
    segmentation_version_name = "temporal_segmentation_gemini_2.5_fps_20_hierarchical_semantic"
    operator_version_name = "test_planning_operators_gpt4o"
    new_fps = 20
    language_goal = "Heat water in a suitable container (e.g., kettle, pot, or mug) using an appropriate appliance (e.g., outlet, induction cooker, or microwave)."
    
    
    # test_vlm_planner_on_video_env(output_dir=output_dir, data_dir=data_dir, segmentation_version_name=segmentation_version_name, operator_version_name=operator_version_name, new_fps=new_fps, language_goal=language_goal)

    # predictor_cfg_path = os.path.join(base_dir, "configs/predicate_classification/inference/generalization_random/gpt4o.yaml")
    # test_intuitive_planner_gpt4o_on_video_env_new(base_cfg_path=base_cfg_path, predictor_cfg_path=predictor_cfg_path, output_dir=output_dir, data_dir=data_dir, segmentation_version_name=segmentation_version_name, operator_version_name=operator_version_name, new_fps=new_fps, language_goal=language_goal)
    # test_intuitive_planner_gpt4o_on_video_env(base_cfg_path=base_cfg_path, predictor_cfg_path=predictor_cfg_path, output_dir=output_dir, data_dir=data_dir, segmentation_version_name=segmentation_version_name, operator_version_name=operator_version_name, new_fps=new_fps, language_goal=language_goal)
    # test_intuitive_planner_gpt4o_on_video_env_new(base_cfg_path=base_cfg_path, predictor_cfg_path=predictor_cfg_path, output_dir=output_dir, data_dir=data_dir, segmentation_version_name=segmentation_version_name, operator_version_name=operator_version_name, new_fps=new_fps, language_goal=language_goal)

    # test_intuitive_planner_gpt4o_state_qwen_zs_plan()
    # test_intuitive_planner_gpt4o_state_qwen_zs_plan()

    # predictor_cfg_path = os.path.join(base_dir, "configs/predicate_classification/inference/generalization_random/qwen25vl_7b_instruct_bnb_4b.yaml")
    # sft_checkpoint_path = "/path/to/data/boil_water/experiments/predicate_classification/v12_081959_547866_random_6epoch/sft_outputs/checkpoint-498"
    # test_intuitive_planner_qwen_state_gpt4o_plan(sft_checkpoint_path=None)  # qwen state zs  # viscam 8
    # test_intuitive_planner_qwen_state_gpt4o_plan(base_cfg_path=base_cfg_path, predictor_cfg_path=predictor_cfg_path, sft_checkpoint_path=sft_checkpoint_path, output_dir=output_dir, data_dir=data_dir, segmentation_version_name=segmentation_version_name, operator_version_name=operator_version_name, new_fps=new_fps, language_goal=language_goal)  # qwen state finetuned  # viscam 10
    # test_intuitive_planner_qwen_state_gpt4o_plan_new(base_cfg_path=base_cfg_path, predictor_cfg_path=predictor_cfg_path, sft_checkpoint_path=sft_checkpoint_path, output_dir=output_dir, data_dir=data_dir, segmentation_version_name=segmentation_version_name, operator_version_name=operator_version_name, new_fps=new_fps, language_goal=language_goal)  # qwen state finetuned  # viscam 10
