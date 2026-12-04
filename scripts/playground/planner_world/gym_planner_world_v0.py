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

def get_video_envs(data_dir=None, segmentation_version_name="temporal_segmentation_gemini_2.5_fps_20_hierarchical_semantic", operator_version_name="operators_gpt4o", new_fps=20, language_goal="have some hot water") -> List[VideoEnvironment]:

    temporal_segmentation_dir = os.path.join(data_dir, segmentation_version_name)
    operator_dir = os.path.join(data_dir, operator_version_name)

    fps = new_fps
    
    video_envs = []
    for video_name_file in os.listdir(temporal_segmentation_dir):
        if not video_name_file.endswith(".json"):
            continue
        video_name = video_name_file.split(".")[0]
        temporal_segmentation_json = os.path.join(temporal_segmentation_dir, video_name_file)
        operator_json = os.path.join(operator_dir, video_name + "_unified.json")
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

def run_intuitive_planner_on_gym_video_env(base_cfg_path=None, predictor_cfg_path=None, sft_predictor_checkpoint_path:Optional[str]=None, planner_cfg_path=None, sft_planner_checkpoint_path:Optional[str]=None, output_dir=None, data_dir=None, segmentation_version_name="temporal_segmentation_gemini_2.5_fps_20_hierarchical_semantic", operator_version_name="operators_gpt4o", new_fps=20, language_goal="have some hot water"):
    """
    Run the intuitive planner on the gym video environment.
    """
    base_cfg = OmegaConf.load(base_cfg_path)
    predictor_cfg = OmegaConf.load(predictor_cfg_path)
    predictor_cfg = OmegaConf.merge(base_cfg, predictor_cfg)
    planner_cfg = OmegaConf.load(planner_cfg_path)
    planner_cfg = OmegaConf.merge(base_cfg, planner_cfg)

    test_output_dir = os.path.join(output_dir, "run_intuitive_planner_on_gym_video_env")
    if "gpt" in predictor_cfg_path:
        test_output_dir += f"_predictor_gpt"
    elif "qwen" in predictor_cfg_path:
        if sft_predictor_checkpoint_path is not None:
            predictor_cfg.MODEL.sft_checkpoint_path = sft_predictor_checkpoint_path
            checkpoint_name = os.path.basename(sft_predictor_checkpoint_path)
            test_output_dir += f"_predictor_qwen_ft_{checkpoint_name}"
        else:
            predictor_cfg.MODEL.sft_checkpoint_path = sft_predictor_checkpoint_path
            test_output_dir += f"_predictor_qwen_zs"
    if "gpt" in planner_cfg_path:
        test_output_dir += f"_planner_gpt"
    elif "qwen" in planner_cfg_path:
        if sft_planner_checkpoint_path is not None:
            planner_cfg.MODEL.sft_checkpoint_path = sft_planner_checkpoint_path
            checkpoint_name = os.path.basename(sft_planner_checkpoint_path)
            test_output_dir += f"_planner_qwen_ft_{checkpoint_name}"
        else:
            planner_cfg.MODEL.sft_checkpoint_path = sft_planner_checkpoint_path
            test_output_dir += f"_planner_qwen_zs"

    test_output_dir += f"/{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    os.makedirs(test_output_dir, exist_ok=True)

    history_buffer_cfg = {"observation_low_history_length": 1, "observation_high_history_length": 1, "action_low_history_length": 0, "action_high_history_length": 100} # set action_high_history_length to very large to ensure we can record the full action history
    config = {"HISTORY_BUFFER": history_buffer_cfg, "operators_dir": os.path.join(data_dir, operator_version_name)} 
    planner = IntuitivePlanner(config, predictor_cfg, planner_cfg)

    # save planner config to a file
    with open(os.path.join(test_output_dir, "config.json"), "w") as f:
        json.dump(config, f, indent=4)
    OmegaConf.save(predictor_cfg, os.path.join(test_output_dir, "predictor_cfg.yaml"))
    OmegaConf.save(planner_cfg, os.path.join(test_output_dir, "planner_cfg.yaml"))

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
                    assert last_executed_action_high is not None, "Not at the initial step, last executed high-level action should not be None"
                    planner.belief_state_update(action_high=last_executed_action_high, verbose=True, log_dir=video_test_output_dir)
                
                # # Plan from current belief
                plan_action_names, plan_full_sequence, plan_step_dir = planner.plan_generation(language_goal=video_env.language_goal, verbose=True, log_dir=video_test_output_dir)

                # get gt plan
                gt_plan = video_env.get_current_gt_plan()
                if len(gt_plan) > 0:
                    gt_action = {"action_name": gt_plan[0].action["action_name"], "precondition": gt_plan[0].action["precondition"], "effect": gt_plan[0].action["effect"]}
                    gt_plan_list = [a.action["action_name"] for a in gt_plan]
                else:
                    gt_action = {"action_name": "goal is achieved", "precondition": [], "effect": []}
                    gt_plan_list = ["goal is achieved"]
                
                # compute metrics
                evaluation_without_gt_plan = get_selfrevision_evaluation(rgb, video_env.language_goal, plan_action_names, gt_plan_list)
                evaluation_with_gt_plan = get_selfrevision_evaluation(rgb, video_env.language_goal, plan_action_names, gt_plan_list)

                # save the predicated plan, gt plan, and evaluation
                with open(os.path.join(plan_step_dir, "predicted_plan_action_names.txt"), "w") as f:
                    json.dump(plan_action_names, f, indent=4)
                with open(os.path.join(plan_step_dir, "predicted_plan_full_sequence.txt"), "w") as f:
                    json.dump(plan_full_sequence, f, indent=4)
                with open(os.path.join(plan_step_dir, "gt_plan.txt"), "w") as f:
                    json.dump(gt_plan_list, f, indent=4)
                with open(os.path.join(plan_step_dir, "evaluation_without_gt_plan.json"), "w") as f:
                    json.dump(evaluation_without_gt_plan, f, indent=4)
                with open(os.path.join(plan_step_dir, "evaluation_with_gt_plan.txt"), "w") as f:
                    json.dump(evaluation_with_gt_plan, f, indent=4)
                
                # add the gt plan to the history buffer
                # TODO: use the predicted plan instead
                planner.history_buffer.create_and_add_action_high(action=gt_action, timestamp_start=current_timestamp)

            # call the policy using the history buffer
            # action_low = policy.predict(obs_hist, plan)
            
            # execute the low-level action
            obs = video_env.execute_low_level_action()
            # add the low-level action to the history buffer
            planner.history_buffer.create_and_add_action_low(action={"frame_index": frame_index}, timestamp=current_timestamp)

            frame_index += 1


if __name__ == "__main__":

    data_dir = "/path/to/data/boil_water/collection_c"
    segmentation_version_name = "temporal_segmentation_gemini_2.5_fps_20_hierarchical_semantic"
    operator_version_name = "test_planning_operators_gpt4o"
    new_fps = 20
    language_goal = "Heat water in a suitable container (e.g., kettle, pot, or mug) using an appropriate appliance (e.g., outlet, induction cooker, or microwave)."
    base_dir = "/path/to/data"
    base_cfg_path = os.path.join(base_dir, "configs/base.yaml")
    predictor_cfg_path = os.path.join(base_dir, "configs/predicate_classification/inference/generalization_random/gpt4o.yaml")
    sft_predictor_checkpoint_path = None
    planner_cfg_path = os.path.join(base_dir, "configs/plan_generation/inference/generalization_random/qwen3vl_8b_instruct_bnb_4b.yaml")
    sft_planner_checkpoint_path = "/path/to/data/boil_water/experiments/plan_generation/v16_213153_044531_random_12epoch/sft_outputs/checkpoint-132"

    output_dir = "/path/to/data/boil_water/experiments/test_planner_world_v0"

    run_intuitive_planner_on_gym_video_env(base_cfg_path=base_cfg_path, predictor_cfg_path=predictor_cfg_path, sft_predictor_checkpoint_path=sft_predictor_checkpoint_path, planner_cfg_path=planner_cfg_path, sft_planner_checkpoint_path=sft_planner_checkpoint_path, output_dir=output_dir, data_dir=data_dir, segmentation_version_name=segmentation_version_name, operator_version_name=operator_version_name, new_fps=new_fps, language_goal=language_goal)