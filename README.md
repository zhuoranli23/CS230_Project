# CS 230 Project Zhuoran Li

## Installation

Use a Linux environment with a CUDA-capable GPU for planner fine-tuning. Install FFmpeg and a PyTorch build compatible with the available driver, then run from the repository root:

```sh
python -m pip install -r requirements.txt
python -m pip install -e .
```

Set `OPENAI_API_KEY` and `GEMINI_API_KEY` in the environment for the corresponding model calls. Online visual grounding also uses `DDS_CLOUDAPI_TOKEN`. The repository contains source code and example configurations. Supply the videos, paired contact annotations, model access and local checkpoint paths for the domain being run.

## Running the pipeline

1. **Induce an abstract world model.** Point `PAW_DATA_DIR` to one domain containing prepared videos and contact annotations. The default pipeline writes its segmentation and consolidated action definitions under that directory.

   ```sh
   export PAW_DATA_DIR=/path/to/domain
   python scripts/playground/segment.py
   ```

2. **Generate planner supervision.** Reconstruct complete trajectories and goal-labeled subsequences from the induction outputs.

   ```sh
   python scripts/playground/planner_world/typed_bimanual_state_action_sequences.py \
     --data-dir "$PAW_DATA_DIR" \
     --segmentation-version-name temporal_segmentation_general_purpose_typed_bimanual_v1 \
     --operator-version-name operators_general_purpose_typed_bimanual_v1 \
     --output-dir "$PAW_DATA_DIR/planner_supervision" --task-goal "Heat water."
   ```

3. **Fine-tune the planner.** Set `base_dirs.data` in `configs/base.yaml` to the domain directory used above. The course example applies the selected LoRA and SFT hyperparameters to an 80/10/10 planning-example split. The splitter shuffles examples within each source task, so integer counts depend on group size. Archived domain configs include different held-out protocols, some with shared validation and test video IDs.

   ```sh
   python scripts/playground/finetune_unsloth_planner_pretraining.py \
     --base_config_file configs/base.yaml \
     --config_file configs/course/qwen3vl_8b_instruct_bnb_4b_planner_tuned.yaml \
     --is_baseline false --use_action_history false \
     --planner_world_model --goal_from_action_sequence
   ```

4. **Deploy the planner.** Update the checkpoint, data and operator paths in the deployment YAML. Start the local server and follow its instructions with the camera supplying new observations.

   ```sh
   python scripts/playground/planner_world/integrated_planning_server.py \
     --config_yaml configs/boil_water/online_planning/integrated_planning_ec2_intuitive_world_model_goal_from_action_sequence.yaml \
     --host 127.0.0.1
   ```

[MIT License](LICENSE)
