# Typed-Bimanual Kitchen Fine-Tuning Splits

These three configurations use the same 32-video, 3,055-example dataset and
unchanged training hyperparameters. Each split assigns a complete video,
including both-hands and one-hand examples, to one side. Validation and test
intentionally contain the same videos and examples.

## Source Methods

The method definitions and the single-fridge-cycle clarification come from
[the original kitchen task design](codex://threads/019fa1aa-f0a3-70f3-94eb-6cc54da5f069).
Video membership was checked against
`/path/to/workspace/Downloads/Clean_Up_The_Kitchen/Method N` and the generated
dataset manifest. Videos below are in ascending recording-name order.

| Method | High-level plan | Videos |
| --- | --- | --- |
| 1 | Store food from paper plate; discard paper plate | IMG_5054, IMG_5056, IMG_5068, IMG_5073 |
| 2 | Store condiment; wash ceramic plate | IMG_5079, IMG_5081, IMG_5085, IMG_5090 |
| 3 | Store food from paper plate and condiment; discard paper plate; clean countertop | IMG_5113, IMG_5122, IMG_5123, IMG_5124 |
| 4 | Store food from ceramic plate; wash ceramic plate; clean countertop | IMG_5133, IMG_5134, IMG_5136, IMG_5137 |
| 5 | Store food from ceramic plate and condiment; wash ceramic plate | IMG_5149, IMG_5151, IMG_5156, IMG_5160 |
| 6 | Store food from both plates; discard paper plate; wash ceramic plate | IMG_5167, IMG_5168, IMG_5173, IMG_5176 |
| 7 | Store condiment; discard paper plate; wash ceramic plate; clean countertop | IMG_5184, IMG_5185, IMG_5186, IMG_5188 |
| 8 | Store food from both plates and condiment; discard paper plate; wash ceramic plate; clean countertop | IMG_5196, IMG_5197, IMG_5202, IMG_5209 |

"Store food and condiment" uses one fridge-opening cycle: open fridge and
store the food container, place ketchup in the already-open fridge, then
close the fridge. Condiment-only storage instead opens the fridge while
placing ketchup, then closes it. Both-plate food storage pours food from
both plates into one food container before closing the container.

## Selected Splits

| Configuration suffix | Withheld methods/videos | Training videos / examples | Validation = test videos / examples |
| --- | --- | --- | --- |
| `full_epochs.yaml` | All videos of Methods 4 and 6 | 24 / 2,116 | 8 / 939 |
| `full_epochs_compositional.yaml` | All videos of Methods 3, 5 and 8 | 20 / 1,663 | 12 / 1,392 |
| `full_epochs_all_data.yaml` | Last video of every method | 24 / 2,286 | 8 / 769 |

All filenames start with `qwen3vl_8b_instruct_bnb_4b_planner_tuned_`.

- **New Action Sequence:** Methods 4 and 6 have unseen complete sequences,
  while training retains ceramic-plate food storage through Method 5,
  both-plate food storage through Method 8, and all constituent strategies.
  This is sequence generalization over subtask selection/combinations, not
  a counterbalanced permutation benchmark with identical subtask sets.
- **New Strategy (Compositional Generalization):** withhold every method
  combining food storage and condiment storage. Training retains food-only
  storage (Methods 1, 4, 6) and condiment-only storage (Methods 2, 7), but not
  their shared-fridge composition. Holding out only Method 8 would leak the
  same composition through Methods 3 and 5. The unimanual condiment-transfer
  component is available in training through one-hand expansions.
- **All-data:** training contains three videos from each of the eight methods.
  The withheld videos are IMG_5073, IMG_5090, IMG_5124, IMG_5137, IMG_5160,
  IMG_5176, IMG_5188 and IMG_5209. This is video/layout withholding, not
  task-plan withholding. It still uses the existing `withheld` split mode.

| Setting | Training both-hands / one-hand | Validation = test both-hands / one-hand |
| --- | --- | --- |
| New Action Sequence | 1,380 / 736 | 620 / 319 |
| New Strategy | 1,100 / 563 | 900 / 492 |
| All-data | 1,497 / 789 | 503 / 266 |

Counts use the actual generated examples, not a uniform examples-per-video
assumption. The current IMG_5167 artifact has 11 top-level actions and 107
examples, while the other Method 6 artifacts have 12 actions and 128 examples
each. In particular, IMG_5167 has no separate ceramic-plate-to-container pour
action. This configuration change preserves its original Method 6 membership
and does not alter or re-audit segmentation or generated trajectories.

## Cluster Paths

`configs/base.yaml` supplies `base_dirs.data: /path/to/data`.
All three dataset paths resolve to:

```text
/path/to/data/clean_up_kitchen/experiments/typed_bimanual_planner_finetuning_32_videos_v1/sub_sequences
```

Experiment directories are isolated under:

```text
/path/to/data/clean_up_kitchen/experiments/plan_generation/new_action_sequence
/path/to/data/clean_up_kitchen/experiments/plan_generation/new_strategy_compositional
/path/to/data/clean_up_kitchen/experiments/plan_generation/all_data
```

Thus split caches and experiment outputs cannot accidentally be shared across
these settings. Model, LoRA, optimizer, epochs and inference settings are unchanged.

## Interpretation and Evaluation Scope

- All held-out action definitions, including nested components, occur in the
  corresponding training pool. The domain-wide catalog is also intentionally
  available. These are trajectory/strategy tests, not unseen-operator tests.
- Whole-video withholding does not make every short sub-trajectory novel.
  Shared subtasks and terminal examples can occur on both sides. The new
  shared-fridge strategy is absent from training demonstrations, but some
  held-out slices do not themselves exercise that strategy.
- Since validation and test overlap by request, test is not an independent
  untouched set after validation-based model or hyperparameter selection.
- The existing script defaults to at most **180 test examples** for post-training
  inference (`INFERENCE.subsampled_test_size`, default 180). This does not
  shrink the validation/test split itself. Full test inference would require
  explicitly setting that field to at least 939, 1392 or 769 respectively;
  this configuration update leaves the existing inference cap unchanged.
- For our abstract world-model planner, retain the launch flags
  `--planner_world_model --goal_from_action_sequence`. These YAMLs do not
  change the existing CLI selection of planner type or history mode.
- Configuration and split checks are CPU-only. They do not verify cluster
  filesystem availability, CUDA/DDP execution or learned planning performance.
