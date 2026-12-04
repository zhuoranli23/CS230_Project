# Typed Planner Format Compatibility

## Input and output contracts

| Planner | Image | Belief state | Catalog | Prediction |
| --- | --- | --- | --- | --- |
| Normal VLM | Yes | Yes | Full definitions and execution metadata | Typed state-action trajectory |
| Abstract world model | No | Yes | Full definitions and execution metadata | Typed state-action trajectory |
| Baseline | Yes | No | Names and execution metadata, no predicates | Names and selected execution types |

The six public prompt names and both formatter call signatures are unchanged.
History/no-history variants differ only in the history input. Catalog entries
are numbered text blocks; `execution_variants` lists alternative execution
forms of a single semantic action. Output actions choose `manuality` and, for
bimanual execution, `bimanual_type`. They do not output the variants array.
Legacy untyped entries retain their original name-only execution representation.
The terminal `goal is achieved` has no execution type. It keeps empty
precondition/effect lists for full-definition planners and only its name for
the baseline.

The abstract world model retains joint planning and complete state prediction,
applicability, effects, inertia, explicit negation, step-level self-correction,
and global trajectory checking. Its kitchen paired example opens a food
container and pours food from a ceramic plate, using the same initial state
and component catalog for AB with both hands or A then B with one hand.
Food on the paper plate persists in both rollouts: the shared food identity
can represent multiple portions at different locations. Exact positive/negative
contradictions remain forbidden, and unobserved food-location facts remain
unknown. World-model few-shot examples use kitchen actions, while the final
Output Format remains a generic typed template. VLM and baseline examples
are unchanged. Coordinated actions are not decomposable. Symbolic
composition does not by itself prove physical overlap feasible.

## Minimal integration

The fine-tuning script continues to call the existing formatters and prompts
directly. Typed manifests provide `video_names` for discovery; file loading,
conversation construction, training, JSON parsing/saving, and inference use
the original implementation. Baseline history and target projection retain
names and execution types while excluding predicates and state predictions.
Target expansion/provenance metadata is not inserted into user prompts.

There is no additional shared planner runtime, data validator, typed scoring,
retry feedback, split fingerprint, or token-length preflight in this update.
Inference saves complete typed JSON alongside the original action-name lists.
Evaluation still uses Presence, Extra Steps, and Ordering on those name lists;
these scores do not measure manuality accuracy. API defaults remain
`gpt-5.6-sol` with medium reasoning.

Unsloth, DDP, LoRA, collator, checkpoint handling, and split algorithms retain
their original behavior. Withheld splitting keeps all examples of each video
together, permits validation/test video overlap, and excludes their union
from training. Existing inference subsampling is unchanged. Configuration
files, hyperparameters, and withheld lists were not modified. In particular,
the earlier `typed_bimanual_qwen3vl.yaml` example still specifies random;
it is not an implicit change to a user's configured withheld experiment.
Use the original CLI/configuration interface; the removed `--override` and
`run_post_training_inference` additions are not part of this implementation.

## CPU checks

Interface checks: focused interface checks and the full
32-video regression passed (3055 examples: 2000 both-hands and 1055 one-hand;
18330 conversations), original inference/JSON-save mocks, and withheld
cache reuse/overlap checks. The 46 existing typed trajectory/unification
tests also passed. These are CPU/interface checks, not model-accuracy scores.

Run from the repository root:

```bash
conda run -n paw python -m unittest \
  scripts.playground.llm_task_planning.test_typed_planner_formats -v
```

For a read-only full dataset regression, set `PAW_TYPED_DATASET` to the
generated `sub_sequences` directory and run the same command. This checks the
actual dataset class and conversation methods on every sample in all six
modes, and exercises withheld splitting with disposable split caches.

The tests extract the actual CPU-compatible functions/class from the training
script using Python AST, avoiding its CUDA/DDP launcher imports. Local/API
inference calls are mocked; no external model is called. These checks do not
claim GPU training, checkpoint reload, distributed hardware execution, or
learned planning accuracy has been tested. Upstream datasets and previous
experimental results are not regenerated or modified.
