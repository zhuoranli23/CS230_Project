# Fine-tuning and Inference for Vision-Language Models (VLMs)

This script provides a complete pipeline for fine-tuning and evaluating vision-language models on state classification (predicate evaluation) tasks using the Unsloth framework.

## Overview

The script enables training VLMs to answer binary questions about visual states: given an image and a natural language predicate (e.g., "the cup is on the table"), determine if the predicate is true or false.

## Usage

```bash
python finetune_unsloth.py --base_config_file path/to/base_config.yaml --config_file path/to/config.yaml
```

## Operation Modes

The script supports 4 main modes (specified in config):

1. **`finetune`**: Fine-tune a model on training data, then evaluate on test data
2. **`inference`**: Run inference using a pre-trained or fine-tuned model checkpoint
3. **`inference_gpt4`**: Run inference using GPT-4/GPT-4o for baseline comparison
4. **`visualization`**: Analyze per-predicate accuracies and generate visualizations of high/low performing predicates

## Generalization Types

The script supports 4 data split strategies:

- **`random`**: Random 80/20 split per predicate (standard evaluation)
- **`environment`**: Hold out the last environment for testing (cross-environment generalization)
- **`semantic`**: Split by semantic clusters using embedding-based clustering (semantic generalization)
- **`predicate_dir_leave_one_out`**: Leave one predicate directory out for testing

## Code Structure

### Core Classes

#### `PredicateDataset`
Loads and manages predicate classification datasets.

**Key Features:**
- Handles multiple environment directories
- Supports normalized and non-normalized folder structures
- Performs semantic clustering of predicates using OpenAI embeddings
- Creates train/test splits with caching support

**Key Methods:**
- `__init__()`: Load data from predicate directories
- `create_train_test_split()`: Generate train/test splits based on generalization type
- `get_ft_dataset()`: Prepare data in Unsloth training format
- `_perform_semantic_clustering()`: Cluster predicates semantically using embeddings

#### `UnslothVLMPredicator`
Wrapper for Unsloth vision-language models.

**Key Features:**
- Loads base models and LoRA adapters
- Supports both LoRA fine-tuning and full fine-tuning
- Handles inference with configurable generation parameters

**Key Methods:**
- `load_pretrained_model()`: Load base model and optional checkpoint
- `prepare_model_for_finetuning()`: Apply LoRA configuration
- `generate()`: Run inference on image + text prompt
- `finetune()`: Train model using SFTTrainer

### Main Functions

#### Training & Inference
- `run_inference()`: Run inference on dataset examples using fine-tuned model
- `run_inference_gpt4()`: Run inference using GPT-4/GPT-4o API
- `compute_scores()`: Calculate accuracy and classification metrics

#### Visualization
- `run_predicate_visualization()`: Analyze per-predicate performance with fine-tuned model
- `run_predicate_visualization_gpt4()`: Analyze per-predicate performance with GPT
- `plot_predicate_accuracy_histogram()`: Generate accuracy distribution plot
- `_create_predicate_visualizations()`: Create image folders for top/bottom performing predicates

### Utility Functions
- `convert_to_conversation()`: Format data into Unsloth conversation format
- `str_to_bool()`: Parse string labels to boolean values
- `get_gpu_memory_stats_*()`: Monitor GPU memory usage during training

## Prompt Template

The script uses a structured prompt template:

```
Given the image, determine if a natural language description of the state 
of the world as shown in the image is true or false.

Natural language description: {predicate}

Respond in JSON format: {"answer": "true"} or {"answer": "false"}
```

## Configuration

Configuration is specified via YAML files with the following main sections:

- **`DATASET`**: Dataset paths and loading parameters
  - `predicate_dir`: Path(s) to predicate directories
  - `clustering_file`: Path for semantic clustering cache
  
- **`TRAIN_TEST_SPLIT`**: Data splitting configuration
  - `generalization_type`: One of {random, environment, semantic, predicate_dir_leave_one_out}
  - `train_ratio`: Training set proportion (default: 0.8)
  - `save_dir`: Directory to cache train/test splits

- **`MODEL`**: Model loading configuration
  - `unsloth_model_cfg`: Model name and quantization settings
  - `sft_checkpoint_path`: Path to fine-tuned checkpoint (for inference)
  - `full_finetuning`: Whether to use full fine-tuning vs LoRA (default: false)

- **`FINETUNE`**: LoRA configuration (only for LoRA fine-tuning)
  - `r`, `lora_alpha`, `target_modules`: LoRA hyperparameters

- **`SFT`**: Training configuration
  - `num_train_epochs`, `per_device_train_batch_size`, `learning_rate`: Training hyperparameters
  - `output_dir`: Where to save checkpoints

- **`INFERENCE`**: Inference configuration
  - `verbose`: Print detailed outputs
  - `retry_times`: Number of retry attempts on failure
  - For visualization mode:
    - `evaluation_method`: "fine_tuned" or "gpt4"
    - `engine`: GPT engine name (if using gpt4)

## Output Structure

Results are saved in `experiment_dir` with timestamp-based folder names:

```
{experiment_dir}/{timestamp}_{generalization_type}_{mode}/
├── config.yaml                          # Saved configuration
├── predictions.pkl                      # Prediction results (inference/finetune modes)
├── scores_test.json                     # Test set metrics
├── scores_subsampled_train.json         # Training set metrics (same size as test)
├── predicate_accuracies.json            # Per-predicate accuracy (visualization mode)
├── predicate_accuracy_histogram.png     # Accuracy distribution plot
├── high_accuracy_predicates/            # Top 20 predicates
│   └── {predicate_name}/
│       ├── predicate_info.json
│       └── *_gt_{gt}_pred_{pred}.jpg    # Incorrectly predicted examples
├── low_accuracy_predicates/             # Bottom 20 predicates
│   └── {predicate_name}/
│       ├── predicate_info.json
│       └── *_gt_{gt}_pred_{pred}.jpg
└── sft_outputs/                         # Training checkpoints (finetune mode only)
    └── checkpoint-*/
```

## Dependencies

- `unsloth`: Fast fine-tuning framework
- `torch`, `transformers`, `peft`: Deep learning libraries
- `PIL`: Image processing
- `sklearn`: Clustering and metrics
- `openai`: GPT API and embeddings (for semantic clustering and GPT evaluation)
- `omegaconf`: Configuration management
- `tqdm`: Progress bars
- `matplotlib`: Plotting (optional, for histograms)

## Notes

- **Semantic clustering** requires OpenAI API key for computing embeddings and naming clusters
- **Train/test splits** are cached as pickle files to ensure reproducibility
- **GPU memory tracking** is automatically performed during fine-tuning
- **Visualization mode** analyzes the entire dataset without creating train/test splits
- **Failed predictions** are handled gracefully with retry logic

