import os
import argparse
import sys

import random
import pickle
import datetime
import json
import hashlib
import torch
import time
import shutil
import copy

from typing import Optional, Any, List, Dict

from omegaconf import OmegaConf, ListConfig
import numpy as np
from PIL import Image
from tqdm import tqdm
from collections import defaultdict
from sklearn.metrics import classification_report

# --------------------------- DDP bootstrap ---------------------------
# This script is intended to be launched via:
#   torchrun --nproc_per_node N_GPUS finetune_unsloth_planner_pretraining.py ...
# or:
#   accelerate launch ...
LOCAL_RANK = int(os.environ.get("LOCAL_RANK", 0))
RANK = int(os.environ.get("RANK", 0))
WORLD_SIZE = int(os.environ.get("WORLD_SIZE", 1))
IS_DIST = WORLD_SIZE > 1
_GLOO_GROUP = None

if IS_DIST:
    if not torch.distributed.is_initialized():
        if torch.cuda.is_available():
            torch.cuda.set_device(LOCAL_RANK)
            _DIST_BACKEND = "nccl"
        else:
            _DIST_BACKEND = "gloo"
        # Long inference runs can exceed NCCL's default 10-minute timeout.
        # Make the timeout configurable to avoid all_gather timeouts at the end of inference.
        _DDP_TIMEOUT_MIN = int(os.environ.get("PAW_DDP_TIMEOUT_MINUTES", "720"))
        torch.distributed.init_process_group(
            backend=_DIST_BACKEND,
            init_method="env://",
            timeout=datetime.timedelta(minutes=_DDP_TIMEOUT_MIN),
        )
    else:
        if torch.cuda.is_available():
            torch.cuda.set_device(LOCAL_RANK)


def is_rank0() -> bool:
    return RANK == 0


def rank0_print(*args, **kwargs):
    if is_rank0():
        print(*args, **kwargs)


def ddp_barrier(group=None):
    if IS_DIST and torch.distributed.is_initialized():
        if group is not None:
            torch.distributed.barrier(group=group)
        else:
            torch.distributed.barrier()


def rank0_makedirs(path: str, exist_ok: bool = True):
    """Create directories only on rank0, then synchronize."""
    if (not IS_DIST) or is_rank0():
        os.makedirs(path, exist_ok=exist_ok)
    ddp_barrier()


def ddp_broadcast_object(obj, src: int = 0):
    """Broadcast a picklable Python object from src to all ranks."""
    if not (IS_DIST and torch.distributed.is_initialized()):
        return obj
    obj_list = [obj if RANK == src else None]
    torch.distributed.broadcast_object_list(obj_list, src=src)
    return obj_list[0]


def ddp_all_gather_object(obj, group=None):
    """All-gather a picklable Python object from all ranks -> list[object]."""
    if not (IS_DIST and torch.distributed.is_initialized()):
        return [obj]
    object_list = [None for _ in range(WORLD_SIZE)]
    if group is not None:
        torch.distributed.all_gather_object(object_list, obj, group=group)
    else:
        torch.distributed.all_gather_object(object_list, obj)
    return object_list


def get_local_torch_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda", torch.cuda.current_device())
    return torch.device("cpu")


def get_gloo_group():
    """Create/get a GLOO process group for CPU-only collectives."""
    global _GLOO_GROUP
    if _GLOO_GROUP is None and IS_DIST and torch.distributed.is_initialized():
        try:
            _GLOO_GROUP = torch.distributed.new_group(backend="gloo")
            rank0_print("[DDP] Created GLOO group for GPT inference gather.")
        except Exception as e:
            rank0_print(f"[DDP] Failed to create GLOO group: {e}. Falling back to default group.")
            _GLOO_GROUP = None
    return _GLOO_GROUP


def filter_invalid_image_indices(
    plan_dataset,
    idxs,
    split_name: str,
    experiment_dir: str = "",
):
    """Filter out indices with unreadable/truncated images (DDP-safe)."""
    if not idxs:
        return idxs

    if IS_DIST and torch.distributed.is_initialized():
        valid_idxs = None
        invalid_records = None
        if is_rank0():
            valid_idxs, invalid_records = plan_dataset.filter_indices_with_valid_images(
                idxs, desc=f"Validating {split_name} images"
            )
        valid_idxs = ddp_broadcast_object(valid_idxs, src=0)

        if is_rank0() and invalid_records:
            if experiment_dir:
                bad_path = os.path.join(experiment_dir, f"bad_images_{split_name}.txt")
                with open(bad_path, "w") as f:
                    for rec in invalid_records:
                        f.write(f"{rec['idx']}\t{rec['path']}\t{rec['error']}\n")
                rank0_print(f"[Data] Logged {len(invalid_records)} bad {split_name} images to {bad_path}")
            rank0_print(
                f"[Data] Filtered {split_name}: kept {len(valid_idxs)} / {len(idxs)}"
            )
        return valid_idxs

    # Single-process
    valid_idxs, invalid_records = plan_dataset.filter_indices_with_valid_images(
        idxs, desc=f"Validating {split_name} images"
    )
    if invalid_records:
        if experiment_dir:
            bad_path = os.path.join(experiment_dir, f"bad_images_{split_name}.txt")
            with open(bad_path, "w") as f:
                for rec in invalid_records:
                    f.write(f"{rec['idx']}\t{rec['path']}\t{rec['error']}\n")
            rank0_print(f"[Data] Logged {len(invalid_records)} bad {split_name} images to {bad_path}")
        rank0_print(
            f"[Data] Filtered {split_name}: kept {len(valid_idxs)} / {len(idxs)}"
        )
    return valid_idxs


# Disable Unsloth compilation to avoid hanging in multi-process launches.
# See: https://unsloth.ai/docs/basics/multi-gpu-training-with-unsloth
os.environ["UNSLOTH_COMPILE_DISABLE"] = "1"


# =====================================================================
# ESSENTIAL PATCH: Fix Unsloth gradient checkpointing for DDP (Vision)
# Copied & adapted from scripts/playground/unsloth_ddp_example.py
# =====================================================================
def patch_unsloth_gradient_checkpointing():
    """Minimal patch to fix DDP reentrant backward issue for Unsloth vision models."""
    try:
        import unsloth_zoo.gradient_checkpointing as unsloth_gc
        if hasattr(unsloth_gc, "Unsloth_Gradient_Checkpointer"):
            CheckpointerClass = unsloth_gc.Unsloth_Gradient_Checkpointer
            original_backward = CheckpointerClass.backward

            @staticmethod
            def patched_backward(ctx, *args):
                """Skip nested backward call in DDP mode."""
                if WORLD_SIZE > 1 and torch.distributed.is_initialized():
                    original_torch_backward = torch.autograd.backward

                    def patched_torch_backward(*args, **kwargs):
                        return  # Skip nested backward - gradients flow naturally

                    torch.autograd.backward = patched_torch_backward
                    result = original_backward(ctx, *args)
                    torch.autograd.backward = original_torch_backward
                    return result
                else:
                    return original_backward(ctx, *args)

            CheckpointerClass.backward = patched_backward
            rank0_print("[Patch] ✅ Fixed Unsloth gradient checkpointing for DDP (vision)")
    except Exception as e:
        rank0_print(f"[Patch] ⚠️ Could not patch Unsloth gradient checkpointing: {e}")


try:
    import matplotlib.pyplot as plt
    import matplotlib
    matplotlib.use('Agg')  # Use non-interactive backend for server environments
    MATPLOTLIB_AVAILABLE = True
except ImportError as e:
    rank0_print(f"Warning: matplotlib not available: {e}")
    rank0_print("Histogram plots will be skipped")
    MATPLOTLIB_AVAILABLE = False

# Patch before importing unsloth
try:
    patch_unsloth_gradient_checkpointing()
except Exception:
    pass

try:
    from unsloth import FastVisionModel # FastLanguageModel for LLMs
    from unsloth.trainer import UnslothVisionDataCollator
    UNSLOTH_AVAILABLE = True

except Exception as e:
    UNSLOTH_AVAILABLE = False
    UNSLOTH_IMPORT_ERROR = e
    pass

if not UNSLOTH_AVAILABLE:
    raise ImportError(f"unsloth not available: {UNSLOTH_IMPORT_ERROR}")

# Patch again after import (safe no-op if already patched)
try:
    patch_unsloth_gradient_checkpointing()
except Exception:
    pass

from trl import SFTTrainer, SFTConfig
from peft import PeftModel  # For loading LoRA adapters from checkpoints
from transformers import EarlyStoppingCallback

try:
    from openai import OpenAI
    from sklearn.cluster import AgglomerativeClustering
    CLUSTERING_AVAILABLE = True
except ImportError as e:
    rank0_print(f"Warning: Clustering dependencies not available: {e}")
    rank0_print("Semantic clustering will fall back to single-predicate clusters")
    CLUSTERING_AVAILABLE = False

import paw.utils.env  # import api keys
from paw.foundation_model.gpt import get_chat_completions, paraphrase_negation, multimodal_query, create_jsonl_file, upload_finetuning_file
from paw.foundation_model.gpt_async import multimodal_query_parallel_sync
from paw.foundation_model.parsing import parse_json, extract_python_program

from llm_task_planning.llm_task_planning import load_operators, create_operators_str, create_operators_str_no_pre_eff
import llm_task_planning.llm_task_planning as llm_task_planning
from planner_world.evaluation import get_selfrevision_evaluation


# ================================
# utils
# ================================

def convert_to_conversation(prompt, image, output, include_image: bool = True):
    """Convert prompt/input/output to conversation format for fine-tuning."""
    user_content = [{"type": "text", "text": prompt}]
    if include_image:
        user_content.append({"type": "image", "image": image})

    conversation = [
        {"role": "user", "content": user_content},
        {"role": "assistant", "content": [{"type": "text", "text": output}]},
    ]
    return {"messages": conversation}


def build_planner_prompt(
    example: Dict[str, Any],
    is_baseline: bool,
    use_action_history: bool,
    planner_world_model: bool,
) -> str:
    """Build planner prompt according to behavior flags."""
    if not is_baseline:
        if planner_world_model:
            if use_action_history:
                return llm_task_planning.ABSTRACT_WORLD_MODEL_TASK_PLANNING_PROMPT.format(
                    initial_state=example["belief_state"],
                    language_goal=example["goal"],
                    prev_actions=example["action_history"],
                    operators=example["action_catalog"],
                )
            return llm_task_planning.ABSTRACT_WORLD_MODEL_NOHISTORY_TASK_PLANNING_PROMPT.format(
                initial_state=example["belief_state"],
                language_goal=example["goal"],
                operators=example["action_catalog"],
            )

        if use_action_history:
            return llm_task_planning.VLM_TASK_PLANNING_PROMPT.format(
                initial_state=example["belief_state"],
                language_goal=example["goal"],
                prev_actions=example["action_history"],
                operators=example["action_catalog"],
            )
        return llm_task_planning.VLM_NOHISTORY_TASK_PLANNING_PROMPT.format(
            initial_state=example["belief_state"],
            language_goal=example["goal"],
            operators=example["action_catalog"],
        )

    if use_action_history:
        return llm_task_planning.BASELINE_NOPREEFF_TASK_PLANNING_PROMPT.format(
            language_goal=example["goal"],
            prev_actions=example["action_history"],
            operators=example["action_catalog"],
        )
    return llm_task_planning.BASELINE_NOPREEFF_NOHISTORY_TASK_PLANNING_PROMPT.format(
        language_goal=example["goal"],
        operators=example["action_catalog"],
    )

def get_gpu_memory_stats_before_finetuning(device: Optional[torch.device] = None):
    """Return (start_reserved_gb, total_memory_gb) for the current rank's GPU."""
    if not torch.cuda.is_available():
        return 0.0, 0.0

    device = device or get_local_torch_device()
    device_idx = device.index if device.type == "cuda" else torch.cuda.current_device()
    gpu_stats = torch.cuda.get_device_properties(device_idx)
    start_gpu_memory = round(torch.cuda.max_memory_reserved(device_idx) / 1024 / 1024 / 1024, 3)
    max_memory = round(gpu_stats.total_memory / 1024 / 1024 / 1024, 3)
    rank0_print(f"GPU[{device_idx}] = {gpu_stats.name}. Max memory = {max_memory} GB.")
    rank0_print(f"GPU[{device_idx}] reserved at start = {start_gpu_memory} GB.")
    return start_gpu_memory, max_memory

def get_gpu_memory_stats_after_finetuning(
    trainer_stats,
    start_gpu_memory: float,
    max_memory: float,
    device: Optional[torch.device] = None,
):
    """Print peak reserved memory stats for the current rank's GPU (rank0 only)."""
    if not torch.cuda.is_available():
        return

    device = device or get_local_torch_device()
    device_idx = device.index if device.type == "cuda" else torch.cuda.current_device()
    used_memory = round(torch.cuda.max_memory_reserved(device_idx) / 1024 / 1024 / 1024, 3)
    used_memory_for_lora = round(used_memory - start_gpu_memory, 3)
    used_percentage = round(used_memory / max_memory * 100, 3) if max_memory else 0.0
    lora_percentage = round(used_memory_for_lora / max_memory * 100, 3) if max_memory else 0.0

    rank0_print(f"{trainer_stats.metrics.get('train_runtime', 0)} seconds used for training.")
    rank0_print(f"{round(trainer_stats.metrics.get('train_runtime', 0)/60, 2)} minutes used for training.")
    rank0_print(f"GPU[{device_idx}] peak reserved memory = {used_memory} GB.")
    rank0_print(f"GPU[{device_idx}] peak reserved memory for training = {used_memory_for_lora} GB.")
    rank0_print(f"GPU[{device_idx}] peak reserved memory % of max memory = {used_percentage} %.")
    rank0_print(f"GPU[{device_idx}] peak reserved memory for training % of max memory = {lora_percentage} %.")


# ================================
# load data
# ================================

class PlanDataset:
    """Dataset class for loading task planning data."""
    
    def __init__(
        self,
        dataset_path=None,
        dataset_paths=None,
        verbose: bool = False,
        is_baseline: bool = False,
        use_action_history: bool = True,
        planner_world_model: bool = False,
        goal_from_action_sequence: bool = False,
        goal_from_state_summary: bool = False,
    ):
        """
        Initialize PlanDataset.
        
        Args:
            dataset_path: Single dataset path for cross-validation
            dataset_paths: List of dataset paths for new-data generalization
            verbose: Whether to print verbose information
        """
        self.examples = []
        self.task_ids = set()
        self.dataset_ids = set()

        # NOTE: baseline uses action names and available execution metadata, without predicates or belief states.
        #       if is_baseline is False, the model is the normal model: use preconditions and effects for all operators in all places (e.g., action catalog, action history, ground-truth plan); also, use the belief state in the prompt to generate the plan
        self.is_baseline = is_baseline

        # NOTE: if use_action_history is True, the model will use the action history in the prompt to generate the plan
        #       if use_action_history is False, the model will not use the action history in the prompt to generate the plan
        self.use_action_history = use_action_history

        # NOTE: planner_world_model is a special non-baseline planner type.
        if is_baseline and planner_world_model:
            raise ValueError("planner_world_model can only be used when is_baseline is False.")
        self.planner_world_model = planner_world_model

        # NOTE: exactly one goal source flag must be enabled.
        if goal_from_action_sequence == goal_from_state_summary:
            raise ValueError(
                "Exactly one of goal_from_action_sequence or goal_from_state_summary must be True."
            )
        self.goal_from_action_sequence = goal_from_action_sequence
        self.goal_from_state_summary = goal_from_state_summary
        self.goal_filename = (
            "goal_from_action_sequence.json"
            if self.goal_from_action_sequence
            else "goal_from_belief_state.json"
        )

        # Handle both single dataset (cross-validation) and multiple datasets (new-data)
        if dataset_path is not None:
            dataset_paths = [dataset_path]
        elif dataset_paths is not None:
            if isinstance(dataset_paths, str):
                dataset_paths = [dataset_paths]
            elif isinstance(dataset_paths, (list, ListConfig)):
                dataset_paths = list(dataset_paths)
            else:
                raise ValueError("dataset_paths must be either a string or a list of strings")
        else:
            raise ValueError("Either dataset_path or dataset_paths must be provided")
        
        # Load data from all datasets
        for dataset_dir in dataset_paths:
            self._load_dataset(dataset_dir, verbose)
        
        self.task_ids = sorted(list(self.task_ids))
        self.dataset_ids = sorted(list(self.dataset_ids))
        
        if verbose:
            print(f"Loaded {len(self.dataset_ids)} datasets: {self.dataset_ids}")
            print(f"Loaded {len(self.task_ids)} task IDs: {self.task_ids}")
            print(f"Loaded {len(self.examples)} plan examples")
            
            # Print dataset distribution
            dataset_counts = {}
            for example in self.examples:
                dataset_id = example["dataset_id"]
                dataset_counts[dataset_id] = dataset_counts.get(dataset_id, 0) + 1
            print("Dataset distribution:")
            for dataset_id, count in dataset_counts.items():
                print(f"  {dataset_id}: {count} examples")
    
    def _load_dataset(self, dataset_dir, verbose):
        """Load data from a single dataset directory."""
        if not os.path.exists(dataset_dir):
            raise ValueError(f"Dataset directory does not exist: {dataset_dir}")
        
        # Extract dataset ID from path
        dataset_id = os.path.basename(dataset_dir.rstrip('/'))
        self.dataset_ids.add(dataset_id)

        # Typed manifests identify videos without requiring an IMG_ filename prefix.
        manifest_path = os.path.join(dataset_dir, "manifest.json")
        manifest = {}
        if os.path.isfile(manifest_path):
            with open(manifest_path, "r") as f:
                manifest = json.load(f)

        task_folders = []
        if str(manifest.get("version", "")).startswith("general-purpose-typed-bimanual-subsequences-"):
            task_folders = manifest["video_names"]
        else:
            for item in os.listdir(dataset_dir):
                if item.startswith("IMG_") and os.path.isdir(os.path.join(dataset_dir, item)):
                    task_folders.append(item)
                elif "_to_" in item and os.path.isdir(os.path.join(dataset_dir, item)):
                    task_folders.append(item)
        
        task_folders = sorted(task_folders)
        
        if verbose:
            print(f"Loading dataset {dataset_id} with {len(task_folders)} tasks")
        
        # Load plan examples from each task folder
        task_iter = tqdm(
            task_folders,
            desc=f"Loading dataset {dataset_id} tasks",
            disable=(IS_DIST and not is_rank0()),
        )
        for task_folder in task_iter:
            task_id = task_folder
            self.task_ids.add(task_id)
            task_path = os.path.join(dataset_dir, task_folder)
            
            # Find all plan sequence folders (plan_step_X_to_plan_step_Y)
            plan_folders = []
            for item in os.listdir(task_path):
                if item.startswith("plan_step_") and "_to_plan_step_" in item and os.path.isdir(os.path.join(task_path, item)):
                    plan_folders.append(item)
            
            plan_folders = sorted(plan_folders)
            
            # Load each plan example
            for plan_folder in plan_folders:
                plan_path = os.path.join(task_path, plan_folder)
                
                # Check required files exist
                required_files = [
                    "action_history.json",
                    "belief_state.json", 
                    "img_current_observation.png",
                    self.goal_filename,
                    "state_action_sequence.json"
                ]
                
                if not all(os.path.exists(os.path.join(plan_path, f)) for f in required_files):
                    if verbose:
                        print(f"Skipping incomplete plan example: {plan_path}")
                    continue
                
                # Load plan example data
                try:
                    action_catalog_path = os.path.join(plan_path, "action_catalog.json")
                    if not os.path.exists(action_catalog_path):
                        raise ValueError(f"Action catalog file not found: {action_catalog_path}")
                    with open(action_catalog_path, "r") as f:
                        action_catalog_data = json.load(f)
                        # Baseline keeps names and execution metadata, without preconditions/effects.
                        # if is_baseline is False (the normal model), use preconditions and effects for all operators
                        action_catalog = create_operators_str(action_catalog_data) if not self.is_baseline else create_operators_str_no_pre_eff(action_catalog_data)

                    with open(os.path.join(plan_path, "action_history.json"), "r") as f:
                        action_history_data = json.load(f)
                        # Baseline keeps names and execution metadata, without preconditions/effects.
                        # if is_baseline is False (the normal model), use preconditions and effects for all operators
                        if self.is_baseline:
                            action_history_data = [
                                {key: action[key] for key in ("action_name", "manuality", "bimanual_type") if key in action}
                                for action in action_history_data
                            ] if action_history_data else []
                        action_history = json.dumps(action_history_data, indent=4)
                    
                    with open(os.path.join(plan_path, "belief_state.json"), "r") as f:
                        belief_state_data = json.load(f)
                        belief_state = json.dumps(belief_state_data, indent=4)
                    
                    with open(os.path.join(plan_path, self.goal_filename), "r") as f:
                        goal_data = json.load(f)
                        goal = goal_data["language_goal"]
                    
                    with open(os.path.join(plan_path, "state_action_sequence.json"), "r") as f:
                        gt_plan_data = json.load(f)
                        if self.is_baseline:
                            gt_plan_data = [
                                {"action": {key: pair["action"][key] for key in ("action_name", "manuality", "bimanual_type") if key in pair["action"]}}
                                for pair in gt_plan_data
                            ] if gt_plan_data else []
                        gt_plan = json.dumps(gt_plan_data, indent=4)
                    
                    img_observation_file = os.path.join(plan_path, "img_current_observation.png")
                    
                    example = {
                        "img_observation_file": img_observation_file,
                        "action_history": action_history,
                        "belief_state": belief_state,
                        "goal": goal,
                        "gt_plan": gt_plan,
                        "task_id": task_id,
                        "dataset_id": dataset_id,
                        "action_catalog": action_catalog,
                        "plan_folder": plan_folder
                    }
                    
                    self.examples.append(example)
                
                except Exception as e:
                    if verbose:
                        print(f"Error loading plan example {plan_path}: {e}")
                    continue
    
    def get_ft_dataset(self, idxs):
        """Prepare fine-tuning dataset from given indices."""
        ft_dataset = []
        for idx in tqdm(idxs, desc="Preparing training data for plan generation"):
            example = self.examples[idx]
            image = None
            if not self.planner_world_model:
                # Fully load image into memory to avoid lazy I/O issues in dataloader workers.
                with Image.open(example["img_observation_file"]) as img:
                    image = img.convert("RGB")

            # Format the task planning prompt
            prompt_str = build_planner_prompt(
                example,
                is_baseline=self.is_baseline,
                use_action_history=self.use_action_history,
                planner_world_model=self.planner_world_model,
            )
            
            # Format the ground truth output
            output_str = "```json\n" + example["gt_plan"] + "\n```"
            
            # Convert the prompt and output to conversation format for fine-tuning
            ft_dataset.append(
                convert_to_conversation(
                    prompt_str,
                    image,
                    output_str,
                    include_image=(not self.planner_world_model),
                )
            )
        
        return ft_dataset
    
    def __len__(self):
        return len(self.examples)

    @staticmethod
    def _format_ratio(value: float) -> str:
        return f"{value:.6f}".rstrip("0").rstrip(".")

    @staticmethod
    def _hash_task_ids(task_ids) -> str:
        if not task_ids:
            return "none"
        joined = "\n".join(sorted(task_ids))
        return hashlib.sha1(joined.encode("utf-8")).hexdigest()[:10]

    def _resolve_random_split_ratios(self, **kwargs):
        """Resolve train/validation/test ratios for random split."""
        train_ratio = kwargs.get("train_ratio", None)
        validation_ratio = kwargs.get("validation_ratio", 0.0)
        test_ratio = kwargs.get("test_ratio", None)

        if train_ratio is None and test_ratio is None:
            if validation_ratio == 0.0:
                train_ratio = 0.8
                test_ratio = 0.2
            else:
                train_ratio = 1.0 - validation_ratio
                test_ratio = 0.0
        elif train_ratio is None:
            train_ratio = 1.0 - validation_ratio - test_ratio
        elif test_ratio is None:
            test_ratio = 1.0 - train_ratio - validation_ratio

        ratios = {
            "train_ratio": train_ratio,
            "validation_ratio": validation_ratio,
            "test_ratio": test_ratio,
        }

        for name, value in ratios.items():
            if value is None:
                raise ValueError(f"Missing {name} for random split")
            if value < 0:
                raise ValueError(f"{name} must be >= 0, got {value}")

        total = train_ratio + validation_ratio + test_ratio
        if abs(total - 1.0) > 1e-6:
            raise ValueError(
                f"Random split ratios must sum to 1.0, got {total:.6f} "
                f"(train={train_ratio}, val={validation_ratio}, test={test_ratio})"
            )

        return train_ratio, validation_ratio, test_ratio
    
    def _compute_train_test_split(self, generalization_type: str, random_seed: int, **kwargs):
        """Compute a split in-memory (no file I/O). Must be deterministic given random_seed."""
        random.seed(random_seed)

        if generalization_type == "cross_validation":
            folds = []
            for test_task_id in self.task_ids:
                train_idxs = []
                test_idxs = []

                for idx, example in enumerate(self.examples):
                    if example["task_id"] == test_task_id:
                        test_idxs.append(idx)
                    else:
                        train_idxs.append(idx)

                random.shuffle(train_idxs)
                random.shuffle(test_idxs)

                folds.append({
                    "test_task_id": test_task_id,
                    "train_idxs": train_idxs,
                    "test_idxs": test_idxs,
                })

                rank0_print(
                    f"Fold {len(folds)}: Test task {test_task_id}, "
                    f"Train: {len(train_idxs)}, Test: {len(test_idxs)}"
                )
            return folds

        if generalization_type == "new_data":
            if len(self.dataset_ids) < 2:
                raise ValueError("New data generalization requires at least 2 datasets")

            test_dataset_id = self.dataset_ids[-1]
            train_dataset_ids = self.dataset_ids[:-1]

            train_idxs = []
            test_idxs = []
            for idx, example in enumerate(self.examples):
                if example["dataset_id"] == test_dataset_id:
                    test_idxs.append(idx)
                else:
                    train_idxs.append(idx)

            random.shuffle(train_idxs)
            random.shuffle(test_idxs)

            rank0_print(f"New data split: Test dataset {test_dataset_id}, Train datasets {train_dataset_ids}")
            rank0_print(f"Train: {len(train_idxs)}, Test: {len(test_idxs)}")

            return {
                "test_dataset_id": test_dataset_id,
                "train_dataset_ids": train_dataset_ids,
                "train_idxs": train_idxs,
                "test_idxs": test_idxs,
            }

        if generalization_type == "withheld":
            test_task_ids = kwargs.get("test_task_ids", None)
            if not test_task_ids:
                raise ValueError("Withheld generalization requires test_task_ids in config")

            validation_task_ids = kwargs.get("validation_task_ids", []) or []

            # Deduplicate while preserving order from config
            test_task_ids = list(dict.fromkeys(test_task_ids))
            validation_task_ids = list(dict.fromkeys(validation_task_ids))
            test_task_id_set = set(test_task_ids)
            validation_task_id_set = set(validation_task_ids)
            all_task_ids = set(self.task_ids)

            unknown_test_ids = sorted(test_task_id_set - all_task_ids)
            unknown_val_ids = sorted(validation_task_id_set - all_task_ids)
            if unknown_test_ids or unknown_val_ids:
                raise ValueError(
                    f"Unknown task_ids in withheld split: "
                    f"test={unknown_test_ids}, val={unknown_val_ids}"
                )

            if test_task_id_set == all_task_ids:
                raise ValueError("Withheld split invalid: all task_ids are in test_task_ids")

            withheld_union = test_task_id_set | validation_task_id_set
            train_task_ids = sorted(all_task_ids - withheld_union)
            if not train_task_ids:
                raise ValueError("Withheld split invalid: no remaining task_ids for training")

            train_idxs = []
            val_idxs = []
            test_idxs = []

            for idx, example in enumerate(self.examples):
                task_id = example["task_id"]
                if task_id in test_task_id_set:
                    test_idxs.append(idx)
                if task_id in validation_task_id_set:
                    val_idxs.append(idx)
                if task_id not in withheld_union:
                    train_idxs.append(idx)

            random.shuffle(train_idxs)
            random.shuffle(val_idxs)
            random.shuffle(test_idxs)

            rank0_print(
                f"Withheld split: Train tasks={len(train_task_ids)}, "
                f"Val tasks={len(validation_task_ids)}, Test tasks={len(test_task_ids)}"
            )
            rank0_print(
                f"Withheld split counts: Train={len(train_idxs)}, "
                f"Val={len(val_idxs)}, Test={len(test_idxs)}"
            )

            return {
                "train_idxs": train_idxs,
                "val_idxs": val_idxs,
                "test_idxs": test_idxs,
                "test_task_ids": test_task_ids,
                "validation_task_ids": validation_task_ids,
                "train_task_ids": train_task_ids,
            }

        if generalization_type == "random":
            train_ratio, validation_ratio, test_ratio = self._resolve_random_split_ratios(**kwargs)

            # Group examples by task_id
            task_to_examples: Dict[str, List[int]] = {}
            for idx, example in enumerate(self.examples):
                task_id = example["task_id"]
                task_to_examples.setdefault(task_id, []).append(idx)

            train_idxs = []
            val_idxs = []
            test_idxs = []

            rank0_print(
                f"Random split with train_ratio={train_ratio}, "
                f"validation_ratio={validation_ratio}, test_ratio={test_ratio}"
            )
            for task_id, example_idxs in task_to_examples.items():
                random.shuffle(example_idxs)
                n_total = len(example_idxs)
                n_train = int(n_total * train_ratio)
                n_val = int(n_total * validation_ratio)
                n_test = n_total - n_train - n_val

                task_train_idxs = example_idxs[:n_train]
                task_val_idxs = example_idxs[n_train:n_train + n_val]
                task_test_idxs = example_idxs[n_train + n_val:]

                train_idxs.extend(task_train_idxs)
                val_idxs.extend(task_val_idxs)
                test_idxs.extend(task_test_idxs)

                rank0_print(
                    f"  Task {task_id}: {len(task_train_idxs)} train, "
                    f"{len(task_val_idxs)} val, {len(task_test_idxs)} test"
                )

            random.shuffle(train_idxs)
            random.shuffle(val_idxs)
            random.shuffle(test_idxs)
            rank0_print(
                f"Total: {len(train_idxs)} train, {len(val_idxs)} val, {len(test_idxs)} test"
            )

            return {
                "train_idxs": train_idxs,
                "val_idxs": val_idxs,
                "test_idxs": test_idxs,
                "train_ratio": train_ratio,
                "validation_ratio": validation_ratio,
                "test_ratio": test_ratio,
                "task_splits": {
                    task_id: {
                        "train": len([idx for idx in train_idxs if self.examples[idx]["task_id"] == task_id]),
                        "val": len([idx for idx in val_idxs if self.examples[idx]["task_id"] == task_id]),
                        "test": len([idx for idx in test_idxs if self.examples[idx]["task_id"] == task_id]),
                    }
                    for task_id in self.task_ids
                },
            }

        raise ValueError(f"Invalid generalization type: {generalization_type}")

    def create_train_test_split(
        self,
        generalization_type: str = "cross_validation",
        random_seed: int = 42,
        save_dir: str = "",
        **kwargs,
    ):
        """Create train/test split.

        DDP behavior:
        - Only rank0 touches filesystem (load/save split).
        - Split object is broadcast to all ranks.
        """
        # Construct save path (must match _try_load_existing_split)
        save_path = None
        if save_dir:
            if generalization_type in ("cross_validation", "new_data"):
                save_path = os.path.join(save_dir, f"{generalization_type}_{random_seed}.pkl")
            elif generalization_type == "withheld":
                test_task_ids = kwargs.get("test_task_ids", None)
                validation_task_ids = kwargs.get("validation_task_ids", []) or []
                if not test_task_ids:
                    raise ValueError("Withheld generalization requires test_task_ids in config")
                test_hash = self._hash_task_ids(test_task_ids)
                val_hash = self._hash_task_ids(validation_task_ids)
                save_path = os.path.join(
                    save_dir,
                    f"{generalization_type}_test{test_hash}_val{val_hash}_{random_seed}.pkl",
                )
            elif generalization_type == "random":
                train_ratio, validation_ratio, test_ratio = self._resolve_random_split_ratios(**kwargs)
                save_path = os.path.join(
                    save_dir,
                    f"{generalization_type}_"
                    f"{self._format_ratio(train_ratio)}_"
                    f"{self._format_ratio(validation_ratio)}_"
                    f"{self._format_ratio(test_ratio)}_"
                    f"{random_seed}.pkl",
                )

        if IS_DIST and torch.distributed.is_initialized():
            split_result = None

            if save_dir and is_rank0():
                os.makedirs(save_dir, exist_ok=True)
            ddp_barrier()

            if is_rank0():
                if save_dir:
                    existing_split = self._try_load_existing_split(
                        save_dir, generalization_type, random_seed, **kwargs
                    )
                    if existing_split is not None:
                        split_result = existing_split
                    else:
                        split_result = self._compute_train_test_split(generalization_type, random_seed, **kwargs)
                        if save_path:
                            with open(save_path, "wb") as f:
                                pickle.dump(split_result, f)
                            rank0_print(f"Saved train/test split to {save_path}")
                else:
                    split_result = self._compute_train_test_split(generalization_type, random_seed, **kwargs)

            split_result = ddp_broadcast_object(split_result, src=0)
            return split_result

        # Single-process behavior (original)
        random.seed(random_seed)
        if save_dir:
            os.makedirs(save_dir, exist_ok=True)
            existing_split = self._try_load_existing_split(save_dir, generalization_type, random_seed, **kwargs)
            if existing_split is not None:
                return existing_split

        split_result = self._compute_train_test_split(generalization_type, random_seed, **kwargs)
        if save_path:
            with open(save_path, "wb") as f:
                pickle.dump(split_result, f)
            rank0_print(f"Saved train/test split to {save_path}")

        return split_result
    
    def _try_load_existing_split(self, save_dir, generalization_type, random_seed, **kwargs):
        """Try to load existing train/test split if it exists and is valid."""
        
        # Construct save path based on generalization type
        if generalization_type == "cross_validation":
            save_path = os.path.join(save_dir, f"{generalization_type}_{random_seed}.pkl")
        elif generalization_type == "new_data":
            save_path = os.path.join(save_dir, f"{generalization_type}_{random_seed}.pkl")
        elif generalization_type == "withheld":
            test_task_ids = kwargs.get("test_task_ids", None)
            validation_task_ids = kwargs.get("validation_task_ids", []) or []
            if not test_task_ids:
                return None
            test_hash = self._hash_task_ids(test_task_ids)
            val_hash = self._hash_task_ids(validation_task_ids)
            save_path = os.path.join(
                save_dir,
                f"{generalization_type}_test{test_hash}_val{val_hash}_{random_seed}.pkl",
            )
        elif generalization_type == "random":
            train_ratio, validation_ratio, test_ratio = self._resolve_random_split_ratios(**kwargs)
            save_path = os.path.join(
                save_dir,
                f"{generalization_type}_"
                f"{self._format_ratio(train_ratio)}_"
                f"{self._format_ratio(validation_ratio)}_"
                f"{self._format_ratio(test_ratio)}_"
                f"{random_seed}.pkl",
            )
        else:
            return None
        
        if not os.path.exists(save_path):
            return None
        
        try:
            with open(save_path, "rb") as f:
                saved_split = pickle.load(f)
            
            # Validate the loaded split
            if self._validate_split(saved_split, generalization_type, **kwargs):
                print(f"Loaded valid train/test split from {save_path}")
                return saved_split
            else:
                print(f"Invalid train/test split found in {save_path}, creating new split")
                return None
                
        except Exception as e:
            print(f"Error loading split file {save_path}: {e}")
            print("Creating new train/test split")
            return None
    
    def _validate_split(self, saved_split, generalization_type, **kwargs):
        """Validate that the saved split is compatible with current dataset."""
        
        try:
            if generalization_type == "cross_validation":
                # Validate cross-validation folds
                if not isinstance(saved_split, list):
                    return False
                
                # Check number of folds matches number of tasks
                if len(saved_split) != len(self.task_ids):
                    return False
                
                # Check that all task IDs are covered
                test_task_ids = {fold["test_task_id"] for fold in saved_split}
                if test_task_ids != set(self.task_ids):
                    return False
                
                # Check total dataset size
                total_indices = set()
                for fold in saved_split:
                    total_indices.update(fold["train_idxs"])
                    total_indices.update(fold["test_idxs"])
                
                if len(total_indices) != len(self.examples):
                    return False
                
                # Check all indices are valid
                if total_indices and max(total_indices) >= len(self.examples):
                    return False
                
                return True
            
            elif generalization_type == "new_data":
                # Validate new data split
                required_keys = ["test_dataset_id", "train_dataset_ids", "train_idxs", "test_idxs"]
                if not all(key in saved_split for key in required_keys):
                    return False
                
                # Check dataset IDs match
                if saved_split["test_dataset_id"] not in self.dataset_ids:
                    return False
                
                if not all(did in self.dataset_ids for did in saved_split["train_dataset_ids"]):
                    return False
                
                # Check total dataset size
                total_indices = set(saved_split["train_idxs"] + saved_split["test_idxs"])
                if len(total_indices) != len(self.examples):
                    return False
                
                # Check all indices are valid
                if total_indices and max(total_indices) >= len(self.examples):
                    return False
                
                return True

            elif generalization_type == "withheld":
                # Validate withheld split
                required_keys = ["train_idxs", "test_idxs", "test_task_ids", "validation_task_ids"]
                validation_task_ids = kwargs.get("validation_task_ids", []) or []
                if validation_task_ids:
                    required_keys.append("val_idxs")
                if not all(key in saved_split for key in required_keys):
                    return False

                # Check test_task_ids match (order-insensitive)
                expected_test_task_ids = set(kwargs.get("test_task_ids", []))
                if not expected_test_task_ids:
                    return False
                if set(saved_split.get("test_task_ids", [])) != expected_test_task_ids:
                    return False
                if set(saved_split.get("validation_task_ids", [])) != set(validation_task_ids):
                    return False

                # Check total dataset size
                total_indices = set(
                    saved_split["train_idxs"]
                    + saved_split.get("val_idxs", [])
                    + saved_split["test_idxs"]
                )
                if len(total_indices) != len(self.examples):
                    return False

                # Check all indices are valid
                if total_indices and max(total_indices) >= len(self.examples):
                    return False

                # Check that test_idxs correspond to withheld tasks
                test_task_id_set = expected_test_task_ids
                for idx in saved_split["test_idxs"]:
                    if self.examples[idx]["task_id"] not in test_task_id_set:
                        return False

                # Check that val_idxs correspond to validation tasks (if any)
                validation_task_id_set = set(validation_task_ids)
                for idx in saved_split.get("val_idxs", []):
                    if self.examples[idx]["task_id"] not in validation_task_id_set:
                        return False

                # Ensure all examples are assigned to the correct splits
                test_idx_set = set(saved_split["test_idxs"])
                val_idx_set = set(saved_split.get("val_idxs", []))
                train_idx_set = set(saved_split["train_idxs"])
                for idx, example in enumerate(self.examples):
                    task_id = example["task_id"]
                    if task_id in test_task_id_set and idx not in test_idx_set:
                        return False
                    if task_id in validation_task_id_set and idx not in val_idx_set:
                        return False
                    if task_id not in (test_task_id_set | validation_task_id_set) and idx not in train_idx_set:
                        return False

                # Train must exclude all withheld task ids (test or validation)
                withheld_task_ids = test_task_id_set | validation_task_id_set
                for idx in saved_split["train_idxs"]:
                    if self.examples[idx]["task_id"] in withheld_task_ids:
                        return False

                return True
            
            elif generalization_type == "random":
                # Validate random split
                train_ratio, validation_ratio, test_ratio = self._resolve_random_split_ratios(**kwargs)
                required_keys = ["train_idxs", "test_idxs", "train_ratio", "validation_ratio", "test_ratio"]
                if validation_ratio > 0:
                    required_keys.append("val_idxs")
                if not all(key in saved_split for key in required_keys):
                    return False
                
                # Check train_ratio matches
                if abs(saved_split["train_ratio"] - train_ratio) > 1e-6:
                    return False
                if abs(saved_split.get("validation_ratio", 0.0) - validation_ratio) > 1e-6:
                    return False
                if abs(saved_split.get("test_ratio", 0.0) - test_ratio) > 1e-6:
                    return False
                
                # Check total dataset size
                if validation_ratio > 0:
                    total_indices = set(
                        saved_split["train_idxs"] + saved_split["val_idxs"] + saved_split["test_idxs"]
                    )
                else:
                    total_indices = set(saved_split["train_idxs"] + saved_split["test_idxs"])
                if len(total_indices) != len(self.examples):
                    return False
                
                # Check all indices are valid
                if total_indices and max(total_indices) >= len(self.examples):
                    return False
                
                # Check task splits if available
                if "task_splits" in saved_split:
                    saved_task_ids = set(saved_split["task_splits"].keys())
                    if saved_task_ids != set(self.task_ids):
                        return False
                
                return True
            
            else:
                return False
                
        except Exception as e:
            print(f"Error during split validation: {e}")
            return False
    
    def get_examples(self, idxs):
        """Get examples by indices."""
        return [self.examples[idx] for idx in idxs]

    def filter_indices_with_valid_images(self, idxs, desc: str = "Validating images"):
        """Return (valid_idxs, invalid_records) after attempting to open/convert images."""
        valid_idxs = []
        invalid_records = []
        for idx in tqdm(
            idxs,
            desc=desc,
            disable=(IS_DIST and not is_rank0()),
        ):
            image_path = self.examples[idx]["img_observation_file"]
            try:
                with Image.open(image_path) as img:
                    img.convert("RGB")
                valid_idxs.append(idx)
            except Exception as e:
                invalid_records.append(
                    {
                        "idx": idx,
                        "path": image_path,
                        "error": str(e),
                    }
                )
        return valid_idxs, invalid_records


# ================================
# VLM Planner
# ================================

class UnslothVLMPlanner:
    """VLM planner using Unsloth for task planning."""
    
    def __init__(self, unsloth_model_cfg, sft_checkpoint_path=None, device:str="cuda", verbose:bool=False):
        self.verbose = verbose
        self.sft_checkpoint_path = sft_checkpoint_path
        self.device = self._resolve_device(device)
        
        # Check if full_finetuning is specified in the config
        self.full_finetuning = getattr(unsloth_model_cfg, 'full_finetuning', False)
        self.model_name, self.model, self.tokenizer = self.load_pretrained_model(unsloth_model_cfg, sft_checkpoint_path)

    def _resolve_device(self, device: str) -> torch.device:
        """Resolve a per-rank device. In DDP, always pin to LOCAL_RANK."""
        if torch.cuda.is_available():
            if IS_DIST:
                return torch.device("cuda", LOCAL_RANK)
            # Single process: respect explicit cuda:{i} if provided, else current device
            if device and device.startswith("cuda:"):
                return torch.device(device)
            return get_local_torch_device()
        return torch.device("cpu")
    
    def load_pretrained_model(self, unsloth_model_cfg, sft_checkpoint_path=None):
        """Load pretrained model and tokenizer."""
        
        # Always load the base model first
        if self.verbose:
            print(f"Loading base model: {unsloth_model_cfg.model_name}")
        
        # Handle dtype parameter if present
        model_kwargs = dict(unsloth_model_cfg)
        dtype_name = model_kwargs.pop("dtype", None)
        dtype = getattr(torch, dtype_name) if dtype_name else None

        # IMPORTANT for DDP: ensure each rank loads onto its own local GPU.
        if torch.cuda.is_available():
            desired_device_map = {"": torch.cuda.current_device()}
            if IS_DIST:
                if "device_map" in model_kwargs and model_kwargs["device_map"] not in (None, desired_device_map):
                    rank0_print(
                        f"[DDP] Overriding unsloth_model_cfg.device_map={model_kwargs['device_map']} "
                        f"-> {desired_device_map} (DDP requires one full model replica per rank)"
                    )
                model_kwargs["device_map"] = desired_device_map
            else:
                model_kwargs.setdefault("device_map", desired_device_map)

        # model, tokenizer = FastVisionModel.from_pretrained(dtype=dtype, max_seq_length=10240, **model_kwargs)
        model, tokenizer = FastVisionModel.from_pretrained(dtype=dtype, **model_kwargs)

        if sft_checkpoint_path is not None:
            # Load LoRA adapters from SFT checkpoint on top of base model
            try:
                if self.verbose:
                    print(f"Loading LoRA adapters from checkpoint: {sft_checkpoint_path}")
                
                # Set is_trainable=True so LoRA adapters remain trainable when resuming finetuning.
                model = PeftModel.from_pretrained(
                    model,
                    sft_checkpoint_path,
                    is_trainable=True,
                )
                
                if self.verbose:
                    print("✅ Successfully loaded LoRA adapters from SFT checkpoint")
            except Exception as e:
                if self.verbose:
                    print(f"⚠️ Failed to load LoRA adapters from {sft_checkpoint_path}: {e}")
                    print("Proceeding with base model only...")
        
        # Extract model name from original config for display purposes
        original_model_name = unsloth_model_cfg.model_name if hasattr(unsloth_model_cfg, 'model_name') else unsloth_model_cfg.get('model_name', 'unknown')
        model_name = original_model_name.split("/")[-1]
        
        if self.verbose:
            print(f"Loaded model: {model_name}")
            print(f"Model config: {unsloth_model_cfg}")
            if sft_checkpoint_path is not None:
                print(f"With LoRA adapters from: {sft_checkpoint_path}")
        
        return model_name, model, tokenizer
    
    def prepare_model_for_finetuning(self, finetune_cfg, planner_world_model: bool = False):
        """Prepare model for fine-tuning."""
        finetune_cfg = dict(finetune_cfg)

        if planner_world_model and finetune_cfg.get("finetune_vision_layers", None) is not False:
            # In world-model mode we do not provide images, so vision adapters must stay frozen
            # to avoid unused trainable parameters under DDP.
            finetune_cfg["finetune_vision_layers"] = False
            rank0_print(
                "[Planner Behavior] planner_world_model=True -> overriding "
                "finetune_vision_layers=False for DDP-safe text-only training."
            )

        if not self.full_finetuning:
            if isinstance(self.model, PeftModel) or hasattr(self.model, "peft_config"):
                # Already has LoRA adapters (e.g., loaded from checkpoint); skip re-adding.
                rank0_print("LoRA adapters already present; skipping get_peft_model.")
            else:
                self.model = FastVisionModel.get_peft_model(self.model, **finetune_cfg)
        
        FastVisionModel.for_training(self.model)  # Enable for training!
    
    def generate(self, image, prompt, include_image: bool = True):
        """Generate output from image and prompt."""

        user_content = [{"type": "text", "text": prompt}]
        if include_image:
            user_content.insert(0, {"type": "image"})
        messages = [{"role": "user", "content": user_content}]

        input_text = self.tokenizer.apply_chat_template(messages, add_generation_prompt=True)
        if include_image:
            inputs = self.tokenizer(
                image,
                input_text,
                add_special_tokens=False,
                return_tensors="pt",
            ).to(self.device)
        else:
            inputs = self.tokenizer(
                images=None,
                text=input_text,
                add_special_tokens=False,
                return_tensors="pt",
            ).to(self.device)
        
        input_length = inputs["input_ids"].shape[1]
        
        FastVisionModel.for_inference(self.model)
        
        output = self.model.generate(**inputs, max_new_tokens=12288, use_cache=True, temperature=1.0, min_p=0.1)
        output_str = self.tokenizer.decode(output[0][input_length:], skip_special_tokens=True)
        
        return output_str

    def finetune(self, ft_dataset, sft_cfg, eval_dataset=None):
        """Fine-tune the model."""
        sft_cfg = dict(sft_cfg)
        # Safer defaults for DDP + LoRA + Unsloth checkpointing
        if IS_DIST:
            sft_cfg.setdefault("ddp_find_unused_parameters", False)
            # sft_cfg.setdefault("gradient_checkpointing", False)  # Unsloth handles this internally
            # sft_cfg.setdefault("dataloader_pin_memory", True)

        early_stopping = sft_cfg.pop("early_stopping", True)
        early_stopping_patience = sft_cfg.pop("early_stopping_patience", 10)
        early_stopping_threshold = sft_cfg.pop("early_stopping_threshold", 0.0)

        trainer = SFTTrainer(
            model=self.model,
            processing_class=self.tokenizer,  # TRL>=0.15 uses processing_class (vision-safe)
            data_collator=UnslothVisionDataCollator(self.model, self.tokenizer),  # Must use!
            train_dataset=ft_dataset,
            eval_dataset=eval_dataset,
            args=SFTConfig(**sft_cfg),
        )

        if eval_dataset is not None and early_stopping:
            trainer.add_callback(
                EarlyStoppingCallback(
                    early_stopping_patience=early_stopping_patience,
                    early_stopping_threshold=early_stopping_threshold,
                )
            )

        if eval_dataset is not None and sft_cfg.get("load_best_model_at_end", False):
            enable_cpu_safe_peft_adapter_reload(self.model)
            # Keep trainer reference patched as well in case wrappers/proxies are used.
            enable_cpu_safe_peft_adapter_reload(getattr(trainer, "model", self.model))
        
        start_gpu_memory, max_memory = get_gpu_memory_stats_before_finetuning(device=self.device)
        
        trainer_stats = trainer.train()
        
        get_gpu_memory_stats_after_finetuning(trainer_stats, start_gpu_memory, max_memory, device=self.device)
        
        return


def enable_cpu_safe_peft_adapter_reload(model):
    """Patch PEFT adapter loading to stage checkpoint weights on CPU first."""
    if not isinstance(model, PeftModel):
        return
    if getattr(model, "_paw_cpu_safe_adapter_reload_patch", False):
        return
    if not hasattr(model, "load_adapter"):
        return

    original_load_adapter = model.load_adapter

    def _load_adapter_cpu_safe(*args, **kwargs):
        kwargs.setdefault("torch_device", "cpu")
        try:
            return original_load_adapter(*args, **kwargs)
        except TypeError:
            # Backward-compatibility for older PEFT versions that may not accept torch_device.
            kwargs.pop("torch_device", None)
            return original_load_adapter(*args, **kwargs)

    model.load_adapter = _load_adapter_cpu_safe
    model._paw_cpu_safe_adapter_reload_patch = True
    rank0_print("[Patch] Enabled CPU-safe PEFT adapter reload for best-checkpoint loading.")


# ================================
# Inference and Evaluation
# ================================

def extract_action_sequence(plan):
    """Extract action names from a plan (state-action sequence)."""
    action_sequence = []
    try:
        for step in plan:
            if "action" in step and "action_name" in step["action"]:
                action_name = step["action"]["action_name"]
                # if action_name != "goal is achieved":  # Skip goal achievement action
                action_sequence.append(action_name)
    except Exception as e:
        rank0_print(f"Error extracting action sequence: {e}")
    return action_sequence


def _resolve_planner_behavior_flags(
    plan_dataset,
    is_baseline: Optional[bool],
    use_action_history: Optional[bool],
    planner_world_model: Optional[bool],
):
    """Resolve planner behavior flags from explicit args or dataset defaults."""
    resolved_is_baseline = (
        is_baseline if is_baseline is not None else getattr(plan_dataset, "is_baseline", False)
    )
    resolved_use_action_history = (
        use_action_history
        if use_action_history is not None
        else getattr(plan_dataset, "use_action_history", True)
    )
    resolved_planner_world_model = (
        planner_world_model
        if planner_world_model is not None
        else getattr(plan_dataset, "planner_world_model", False)
    )
    if resolved_is_baseline and resolved_planner_world_model:
        raise ValueError("planner_world_model can only be used when is_baseline is False.")
    return resolved_is_baseline, resolved_use_action_history, resolved_planner_world_model


def _coerce_bool(value, default: bool) -> bool:
    """Robustly coerce config/CLI values into booleans."""
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        value_lower = value.strip().lower()
        if value_lower in {"true", "1", "yes", "y", "t"}:
            return True
        if value_lower in {"false", "0", "no", "n", "f"}:
            return False
    raise ValueError(f"Invalid boolean value: {value}")


def run_inference(
    plan_dataset,
    data_idxs,
    planner,
    verbose: bool = False,
    retry_times: int = 3,
    save_dir: str = "",
    experiment_postfix: str = "",
    is_baseline: Optional[bool] = None,
    use_action_history: Optional[bool] = None,
    planner_world_model: Optional[bool] = None,
):
    """Run inference on plan examples using the fine-tuned planner."""
    is_baseline, use_action_history, planner_world_model = _resolve_planner_behavior_flags(
        plan_dataset, is_baseline, use_action_history, planner_world_model
    )

    results = []
    for example in tqdm(
        plan_dataset.get_examples(data_idxs),
        desc=f"Running inference on plan examples (rank={RANK})",
        disable=(IS_DIST and not is_rank0()),
    ):
        image = None
        if not planner_world_model:
            with Image.open(example["img_observation_file"]) as img:
                image = img.convert("RGB")

        # Format the task planning prompt
        prompt_str = build_planner_prompt(
            example,
            is_baseline=is_baseline,
            use_action_history=use_action_history,
            planner_world_model=planner_world_model,
        )
        
        gt_plan = json.loads(example["gt_plan"])
        
        if verbose:
            print("\\n\\ninput prompt:")
            print("-" * 20)
            print(prompt_str[:500] + "..." if len(prompt_str) > 500 else prompt_str)
            print("-" * 20)
        
        for _ in range(retry_times):
            try:
                output_str = planner.generate(
                    image,
                    prompt_str,
                    include_image=(not planner_world_model),
                )
                if verbose:
                    print("\\n\\noutput:")
                    print("-" * 20)
                    print(output_str)
                    print("-" * 20)
                
                # Parse the predicted plan
                pred_plan = parse_json(output_str)
                
                # Extract action sequences for evaluation
                gt_action_sequence = extract_action_sequence(gt_plan)
                pred_action_sequence = extract_action_sequence(pred_plan)
                
                if verbose:
                    print(f"GT action sequence: {gt_action_sequence}")
                    print(f"Pred action sequence: {pred_action_sequence}")
                
                data_point = {
                    "task_id": example["task_id"],
                    "dataset_id": example["dataset_id"],
                    "plan_folder": example["plan_folder"],
                    "img_observation_file": example["img_observation_file"],
                    "belief_state": example["belief_state"],
                    "goal": example["goal"],
                    "action_history": example["action_history"],
                    "action_catalog": example["action_catalog"],
                    "pred_plan": pred_plan,
                    "gt_plan": gt_plan,
                    "pred_action_sequence": pred_action_sequence,
                    "gt_action_sequence": gt_action_sequence,
                    "output_str": output_str,
                    "input_prompt": prompt_str
                }
                
                results.append(data_point)
                
                # Save individual example results
                if save_dir and experiment_postfix and (not IS_DIST or is_rank0()):
                    example_name = f"{example['dataset_id']}_{example['task_id']}_{example['plan_folder']}"
                    example_dir = os.path.join(save_dir, experiment_postfix, example_name)
                    os.makedirs(example_dir, exist_ok=True)
                    
                    # Save image
                    image_save_path = os.path.join(example_dir, "img_current_observation.png")
                    shutil.copy2(example["img_observation_file"], image_save_path)
                    
                    # if not is_baseline, save belief state
                    if not is_baseline:
                        with open(os.path.join(example_dir, "belief_state.json"), "w") as f:
                            f.write(example["belief_state"])
                    
                    # Save goal
                    with open(os.path.join(example_dir, "goal.json"), "w") as f:
                        json.dump({"language_goal": example["goal"]}, f, indent=4)
                    
                    # if use_action_history, save action history
                    if use_action_history:
                        with open(os.path.join(example_dir, "action_history.json"), "w") as f:
                            f.write(example["action_history"])
                    
                    # Save action catalog
                    with open(os.path.join(example_dir, "action_catalog.txt"), "w") as f:
                        f.write(example["action_catalog"])
                    
                    # Save prompt
                    with open(os.path.join(example_dir, "prompt.txt"), "w") as f:
                        f.write(prompt_str)
                    
                    # Save output
                    with open(os.path.join(example_dir, "output.txt"), "w") as f:
                        f.write(output_str)
                    
                    # Save predicted plan
                    with open(os.path.join(example_dir, "pred_plan.json"), "w") as f:
                        json.dump(pred_plan, f, indent=4)
                    
                    # Save ground truth plan
                    with open(os.path.join(example_dir, "gt_plan.json"), "w") as f:
                        json.dump(gt_plan, f, indent=4)
                    
                    # Save predicted action sequence
                    with open(os.path.join(example_dir, "pred_action_sequence.json"), "w") as f:
                        json.dump(pred_action_sequence, f, indent=4)
                    
                    # Save ground truth action sequence
                    with open(os.path.join(example_dir, "gt_action_sequence.json"), "w") as f:
                        json.dump(gt_action_sequence, f, indent=4)
                
                break
            except Exception as e:
                err = str(e)
                if len(err) > 600:
                    err = err[:600] + "... [truncated]"
                print(f"Error: {err}")
                continue
    
    return results


def _shard_indices_round_robin(data_idxs: List[int]) -> List[int]:
    """Deterministically shard indices across ranks via round-robin slicing."""
    if not (IS_DIST and torch.distributed.is_initialized()):
        return list(data_idxs)
    return list(data_idxs)[RANK::WORLD_SIZE]


def save_inference_results(
    results: List[Dict[str, Any]],
    save_dir: str,
    experiment_postfix: str,
    is_baseline: bool = False,
    use_action_history: bool = True,
):
    """Save per-example artifacts for a list of inference results (rank0 only)."""
    if not save_dir or not experiment_postfix:
        return
    if IS_DIST and not is_rank0():
        return

    # Stable ordering to reduce nondeterministic filesystem writes.
    results_sorted = sorted(
        results,
        key=lambda r: (r.get("dataset_id", ""), r.get("task_id", ""), r.get("plan_folder", "")),
    )

    for result in results_sorted:
        example_name = f"{result['dataset_id']}_{result['task_id']}_{result['plan_folder']}"
        example_dir = os.path.join(save_dir, experiment_postfix, example_name)
        os.makedirs(example_dir, exist_ok=True)

        # Save image
        image_save_path = os.path.join(example_dir, "img_current_observation.png")
        shutil.copy2(result["img_observation_file"], image_save_path)

        # if not is_baseline, save belief state
        if not is_baseline:
            with open(os.path.join(example_dir, "belief_state.json"), "w") as f:
                f.write(result.get("belief_state", ""))

        # Save goal
        with open(os.path.join(example_dir, "goal.json"), "w") as f:
            json.dump({"language_goal": result.get("goal", "")}, f, indent=4)

        # if use_action_history, save action history
        if use_action_history:
            with open(os.path.join(example_dir, "action_history.json"), "w") as f:
                f.write(result.get("action_history", ""))

        # Save action catalog
        with open(os.path.join(example_dir, "action_catalog.txt"), "w") as f:
            f.write(result.get("action_catalog", ""))

        # Save prompt / output
        with open(os.path.join(example_dir, "prompt.txt"), "w") as f:
            f.write(result.get("input_prompt", ""))
        with open(os.path.join(example_dir, "output.txt"), "w") as f:
            f.write(result.get("output_str", ""))

        # Save predicted / GT plans
        with open(os.path.join(example_dir, "pred_plan.json"), "w") as f:
            json.dump(result.get("pred_plan", {}), f, indent=4)
        with open(os.path.join(example_dir, "gt_plan.json"), "w") as f:
            json.dump(result.get("gt_plan", {}), f, indent=4)

        # Save predicted / GT action sequences
        with open(os.path.join(example_dir, "pred_action_sequence.json"), "w") as f:
            json.dump(result.get("pred_action_sequence", []), f, indent=4)
        with open(os.path.join(example_dir, "gt_action_sequence.json"), "w") as f:
            json.dump(result.get("gt_action_sequence", []), f, indent=4)


def run_inference_ddp(
    plan_dataset,
    data_idxs: List[int],
    planner,
    verbose: bool = False,
    retry_times: int = 3,
    save_dir: str = "",
    experiment_postfix: str = "",
    is_baseline: Optional[bool] = None,
    use_action_history: Optional[bool] = None,
    planner_world_model: Optional[bool] = None,
):
    """DDP-safe inference:
    - Shard indices across ranks
    - Run inference on each rank
    - Gather results to rank0
    - Only rank0 saves artifacts
    """
    is_baseline, use_action_history, planner_world_model = _resolve_planner_behavior_flags(
        plan_dataset, is_baseline, use_action_history, planner_world_model
    )
    local_idxs = _shard_indices_round_robin(data_idxs)
    local_results = run_inference(
        plan_dataset,
        local_idxs,
        planner,
        verbose=verbose,
        retry_times=retry_times,
        save_dir="",  # no filesystem I/O in worker ranks
        experiment_postfix="",
        is_baseline=is_baseline,
        use_action_history=use_action_history,
        planner_world_model=planner_world_model,
    )

    gathered = ddp_all_gather_object(local_results)
    if is_rank0():
        merged: List[Dict[str, Any]] = []
        for part in gathered:
            merged.extend(part or [])
        if save_dir and experiment_postfix:
            save_inference_results(
                merged,
                save_dir,
                experiment_postfix,
                is_baseline=is_baseline,
                use_action_history=use_action_history,
            )
        return merged

    return []

def run_inference_gpt4o(
    plan_dataset,
    data_idxs,
    engine: str = "gpt-5.6-sol",
    retry_times: int = 3,
    verbose: bool = False,
    save_dir: str = "",
    experiment_postfix: str = "",
    is_baseline: Optional[bool] = None,
    use_action_history: Optional[bool] = None,
    planner_world_model: Optional[bool] = None,
):
    """Run API planner inference (the entry point retains its legacy name)."""
    is_baseline, use_action_history, planner_world_model = _resolve_planner_behavior_flags(
        plan_dataset, is_baseline, use_action_history, planner_world_model
    )

    rank0_print("*" * 20)
    rank0_print(f"Using GPT engine: {engine}...")
    rank0_print("*" * 20)
    
    results = []
    for example in tqdm(
        plan_dataset.get_examples(data_idxs),
        desc=f"Running inference on plan examples with GPT (rank={RANK})",
        disable=(IS_DIST and not is_rank0()),
    ):
        image_file = example["img_observation_file"]

        # Format the task planning prompt
        prompt_str = build_planner_prompt(
            example,
            is_baseline=is_baseline,
            use_action_history=use_action_history,
            planner_world_model=planner_world_model,
        )
        
        gt_plan = json.loads(example["gt_plan"])
        
        if verbose:
            print("\\n\\ninput prompt:")
            print("-" * 20)
            print(prompt_str[:500] + "..." if len(prompt_str) > 500 else prompt_str)
            print("-" * 20)
        
        for _ in range(retry_times):
            try:
                completions = multimodal_query(text_prompt=prompt_str,
                                               images=([image_file] if not planner_world_model else []), engine=engine,
                                               reasoning_effort="medium")
                output_str = completions[0]
                if verbose:
                    print("\\n\\noutput:")
                    print("-" * 20)
                    print(output_str)
                    print("-" * 20)
                
                # Parse the predicted plan
                pred_plan = parse_json(output_str)
                
                # Extract action sequences for evaluation
                gt_action_sequence = extract_action_sequence(gt_plan)
                pred_action_sequence = extract_action_sequence(pred_plan)
                
                if verbose:
                    print(f"GT action sequence: {gt_action_sequence}")
                    print(f"Pred action sequence: {pred_action_sequence}")
                
                data_point = {
                    "task_id": example["task_id"],
                    "dataset_id": example["dataset_id"],
                    "plan_folder": example["plan_folder"],
                    "img_observation_file": example["img_observation_file"],
                    "belief_state": example["belief_state"],
                    "goal": example["goal"],
                    "action_history": example["action_history"],
                    "action_catalog": example["action_catalog"],
                    "pred_plan": pred_plan,
                    "gt_plan": gt_plan,
                    "pred_action_sequence": pred_action_sequence,
                    "gt_action_sequence": gt_action_sequence,
                    "output_str": output_str,
                    "input_prompt": prompt_str
                }
                
                results.append(data_point)
                
                # Save individual example results
                if save_dir and experiment_postfix and (not IS_DIST or is_rank0()):
                    example_name = f"{example['dataset_id']}_{example['task_id']}_{example['plan_folder']}"
                    example_dir = os.path.join(save_dir, experiment_postfix, example_name)
                    os.makedirs(example_dir, exist_ok=True)
                    
                    # Save image
                    image_save_path = os.path.join(example_dir, "img_current_observation.png")
                    shutil.copy2(image_file, image_save_path)
                    
                    # if not is_baseline, save belief state
                    if not is_baseline:
                        with open(os.path.join(example_dir, "belief_state.json"), "w") as f:
                            f.write(example["belief_state"])
                    
                    # Save goal
                    with open(os.path.join(example_dir, "goal.json"), "w") as f:
                        json.dump({"language_goal": example["goal"]}, f, indent=4)
                    
                    # if use_action_history, save action history
                    if use_action_history:
                        with open(os.path.join(example_dir, "action_history.json"), "w") as f:
                            f.write(example["action_history"])
                    
                    # Save action catalog
                    with open(os.path.join(example_dir, "action_catalog.txt"), "w") as f:
                        f.write(example["action_catalog"])
                    
                    # Save prompt
                    with open(os.path.join(example_dir, "prompt.txt"), "w") as f:
                        f.write(prompt_str)
                    
                    # Save output
                    with open(os.path.join(example_dir, "output.txt"), "w") as f:
                        f.write(output_str)
                    
                    # Save predicted plan
                    with open(os.path.join(example_dir, "pred_plan.json"), "w") as f:
                        json.dump(pred_plan, f, indent=4)
                    
                    # Save ground truth plan
                    with open(os.path.join(example_dir, "gt_plan.json"), "w") as f:
                        json.dump(gt_plan, f, indent=4)
                    
                    # Save predicted action sequence
                    with open(os.path.join(example_dir, "pred_action_sequence.json"), "w") as f:
                        json.dump(pred_action_sequence, f, indent=4)
                    
                    # Save ground truth action sequence
                    with open(os.path.join(example_dir, "gt_action_sequence.json"), "w") as f:
                        json.dump(gt_action_sequence, f, indent=4)
                
                break
            except Exception as e:
                err = str(e)
                if len(err) > 600:
                    err = err[:600] + "... [truncated]"
                print(f"Error: {err}")
                continue
    
    return results


def run_inference_gpt4o_ddp(
    plan_dataset,
    data_idxs: List[int],
    engine: str = "gpt-5.6-sol",
    retry_times: int = 3,
    verbose: bool = False,
    save_dir: str = "",
    experiment_postfix: str = "",
    is_baseline: Optional[bool] = None,
    use_action_history: Optional[bool] = None,
    planner_world_model: Optional[bool] = None,
):
    """DDP-safe GPT-4o inference:
    - Shard indices across ranks
    - Run inference on each rank
    - Gather results to rank0
    - Only rank0 saves artifacts
    """
    is_baseline, use_action_history, planner_world_model = _resolve_planner_behavior_flags(
        plan_dataset, is_baseline, use_action_history, planner_world_model
    )
    local_idxs = _shard_indices_round_robin(data_idxs)
    local_results = run_inference_gpt4o(
        plan_dataset,
        local_idxs,
        engine=engine,
        retry_times=retry_times,
        verbose=verbose,
        save_dir="",  # no filesystem I/O in worker ranks
        experiment_postfix="",
        is_baseline=is_baseline,
        use_action_history=use_action_history,
        planner_world_model=planner_world_model,
    )

    gathered = ddp_all_gather_object(local_results)
    if is_rank0():
        merged: List[Dict[str, Any]] = []
        for part in gathered:
            merged.extend(part or [])
        if save_dir and experiment_postfix:
            save_inference_results(
                merged,
                save_dir,
                experiment_postfix,
                is_baseline=is_baseline,
                use_action_history=use_action_history,
            )
        return merged

    return []

def evaluate_results(results, save_dir:str="", experiment_postfix:str=""):
    """Evaluate prediction results using selfrevision evaluation."""
    
    evaluations = []
    
    for result in tqdm(results, desc="Evaluating predictions"):
        try:
            evaluation = get_selfrevision_evaluation(
                img=None,  # Not used in the evaluation function
                goal=None,  # Not used in the evaluation function
                plan=result["pred_action_sequence"],
                gt_plan=result["gt_action_sequence"]
            )
            
            # Keep only the numeric metrics, remove explanation fields
            filtered_evaluation = {
                "Presence": evaluation.get("Presence", 0),
                "Extra Steps": evaluation.get("Extra Steps", 0), 
                "Ordering": evaluation.get("Ordering", 0)
            }
            
            evaluations.append(filtered_evaluation)
            
            # Save individual evaluation for this example
            if save_dir and experiment_postfix and (not IS_DIST or is_rank0()):
                example_name = f"{result['dataset_id']}_{result['task_id']}_{result['plan_folder']}"
                example_dir = os.path.join(save_dir, experiment_postfix, example_name)
                os.makedirs(example_dir, exist_ok=True)
                
                eval_save_path = os.path.join(example_dir, "evaluation.json")
                with open(eval_save_path, "w") as f:
                    json.dump(filtered_evaluation, f, indent=4)
            
        except Exception as e:
            print(f"Error in evaluation: {e}")
            # Use default values if evaluation fails
            default_eval = {
                "Presence": 0,
                "Extra Steps": 0,
                "Ordering": 0
            }
            evaluations.append(default_eval)
            
            # Save the failed evaluation with default values
            if save_dir and experiment_postfix and (not IS_DIST or is_rank0()):
                example_name = f"{result['dataset_id']}_{result['task_id']}_{result['plan_folder']}"
                example_dir = os.path.join(save_dir, experiment_postfix, example_name)
                os.makedirs(example_dir, exist_ok=True)
                
                eval_save_path = os.path.join(example_dir, "evaluation.json")
                with open(eval_save_path, "w") as f:
                    json.dump(default_eval, f, indent=4)
    
    if not evaluations:
        print("No successful evaluations")
        return {}
    
    # Compute mean and std for each metric
    presence_scores = [eval_dict["Presence"] for eval_dict in evaluations]
    extra_steps_scores = [eval_dict["Extra Steps"] for eval_dict in evaluations]
    ordering_scores = [eval_dict["Ordering"] for eval_dict in evaluations]
    
    evaluation_summary = {
        "Presence": {
            "mean": np.mean(presence_scores),
            "std": np.std(presence_scores)
        },
        "Extra Steps": {
            "mean": np.mean(extra_steps_scores),
            "std": np.std(extra_steps_scores)
        },
        "Ordering": {
            "mean": np.mean(ordering_scores),
            "std": np.std(ordering_scores)
        },
        "num_examples": len(evaluations)
    }
    
    print("Evaluation Results:")
    for metric, stats in evaluation_summary.items():
        if metric != "num_examples":
            print(f"{metric}: {stats['mean']:.3f} ± {stats['std']:.3f}")
    print(f"Number of examples: {evaluation_summary['num_examples']}")
    
    # Save aggregated evaluation summary to experiment_postfix folder
    if save_dir and experiment_postfix and (not IS_DIST or is_rank0()):
        postfix_dir = os.path.join(save_dir, experiment_postfix)
        os.makedirs(postfix_dir, exist_ok=True)
        
        summary_save_path = os.path.join(postfix_dir, "evaluation_summary.json")
        with open(summary_save_path, "w") as f:
            json.dump(evaluation_summary, f, indent=4)
        print(f"Saved evaluation summary to {summary_save_path}")
    
    return evaluation_summary


def aggregate_cross_validation_results(experiment_dir, num_folds):
    """Aggregate evaluation results across k-fold cross validation by reading existing evaluation files."""
    
    # Collect results from existing evaluation files
    test_summaries = []
    train_summaries = []
    
    for fold_idx in range(num_folds):
        fold_dir = os.path.join(experiment_dir, f"fold_{fold_idx}")
        
        # Read test evaluation summary (saved by evaluate_results)
        test_eval_path = os.path.join(fold_dir, "test", "evaluation_summary.json")
        if os.path.exists(test_eval_path):
            with open(test_eval_path, "r") as f:
                test_summary = json.load(f)
                test_summaries.append(test_summary)
        
        # Read train evaluation summary (saved by evaluate_results)
        train_eval_path = os.path.join(fold_dir, "subsampled_train", "evaluation_summary.json")
        if os.path.exists(train_eval_path):
            with open(train_eval_path, "r") as f:
                train_summary = json.load(f)
                train_summaries.append(train_summary)
    
    print(f"Found evaluation results from {len(test_summaries)} folds (test) and {len(train_summaries)} folds (train)")
    
    # Aggregate test results
    if test_summaries:
        aggregated_test = _aggregate_fold_summaries(test_summaries, "test")
        test_save_path = os.path.join(experiment_dir, "cross_validation_evaluation_test.json")
        with open(test_save_path, "w") as f:
            json.dump(aggregated_test, f, indent=4)
        print(f"Saved aggregated test results to {test_save_path}")
        
        # Print aggregated test results
        print("\\nAggregated Test Results (across k-folds):")
        for metric in ["Presence", "Extra Steps", "Ordering"]:
            if metric in aggregated_test:
                mean = aggregated_test[metric]["mean_across_folds"]
                std = aggregated_test[metric]["std_across_folds"]
                print(f"  {metric}: {mean:.3f} ± {std:.3f}")
    
    # Aggregate train results
    if train_summaries:
        aggregated_train = _aggregate_fold_summaries(train_summaries, "subsampled_train") 
        train_save_path = os.path.join(experiment_dir, "cross_validation_evaluation_subsampled_train.json")
        with open(train_save_path, "w") as f:
            json.dump(aggregated_train, f, indent=4)
        print(f"Saved aggregated train results to {train_save_path}")
        
        # Print aggregated train results
        print("\\nAggregated Train Results (across k-folds):")
        for metric in ["Presence", "Extra Steps", "Ordering"]:
            if metric in aggregated_train:
                mean = aggregated_train[metric]["mean_across_folds"]
                std = aggregated_train[metric]["std_across_folds"]
                print(f"  {metric}: {mean:.3f} ± {std:.3f}")


def _aggregate_fold_summaries(fold_summaries, split_type):
    """Aggregate summary statistics from multiple folds."""
    
    metrics = ["Presence", "Extra Steps", "Ordering"]
    aggregated = {
        "split_type": split_type,
        "num_folds": len(fold_summaries),
        "fold_summaries": fold_summaries  # Store original summaries for reference
    }
    
    for metric in metrics:
        # Extract means from each fold's summary
        fold_means = []
        total_examples = 0
        
        for summary in fold_summaries:
            if metric in summary:
                fold_means.append(summary[metric]["mean"])
                total_examples += summary.get("num_examples", 0)
        
        if fold_means:
            # Compute statistics across folds
            mean_across_folds = np.mean(fold_means)
            std_across_folds = np.std(fold_means)  # Standard deviation of fold means
            
            aggregated[metric] = {
                "mean_across_folds": mean_across_folds,
                "std_across_folds": std_across_folds,
                "fold_means": fold_means,
                "total_examples": total_examples
            }
    
    return aggregated


# ================================
# Main Pipeline
# ================================

def main(cfg):
    """Main function to orchestrate the fine-tuning and inference pipeline."""
    
    random.seed(cfg.random_seed)
    np.random.seed(cfg.random_seed)
    torch.manual_seed(cfg.random_seed)

    planner_is_baseline = _coerce_bool(getattr(cfg, "is_baseline", False), default=False)
    planner_use_action_history = _coerce_bool(getattr(cfg, "use_action_history", True), default=True)
    planner_world_model = _coerce_bool(getattr(cfg, "planner_world_model", False), default=False)
    planner_goal_from_action_sequence = _coerce_bool(
        getattr(cfg, "goal_from_action_sequence", False), default=False
    )
    planner_goal_from_state_summary = _coerce_bool(
        getattr(cfg, "goal_from_state_summary", False), default=False
    )
    if planner_goal_from_action_sequence == planner_goal_from_state_summary:
        raise ValueError(
            "Exactly one of cfg.goal_from_action_sequence and "
            "cfg.goal_from_state_summary must be True."
        )
    if planner_is_baseline and planner_world_model:
        raise ValueError("planner_world_model can only be used when is_baseline is False.")
    cfg.is_baseline = planner_is_baseline
    cfg.use_action_history = planner_use_action_history
    cfg.planner_world_model = planner_world_model
    cfg.goal_from_action_sequence = planner_goal_from_action_sequence
    cfg.goal_from_state_summary = planner_goal_from_state_summary
    rank0_print(
        f"[Planner Behavior] is_baseline={planner_is_baseline}, "
        f"use_action_history={planner_use_action_history}, "
        f"planner_world_model={planner_world_model}"
    )
    rank0_print(
        "[Goal Source] "
        + (
            "goal_from_action_sequence.json"
            if planner_goal_from_action_sequence
            else "goal_from_belief_state.json"
        )
    )
    
    # Create experiment directory (rank0 only) + broadcast path to all ranks
    exp_info = None
    if is_rank0():
        experiment_time = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        base_dir = os.path.join(cfg.experiment_dir, experiment_time)
        if os.path.exists(base_dir):
            while True:
                time.sleep(1)
                experiment_time = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
                base_dir = os.path.join(cfg.experiment_dir, experiment_time)
                if not os.path.exists(base_dir):
                    break

        # Add mode and generalization type to experiment directory name
        if cfg.mode == "finetune":
            experiment_dir = base_dir + f"_{cfg.TRAIN_TEST_SPLIT.generalization_type}_{cfg.SFT.num_train_epochs}epoch"
        elif cfg.mode == "inference":
            experiment_dir = base_dir + f"_{cfg.TRAIN_TEST_SPLIT.generalization_type}_{cfg.mode}"
        elif cfg.mode == "inference_gpt4o":
            engine = getattr(cfg.INFERENCE, "engine", "gpt-5.6-sol")
            experiment_dir = base_dir + f"_{cfg.TRAIN_TEST_SPLIT.generalization_type}_{cfg.mode}_{engine}"
        else:
            raise ValueError(f"Invalid mode: {cfg.mode}")

        exp_info = {"experiment_time": experiment_time, "experiment_dir": experiment_dir}

    exp_info = ddp_broadcast_object(exp_info, src=0)
    experiment_time = exp_info["experiment_time"]
    experiment_dir = exp_info["experiment_dir"]

    rank0_makedirs(experiment_dir, exist_ok=True)

    # Save the config (rank0 only)
    if is_rank0():
        with open(os.path.join(experiment_dir, "config.yaml"), "w") as f:
            OmegaConf.save(cfg, f)
    ddp_barrier()
    
    # Load dataset
    dataset_cfg = dict(cfg.DATASET)
    dataset_cfg["is_baseline"] = planner_is_baseline
    dataset_cfg["use_action_history"] = planner_use_action_history
    dataset_cfg["planner_world_model"] = planner_world_model
    dataset_cfg["goal_from_action_sequence"] = planner_goal_from_action_sequence
    dataset_cfg["goal_from_state_summary"] = planner_goal_from_state_summary
    plan_dataset = PlanDataset(**dataset_cfg)
    
    # Create train/test split
    split_result = plan_dataset.create_train_test_split(**cfg.TRAIN_TEST_SPLIT)
    
    if cfg.TRAIN_TEST_SPLIT.generalization_type == "cross_validation":
        # Handle k-fold cross validation
        for fold_idx, fold in enumerate(split_result):
            fold_experiment_dir = os.path.join(experiment_dir, f"fold_{fold_idx}")
            rank0_makedirs(fold_experiment_dir, exist_ok=True)
            
            train_idxs = fold["train_idxs"]
            test_idxs = fold["test_idxs"]
            test_task_id = fold["test_task_id"]
            
            rank0_print(f"\\n{'='*50}")
            rank0_print(f"Processing Fold {fold_idx + 1}/{len(split_result)}")
            rank0_print(f"Test Task: {test_task_id}")
            rank0_print(f"Train examples: {len(train_idxs)}, Test examples: {len(test_idxs)}")
            rank0_print(f"{'='*50}")
            
            if cfg.debug:
                train_idxs = train_idxs[:3]
                test_idxs = test_idxs[:3]
                rank0_print(f"Debug mode: reduced to {len(train_idxs)} train, {len(test_idxs)} test")
            
            if cfg.mode == "finetune":
                # Fine-tune model for this fold
                planner = UnslothVLMPlanner(**cfg.MODEL)
                planner.prepare_model_for_finetuning(
                    cfg.FINETUNE,
                    planner_world_model=planner_world_model,
                )
                ft_dataset = plan_dataset.get_ft_dataset(train_idxs)
                
                # Set up SFT config for this fold
                fold_sft_cfg = dict(cfg.SFT)
                fold_sft_cfg["output_dir"] = os.path.join(fold_experiment_dir, "sft_outputs")
                rank0_makedirs(fold_sft_cfg["output_dir"], exist_ok=True)
                fold_sft_cfg["run_name"] = f"{experiment_time}_fold_{fold_idx}"
                fold_sft_cfg["report_to"] = "wandb" if is_rank0() else "none"
                
                planner.finetune(ft_dataset, fold_sft_cfg)
                ddp_barrier()
                
                # Run inference on test set
                test_results = run_inference_ddp(
                    plan_dataset, test_idxs, planner,
                    save_dir=fold_experiment_dir, experiment_postfix="test",
                    **cfg.INFERENCE,
                )
                if is_rank0():
                    evaluate_results(test_results, save_dir=fold_experiment_dir, experiment_postfix="test")
                ddp_barrier()
                
                # Run inference on subsampled train set
                subsampled_train_idxs = train_idxs[:min(len(test_idxs), len(train_idxs))]
                train_results = run_inference_ddp(
                    plan_dataset, subsampled_train_idxs, planner,
                    save_dir=fold_experiment_dir, experiment_postfix="subsampled_train",
                    **cfg.INFERENCE,
                )
                if is_rank0():
                    evaluate_results(train_results, save_dir=fold_experiment_dir, experiment_postfix="subsampled_train")
                ddp_barrier()
            
            elif cfg.mode == "inference":
                # Load fine-tuned model for this fold from specified checkpoint
                if hasattr(cfg, 'sft_checkpoint_path') and test_task_id in cfg.sft_checkpoint_path:
                    checkpoint_path = cfg.sft_checkpoint_path[test_task_id]
                    rank0_print(f"Using checkpoint for task {test_task_id}: {checkpoint_path}")
                else:
                    raise ValueError(f"No checkpoint specified for test task {test_task_id}. Please add sft_checkpoint_path section to config with mapping.")
                
                model_cfg = dict(cfg.MODEL)
                model_cfg["sft_checkpoint_path"] = checkpoint_path
                planner = UnslothVLMPlanner(**model_cfg)
                
                # Run inference
                test_results = run_inference_ddp(
                    plan_dataset, test_idxs, planner,
                    save_dir=fold_experiment_dir, experiment_postfix="test",
                    **cfg.INFERENCE,
                )
                if is_rank0():
                    evaluate_results(test_results, save_dir=fold_experiment_dir, experiment_postfix="test")
                ddp_barrier()
                
                subsampled_train_idxs = train_idxs[:min(len(test_idxs), len(train_idxs))]
                train_results = run_inference_ddp(
                    plan_dataset, subsampled_train_idxs, planner,
                    save_dir=fold_experiment_dir, experiment_postfix="subsampled_train",
                    **cfg.INFERENCE,
                )
                if is_rank0():
                    evaluate_results(train_results, save_dir=fold_experiment_dir, experiment_postfix="subsampled_train")
                ddp_barrier()
            
            elif cfg.mode == "inference_gpt4o":
                # Run GPT-4o baseline
                if is_rank0():
                    test_results = run_inference_gpt4o(
                        plan_dataset, test_idxs,
                        save_dir=fold_experiment_dir, experiment_postfix="test",
                        **cfg.INFERENCE,
                    )
                    evaluate_results(test_results, save_dir=fold_experiment_dir, experiment_postfix="test")
                ddp_barrier()
                
                subsampled_train_idxs = train_idxs[:min(len(test_idxs), len(train_idxs))]
                if is_rank0():
                    train_results = run_inference_gpt4o(
                        plan_dataset, subsampled_train_idxs,
                        save_dir=fold_experiment_dir, experiment_postfix="subsampled_train",
                        **cfg.INFERENCE,
                    )
                    evaluate_results(train_results, save_dir=fold_experiment_dir, experiment_postfix="subsampled_train")
                ddp_barrier()
        
        if is_rank0():
            print(f"\\n{'='*50}")
            print(f"Completed all {len(split_result)} folds for cross-validation")
            print(f"Results saved to {experiment_dir}")
            print(f"{'='*50}")
            
            # Aggregate evaluation results across all folds
            print("\\nAggregating evaluation results across k-folds...")
            aggregate_cross_validation_results(experiment_dir, len(split_result))
        ddp_barrier()
    
    elif cfg.TRAIN_TEST_SPLIT.generalization_type == "new_data":
        # Handle new data generalization (single train/test split)
        train_idxs = split_result["train_idxs"]
        test_idxs = split_result["test_idxs"]
        
        rank0_print(f"\\n{'='*50}")
        rank0_print("Processing New Data Generalization")
        rank0_print(f"Train datasets: {split_result['train_dataset_ids']}")
        rank0_print(f"Test dataset: {split_result['test_dataset_id']}")
        rank0_print(f"Train examples: {len(train_idxs)}, Test examples: {len(test_idxs)}")
        rank0_print(f"{'='*50}")
        
        if cfg.debug:
            train_idxs = train_idxs[:3]
            test_idxs = test_idxs[:3]
            rank0_print(f"Debug mode: reduced to {len(train_idxs)} train, {len(test_idxs)} test")
        
        if cfg.mode == "finetune":
            # Fine-tune model
            planner = UnslothVLMPlanner(**cfg.MODEL)
            planner.prepare_model_for_finetuning(
                cfg.FINETUNE,
                planner_world_model=planner_world_model,
            )
            ft_dataset = plan_dataset.get_ft_dataset(train_idxs)
            
            # Set up SFT config
            sft_cfg = dict(cfg.SFT)
            sft_cfg["output_dir"] = os.path.join(experiment_dir, "sft_outputs")
            rank0_makedirs(sft_cfg["output_dir"], exist_ok=True)
            sft_cfg["run_name"] = experiment_time
            sft_cfg["report_to"] = "wandb" if is_rank0() else "none"
            
            planner.finetune(ft_dataset, sft_cfg)
            ddp_barrier()
            
            # Run inference on test set
            test_results = run_inference_ddp(
                plan_dataset, test_idxs, planner,
                save_dir=experiment_dir, experiment_postfix="test",
                **cfg.INFERENCE,
            )
            if is_rank0():
                evaluate_results(test_results, save_dir=experiment_dir, experiment_postfix="test")
            ddp_barrier()
            
            # Run inference on subsampled train set
            subsampled_train_idxs = train_idxs[:min(len(test_idxs), len(train_idxs))]
            train_results = run_inference_ddp(
                plan_dataset, subsampled_train_idxs, planner,
                save_dir=experiment_dir, experiment_postfix="subsampled_train",
                **cfg.INFERENCE,
            )
            if is_rank0():
                evaluate_results(train_results, save_dir=experiment_dir, experiment_postfix="subsampled_train")
            ddp_barrier()
        
        elif cfg.mode == "inference":
            # Load fine-tuned model
            planner = UnslothVLMPlanner(**cfg.MODEL)
            
            # Run inference
            test_results = run_inference_ddp(
                plan_dataset, test_idxs, planner,
                save_dir=experiment_dir, experiment_postfix="test",
                **cfg.INFERENCE,
            )
            if is_rank0():
                evaluate_results(test_results, save_dir=experiment_dir, experiment_postfix="test")
            ddp_barrier()
            
            subsampled_train_idxs = train_idxs[:min(len(test_idxs), len(train_idxs))]
            train_results = run_inference_ddp(
                plan_dataset, subsampled_train_idxs, planner,
                save_dir=experiment_dir, experiment_postfix="subsampled_train",
                **cfg.INFERENCE,
            )
            if is_rank0():
                evaluate_results(train_results, save_dir=experiment_dir, experiment_postfix="subsampled_train")
            ddp_barrier()
        
        elif cfg.mode == "inference_gpt4o":
            # Run GPT-4o baseline
            if is_rank0():
                test_results = run_inference_gpt4o(
                    plan_dataset, test_idxs,
                    save_dir=experiment_dir, experiment_postfix="test",
                    **cfg.INFERENCE,
                )
                evaluate_results(test_results, save_dir=experiment_dir, experiment_postfix="test")
            ddp_barrier()
            
            subsampled_train_idxs = train_idxs[:min(len(test_idxs), len(train_idxs))]
            if is_rank0():
                train_results = run_inference_gpt4o(
                    plan_dataset, subsampled_train_idxs,
                    save_dir=experiment_dir, experiment_postfix="subsampled_train",
                    **cfg.INFERENCE,
                )
                evaluate_results(train_results, save_dir=experiment_dir, experiment_postfix="subsampled_train")
            ddp_barrier()
        
        if is_rank0():
            print(f"\\n{'='*50}")
            print("Completed new data generalization")
            print(f"Results saved to {experiment_dir}")
            print(f"{'='*50}")
        ddp_barrier()
    
    elif cfg.TRAIN_TEST_SPLIT.generalization_type == "withheld":
        # Handle withheld generalization (specified task ids for val/test)
        train_idxs = split_result["train_idxs"]
        val_idxs = split_result.get("val_idxs", [])
        test_idxs = split_result["test_idxs"]
        test_task_ids = split_result.get("test_task_ids", [])
        validation_task_ids = split_result.get("validation_task_ids", [])
        train_task_ids = split_result.get("train_task_ids", [])
        
        rank0_print(f"\n{'='*50}")
        rank0_print("Processing Withheld Generalization")
        rank0_print(f"Withheld val tasks: {validation_task_ids}")
        rank0_print(f"Withheld test tasks: {test_task_ids}")
        rank0_print(f"Train tasks: {train_task_ids}")
        rank0_print(
            f"Train examples: {len(train_idxs)}, "
            f"Val examples: {len(val_idxs)}, "
            f"Test examples: {len(test_idxs)}"
        )
        rank0_print(f"{'='*50}")
        
        if cfg.debug:
            train_idxs = train_idxs[:3]
            val_idxs = val_idxs[:3]
            test_idxs = test_idxs[:3]
            rank0_print(
                f"Debug mode: reduced to {len(train_idxs)} train, "
                f"{len(val_idxs)} val, {len(test_idxs)} test"
            )

        # Filter out unreadable/truncated images to avoid dataloader crashes
        train_idxs = filter_invalid_image_indices(plan_dataset, train_idxs, "train", experiment_dir)
        val_idxs = filter_invalid_image_indices(plan_dataset, val_idxs, "val", experiment_dir)
        test_idxs = filter_invalid_image_indices(plan_dataset, test_idxs, "test", experiment_dir)

        if not train_idxs:
            raise ValueError("No valid training images after filtering.")

        subsampled_test_size = int(getattr(cfg.INFERENCE, "subsampled_test_size", 180))
        if subsampled_test_size <= 0:
            raise ValueError(f"subsampled_test_size must be > 0, got {subsampled_test_size}")
        subsampled_test_idxs = test_idxs[:min(subsampled_test_size, len(test_idxs))]
        subsampled_train_idxs = train_idxs[:min(len(subsampled_test_idxs), len(train_idxs))]
        rank0_print(
            f"Withheld inference subsampling: "
            f"test={len(subsampled_test_idxs)}/{len(test_idxs)} "
            f"(cap={subsampled_test_size}), "
            f"subsampled_train={len(subsampled_train_idxs)}"
        )
        
        if cfg.mode == "finetune":
            # Fine-tune model
            planner = UnslothVLMPlanner(**cfg.MODEL)
            planner.prepare_model_for_finetuning(
                cfg.FINETUNE,
                planner_world_model=planner_world_model,
            )
            ft_dataset = plan_dataset.get_ft_dataset(train_idxs)
            val_dataset = plan_dataset.get_ft_dataset(val_idxs) if val_idxs else None
            
            # Set up SFT config
            sft_cfg = dict(cfg.SFT)
            sft_cfg["output_dir"] = os.path.join(experiment_dir, "sft_outputs")
            rank0_makedirs(sft_cfg["output_dir"], exist_ok=True)
            sft_cfg["run_name"] = experiment_time
            sft_cfg["report_to"] = "wandb" if is_rank0() else "none"
            if not val_idxs:
                sft_cfg["eval_strategy"] = "no"
            
            planner.finetune(ft_dataset, sft_cfg, eval_dataset=val_dataset)
            ddp_barrier()
            
            # Run inference on test set
            test_results = run_inference_ddp(
                plan_dataset, subsampled_test_idxs, planner,
                save_dir=experiment_dir, experiment_postfix="test",
                **cfg.INFERENCE,
            )
            if is_rank0():
                evaluate_results(test_results, save_dir=experiment_dir, experiment_postfix="test")
            ddp_barrier()
            
            # Run inference on subsampled train set
            train_results = run_inference_ddp(
                plan_dataset, subsampled_train_idxs, planner,
                save_dir=experiment_dir, experiment_postfix="subsampled_train",
                **cfg.INFERENCE,
            )
            if is_rank0():
                evaluate_results(train_results, save_dir=experiment_dir, experiment_postfix="subsampled_train")
            ddp_barrier()
        
        elif cfg.mode == "inference":
            # Load fine-tuned model
            planner = UnslothVLMPlanner(**cfg.MODEL)
            
            # Run inference
            test_results = run_inference_ddp(
                plan_dataset, subsampled_test_idxs, planner,
                save_dir=experiment_dir, experiment_postfix="test",
                **cfg.INFERENCE,
            )
            if is_rank0():
                evaluate_results(test_results, save_dir=experiment_dir, experiment_postfix="test")
            ddp_barrier()
            
            train_results = run_inference_ddp(
                plan_dataset, subsampled_train_idxs, planner,
                save_dir=experiment_dir, experiment_postfix="subsampled_train",
                **cfg.INFERENCE,
            )
            if is_rank0():
                evaluate_results(train_results, save_dir=experiment_dir, experiment_postfix="subsampled_train")
            ddp_barrier()
        
        elif cfg.mode == "inference_gpt4o":
            # Run GPT-4o baseline
            test_results = run_inference_gpt4o_ddp(
                plan_dataset, subsampled_test_idxs,
                save_dir=experiment_dir, experiment_postfix="test",
                **cfg.INFERENCE,
            )
            if is_rank0():
                evaluate_results(test_results, save_dir=experiment_dir, experiment_postfix="test")
            ddp_barrier(group=get_gloo_group())
            
            train_results = run_inference_gpt4o_ddp(
                plan_dataset, subsampled_train_idxs,
                save_dir=experiment_dir, experiment_postfix="subsampled_train",
                **cfg.INFERENCE,
            )
            if is_rank0():
                evaluate_results(train_results, save_dir=experiment_dir, experiment_postfix="subsampled_train")
            ddp_barrier(group=get_gloo_group())
        
        if is_rank0():
            print(f"\n{'='*50}")
            print("Completed withheld generalization")
            print(f"Results saved to {experiment_dir}")
            print(f"{'='*50}")
        ddp_barrier()
    
    elif cfg.TRAIN_TEST_SPLIT.generalization_type == "random":
        # Handle random generalization (single train/test split within each task)
        train_idxs = split_result["train_idxs"]
        val_idxs = split_result.get("val_idxs", [])
        test_idxs = split_result["test_idxs"]
        
        rank0_print(f"\\n{'='*50}")
        rank0_print("Processing Random Generalization")
        rank0_print(
            f"Train/Val/Test ratio: "
            f"{split_result.get('train_ratio', 'n/a')}/"
            f"{split_result.get('validation_ratio', 0.0)}/"
            f"{split_result.get('test_ratio', 'n/a')}"
        )
        rank0_print(
            f"Train examples: {len(train_idxs)}, "
            f"Val examples: {len(val_idxs)}, "
            f"Test examples: {len(test_idxs)}"
        )
        rank0_print(f"Task-wise splits: {split_result['task_splits']}")
        rank0_print(f"{'='*50}")
        
        if cfg.debug:
            train_idxs = train_idxs[:3]
            val_idxs = val_idxs[:3]
            test_idxs = test_idxs[:3]
            rank0_print(
                f"Debug mode: reduced to {len(train_idxs)} train, "
                f"{len(val_idxs)} val, {len(test_idxs)} test"
            )

        # Filter out unreadable/truncated images to avoid dataloader crashes
        train_idxs = filter_invalid_image_indices(plan_dataset, train_idxs, "train", experiment_dir)
        val_idxs = filter_invalid_image_indices(plan_dataset, val_idxs, "val", experiment_dir)
        test_idxs = filter_invalid_image_indices(plan_dataset, test_idxs, "test", experiment_dir)

        if not train_idxs:
            raise ValueError("No valid training images after filtering.")
        
        if cfg.mode == "finetune":
            # Fine-tune model
            planner = UnslothVLMPlanner(**cfg.MODEL)
            planner.prepare_model_for_finetuning(
                cfg.FINETUNE,
                planner_world_model=planner_world_model,
            )
            ft_dataset = plan_dataset.get_ft_dataset(train_idxs)
            val_dataset = plan_dataset.get_ft_dataset(val_idxs) if val_idxs else None
            
            # Set up SFT config
            sft_cfg = dict(cfg.SFT)
            sft_cfg["output_dir"] = os.path.join(experiment_dir, "sft_outputs")
            rank0_makedirs(sft_cfg["output_dir"], exist_ok=True)
            sft_cfg["run_name"] = experiment_time
            sft_cfg["report_to"] = "wandb" if is_rank0() else "none"
            if not val_idxs:
                sft_cfg["eval_strategy"] = "no"
            
            planner.finetune(ft_dataset, sft_cfg, eval_dataset=val_dataset)
            ddp_barrier()
            
            # Run inference on test set
            test_results = run_inference_ddp(
                plan_dataset, test_idxs, planner,
                save_dir=experiment_dir, experiment_postfix="test",
                **cfg.INFERENCE,
            )
            if is_rank0():
                evaluate_results(test_results, save_dir=experiment_dir, experiment_postfix="test")
            ddp_barrier()
            
            # Run inference on subsampled train set
            subsampled_train_idxs = train_idxs[:min(len(test_idxs), len(train_idxs))]
            train_results = run_inference_ddp(
                plan_dataset, subsampled_train_idxs, planner,
                save_dir=experiment_dir, experiment_postfix="subsampled_train",
                **cfg.INFERENCE,
            )
            if is_rank0():
                evaluate_results(train_results, save_dir=experiment_dir, experiment_postfix="subsampled_train")
            ddp_barrier()
        
        elif cfg.mode == "inference":
            # Load fine-tuned model
            planner = UnslothVLMPlanner(**cfg.MODEL)
            
            # Run inference
            test_results = run_inference_ddp(
                plan_dataset, test_idxs, planner,
                save_dir=experiment_dir, experiment_postfix="test",
                **cfg.INFERENCE,
            )
            if is_rank0():
                evaluate_results(test_results, save_dir=experiment_dir, experiment_postfix="test")
            ddp_barrier()
            
            subsampled_train_idxs = train_idxs[:min(len(test_idxs), len(train_idxs))]
            train_results = run_inference_ddp(
                plan_dataset, subsampled_train_idxs, planner,
                save_dir=experiment_dir, experiment_postfix="subsampled_train",
                **cfg.INFERENCE,
            )
            if is_rank0():
                evaluate_results(train_results, save_dir=experiment_dir, experiment_postfix="subsampled_train")
            ddp_barrier()
        
        elif cfg.mode == "inference_gpt4o":
            # Run GPT-4o baseline
            test_results = run_inference_gpt4o_ddp(
                plan_dataset, test_idxs,
                save_dir=experiment_dir, experiment_postfix="test",
                **cfg.INFERENCE,
            )
            if is_rank0():
                evaluate_results(test_results, save_dir=experiment_dir, experiment_postfix="test")
            ddp_barrier(group=get_gloo_group())
            
            subsampled_train_idxs = train_idxs[:min(len(test_idxs), len(train_idxs))]
            train_results = run_inference_gpt4o_ddp(
                plan_dataset, subsampled_train_idxs,
                save_dir=experiment_dir, experiment_postfix="subsampled_train",
                **cfg.INFERENCE,
            )
            if is_rank0():
                evaluate_results(train_results, save_dir=experiment_dir, experiment_postfix="subsampled_train")
            ddp_barrier(group=get_gloo_group())
        
        if is_rank0():
            print(f"\\n{'='*50}")
            print("Completed random generalization")
            print(f"Results saved to {experiment_dir}")
            print(f"{'='*50}")
        ddp_barrier()
    
    else:
        raise ValueError(f"Invalid generalization type: {cfg.TRAIN_TEST_SPLIT.generalization_type}")


if __name__ == "__main__":
    def _str2bool(value):
        if isinstance(value, bool):
            return value
        value_lower = str(value).strip().lower()
        if value_lower in {"true", "1", "yes", "y", "t"}:
            return True
        if value_lower in {"false", "0", "no", "n", "f"}:
            return False
        raise argparse.ArgumentTypeError(f"Boolean value expected, got: {value}")

    parser = argparse.ArgumentParser(description="Fine-tune and evaluate VLM task planner")
    parser.add_argument(
        "--base_config_file", help="base config yaml file", default="../../configs/base.yaml", type=str
    )
    parser.add_argument(
        "--config_file",
        help="config yaml file",
        default="../../configs/plan_generation/finetune/generalization_cross_validation/qwen25vl_7b_instruct_bnb_4b_3epoch.yaml",
        type=str,
    )
    parser.add_argument(
        "--is_baseline",
        type=_str2bool,
        nargs="?",
        const=True,
        default=None,
        help="Planner behavior flag. True=baseline (no pre/eff, no belief-state prompt).",
    )
    parser.add_argument(
        "--use_action_history",
        type=_str2bool,
        nargs="?",
        const=True,
        default=None,
        help="Planner behavior flag. True=include action history in prompt.",
    )
    parser.add_argument(
        "--planner_world_model",
        action="store_true",
        help="Enable abstract world-model planner (only valid when is_baseline is False).",
    )
    goal_group = parser.add_mutually_exclusive_group(required=True)
    goal_group.add_argument(
        "--goal_from_action_sequence",
        action="store_true",
        help="Use goal text from goal_from_action_sequence.json.",
    )
    goal_group.add_argument(
        "--goal_from_state_summary",
        action="store_true",
        help="Use goal text from goal_from_belief_state.json.",
    )
    args = parser.parse_args()
    base_cfg = OmegaConf.load(args.base_config_file)
    cfg = OmegaConf.load(args.config_file)
    cfg = OmegaConf.merge(base_cfg, cfg)

    if args.is_baseline is not None:
        cfg.is_baseline = args.is_baseline
    elif "is_baseline" not in cfg:
        cfg.is_baseline = False

    if args.use_action_history is not None:
        cfg.use_action_history = args.use_action_history
    elif "use_action_history" not in cfg:
        cfg.use_action_history = True

    cfg.planner_world_model = args.planner_world_model

    cfg.goal_from_action_sequence = args.goal_from_action_sequence
    cfg.goal_from_state_summary = args.goal_from_state_summary
    
    main(cfg)

    if IS_DIST and torch.distributed.is_initialized():
        torch.distributed.barrier()
        torch.distributed.destroy_process_group()

