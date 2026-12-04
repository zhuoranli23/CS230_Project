import os
import argparse
import sys

import random
import pickle
import datetime
import json
import torch
import time
import shutil
import copy

from typing import Optional

from omegaconf import OmegaConf, ListConfig
import numpy as np
from PIL import Image
from tqdm import tqdm
from collections import defaultdict
from sklearn.metrics import classification_report

try:
    import matplotlib.pyplot as plt
    import matplotlib
    matplotlib.use('Agg')  # Use non-interactive backend for server environments
    MATPLOTLIB_AVAILABLE = True
except ImportError as e:
    print(f"Warning: matplotlib not available: {e}")
    print("Histogram plots will be skipped")
    MATPLOTLIB_AVAILABLE = False

try:
    from unsloth import FastVisionModel # FastLanguageModel for LLMs
    from unsloth.trainer import UnslothVisionDataCollator
    UNSLOTH_AVAILABLE = True
    from trl import SFTTrainer, SFTConfig
    from peft import PeftModel  # For loading LoRA adapters from checkpoints
except Exception as e:
    UNSLOTH_AVAILABLE = False
    UNSLOTH_IMPORT_ERROR = e
    pass

if not UNSLOTH_AVAILABLE:
    raise ImportError(f"unsloth not available: {UNSLOTH_IMPORT_ERROR}")

try:
    from openai import OpenAI
    from sklearn.cluster import AgglomerativeClustering
    CLUSTERING_AVAILABLE = True
except ImportError as e:
    print(f"Warning: Clustering dependencies not available: {e}")
    print("Semantic clustering will fall back to single-predicate clusters")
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

def convert_to_conversation(prompt, image, output):
    """Convert prompt, image, and output to conversation format for fine-tuning."""
    conversation = [
        { "role": "user",
        #   "content" : [
        #     {"type" : "image", "image" : image},
        #     {"type" : "text",  "text"  : prompt} ]
          "content" : [
            {"type" : "text",  "text"  : prompt},
            {"type" : "image", "image" : image} ]
        },
        { "role" : "assistant",
          "content" : [
            {"type" : "text",  "text"  : output} ]
        },
    ]
    return { "messages" : conversation }

def get_gpu_memory_stats_before_finetuning():
    # @title Show current memory stats
    gpu_stats = torch.cuda.get_device_properties(0)
    start_gpu_memory = round(torch.cuda.max_memory_reserved() / 1024 / 1024 / 1024, 3)
    max_memory = round(gpu_stats.total_memory / 1024 / 1024 / 1024, 3)
    print(f"GPU = {gpu_stats.name}. Max memory = {max_memory} GB.")
    print(f"{start_gpu_memory} GB of memory reserved.")
    return start_gpu_memory, max_memory

def get_gpu_memory_stats_after_finetuning(trainer_stats, start_gpu_memory, max_memory):
    # @title Show final memory and time stats
    used_memory = round(torch.cuda.max_memory_reserved() / 1024 / 1024 / 1024, 3)
    used_memory_for_lora = round(used_memory - start_gpu_memory, 3)
    used_percentage = round(used_memory / max_memory * 100, 3)
    lora_percentage = round(used_memory_for_lora / max_memory * 100, 3)
    print(f"{trainer_stats.metrics['train_runtime']} seconds used for training.")
    print(f"{round(trainer_stats.metrics['train_runtime']/60, 2)} minutes used for training.")
    print(f"Peak reserved memory = {used_memory} GB.")
    print(f"Peak reserved memory for training = {used_memory_for_lora} GB.")
    print(f"Peak reserved memory % of max memory = {used_percentage} %.")
    print(f"Peak reserved memory for training % of max memory = {lora_percentage} %.")


# ================================
# load data
# ================================

class PlanDataset:
    """Dataset class for loading task planning data."""
    
    def __init__(self, dataset_path=None, dataset_paths=None, verbose:bool=False):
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
        
        # Load action catalog for this dataset
        action_catalog_dir = os.path.join(dataset_dir, "action_catalog")
        if not os.path.exists(action_catalog_dir):
            raise ValueError(f"Action catalog directory not found: {action_catalog_dir}")
        
        operators = load_operators(action_catalog_dir)
        action_catalog = create_operators_str(operators)
        use_pre_eff = True
        # action_catalog = create_operators_str_no_pre_eff(operators)
        # use_pre_eff = False

        # Find all task folders (IMG_XXXX)
        task_folders = []
        for item in os.listdir(dataset_dir):
            if item.startswith("IMG_") and os.path.isdir(os.path.join(dataset_dir, item)):
                task_folders.append(item)
        
        task_folders = sorted(task_folders)
        
        if verbose:
            print(f"Loading dataset {dataset_id} with {len(task_folders)} tasks")
        
        # Load plan examples from each task folder
        for task_folder in task_folders:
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
                    "goal.json",
                    "state_action_sequence.json"
                ]
                
                if not all(os.path.exists(os.path.join(plan_path, f)) for f in required_files):
                    if verbose:
                        print(f"Skipping incomplete plan example: {plan_path}")
                    continue
                
                # Load plan example data
                try:
                    with open(os.path.join(plan_path, "action_history.json"), "r") as f:
                        action_history_data = json.load(f)
                        # Extract action names only and format as string list
                        if not use_pre_eff:
                            action_history_data = [{"action_name": action["action_name"]} for action in action_history_data] if action_history_data else []
                        # action_names = [action["action_name"] for action in action_history_data] if action_history_data else []
                        # action_history = "[" + ", ".join([f'"{name}"' for name in action_names]) + "]"
                        action_history = json.dumps(action_history_data, indent=4)
                    
                    with open(os.path.join(plan_path, "belief_state.json"), "r") as f:
                        belief_state_data = json.load(f)
                        # Format as string list (predicates are already strings)
                        # belief_state = "[" + ", ".join([f'"{pred}"' for pred in belief_state_data]) + "]"
                        belief_state = json.dumps(belief_state_data, indent=4)
                    
                    with open(os.path.join(plan_path, "goal.json"), "r") as f:
                        goal_data = json.load(f)
                        goal = goal_data["language_goal"]
                    
                    with open(os.path.join(plan_path, "state_action_sequence.json"), "r") as f:
                        gt_plan_data = json.load(f)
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
            image = Image.open(example["img_observation_file"])
            
            # Format the task planning prompt
            prompt_str = llm_task_planning.VLM_TASK_PLANNING_PROMPT.format(
                initial_state=example["belief_state"],
                language_goal=example["goal"],
                prev_actions=example["action_history"],
                operators=example["action_catalog"]
            )
            # prompt_str = llm_task_planning.BASELINE_TASK_PLANNING_PROMPT.format(
            #     language_goal=example["goal"],
            #     prev_actions=example["action_history"],
            #     operators=example["action_catalog"]
            # )
            # prompt_str = llm_task_planning.BASELINE_NOPREEFF_TASK_PLANNING_PROMPT.format(
            #     language_goal=example["goal"],
            #     prev_actions=example["action_history"],
            #     operators=example["action_catalog"]
            # )
            
            # Format the ground truth output

            # # TEST 1: STATE-ACTION JOINT SEQUENCE FORMAT
            output_str = "```json\n" + example["gt_plan"] + "\n```"

            # # TEST 2: ACTION SEQUENCE FORMAT
            # action_sequence = []
            # gt_plan = json.loads(example["gt_plan"])
            # for step in gt_plan:
            #     if "action" in step:
            #         action_sequence.append({"action": step["action"]})
            #     else:
            #         raise ValueError(f"Invalid plan format, no action provided: {step}")
            # output_str = "```json\n" + json.dumps(action_sequence, indent=4) + "\n```"

            # # TEST 3: ACTION SEQUENCE -- NAME ONLY -- FORMAT
            # action_sequence = []
            # gt_plan = json.loads(example["gt_plan"])
            # for step in gt_plan:
            #     if "action" in step:
            #         action_sequence.append({"action": {"action_name": step["action"]["action_name"]}})
            #     else:
            #         raise ValueError(f"Invalid plan format, no action provided: {step}")
            # output_str = "```json\n" + json.dumps(action_sequence, indent=4) + "\n```"
            
            ft_dataset.append(convert_to_conversation(prompt_str, image, output_str))
        
        return ft_dataset
    
    def __len__(self):
        return len(self.examples)
    
    def create_train_test_split(self, generalization_type:str="cross_validation", 
                                random_seed:int=42,
                                save_dir:str="",
                                **kwargs):
        """Create train/test split based on generalization type."""
        
        random.seed(random_seed)
        
        if save_dir:
            os.makedirs(save_dir, exist_ok=True)
            # Try to load existing split if it exists and is valid
            existing_split = self._try_load_existing_split(save_dir, generalization_type, random_seed, **kwargs)
            if existing_split is not None:
                return existing_split
        
        if generalization_type == "cross_validation":
            # K-fold cross validation: each task folder is test set once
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
                    "test_idxs": test_idxs
                })
                
                print(f"Fold {len(folds)}: Test task {test_task_id}, Train: {len(train_idxs)}, Test: {len(test_idxs)}")
            
            if save_dir:
                save_path = os.path.join(save_dir, f"{generalization_type}_{random_seed}.pkl")
                with open(save_path, "wb") as f:
                    pickle.dump(folds, f)
                print(f"Saved cross-validation folds to {save_path}")
            
            return folds
        
        elif generalization_type == "new_data":
            # Last dataset for testing, others for training
            if len(self.dataset_ids) < 2:
                raise ValueError("New data generalization requires at least 2 datasets")
            
            test_dataset_id = self.dataset_ids[-1]  # Last dataset for testing
            train_dataset_ids = self.dataset_ids[:-1]  # All other datasets for training
            
            train_idxs = []
            test_idxs = []
            
            for idx, example in enumerate(self.examples):
                if example["dataset_id"] == test_dataset_id:
                    test_idxs.append(idx)
                else:
                    train_idxs.append(idx)
            
            random.shuffle(train_idxs)
            random.shuffle(test_idxs)
            
            print(f"New data split: Test dataset {test_dataset_id}, Train datasets {train_dataset_ids}")
            print(f"Train: {len(train_idxs)}, Test: {len(test_idxs)}")
            
            split_result = {
                "test_dataset_id": test_dataset_id,
                "train_dataset_ids": train_dataset_ids,
                "train_idxs": train_idxs,
                "test_idxs": test_idxs
            }
            
            if save_dir:
                save_path = os.path.join(save_dir, f"{generalization_type}_{random_seed}.pkl")
                with open(save_path, "wb") as f:
                    pickle.dump(split_result, f)
                print(f"Saved new data split to {save_path}")
            
            return split_result
        
        elif generalization_type == "random":
            # For each task folder, split examples by train_ratio
            train_ratio = kwargs.get("train_ratio", 0.8)
            
            # Group examples by task_id
            task_to_examples = {}
            for idx, example in enumerate(self.examples):
                task_id = example["task_id"]
                if task_id not in task_to_examples:
                    task_to_examples[task_id] = []
                task_to_examples[task_id].append(idx)
            
            train_idxs = []
            test_idxs = []
            
            print(f"Random split with train_ratio={train_ratio}")
            for task_id, example_idxs in task_to_examples.items():
                random.shuffle(example_idxs)  # randomize within task
                split_point = int(len(example_idxs) * train_ratio)
                
                task_train_idxs = example_idxs[:split_point]
                task_test_idxs = example_idxs[split_point:]
                
                train_idxs.extend(task_train_idxs)
                test_idxs.extend(task_test_idxs)
                
                print(f"  Task {task_id}: {len(task_train_idxs)} train, {len(task_test_idxs)} test")
            
            # Final shuffle
            random.shuffle(train_idxs)
            random.shuffle(test_idxs)
            
            print(f"Total: {len(train_idxs)} train, {len(test_idxs)} test")
            
            split_result = {
                "train_idxs": train_idxs,
                "test_idxs": test_idxs,
                "train_ratio": train_ratio,
                "task_splits": {task_id: {"train": len([idx for idx in train_idxs if self.examples[idx]["task_id"] == task_id]),
                                        "test": len([idx for idx in test_idxs if self.examples[idx]["task_id"] == task_id])}
                               for task_id in self.task_ids}
            }
            
            if save_dir:
                save_path = os.path.join(save_dir, f"{generalization_type}_{train_ratio}_{random_seed}.pkl")
                with open(save_path, "wb") as f:
                    pickle.dump(split_result, f)
                print(f"Saved random split to {save_path}")
            
            return split_result
        
        else:
            raise ValueError(f"Invalid generalization type: {generalization_type}")
    
    def _try_load_existing_split(self, save_dir, generalization_type, random_seed, **kwargs):
        """Try to load existing train/test split if it exists and is valid."""
        
        # Construct save path based on generalization type
        if generalization_type == "cross_validation":
            save_path = os.path.join(save_dir, f"{generalization_type}_{random_seed}.pkl")
        elif generalization_type == "new_data":
            save_path = os.path.join(save_dir, f"{generalization_type}_{random_seed}.pkl")
        elif generalization_type == "random":
            train_ratio = kwargs.get("train_ratio", 0.8)
            save_path = os.path.join(save_dir, f"{generalization_type}_{train_ratio}_{random_seed}.pkl")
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
            
            elif generalization_type == "random":
                # Validate random split
                required_keys = ["train_idxs", "test_idxs", "train_ratio"]
                if not all(key in saved_split for key in required_keys):
                    return False
                
                # Check train_ratio matches
                current_train_ratio = kwargs.get("train_ratio", 0.8)
                if abs(saved_split["train_ratio"] - current_train_ratio) > 1e-6:
                    return False
                
                # Check total dataset size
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


# ================================
# VLM Planner
# ================================

class UnslothVLMPlanner:
    """VLM planner using Unsloth for task planning."""
    
    def __init__(self, unsloth_model_cfg, sft_checkpoint_path=None, device:str="cuda", verbose:bool=False):
        self.verbose = verbose
        self.sft_checkpoint_path = sft_checkpoint_path
        
        # Check if full_finetuning is specified in the config
        self.full_finetuning = getattr(unsloth_model_cfg, 'full_finetuning', False)
        self.model_name, self.model, self.tokenizer = self.load_pretrained_model(unsloth_model_cfg, sft_checkpoint_path)
    
    def load_pretrained_model(self, unsloth_model_cfg, sft_checkpoint_path=None):
        """Load pretrained model and tokenizer."""
        
        # Always load the base model first
        if self.verbose:
            print(f"Loading base model: {unsloth_model_cfg.model_name}")
        
        # Handle dtype parameter if present
        if "dtype" in unsloth_model_cfg:
            dtype = getattr(torch, unsloth_model_cfg.dtype)
            del unsloth_model_cfg.dtype
        else:
            dtype = None
        
        # model, tokenizer = FastVisionModel.from_pretrained(dtype=dtype, max_seq_length=10240, **unsloth_model_cfg)
        model, tokenizer = FastVisionModel.from_pretrained(dtype=dtype, **unsloth_model_cfg)

        if sft_checkpoint_path is not None:
            # Load LoRA adapters from SFT checkpoint on top of base model
            try:
                if self.verbose:
                    print(f"Loading LoRA adapters from checkpoint: {sft_checkpoint_path}")
                
                model = PeftModel.from_pretrained(model, sft_checkpoint_path)
                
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
    
    def prepare_model_for_finetuning(self, finetune_cfg):
        """Prepare model for fine-tuning."""
        if not self.full_finetuning:
            self.model = FastVisionModel.get_peft_model(self.model, **finetune_cfg)
        
        FastVisionModel.for_training(self.model)  # Enable for training!
    
    def generate(self, image, prompt):
        """Generate output from image and prompt."""
        
        messages = [
            {"role": "user", "content": [
                {"type": "image"},
                {"type": "text", "text": prompt}
            ]}
        ]
        
        input_text = self.tokenizer.apply_chat_template(messages, add_generation_prompt=True)
        inputs = self.tokenizer(
            image,
            input_text,
            add_special_tokens=False,
            return_tensors="pt",
        ).to("cuda")
        
        input_length = inputs["input_ids"].shape[1]
        
        FastVisionModel.for_inference(self.model)
        
        output = self.model.generate(**inputs, max_new_tokens=6500, use_cache=True, temperature=1.0, min_p=0.1)
        output_str = self.tokenizer.decode(output[0][input_length:], skip_special_tokens=True)
        
        return output_str
    
    def finetune(self, ft_dataset, sft_cfg):
        """Fine-tune the model."""
        
        trainer = SFTTrainer(
            model=self.model,
            tokenizer=self.tokenizer,
            data_collator=UnslothVisionDataCollator(self.model, self.tokenizer),  # Must use!
            train_dataset=ft_dataset,
            args=SFTConfig(**sft_cfg),
        )
        
        start_gpu_memory, max_memory = get_gpu_memory_stats_before_finetuning()
        
        trainer_stats = trainer.train()
        
        get_gpu_memory_stats_after_finetuning(trainer_stats, start_gpu_memory, max_memory)
        
        return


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
        print(f"Error extracting action sequence: {e}")
    return action_sequence

def run_inference(plan_dataset, data_idxs, planner, verbose:bool=False, retry_times:int=3, save_dir:str="", experiment_postfix:str=""):
    """Run inference on plan examples using the fine-tuned planner."""
    
    results = []
    for example in tqdm(plan_dataset.get_examples(data_idxs), desc="Running inference on plan examples"):
        image = Image.open(example["img_observation_file"])
        
        # Format the task planning prompt
        prompt_str = llm_task_planning.VLM_TASK_PLANNING_PROMPT.format(
            initial_state=example["belief_state"],
            language_goal=example["goal"],
            prev_actions=example["action_history"],
            operators=example["action_catalog"]
        )
        # prompt_str = llm_task_planning.BASELINE_TASK_PLANNING_PROMPT.format(
        #         language_goal=example["goal"],
        #         prev_actions=example["action_history"],
        #         operators=example["action_catalog"]
        # )
        # prompt_str = llm_task_planning.BASELINE_NOPREEFF_TASK_PLANNING_PROMPT.format(
        #         language_goal=example["goal"],
        #         prev_actions=example["action_history"],
        #         operators=example["action_catalog"]
        # )
        
        gt_plan = json.loads(example["gt_plan"])
        
        if verbose:
            print("\\n\\ninput prompt:")
            print("-" * 20)
            print(prompt_str[:500] + "..." if len(prompt_str) > 500 else prompt_str)
            print("-" * 20)
        
        for _ in range(retry_times):
            try:
                output_str = planner.generate(image, prompt_str)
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
                    "pred_plan": pred_plan,
                    "gt_plan": gt_plan,
                    "pred_action_sequence": pred_action_sequence,
                    "gt_action_sequence": gt_action_sequence,
                    "output_str": output_str,
                    "input_prompt": prompt_str
                }
                
                results.append(data_point)
                
                # Save individual example results
                if save_dir and experiment_postfix:
                    example_name = f"{example['dataset_id']}_{example['task_id']}_{example['plan_folder']}"
                    example_dir = os.path.join(save_dir, experiment_postfix, example_name)
                    os.makedirs(example_dir, exist_ok=True)
                    
                    # Save image
                    image_save_path = os.path.join(example_dir, "img_current_observation.png")
                    shutil.copy2(example["img_observation_file"], image_save_path)
                    
                    # Save belief state
                    with open(os.path.join(example_dir, "belief_state.json"), "w") as f:
                        f.write(example["belief_state"])
                    
                    # Save goal
                    with open(os.path.join(example_dir, "goal.json"), "w") as f:
                        json.dump({"language_goal": example["goal"]}, f, indent=4)
                    
                    # Save action history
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
                print(f"Error: {e}")
                continue
    
    return results

def run_inference_gpt4o(plan_dataset, data_idxs, engine:str="gpt-4o", retry_times:int=3, verbose:bool=False, save_dir:str="", experiment_postfix:str=""):
    """Run inference on plan examples using GPT-4o baseline."""
    
    print("*" * 20)
    print(f"Using GPT engine: {engine}...")
    print("*" * 20)
    
    results = []
    for example in tqdm(plan_dataset.get_examples(data_idxs), desc="Running inference on plan examples with GPT"):
        image_file = example["img_observation_file"]
        
        # Format the task planning prompt
        prompt_str = llm_task_planning.VLM_TASK_PLANNING_PROMPT.format(
            initial_state=example["belief_state"],
            language_goal=example["goal"],
            prev_actions=example["action_history"],
            operators=example["action_catalog"]
        )
        # prompt_str = llm_task_planning.BASELINE_TASK_PLANNING_PROMPT.format(
        #         language_goal=example["goal"],
        #         prev_actions=example["action_history"],
        #         operators=example["action_catalog"]
        # )
        # prompt_str = llm_task_planning.BASELINE_NOPREEFF_TASK_PLANNING_PROMPT.format(
        #         language_goal=example["goal"],
        #         prev_actions=example["action_history"],
        #         operators=example["action_catalog"]
        # )
        
        gt_plan = json.loads(example["gt_plan"])
        
        if verbose:
            print("\\n\\ninput prompt:")
            print("-" * 20)
            print(prompt_str[:500] + "..." if len(prompt_str) > 500 else prompt_str)
            print("-" * 20)
        
        for _ in range(retry_times):
            try:
                completions = multimodal_query(text_prompt=prompt_str,
                                               images=[image_file], engine=engine)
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
                    "pred_plan": pred_plan,
                    "gt_plan": gt_plan,
                    "pred_action_sequence": pred_action_sequence,
                    "gt_action_sequence": gt_action_sequence,
                    "output_str": output_str,
                    "input_prompt": prompt_str
                }
                
                results.append(data_point)
                
                # Save individual example results
                if save_dir and experiment_postfix:
                    example_name = f"{example['dataset_id']}_{example['task_id']}_{example['plan_folder']}"
                    example_dir = os.path.join(save_dir, experiment_postfix, example_name)
                    os.makedirs(example_dir, exist_ok=True)
                    
                    # Save image
                    image_save_path = os.path.join(example_dir, "img_current_observation.png")
                    shutil.copy2(image_file, image_save_path)
                    
                    # Save belief state
                    with open(os.path.join(example_dir, "belief_state.json"), "w") as f:
                        f.write(example["belief_state"])
                    
                    # Save goal
                    with open(os.path.join(example_dir, "goal.json"), "w") as f:
                        json.dump({"language_goal": example["goal"]}, f, indent=4)
                    
                    # Save action history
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
                print(f"Error: {e}")
                continue
    
    return results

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
            if save_dir and experiment_postfix:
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
            if save_dir and experiment_postfix:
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
    if save_dir and experiment_postfix:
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
    
    # Create experiment directory
    experiment_time = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    experiment_dir = os.path.join(cfg.experiment_dir, experiment_time)
    if os.path.exists(experiment_dir):
        while True:
            time.sleep(1)
            experiment_time = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            experiment_dir = os.path.join(cfg.experiment_dir, experiment_time)
            if not os.path.exists(experiment_dir):
                break
    
    # Add mode and generalization type to experiment directory name
    if cfg.mode == "finetune":
        experiment_dir = experiment_dir + f"_{cfg.TRAIN_TEST_SPLIT.generalization_type}_{cfg.SFT.num_train_epochs}epoch"
    elif cfg.mode == "inference":
        experiment_dir = experiment_dir + f"_{cfg.TRAIN_TEST_SPLIT.generalization_type}_{cfg.mode}"
    elif cfg.mode == "inference_gpt4o":
        engine = getattr(cfg.INFERENCE, 'engine', 'gpt-4o')
        experiment_dir = experiment_dir + f"_{cfg.TRAIN_TEST_SPLIT.generalization_type}_{cfg.mode}_{engine}"
    else:
        raise ValueError(f"Invalid mode: {cfg.mode}")
    
    os.makedirs(experiment_dir, exist_ok=True)
    
    # Save the config
    with open(os.path.join(experiment_dir, "config.yaml"), "w") as f:
        OmegaConf.save(cfg, f)
    
    # Load dataset
    dataset_cfg = dict(cfg.DATASET)
    plan_dataset = PlanDataset(**dataset_cfg)
    
    # Create train/test split
    split_result = plan_dataset.create_train_test_split(**cfg.TRAIN_TEST_SPLIT)
    
    if cfg.TRAIN_TEST_SPLIT.generalization_type == "cross_validation":
        # Handle k-fold cross validation
        for fold_idx, fold in enumerate(split_result):
            fold_experiment_dir = os.path.join(experiment_dir, f"fold_{fold_idx}")
            os.makedirs(fold_experiment_dir, exist_ok=True)
            
            train_idxs = fold["train_idxs"]
            test_idxs = fold["test_idxs"]
            test_task_id = fold["test_task_id"]
            
            print(f"\\n{'='*50}")
            print(f"Processing Fold {fold_idx + 1}/{len(split_result)}")
            print(f"Test Task: {test_task_id}")
            print(f"Train examples: {len(train_idxs)}, Test examples: {len(test_idxs)}")
            print(f"{'='*50}")
            
            if cfg.debug:
                train_idxs = train_idxs[:3]
                test_idxs = test_idxs[:3]
                print(f"Debug mode: reduced to {len(train_idxs)} train, {len(test_idxs)} test")
            
            if cfg.mode == "finetune":
                # Fine-tune model for this fold
                planner = UnslothVLMPlanner(**cfg.MODEL)
                planner.prepare_model_for_finetuning(cfg.FINETUNE)
                ft_dataset = plan_dataset.get_ft_dataset(train_idxs)
                
                # Set up SFT config for this fold
                fold_sft_cfg = dict(cfg.SFT)
                fold_sft_cfg["output_dir"] = os.path.join(fold_experiment_dir, "sft_outputs")
                os.makedirs(fold_sft_cfg["output_dir"], exist_ok=True)
                fold_sft_cfg["run_name"] = f"{experiment_time}_fold_{fold_idx}"
                fold_sft_cfg["report_to"] = "wandb"
                
                planner.finetune(ft_dataset, fold_sft_cfg)
                
                # Run inference on test set
                test_results = run_inference(plan_dataset, test_idxs, planner, 
                                            save_dir=fold_experiment_dir, experiment_postfix="test", **cfg.INFERENCE)
                evaluate_results(test_results, save_dir=fold_experiment_dir, experiment_postfix="test")
                
                # Run inference on subsampled train set
                subsampled_train_idxs = train_idxs[:min(len(test_idxs), len(train_idxs))]
                train_results = run_inference(plan_dataset, subsampled_train_idxs, planner,
                                            save_dir=fold_experiment_dir, experiment_postfix="subsampled_train", **cfg.INFERENCE)
                evaluate_results(train_results, save_dir=fold_experiment_dir, experiment_postfix="subsampled_train")
            
            elif cfg.mode == "inference":
                # Load fine-tuned model for this fold from specified checkpoint
                if hasattr(cfg, 'sft_checkpoint_path') and test_task_id in cfg.sft_checkpoint_path:
                    checkpoint_path = cfg.sft_checkpoint_path[test_task_id]
                    print(f"Using checkpoint for task {test_task_id}: {checkpoint_path}")
                else:
                    raise ValueError(f"No checkpoint specified for test task {test_task_id}. Please add sft_checkpoint_path section to config with mapping.")
                
                model_cfg = dict(cfg.MODEL)
                model_cfg["sft_checkpoint_path"] = checkpoint_path
                planner = UnslothVLMPlanner(**model_cfg)
                
                # Run inference
                test_results = run_inference(plan_dataset, test_idxs, planner,
                                            save_dir=fold_experiment_dir, experiment_postfix="test", **cfg.INFERENCE)
                evaluate_results(test_results, save_dir=fold_experiment_dir, experiment_postfix="test")
                
                subsampled_train_idxs = train_idxs[:min(len(test_idxs), len(train_idxs))]
                train_results = run_inference(plan_dataset, subsampled_train_idxs, planner,
                                            save_dir=fold_experiment_dir, experiment_postfix="subsampled_train", **cfg.INFERENCE)
                evaluate_results(train_results, save_dir=fold_experiment_dir, experiment_postfix="subsampled_train")
            
            elif cfg.mode == "inference_gpt4o":
                # Run GPT-4o baseline
                test_results = run_inference_gpt4o(plan_dataset, test_idxs, 
                                                 save_dir=fold_experiment_dir, experiment_postfix="test", **cfg.INFERENCE)
                evaluate_results(test_results, save_dir=fold_experiment_dir, experiment_postfix="test")
                
                subsampled_train_idxs = train_idxs[:min(len(test_idxs), len(train_idxs))]
                train_results = run_inference_gpt4o(plan_dataset, subsampled_train_idxs,
                                                  save_dir=fold_experiment_dir, experiment_postfix="subsampled_train", **cfg.INFERENCE)
                evaluate_results(train_results, save_dir=fold_experiment_dir, experiment_postfix="subsampled_train")
        
        print(f"\\n{'='*50}")
        print(f"Completed all {len(split_result)} folds for cross-validation")
        print(f"Results saved to {experiment_dir}")
        print(f"{'='*50}")
        
        # Aggregate evaluation results across all folds
        print("\\nAggregating evaluation results across k-folds...")
        aggregate_cross_validation_results(experiment_dir, len(split_result))
    
    elif cfg.TRAIN_TEST_SPLIT.generalization_type == "new_data":
        # Handle new data generalization (single train/test split)
        train_idxs = split_result["train_idxs"]
        test_idxs = split_result["test_idxs"]
        
        print(f"\\n{'='*50}")
        print(f"Processing New Data Generalization")
        print(f"Train datasets: {split_result['train_dataset_ids']}")
        print(f"Test dataset: {split_result['test_dataset_id']}")
        print(f"Train examples: {len(train_idxs)}, Test examples: {len(test_idxs)}")
        print(f"{'='*50}")
        
        if cfg.debug:
            train_idxs = train_idxs[:3]
            test_idxs = test_idxs[:3]
            print(f"Debug mode: reduced to {len(train_idxs)} train, {len(test_idxs)} test")
        
        if cfg.mode == "finetune":
            # Fine-tune model
            planner = UnslothVLMPlanner(**cfg.MODEL)
            planner.prepare_model_for_finetuning(cfg.FINETUNE)
            ft_dataset = plan_dataset.get_ft_dataset(train_idxs)
            
            # Set up SFT config
            sft_cfg = dict(cfg.SFT)
            sft_cfg["output_dir"] = os.path.join(experiment_dir, "sft_outputs")
            os.makedirs(sft_cfg["output_dir"], exist_ok=True)
            sft_cfg["run_name"] = experiment_time
            sft_cfg["report_to"] = "wandb"
            
            planner.finetune(ft_dataset, sft_cfg)
            
            # Run inference on test set
            test_results = run_inference(plan_dataset, test_idxs, planner,
                                        save_dir=experiment_dir, experiment_postfix="test", **cfg.INFERENCE)
            evaluate_results(test_results, save_dir=experiment_dir, experiment_postfix="test")
            
            # Run inference on subsampled train set
            subsampled_train_idxs = train_idxs[:min(len(test_idxs), len(train_idxs))]
            train_results = run_inference(plan_dataset, subsampled_train_idxs, planner,
                                        save_dir=experiment_dir, experiment_postfix="subsampled_train", **cfg.INFERENCE)
            evaluate_results(train_results, save_dir=experiment_dir, experiment_postfix="subsampled_train")
        
        elif cfg.mode == "inference":
            # Load fine-tuned model
            planner = UnslothVLMPlanner(**cfg.MODEL)
            
            # Run inference
            test_results = run_inference(plan_dataset, test_idxs, planner,
                                        save_dir=experiment_dir, experiment_postfix="test", **cfg.INFERENCE)
            evaluate_results(test_results, save_dir=experiment_dir, experiment_postfix="test")
            
            subsampled_train_idxs = train_idxs[:min(len(test_idxs), len(train_idxs))]
            train_results = run_inference(plan_dataset, subsampled_train_idxs, planner,
                                        save_dir=experiment_dir, experiment_postfix="subsampled_train", **cfg.INFERENCE)
            evaluate_results(train_results, save_dir=experiment_dir, experiment_postfix="subsampled_train")
        
        elif cfg.mode == "inference_gpt4o":
            # Run GPT-4o baseline
            test_results = run_inference_gpt4o(plan_dataset, test_idxs,
                                             save_dir=experiment_dir, experiment_postfix="test", **cfg.INFERENCE)
            evaluate_results(test_results, save_dir=experiment_dir, experiment_postfix="test")
            
            subsampled_train_idxs = train_idxs[:min(len(test_idxs), len(train_idxs))]
            train_results = run_inference_gpt4o(plan_dataset, subsampled_train_idxs,
                                              save_dir=experiment_dir, experiment_postfix="subsampled_train", **cfg.INFERENCE)
            evaluate_results(train_results, save_dir=experiment_dir, experiment_postfix="subsampled_train")
        
        print(f"\\n{'='*50}")
        print(f"Completed new data generalization")
        print(f"Results saved to {experiment_dir}")
        print(f"{'='*50}")
    
    elif cfg.TRAIN_TEST_SPLIT.generalization_type == "random":
        # Handle random generalization (single train/test split within each task)
        train_idxs = split_result["train_idxs"]
        test_idxs = split_result["test_idxs"]
        
        print(f"\\n{'='*50}")
        print(f"Processing Random Generalization")
        print(f"Train ratio: {split_result['train_ratio']}")
        print(f"Train examples: {len(train_idxs)}, Test examples: {len(test_idxs)}")
        print(f"Task-wise splits: {split_result['task_splits']}")
        print(f"{'='*50}")
        
        if cfg.debug:
            train_idxs = train_idxs[:3]
            test_idxs = test_idxs[:3]
            print(f"Debug mode: reduced to {len(train_idxs)} train, {len(test_idxs)} test")
        
        if cfg.mode == "finetune":
            # Fine-tune model
            planner = UnslothVLMPlanner(**cfg.MODEL)
            planner.prepare_model_for_finetuning(cfg.FINETUNE)
            ft_dataset = plan_dataset.get_ft_dataset(train_idxs)
            
            # Set up SFT config
            sft_cfg = dict(cfg.SFT)
            sft_cfg["output_dir"] = os.path.join(experiment_dir, "sft_outputs")
            os.makedirs(sft_cfg["output_dir"], exist_ok=True)
            sft_cfg["run_name"] = experiment_time
            sft_cfg["report_to"] = "wandb"
            
            planner.finetune(ft_dataset, sft_cfg)
            
            # Run inference on test set
            test_results = run_inference(plan_dataset, test_idxs, planner,
                                        save_dir=experiment_dir, experiment_postfix="test", **cfg.INFERENCE)
            evaluate_results(test_results, save_dir=experiment_dir, experiment_postfix="test")
            
            # Run inference on subsampled train set
            subsampled_train_idxs = train_idxs[:min(len(test_idxs), len(train_idxs))]
            train_results = run_inference(plan_dataset, subsampled_train_idxs, planner,
                                        save_dir=experiment_dir, experiment_postfix="subsampled_train", **cfg.INFERENCE)
            evaluate_results(train_results, save_dir=experiment_dir, experiment_postfix="subsampled_train")
        
        elif cfg.mode == "inference":
            # Load fine-tuned model
            planner = UnslothVLMPlanner(**cfg.MODEL)
            
            # Run inference
            test_results = run_inference(plan_dataset, test_idxs, planner,
                                        save_dir=experiment_dir, experiment_postfix="test", **cfg.INFERENCE)
            evaluate_results(test_results, save_dir=experiment_dir, experiment_postfix="test")
            
            subsampled_train_idxs = train_idxs[:min(len(test_idxs), len(train_idxs))]
            train_results = run_inference(plan_dataset, subsampled_train_idxs, planner,
                                        save_dir=experiment_dir, experiment_postfix="subsampled_train", **cfg.INFERENCE)
            evaluate_results(train_results, save_dir=experiment_dir, experiment_postfix="subsampled_train")
        
        elif cfg.mode == "inference_gpt4o":
            # Run GPT-4o baseline
            test_results = run_inference_gpt4o(plan_dataset, test_idxs,
                                             save_dir=experiment_dir, experiment_postfix="test", **cfg.INFERENCE)
            evaluate_results(test_results, save_dir=experiment_dir, experiment_postfix="test")
            
            subsampled_train_idxs = train_idxs[:min(len(test_idxs), len(train_idxs))]
            train_results = run_inference_gpt4o(plan_dataset, subsampled_train_idxs,
                                              save_dir=experiment_dir, experiment_postfix="subsampled_train", **cfg.INFERENCE)
            evaluate_results(train_results, save_dir=experiment_dir, experiment_postfix="subsampled_train")
        
        print(f"\\n{'='*50}")
        print(f"Completed random generalization")
        print(f"Results saved to {experiment_dir}")
        print(f"{'='*50}")
    
    else:
        raise ValueError(f"Invalid generalization type: {cfg.TRAIN_TEST_SPLIT.generalization_type}")


if __name__ == "__main__":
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
    args = parser.parse_args()
    base_cfg = OmegaConf.load(args.base_config_file)
    cfg = OmegaConf.load(args.config_file)
    cfg = OmegaConf.merge(base_cfg, cfg)
    
    main(cfg)


