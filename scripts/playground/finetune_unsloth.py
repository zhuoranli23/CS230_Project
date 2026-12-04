#!/usr/bin/env python3
"""
Training script for predicate classification using Unsloth VLM models.

This script supports four generalization types:
- random: Random split per predicate
- environment: Environment-based split (last environment for testing)  
- semantic: Semantic cluster-based split (proportional split per cluster)
- predicate_dir_leave_one_out: Leave one predicate directory out for testing

Required dependencies for semantic clustering:
- openai (for embeddings and cluster naming)
- scikit-learn (for clustering algorithms)
- numpy (for array operations)

Usage:
    python finetune_unsloth.py --config_file path/to/config.yaml
"""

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
from transformers import EarlyStoppingCallback

# --------------------------- DDP bootstrap ---------------------------
# This script is intended to be launched via:
#   torchrun --nproc_per_node N_GPUS finetune_unsloth.py ...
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


# Disable Unsloth compilation to avoid hanging in multi-process launches.
os.environ.setdefault("UNSLOTH_COMPILE_DISABLE", "1")


def filter_invalid_image_indices(
    predicate_dataset,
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
            valid_idxs, invalid_records = predicate_dataset.filter_indices_with_valid_images(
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
    valid_idxs, invalid_records = predicate_dataset.filter_indices_with_valid_images(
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


# =====================================================================
# ESSENTIAL PATCH: Fix Unsloth gradient checkpointing for DDP (Vision)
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
                        return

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


# Patch before importing unsloth
try:
    patch_unsloth_gradient_checkpointing()
except Exception:
    pass
try:
    import matplotlib.pyplot as plt
    import matplotlib
    matplotlib.use('Agg')  # Use non-interactive backend for server environments
    MATPLOTLIB_AVAILABLE = True
except ImportError as e:
    rank0_print(f"Warning: matplotlib not available: {e}")
    rank0_print("Histogram plots will be skipped")
    MATPLOTLIB_AVAILABLE = False

try:
    from unsloth import FastVisionModel # FastLanguageModel for LLMs
    from unsloth.trainer import UnslothVisionDataCollator
    UNSLOTH_AVAILABLE = True
    from trl import SFTTrainer, SFTConfig
    from peft import PeftModel  # For loading LoRA adapters from checkpoints

    # Patch again after import (safe no-op if already patched)
    try:
        patch_unsloth_gradient_checkpointing()
    except Exception:
        pass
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
    rank0_print(f"Warning: Clustering dependencies not available: {e}")
    rank0_print("Semantic clustering will fall back to single-predicate clusters")
    CLUSTERING_AVAILABLE = False

from paw.foundation_model.parsing import parse_json, extract_python_program

import paw.utils.env  # import api keys
from paw.foundation_model.gpt import get_chat_completions, paraphrase_negation, multimodal_query, create_jsonl_file, upload_finetuning_file


# ================================
# utils
# ================================

PROMPT_TEMPLATE = """
You are a helpful assistant that can answer questions about the image.

Given the image, determine if a natural language description of the state of the world as shown in the image is true or false.

IMPORTANT: Your response must be a fenced JSON code block that strictly follows the format shown below. Do not include any other text outside the code block.

Your answer must be exactly "true" or "false" (lowercase strings only). No other values such as "unknown", "uncertain", or any variation are allowed.

Example output format (if the description is true):

```json
{{
    "answer": "true"
}}
```

Example output format (if the description is false):

```json
{{
    "answer": "false"
}}
```

IMPORATANT -- SPECIAL CASE: 
1. When the description is "The water is hot." -- then the answer is "true" if the displayed temperature is 65°C or higher; otherwise, the answer is "false".
2. When the description is "The stove is turned on." -- then the answer is "true" if the induction cooktop display shows a numeric power level (e.g., 1-12); otherwise, the answer is "false".

Natural language description of the state of the world: {predicate}

Determine if the description is true or false. Output your answer as a fenced JSON code block in the exact format shown above.
"""
# PROMPT_TEMPLATE = """
# You are a helpful assistant that can answer questions about the image.

# Given the image, determine if a natural language description of the state of the world as shown in the image is true or false.

# Write your answer in the following JSON format, using only `"true"` or `"false"` as the value of `"answer"` based on your best judgment. Do not answer `"unknown"` or anything else. For example

# ```json
# {{
#     "answer": "false" // if the description is false, or "true" if the description is true
# }}
# ```

# Natural language description of the state of the world: {predicate}

# Determine if the description is true or false.
# """
# PROMPT_TEMPLATE = """
# You are an expert visual-reasoning assistant that can evaluate the truth of a statement based on the provided image.

# You will be given a natural language description of a possible state of the world. Your task is to determine **strictly** whether this description is true or false based on the image.

# You **must respond in the following exact JSON format**, and only with `"true"` or `"false"` as the value of `"answer"` with your best judgment - you must not answer "unknown" or anything else. Do not add explanations, comments, or any other words.

# Output JSON Format:

# ```json
# {{
#     "answer": "true"
# }}
# ```
# or
# ```json
# {{
#     "answer": "false"
# }}
# ```

# Natural language description of the state of the world: {predicate}

# Determine if the description is true or false based on the image. Reply only with `"true"` or `"false"` in the **exact** JSON format above.
# """

# PROMPT_TEMPLATE = """
# You are an expert visual-reasoning assistant that can evaluate the truth of a statement about the state of the world as shown in the given image.

# **Objective**:
# You are given an RGB image captured from an egocentric (first-person) kitchen scene, along with a natural language statement describing the state of the world as shown in the image. The user’s **right hand is always the only hand possibly present**, and it will be pre-masked in **green** if visible. You can use this green mask as a strong hint to identify and localize the right hand. Your **goal** is to **strictly determine whether the given statement is true or false based on the image**.

# **Output**:
# You **must respond in the following exact JSON format**, using only `"true"` or `"false"` as the value of `"answer"` based on your best judgment. Do **not** answer `"unknown"` or anything else. Do **not** include explanations, comments, or additional text.

# **Output JSON Format**:

# ```json
# {{
#     "answer": "true" // if the statement is true
# }}
# ```
# or
# ```json
# {{
#     "answer": "false" // if the statement is false
# }}
# ```

# Natural language statement about the state of the world: {predicate}

# Determine whether the statement is true or false based on the given image. Reply only with `"true"` or `"false"` in the **exact** JSON format above.
# """

OUTPUT_TEMPLATE = """
```json
{{
    "answer": "{label}"
}}
```
"""

def convert_to_conversation(prompt, image, output):
    conversation = [
        { "role": "user",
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

def get_gpu_memory_stats_before_finetuning(device: Optional[torch.device] = None):
    # @title Show current memory stats
    if not torch.cuda.is_available():
        return 0.0, 0.0
    device = device or get_local_torch_device()
    device_idx = device.index if device.type == "cuda" else torch.cuda.current_device()
    gpu_stats = torch.cuda.get_device_properties(device_idx)
    start_gpu_memory = round(torch.cuda.max_memory_reserved(device_idx) / 1024 / 1024 / 1024, 3)
    max_memory = round(gpu_stats.total_memory / 1024 / 1024 / 1024, 3)
    rank0_print(f"GPU[{device_idx}] = {gpu_stats.name}. Max memory = {max_memory} GB.")
    rank0_print(f"{start_gpu_memory} GB of memory reserved.")
    return start_gpu_memory, max_memory

def get_gpu_memory_stats_after_finetuning(trainer_stats, start_gpu_memory, max_memory, device: Optional[torch.device] = None):
    # @title Show final memory and time stats
    if not torch.cuda.is_available():
        return
    device = device or get_local_torch_device()
    device_idx = device.index if device.type == "cuda" else torch.cuda.current_device()
    used_memory = round(torch.cuda.max_memory_reserved(device_idx) / 1024 / 1024 / 1024, 3)
    used_memory_for_lora = round(used_memory - start_gpu_memory, 3)
    used_percentage = round(used_memory / max_memory * 100, 3) if max_memory else 0.0
    lora_percentage = round(used_memory_for_lora / max_memory * 100, 3) if max_memory else 0.0
    rank0_print(f"{trainer_stats.metrics['train_runtime']} seconds used for training.")
    rank0_print(f"{round(trainer_stats.metrics['train_runtime']/60, 2)} minutes used for training.")
    rank0_print(f"Peak reserved memory = {used_memory} GB.")
    rank0_print(f"Peak reserved memory for training = {used_memory_for_lora} GB.")
    rank0_print(f"Peak reserved memory % of max memory = {used_percentage} %.")
    rank0_print(f"Peak reserved memory for training % of max memory = {lora_percentage} %.")

# ================================
# load data
# ================================

class PredicateDataset:

    def __init__(self, predicate_dir, verbose:bool=False, clustering_file:str=""):
        """
        Initialize PredicateDataset with either a single predicate directory or a list of predicate directories.
        
        Args:
            predicate_dir: Either a string path to a single predicate directory, 
                          or a list of string paths to multiple predicate directories (for environment generalization)
            verbose: Whether to print verbose information
            clustering_file: Path to save/load semantic clustering results for reproducibility.
                           If file exists and validates, it will be used. Otherwise, new clustering 
                           will be performed and saved to this path.
        """

        self.examples = []
        self.predicates = set()
        self.environments = []
        self.predicate_dirs = []

        # Handle both single directory (backward compatibility) and list of directories
        # print(predicate_dir, type(predicate_dir))
        if isinstance(predicate_dir, str):
            predicate_dirs = [predicate_dir]
        elif isinstance(predicate_dir, (list, ListConfig)):
            predicate_dirs = predicate_dir
        else:
            raise ValueError("predicate_dir must be either a string or a list of strings")
        
        # predicate_dirs = list(sorted(predicate_dirs))
        
        # Extract environment names from predicate directory paths
        for pred_dir in predicate_dirs:
            # Extract environment name from second-to-last part of path
            path_parts = pred_dir.strip('/').split('/')
            if len(path_parts) >= 2:
                environment_name = path_parts[-2]
            else:
                environment_name = f"env_{len(self.environments)}"  # fallback naming
            self.environments.append(environment_name)
        
        # Load data from all predicate directories
        for env_idx, pred_dir in enumerate(predicate_dirs):
            environment_name = self.environments[env_idx]
            
            for predicate in sorted(os.listdir(pred_dir)):
                predicate_path = os.path.join(pred_dir, predicate)
                if not os.path.isdir(predicate_path):
                    continue
                # # skip predicates that contain "hand", not of our interest
                if "right hand" in predicate or "left hand" in predicate:
                    continue

                # the predicate_dir dataset is normalized, folder structure: predicate_dir/predicate/negative_examples/image.jpg, predicate_dir/predicate/positive_examples/image.jpg
                # if "normalized" in pred_dir or "unified" in pred_dir:
                if True:
                    positive_dir = os.path.join(predicate_path, "positive_examples")
                    negative_dir = os.path.join(predicate_path, "negative_examples")

                    # Positive examples
                    if os.path.isdir(positive_dir):
                        for image_file in sorted(os.listdir(positive_dir)):
                            if image_file.lower().endswith(".jpg"):
                                example = {
                                    "image_file": os.path.join(positive_dir, image_file),
                                    "predicate": predicate,
                                    "gt_label": "true",
                                    "environment": environment_name,
                                    "predicate_dir": pred_dir,
                                }
                                self.examples.append(example)
                                self.predicates.add(predicate)

                    # Negative examples
                    if os.path.isdir(negative_dir):
                        for image_file in sorted(os.listdir(negative_dir)):
                            if image_file.lower().endswith(".jpg"):
                                example = {
                                    "image_file": os.path.join(negative_dir, image_file),
                                    "predicate": predicate,
                                    "gt_label": "false",
                                    "environment": environment_name,
                                    "predicate_dir": pred_dir,
                                }
                                self.examples.append(example)
                                self.predicates.add(predicate)

                # the predicate_dir dataset is not normalized, folder structure: predicate_dir/NOT_predicate/image.jpg, predicate_dir/predicate/image.jpg
                else:
                    for image_file in sorted(os.listdir(predicate_path)):
                        if image_file.lower().endswith(".jpg"):
                            # important: we will remove NOT_ prefix from these predicates and use the as negative examples for the predicate
                            if predicate.startswith("NOT_"):
                                gt_label = "false"
                                new_predicate = predicate[4:]
                            else:
                                gt_label = "true"
                                new_predicate = predicate

                            example = {
                                "image_file": os.path.join(pred_dir, predicate, image_file),
                                "predicate": new_predicate,
                                "gt_label": gt_label,
                                "environment": environment_name,
                                "predicate_dir": pred_dir
                            }
                            self.examples.append(example)
                            self.predicates.add(new_predicate)
                        
        self.predicates = sorted(list(self.predicates))
        self.predicate_dirs = predicate_dirs
        
        # # Perform semantic clustering of predicates
        # self.predicate_clusters = self._perform_semantic_clustering(clustering_file)
        # self.predicate_to_cluster = {}
        # for cluster in self.predicate_clusters:
        #     cluster_name = cluster["cluster_name"]
        #     for predicate in cluster["predicates"]:
        #         self.predicate_to_cluster[predicate] = cluster_name
        
        # # Add cluster information to examples
        # for example in self.examples:
        #     predicate = example["predicate"]
        #     example["cluster"] = self.predicate_to_cluster.get(predicate, "unknown_cluster")
        
        if verbose:
            print(f"Loaded {len(self.environments)} environments: {self.environments}")
            print(f"Loaded {len(self.predicate_dirs)} predicate dirs: {self.predicate_dirs}")
            print(f"Loaded {len(self.predicates)} predicates")
            print(f"Loaded {len(self.examples)} examples")
            print(f"Average number of examples per predicate: {len(self.examples) / len(self.predicates)}")
            
            # Print environment distribution
            env_counts = {}
            for example in self.examples:
                env = example["environment"]
                env_counts[env] = env_counts.get(env, 0) + 1
            print("Environment distribution:")
            for env, count in env_counts.items():
                print(f"  {env}: {count} examples")
            
            # # Print cluster information
            # cluster_counts = {}
            # for example in self.examples:
            #     cluster = example["cluster"]
            #     cluster_counts[cluster] = cluster_counts.get(cluster, 0) + 1
            # print(f"Loaded {len(self.predicate_clusters)} semantic clusters:")
            # for cluster in self.predicate_clusters:
            #     cluster_name = cluster["cluster_name"]
            #     predicates = cluster["predicates"]
            #     count = cluster_counts.get(cluster_name, 0)
            #     print(f"  {cluster_name}: {len(predicates)} predicates, {count} examples")
            #     # print(f"    Predicates: {predicates}")

    def _perform_semantic_clustering(self, clustering_file:str):
        """
        Perform semantic clustering of predicates using embeddings + clustering + GPT naming.
        
        Args:
            clustering_file: Path to save/load clustering results for reproducibility
        
        Returns:
            List of cluster dictionaries with 'cluster_name' and 'predicates' keys
        """
        
        # Use self.predicates directly - it already contains cleaned predicate names
        # without "NOT_" prefix, so positive and negative examples will naturally
        # be grouped together in the same clusters
        raw_predicates = sorted(list(self.predicates))
        
        print(f"Performing semantic clustering on {len(raw_predicates)} predicates...")
        # print(f"Predicates: {raw_predicates[:10]}{'...' if len(raw_predicates) > 10 else ''}")
        
        # Try to load existing clustering file if provided
        if clustering_file and os.path.exists(clustering_file):
            print(f"Found existing clustering file: {clustering_file}")
            try:
                with open(clustering_file, 'r') as f:
                    existing_clusters = json.load(f)
                
                # Validate the existing clustering
                self._validate_clustering_result(existing_clusters, raw_predicates)
                print(f"Successfully loaded and validated {len(existing_clusters)} clusters from file")
                return existing_clusters
                
            except Exception as e:
                print(f"Failed to load/validate existing clustering file: {e}")
                print("Proceeding with new clustering...")
        
        # Check if clustering dependencies are available
        if not CLUSTERING_AVAILABLE:
            raise ImportError("Required clustering dependencies (openai, scikit-learn) are not available")
        
        # Step 1: Get embeddings for all predicates
        print("Step 1: Getting embeddings from OpenAI...")
        
        from openai import OpenAI
        client = OpenAI()  # Uses OPENAI_API_KEY environment variable
        
        response = client.embeddings.create(
            model="text-embedding-3-large",
            input=raw_predicates
        )
        embeddings = [d.embedding for d in response.data]
        print(f"✅ Computed embeddings for {len(embeddings)} predicates")
        
        # Step 2: Perform clustering using embeddings
        print("Step 2: Performing clustering...")
        
        # Determine number of clusters (heuristic: roughly sqrt of number of predicates, but at least 5 and at most 30)
        n_clusters = max(5, min(30, int(np.sqrt(len(raw_predicates)))))
        # n_clusters = 30
        print(f"Using {n_clusters} clusters for {len(raw_predicates)} predicates")
        
        embeddings_array = np.array(embeddings)
        
        clust = AgglomerativeClustering(
            n_clusters=n_clusters,
            metric='cosine',
            linkage='average'
        )
        labels = clust.fit_predict(embeddings_array)
        print(f"✅ Clustering completed")
        
        # Step 3: Generate cluster names using GPT
        print("Step 3: Generating cluster names with GPT...")
        
        clusters = []
        for cluster_id in sorted(set(labels)):
            # Get predicates in this cluster
            cluster_predicates = [raw_predicates[i] for i, lbl in enumerate(labels) if lbl == cluster_id]
            
            # Create prompt for cluster naming using ALL predicates in the cluster
            cluster_naming_prompt = f"""You are analyzing predicates used in robotic task planning and vision-language models for household activities.

            Below are {len(cluster_predicates)} semantically similar predicates that describe states in kitchen/cooking scenarios:

            {cluster_predicates}

            TASK: Create a concise, informative cluster name that captures the shared semantic meaning of these predicates.

            REQUIREMENTS:
            - Use 2-6 words that describe the common concept
            - Focus on the core semantic meaning (e.g., "Object location", "Container water status", "Device power status", "Container emptiness status")
            - Avoid being too specific to individual predicates
            - Use clear, descriptive language suitable for robotics/AI systems

            Examples of good cluster names:
            - "Device power status"
            - "Hand contact with objects"  
            - "Object placement status"
            - "Water flow status"
            - "Container water status"
            - "Container emptiness status"

            Respond with ONLY the cluster name, no additional text or explanation."""

            try:
                # Use the existing helper function from segment.py
                response = get_chat_completions(
                    [{"role": "user", "content": cluster_naming_prompt}], 
                    engine="gpt-5"
                )
                response_text = response[0]
                
                cluster_name = response_text.strip()
                
                # Clean up the cluster name
                cluster_name = cluster_name.strip('"\'').strip()
                if not cluster_name:
                    cluster_name = f"Cluster {cluster_id}"
                    
                print(f"  Cluster {cluster_id}: '{cluster_name}' ({len(cluster_predicates)} predicates)")
                
            except Exception as e:
                print(f"  Error generating name for cluster {cluster_id}: {e}")
                raise RuntimeError(f"Failed to generate cluster name for cluster {cluster_id}: {e}")
            
            clusters.append({
                "cluster_name": cluster_name,
                "predicates": cluster_predicates
            })
        
        # Validate the clustering result
        self._validate_clustering_result(clusters, raw_predicates)
        
        print(f"✅ Successfully created {len(clusters)} semantic clusters using embedding-based approach")
        
        # Save clustering result if file path provided
        if clustering_file:
            os.makedirs(os.path.dirname(clustering_file) if os.path.dirname(clustering_file) else ".", exist_ok=True)
            with open(clustering_file, 'w') as f:
                json.dump(clusters, f, indent=4)
            print(f"✅ Saved clustering result to {clustering_file}")
        
        return clusters
    
    def _validate_clustering_result(self, clusters, original_predicates):
        """
        Validate that the clustering result contains all original predicates exactly once.
        
        Args:
            clusters: List of cluster dictionaries
            original_predicates: List of original predicate strings
        """
        
        # Collect all predicates from clusters
        clustered_predicates = []
        for cluster in clusters:
            clustered_predicates.extend(cluster["predicates"])
        
        # Check that every original predicate appears exactly once
        original_set = set(original_predicates)
        clustered_set = set(clustered_predicates)
        
        if original_set != clustered_set:
            missing = original_set - clustered_set
            extra = clustered_set - original_set
            
            error_msg = "Clustering validation failed:\n"
            if missing:
                error_msg += f"Missing predicates: {missing}\n"
            if extra:
                error_msg += f"Extra predicates: {extra}\n"
            
            raise ValueError(error_msg)
        
        # Check for duplicates within clusters
        if len(clustered_predicates) != len(clustered_set):
            raise ValueError("Clustering contains duplicate predicates")
        
        print("Clustering validation passed")

    def get_ft_dataset(self, idxs, preload_images: bool = False):
        """Prepare fine-tuning dataset. Use lazy loading by default to avoid OOM."""
        if not preload_images:
            return PredicateConversationDataset(self, idxs)

        ft_dataset = []
        for idx in tqdm(
            idxs,
            desc="Preparing training data for predicates",
            disable=(IS_DIST and not is_rank0()),
        ):
            example = self.examples[idx]
            with Image.open(example["image_file"]) as img:
                image = img.convert("RGB")

            prompt_str = PROMPT_TEMPLATE.format(predicate=example["predicate"])
            output_str = OUTPUT_TEMPLATE.format(label=example["gt_label"])
            ft_dataset.append(convert_to_conversation(prompt_str, image, output_str))

        return ft_dataset

    def __len__(self):
        return len(self.examples)

    def filter_indices_with_valid_images(self, idxs, desc: str = "Validating images"):
        """Return (valid_idxs, invalid_records) after attempting to open/convert images."""
        valid_idxs = []
        invalid_records = []
        for idx in tqdm(
            idxs,
            desc=desc,
            disable=(IS_DIST and not is_rank0()),
        ):
            image_path = self.examples[idx]["image_file"]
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

    @staticmethod
    def _format_ratio(value: float) -> str:
        return f"{value:.6f}".rstrip("0").rstrip(".")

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

    def _create_train_test_split_single(
        self,
        generalization_type: str = "random",
        train_ratio: float = 0.8,
        validation_ratio: float = 0.0,
        test_ratio: Optional[float] = None,
        random_seed: int = 42,
        train_example_per_predicate: Optional[int] = None,
        test_example_per_predicate: Optional[int] = None,
        save_dir: str = "",
    ):

        # TODO: bug fix, change pickle file

        train_idxs = []
        val_idxs = []
        test_idxs = []

        random.seed(random_seed)

        if generalization_type == "random":
            train_ratio, validation_ratio, test_ratio = self._resolve_random_split_ratios(
                train_ratio=train_ratio,
                validation_ratio=validation_ratio,
                test_ratio=test_ratio,
            )

        if save_dir:
            os.makedirs(save_dir, exist_ok=True)
            if generalization_type == "random":
                save_path = os.path.join(
                    save_dir,
                    f"{generalization_type}_"
                    f"{self._format_ratio(train_ratio)}_"
                    f"{self._format_ratio(validation_ratio)}_"
                    f"{self._format_ratio(test_ratio)}_"
                    f"{random_seed}.pkl",
                )
            else:
                save_path = os.path.join(save_dir, f"{generalization_type}_{train_ratio}_{random_seed}.pkl")
            if generalization_type == "semantic":
                # # Include number of clusters in filename for semantic generalization
                # num_clusters = len(self.predicate_clusters) if hasattr(self, 'predicate_clusters') else 0
                # save_path = os.path.join(save_dir, f"{generalization_type}_{train_ratio}_{random_seed}_{num_clusters}clusters.pkl")
                pass
            
            if os.path.exists(save_path):
                try:
                    with open(save_path, "rb") as f:
                        split_dict = pickle.load(f)
                    
                    # Validate the loaded split
                    train_idxs_loaded = split_dict["train_idxs"]
                    val_idxs_loaded = split_dict.get("val_idxs", [])
                    test_idxs_loaded = split_dict["test_idxs"]
                    
                    # Check 1: Generalization type matches
                    saved_generalization_type = split_dict.get("generalization_type", "unknown")
                    if saved_generalization_type != generalization_type:
                        print(f"Generalization type mismatch: saved={saved_generalization_type}, current={generalization_type}")
                        print("Proceeding with new split generation...")
                    elif generalization_type == "random":
                        if validation_ratio > 0 and not val_idxs_loaded:
                            print("Validation split missing in saved random split")
                            print("Proceeding with new split generation...")
                        elif validation_ratio == 0 and val_idxs_loaded:
                            print("Unexpected validation split in saved random split")
                            print("Proceeding with new split generation...")
                        else:
                            saved_train_ratio = split_dict.get("train_ratio", None)
                            saved_val_ratio = split_dict.get("validation_ratio", 0.0)
                            saved_test_ratio = split_dict.get("test_ratio", None)
                            if (
                                saved_train_ratio is None
                                or saved_test_ratio is None
                                or abs(saved_train_ratio - train_ratio) > 1e-6
                                or abs(saved_val_ratio - validation_ratio) > 1e-6
                                or abs(saved_test_ratio - test_ratio) > 1e-6
                            ):
                                print(
                                    "Random split ratio mismatch: "
                                    f"saved(train={saved_train_ratio}, val={saved_val_ratio}, test={saved_test_ratio}) "
                                    f"!= current(train={train_ratio}, val={validation_ratio}, test={test_ratio})"
                                )
                                print("Proceeding with new split generation...")
                    # Check 2: Dataset size matches (total examples)
                    elif generalization_type == "random" and validation_ratio > 0:
                        if len(train_idxs_loaded) + len(val_idxs_loaded) + len(test_idxs_loaded) != len(self.examples):
                            print(
                                f"Dataset size mismatch: saved={len(train_idxs_loaded) + len(val_idxs_loaded) + len(test_idxs_loaded)}, "
                                f"current={len(self.examples)}"
                            )
                            print("Proceeding with new split generation...")
                    elif len(train_idxs_loaded) + len(test_idxs_loaded) != len(self.examples):
                        print(
                            f"Dataset size mismatch: saved={len(train_idxs_loaded) + len(test_idxs_loaded)}, "
                            f"current={len(self.examples)}"
                        )
                        print("Proceeding with new split generation...")
                    # Check 3: No index out of bounds
                    elif (
                        max(train_idxs_loaded + val_idxs_loaded + test_idxs_loaded) >= len(self.examples)
                        if train_idxs_loaded or val_idxs_loaded or test_idxs_loaded
                        else False
                    ):
                        print("Invalid indices in saved split (out of bounds)")
                        print("Proceeding with new split generation...")
                    # Check 4: Predicate splits (optional)
                    elif "predicate_splits" in split_dict:
                        saved_predicates = set(split_dict["predicate_splits"].keys())
                        if saved_predicates != set(self.predicates):
                            print("Predicate split keys mismatch in saved random split")
                            print("Proceeding with new split generation...")
                    else:
                        print(f"Loaded valid train and test indices from {save_path}")
                        if generalization_type == "random" and validation_ratio > 0:
                            print(
                                f"Validation: generalization_type={saved_generalization_type}, dataset_size="
                                f"{len(train_idxs_loaded) + len(val_idxs_loaded) + len(test_idxs_loaded)}"
                            )
                        else:
                            print(
                                f"Validation: generalization_type={saved_generalization_type}, dataset_size="
                                f"{len(train_idxs_loaded) + len(test_idxs_loaded)}"
                            )
                        return {
                            "train_idxs": train_idxs_loaded,
                            "val_idxs": val_idxs_loaded,
                            "test_idxs": test_idxs_loaded,
                            "generalization_type": saved_generalization_type,
                            "train_ratio": split_dict.get("train_ratio", train_ratio),
                            "validation_ratio": split_dict.get("validation_ratio", validation_ratio),
                            "test_ratio": split_dict.get("test_ratio", test_ratio),
                            "predicate_splits": split_dict.get("predicate_splits", None),
                        }
                        
                except Exception as e:
                    print(f"Error loading split file {save_path}: {e}")
                    print("Proceeding with new split generation...")

        if generalization_type == "random":
            # for this type, for each predicate, we will randomly select a subset of the examples as the test set
            # and the rest as the training set (with optional validation split)
            for predicate in self.predicates:
                predicate_example_idxs = [ei for ei, example in enumerate(self.examples) if example["predicate"] == predicate]
                random.shuffle(predicate_example_idxs)
                n_total = len(predicate_example_idxs)
                n_train = int(n_total * train_ratio)
                n_val = int(n_total * validation_ratio)
                n_test = n_total - n_train - n_val

                train_idxs.extend(predicate_example_idxs[:n_train])
                val_idxs.extend(predicate_example_idxs[n_train:n_train + n_val])
                test_idxs.extend(predicate_example_idxs[n_train + n_val:])
        
        elif generalization_type == "environment":
            # for this type, we use the last environment as test set and all others as training set
            if len(self.environments) < 2:
                raise ValueError("Environment generalization requires at least 2 environments")
            
            test_environment = self.environments[-1]  # last environment for testing
            train_environments = self.environments[:-1]  # all other environments for training
            
            print(f"Using environment '{test_environment}' for testing")
            print(f"Using environments {train_environments} for training")
            
            for ei, example in enumerate(self.examples):
                if example["environment"] == test_environment:
                    test_idxs.append(ei)
                else:
                    train_idxs.append(ei)
            
            # Shuffle the indices within each split for better randomization
            random.shuffle(train_idxs)
            random.shuffle(test_idxs)
        
        elif generalization_type == "semantic":
            # for this type, we use train_ratio percent of each cluster for training and the rest for testing
            print(f"Using semantic generalization with train_ratio={train_ratio}")
            
            # Group examples by cluster
            cluster_to_example_idxs = {}
            for ei, example in enumerate(self.examples):
                cluster = example["cluster"]
                if cluster not in cluster_to_example_idxs:
                    cluster_to_example_idxs[cluster] = []
                cluster_to_example_idxs[cluster].append(ei)
            
            # For each cluster, split according to train_ratio
            for cluster, example_idxs in cluster_to_example_idxs.items():
                random.shuffle(example_idxs)  # randomize within cluster
                split_point = int(len(example_idxs) * train_ratio)
                
                cluster_train_idxs = example_idxs[:split_point]
                cluster_test_idxs = example_idxs[split_point:]
                
                train_idxs.extend(cluster_train_idxs)
                test_idxs.extend(cluster_test_idxs)
                
                print(f"Cluster '{cluster}': {len(cluster_train_idxs)} train, {len(cluster_test_idxs)} test")
        
        elif generalization_type == "predicate_dir_leave_one_out":
            # for this type, we will leave one predicate dir out and use the rest as the training set
            # if train_example_per_predicate is not None, we will randomly select train_example_per_predicate examples per predicate
            # if test_example_per_predicate is not None, we will randomly select test_example_per_predicate examples per predicate
            random_idxs = np.random.permutation(len(self.predicate_dirs))
            test_predicate_dir_idx = random_idxs[0]
            train_predicate_dir_idxs = random_idxs[1:]
            test_predicate_dir = self.predicate_dirs[test_predicate_dir_idx]
            train_predicate_dirs = [self.predicate_dirs[i] for i in train_predicate_dir_idxs]

            for predicate in self.predicates:
                train_predicate_example_idxs = [ei for ei, example in enumerate(self.examples) if example["predicate"] == predicate and example["predicate_dir"] in train_predicate_dirs]
                test_predicate_example_idxs = [ei for ei, example in enumerate(self.examples) if example["predicate"] == predicate and example["predicate_dir"] == test_predicate_dir]

                train_predicate_num = len(set([self.examples[ei]["predicate"] for ei in train_predicate_example_idxs]))
                test_predicate_num = len(set([self.examples[ei]["predicate"] for ei in test_predicate_example_idxs]))
                print(f"train_predicate_num: {train_predicate_num}, test_predicate_num: {test_predicate_num}")

                if train_example_per_predicate is not None:
                    random.shuffle(train_predicate_example_idxs)
                    train_idxs.extend(train_predicate_example_idxs[:train_example_per_predicate])
                else:
                    train_idxs.extend(train_predicate_example_idxs)
                if test_example_per_predicate is not None:
                    random.shuffle(test_predicate_example_idxs)
                    test_idxs.extend(test_predicate_example_idxs[:test_example_per_predicate])
                else:
                    test_idxs.extend(test_predicate_example_idxs)
        else:
            raise ValueError(f"Invalid generalization type: {generalization_type}")

        if save_dir:
            with open(save_path, "wb") as f:
                split_dict = {
                    "train_idxs": train_idxs, 
                    "val_idxs": val_idxs,
                    "test_idxs": test_idxs,
                    "generalization_type": generalization_type,
                    "train_ratio": train_ratio,
                    "validation_ratio": validation_ratio,
                    "test_ratio": test_ratio,
                    "random_seed": random_seed,
                    "total_examples": len(self.examples),
                    "num_predicates": len(self.predicates),
                    "num_environments": len(self.environments)
                }
                if generalization_type == "random":
                    split_dict["predicate_splits"] = {
                        predicate: {
                            "train": len([idx for idx in train_idxs if self.examples[idx]["predicate"] == predicate]),
                            "val": len([idx for idx in val_idxs if self.examples[idx]["predicate"] == predicate]),
                            "test": len([idx for idx in test_idxs if self.examples[idx]["predicate"] == predicate]),
                        }
                        for predicate in self.predicates
                    }
                if generalization_type == "semantic":
                    # split_dict["num_clusters"] = len(self.predicate_clusters)
                    pass
                
                pickle.dump(split_dict, f)
            print(f"Saved train and test idxs to {save_path}")
        
        print("Generated train/val/test idxs")
        print(f"# Train idxs: {len(train_idxs)}")
        print(f"# Val idxs: {len(val_idxs)}")
        print(f"# Test idxs: {len(test_idxs)}")
        
        if generalization_type == "environment":
            # Print environment distribution in train/test splits
            train_env_counts = {}
            test_env_counts = {}
            for idx in train_idxs:
                env = self.examples[idx]["environment"]
                train_env_counts[env] = train_env_counts.get(env, 0) + 1
            for idx in test_idxs:
                env = self.examples[idx]["environment"]
                test_env_counts[env] = test_env_counts.get(env, 0) + 1
            
            print("Training set environment distribution:")
            for env, count in train_env_counts.items():
                print(f"  {env}: {count} examples")
            print("Test set environment distribution:")
            for env, count in test_env_counts.items():
                print(f"  {env}: {count} examples")

        elif generalization_type == "semantic":
            # Print cluster distribution in train/test splits
            train_cluster_counts = {}
            test_cluster_counts = {}
            for idx in train_idxs:
                cluster = self.examples[idx]["cluster"]
                train_cluster_counts[cluster] = train_cluster_counts.get(cluster, 0) + 1
            for idx in test_idxs:
                cluster = self.examples[idx]["cluster"]
                test_cluster_counts[cluster] = test_cluster_counts.get(cluster, 0) + 1
            
            print("Training set cluster distribution:")
            for cluster, count in train_cluster_counts.items():
                print(f"  {cluster}: {count} examples")
            print("Test set cluster distribution:")
            for cluster, count in test_cluster_counts.items():
                print(f"  {cluster}: {count} examples")

        return {
            "train_idxs": train_idxs,
            "val_idxs": val_idxs,
            "test_idxs": test_idxs,
            "generalization_type": generalization_type,
            "train_ratio": train_ratio,
            "validation_ratio": validation_ratio,
            "test_ratio": test_ratio,
            "predicate_splits": (
                {
                    predicate: {
                        "train": len([idx for idx in train_idxs if self.examples[idx]["predicate"] == predicate]),
                        "val": len([idx for idx in val_idxs if self.examples[idx]["predicate"] == predicate]),
                        "test": len([idx for idx in test_idxs if self.examples[idx]["predicate"] == predicate]),
                    }
                    for predicate in self.predicates
                }
                if generalization_type == "random"
                else None
            ),
        }

    def create_train_test_split(
        self,
        generalization_type: str = "random",
        train_ratio: float = 0.8,
        validation_ratio: float = 0.0,
        test_ratio: Optional[float] = None,
        random_seed: int = 42,
        train_example_per_predicate: Optional[int] = None,
        test_example_per_predicate: Optional[int] = None,
        save_dir: str = "",
    ):
        """Create train/test split (DDP-safe)."""
        if IS_DIST and torch.distributed.is_initialized():
            split_result = None
            if save_dir and is_rank0():
                os.makedirs(save_dir, exist_ok=True)
            ddp_barrier()
            if is_rank0():
                split_result = self._create_train_test_split_single(
                    generalization_type=generalization_type,
                    train_ratio=train_ratio,
                    validation_ratio=validation_ratio,
                    test_ratio=test_ratio,
                    random_seed=random_seed,
                    train_example_per_predicate=train_example_per_predicate,
                    test_example_per_predicate=test_example_per_predicate,
                    save_dir=save_dir,
                )
            split_result = ddp_broadcast_object(split_result, src=0)
            return split_result

        return self._create_train_test_split_single(
            generalization_type=generalization_type,
            train_ratio=train_ratio,
            validation_ratio=validation_ratio,
            test_ratio=test_ratio,
            random_seed=random_seed,
            train_example_per_predicate=train_example_per_predicate,
            test_example_per_predicate=test_example_per_predicate,
            save_dir=save_dir,
        )

    def get_examples(self, idxs):
        return [self.examples[idx] for idx in idxs]


class PredicateConversationDataset(torch.utils.data.Dataset):
    """Lazy dataset for predicate classification fine-tuning."""

    def __init__(self, predicate_dataset: PredicateDataset, idxs):
        self.predicate_dataset = predicate_dataset
        self.idxs = list(idxs)

    def __len__(self) -> int:
        return len(self.idxs)

    def __getitem__(self, i: int):
        idx = self.idxs[i]
        example = self.predicate_dataset.examples[idx]
        with Image.open(example["image_file"]) as img:
            image = img.convert("RGB")

        prompt_str = PROMPT_TEMPLATE.format(predicate=example["predicate"])
        output_str = OUTPUT_TEMPLATE.format(label=example["gt_label"])
        return convert_to_conversation(prompt_str, image, output_str)
# ================================
# make inference
# ================================
class UnslothVLMPredicator:

    def __init__(self, unsloth_model_cfg, sft_checkpoint_path=None, device:str="cuda", verbose:bool=False):
        self.verbose = verbose

        self.sft_checkpoint_path = sft_checkpoint_path
        self.device = self._resolve_device(device)
        
        # Check if full_finetuning is specified in the config
        self.full_finetuning = getattr(unsloth_model_cfg, 'full_finetuning', False)
        self.model_name, self.model, self.tokenizer = self.load_pretrained_model(unsloth_model_cfg, sft_checkpoint_path)

    def _resolve_device(self, device: str) -> torch.device:
        if torch.cuda.is_available():
            if IS_DIST:
                return torch.device("cuda", LOCAL_RANK)
            if device and device.startswith("cuda:"):
                return torch.device(device)
            return get_local_torch_device()
        return torch.device("cpu")

    def load_pretrained_model(self, unsloth_model_cfg, sft_checkpoint_path=None):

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

        model, tokenizer = FastVisionModel.from_pretrained(dtype=dtype, **model_kwargs)
        
        if sft_checkpoint_path is not None:
            # Load LoRA adapters from SFT checkpoint on top of base model
            try:
                if self.verbose:
                    print(f"Loading LoRA adapters from checkpoint: {sft_checkpoint_path}")
                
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

    def prepare_model_for_finetuning(self, finetune_cfg):
        if not self.full_finetuning:
            if isinstance(self.model, PeftModel) or hasattr(self.model, "peft_config"):
                rank0_print("LoRA adapters already present; skipping get_peft_model.")
            else:
                self.model = FastVisionModel.get_peft_model(self.model, **finetune_cfg)

        FastVisionModel.for_training(self.model) # Enable for training!

    
    def generate(self, image, prompt):

        messages = [
                {"role": "user", "content": [
                    {"type": "image"},
                    {"type": "text", "text": prompt}
                ]}
            ]

        input_text = self.tokenizer.apply_chat_template(messages, add_generation_prompt = True)
        inputs = self.tokenizer(
            image,
            input_text,
            add_special_tokens = False,
            return_tensors = "pt",
        ).to(self.device)

        input_length = inputs["input_ids"].shape[1]

        FastVisionModel.for_inference(self.model)

        output = self.model.generate(**inputs, max_new_tokens = 1024, use_cache = True, temperature = 1.5, min_p = 0.1)
        output_str = self.tokenizer.decode(output[0][input_length:], skip_special_tokens = True)

        return output_str


    def finetune(self, ft_dataset, sft_cfg, eval_dataset=None):

        sft_cfg = dict(sft_cfg)
        if IS_DIST:
            sft_cfg.setdefault("ddp_find_unused_parameters", False)

        early_stopping_patience = sft_cfg.pop("early_stopping_patience", 5)
        early_stopping_threshold = sft_cfg.pop("early_stopping_threshold", 0.0001)

        trainer = SFTTrainer(
            model = self.model,
            processing_class = self.tokenizer,
            data_collator = UnslothVisionDataCollator(self.model, self.tokenizer), # Must use!
            train_dataset = ft_dataset,
            eval_dataset = eval_dataset,
            args = SFTConfig(
                **sft_cfg
            ),
        )

        if eval_dataset is not None:
            trainer.add_callback(
                EarlyStoppingCallback(
                    early_stopping_patience=early_stopping_patience,
                    early_stopping_threshold=early_stopping_threshold,
                )
            )

        start_gpu_memory, max_memory = get_gpu_memory_stats_before_finetuning(device=self.device)

        trainer_stats = trainer.train()

        get_gpu_memory_stats_after_finetuning(trainer_stats, start_gpu_memory, max_memory, device=self.device)

        return

def run_inference(predicate_dataset, data_idxs, predicator, verbose:bool=False, retry_times:int=3, save_dir:str=""):

    results = []
    for example in tqdm(
        predicate_dataset.get_examples(data_idxs),
        desc=f"Running inference on examples (rank={RANK})",
        disable=(IS_DIST and not is_rank0()),
    ):
        with Image.open(example["image_file"]) as img:
            image = img.convert("RGB")
        prompt_str = PROMPT_TEMPLATE.format(predicate=example["predicate"])
        gt_label = example["gt_label"]
        
        if verbose:
            print("\n\ninput prompt:")
            print("-" * 20)
            print(prompt_str)
            print("-" * 20)

        for _ in range(retry_times):
            try:
                output_str = predicator.generate(image, prompt_str)
                if verbose:
                    print("\n\noutput:")
                    print("-" * 20)
                    print(output_str)
                    print("-" * 20)

                pred_label = parse_json(output_str)["answer"]  # boolean value
                if verbose:
                    print(f"gt_label: {gt_label}, pred_label: {pred_label}")

                data_point = {
                    "image_name": os.path.basename(example["image_file"]),
                    "pred_label": pred_label,
                    "gt_label": gt_label,
                    "output_str": output_str,
                    "input_prompt": prompt_str,
                    "predicate": example["predicate"]
                }

                results.append(data_point)
                break
            except Exception as e:
                print(f"Error: {e}")
                continue

    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        save_path = os.path.join(save_dir, f"predictions.pkl")
        with open(save_path, "wb") as f:
            pickle.dump(results, f)
        print(f"Saved results to {save_path}")

    return results


def _shard_indices_round_robin(data_idxs):
    if not (IS_DIST and torch.distributed.is_initialized()):
        return list(data_idxs)
    return list(data_idxs)[RANK::WORLD_SIZE]


def save_predicate_inference_results(results, save_dir:str=""):
    if not save_dir:
        return
    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(save_dir, "predictions.pkl")
    with open(save_path, "wb") as f:
        pickle.dump(results, f)
    rank0_print(f"Saved results to {save_path}")


def run_inference_ddp(predicate_dataset, data_idxs, predicator, verbose:bool=False, retry_times:int=3, save_dir:str=""):
    """DDP-safe inference for predicator model."""
    local_idxs = _shard_indices_round_robin(data_idxs)
    local_results = run_inference(
        predicate_dataset,
        local_idxs,
        predicator,
        verbose=verbose,
        retry_times=retry_times,
        save_dir="",
    )
    gathered = ddp_all_gather_object(local_results)
    if is_rank0():
        merged = []
        for part in gathered:
            merged.extend(part or [])
        if save_dir:
            save_predicate_inference_results(merged, save_dir)
        return merged
    return []


def run_inference_gpt4(predicate_dataset, data_idxs, engine:str="gpt-4o", retry_times:int=3, verbose:bool=False, save_dir:str=""):

    print("*" * 20)
    print(f"Using GPT engine: {engine}...")
    print("*" * 20)

    results = []
    for example in tqdm(
        predicate_dataset.get_examples(data_idxs),
        desc=f"Running inference on examples with GPT (rank={RANK})",
        disable=(IS_DIST and not is_rank0()),
    ):
        image_file = example["image_file"]
        prompt_str = PROMPT_TEMPLATE.format(predicate=example["predicate"])
        gt_label = example["gt_label"]
        
        if verbose:
            print("\n\ninput prompt:")
            print("-" * 20)
            print(prompt_str)
            print("-" * 20)

        for _ in range(retry_times):
            try:
                completions = multimodal_query(text_prompt=prompt_str,
                                               images=[image_file], engine=engine)
                output_str = completions[0]
                if verbose:
                    print("\n\noutput:")
                    print("-" * 20)
                    print(output_str)
                    print("-" * 20)

                pred_label = parse_json(output_str)["answer"]  # boolean value
                if verbose:
                    print(f"gt_label: {gt_label}, pred_label: {pred_label}")

                data_point = {
                    "image_name": os.path.basename(example["image_file"]),
                    "pred_label": pred_label,
                    "gt_label": gt_label,
                    "output_str": output_str,
                    "input_prompt": prompt_str,
                    "predicate": example["predicate"]
                }

                results.append(data_point)
                break
            except Exception as e:
                print(f"Error: {e}")
                continue

    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        save_path = os.path.join(save_dir, f"predictions.pkl")
        with open(save_path, "wb") as f:
            pickle.dump(results, f)
        print(f"Saved results to {save_path}")

    return results


def run_inference_gpt4_ddp(predicate_dataset, data_idxs, engine:str="gpt-4o", retry_times:int=3, verbose:bool=False, save_dir:str=""):
    """DDP-safe GPT inference."""
    local_idxs = _shard_indices_round_robin(data_idxs)
    local_results = run_inference_gpt4(
        predicate_dataset,
        local_idxs,
        engine=engine,
        retry_times=retry_times,
        verbose=verbose,
        save_dir="",
    )
    gloo_group = get_gloo_group()
    gathered = ddp_all_gather_object(local_results, group=gloo_group)
    if is_rank0():
        merged = []
        for part in gathered:
            merged.extend(part or [])
        if save_dir:
            save_predicate_inference_results(merged, save_dir)
        return merged
    return []


def run_predicate_visualization(predicate_dataset, predicator, verbose:bool=False, retry_times:int=3, save_dir:str=""):
    """
    Run inference on all examples for each predicate and compute per-predicate accuracies.
    Create visualizations for highest and lowest accuracy predicates.
    
    Args:
        predicate_dataset: PredicateDataset instance
        predicator: Model predicator instance
        verbose: Whether to print verbose output
        retry_times: Number of retry attempts for inference
        save_dir: Directory to save results and visualizations
    """
    
    print("Starting predicate visualization analysis...")
    
    # Group examples by predicate
    predicate_to_examples = {}
    for idx, example in enumerate(predicate_dataset.examples):
        predicate = example["predicate"]
        if predicate not in predicate_to_examples:
            predicate_to_examples[predicate] = []
        predicate_to_examples[predicate].append((idx, example))
    
    print(f"Found {len(predicate_to_examples)} unique predicates")
    
    # Run inference for each predicate and compute accuracy
    predicate_accuracies = []
    detailed_results = {}  # Store detailed results for each predicate
    
    for predicate in tqdm(sorted(predicate_to_examples.keys()), desc="Computing per-predicate accuracies"):
        examples_info = predicate_to_examples[predicate]
        correct_predictions = 0
        total_predictions = 0
        predicate_results = []  # Store results for this predicate
        
        for idx, example in examples_info:
            image = Image.open(example["image_file"])
            prompt_str = PROMPT_TEMPLATE.format(predicate=example["predicate"])
            gt_label = example["gt_label"]
            
            # Try to get prediction with retries
            prediction_success = False
            pred_label = None
            output_str = ""
            
            for _ in range(retry_times):
                try:
                    output_str = predicator.generate(image, prompt_str)
                    pred_label = parse_json(output_str)["answer"]
                    
                    # Convert to boolean for comparison
                    pred_bool = str_to_bool(pred_label)
                    gt_bool = str_to_bool(gt_label)
                    
                    if pred_bool == gt_bool:
                        correct_predictions += 1
                    total_predictions += 1
                    prediction_success = True
                    break
                    
                except Exception as e:
                    if verbose:
                        print(f"Error for predicate '{predicate}', example {idx}: {e}")
                    continue
            
            if not prediction_success:
                if verbose:
                    print(f"Failed to get prediction for predicate '{predicate}', example {idx}")
                # Still count as total prediction with incorrect result
                total_predictions += 1
                pred_label = "unknown"  # Mark as failed prediction
            
            # Store detailed result for this example
            predicate_results.append({
                "example_idx": idx,
                "example": example,
                "gt_label": gt_label,
                "pred_label": pred_label,
                "output_str": output_str,
                "prediction_success": prediction_success,
                "is_correct": str_to_bool(pred_label) == str_to_bool(gt_label) if prediction_success else False
            })
        
        # Store results for this predicate
        detailed_results[predicate] = predicate_results
        
        # Compute accuracy for this predicate
        accuracy = correct_predictions / total_predictions if total_predictions > 0 else 0.0
        predicate_accuracies.append({
            "predicate": predicate,
            "accuracy": accuracy,
            "correct": correct_predictions,
            "total": total_predictions
        })
        
        if verbose:
            print(f"Predicate '{predicate}': {correct_predictions}/{total_predictions} = {accuracy:.3f}")
    
    # Sort by accuracy (descending)
    predicate_accuracies.sort(key=lambda x: x["accuracy"], reverse=True)
    
    # Save predicate accuracies as JSON
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        accuracies_path = os.path.join(save_dir, "predicate_accuracies.json")
        with open(accuracies_path, "w") as f:
            json.dump(predicate_accuracies, f, indent=4)
        print(f"Saved predicate accuracies to {accuracies_path}")
        
        # Create and save histogram plot of predicate accuracies
        plot_predicate_accuracy_histogram(predicate_accuracies, save_dir)
    
    # Create visualizations for top 20 and bottom 20 predicates
    _create_predicate_visualizations(
        predicate_dataset, predicate_accuracies, predicate_to_examples, save_dir, detailed_results
    )
    
    return predicate_accuracies


def _create_predicate_visualizations(predicate_dataset, predicate_accuracies, predicate_to_examples, save_dir, detailed_results):
    """
    Create visualization folders with image examples for highest and lowest accuracy predicates.
    Only shows incorrectly predicted examples to understand model failures.
    
    Args:
        predicate_dataset: PredicateDataset instance
        predicate_accuracies: List of predicate accuracy dictionaries, sorted by accuracy
        predicate_to_examples: Dictionary mapping predicate names to example lists
        save_dir: Directory to save visualizations
        detailed_results: Dictionary mapping predicate names to detailed prediction results
    """
    
    if not save_dir:
        print("No save directory specified, skipping visualizations")
        return
    
    # Get top 20 and bottom 20 predicates
    top_20_predicates = predicate_accuracies[:20]
    bottom_20_predicates = predicate_accuracies[-20:]
    
    print(f"Creating visualizations for top 20 and bottom 20 predicates...")
    
    # Create directories
    high_acc_dir = os.path.join(save_dir, "high_accuracy_predicates")
    low_acc_dir = os.path.join(save_dir, "low_accuracy_predicates")
    os.makedirs(high_acc_dir, exist_ok=True)
    os.makedirs(low_acc_dir, exist_ok=True)
    
    # Process high accuracy predicates
    print("Processing high accuracy predicates...")
    for pred_info in tqdm(top_20_predicates, desc="High accuracy predicates"):
        predicate = pred_info["predicate"]
        accuracy = pred_info["accuracy"]
        
        # Get detailed results for this predicate
        predicate_detailed_results = detailed_results.get(predicate, [])
        
        # Filter for only incorrect predictions
        incorrect_examples = [result for result in predicate_detailed_results if not result["is_correct"]]
        
        # Skip if no incorrect examples
        if not incorrect_examples:
            print(f"Skipping predicate '{predicate}' (high accuracy) - no incorrect predictions to visualize")
            continue
        
        # Create predicate directory
        pred_dir = os.path.join(high_acc_dir, predicate)
        os.makedirs(pred_dir, exist_ok=True)
        
        # Select up to 5 incorrect examples (or all if less than 5)
        num_examples = min(5, len(incorrect_examples))
        selected_incorrect_examples = random.sample(incorrect_examples, num_examples)
        
        # Copy images to predicate directory with detailed naming
        for i, result in enumerate(selected_incorrect_examples):
            example = result["example"]
            src_image_path = example["image_file"]
            image_filename = os.path.basename(src_image_path)
            
            # Create filename with gt and pred values
            base_name, ext = os.path.splitext(image_filename)
            gt_value = result["gt_label"]
            pred_value = result["pred_label"]
            new_filename = f"{i+1}_{base_name}_gt_{gt_value}_pred_{pred_value}{ext}"
            dst_image_path = os.path.join(pred_dir, new_filename)
            
            try:
                shutil.copy2(src_image_path, dst_image_path)
            except Exception as e:
                print(f"Failed to copy image {src_image_path}: {e}")
        
        # Create a summary file with predicate info
        summary_info = {
            "predicate": predicate,
            "accuracy": accuracy,
            "correct": pred_info["correct"],
            "total": pred_info["total"],
            "incorrect_examples_shown": len(selected_incorrect_examples),
            "total_incorrect_examples": len(incorrect_examples),
            "rank": predicate_accuracies.index(pred_info) + 1,
            "category": "high_accuracy"
        }
        
        summary_path = os.path.join(pred_dir, "predicate_info.json")
        with open(summary_path, "w") as f:
            json.dump(summary_info, f, indent=4)
    
    # Process low accuracy predicates
    print("Processing low accuracy predicates...")
    for pred_info in tqdm(bottom_20_predicates, desc="Low accuracy predicates"):
        predicate = pred_info["predicate"]
        accuracy = pred_info["accuracy"]
        
        # Get detailed results for this predicate
        predicate_detailed_results = detailed_results.get(predicate, [])
        
        # Filter for only incorrect predictions
        incorrect_examples = [result for result in predicate_detailed_results if not result["is_correct"]]
        
        # Skip if no incorrect examples
        if not incorrect_examples:
            print(f"Skipping predicate '{predicate}' (low accuracy) - no incorrect predictions to visualize")
            continue
        
        # Create predicate directory
        pred_dir = os.path.join(low_acc_dir, predicate)
        os.makedirs(pred_dir, exist_ok=True)
        
        # Select up to 5 incorrect examples (or all if less than 5)
        num_examples = min(5, len(incorrect_examples))
        selected_incorrect_examples = random.sample(incorrect_examples, num_examples)
        
        # Copy images to predicate directory with detailed naming
        for i, result in enumerate(selected_incorrect_examples):
            example = result["example"]
            src_image_path = example["image_file"]
            image_filename = os.path.basename(src_image_path)
            
            # Create filename with gt and pred values
            base_name, ext = os.path.splitext(image_filename)
            gt_value = result["gt_label"]
            pred_value = result["pred_label"]
            new_filename = f"{i+1}_{base_name}_gt_{gt_value}_pred_{pred_value}{ext}"
            dst_image_path = os.path.join(pred_dir, new_filename)
            
            try:
                shutil.copy2(src_image_path, dst_image_path)
            except Exception as e:
                print(f"Failed to copy image {src_image_path}: {e}")
        
        # Create a summary file with predicate info
        summary_info = {
            "predicate": predicate,
            "accuracy": accuracy,
            "correct": pred_info["correct"],
            "total": pred_info["total"],
            "incorrect_examples_shown": len(selected_incorrect_examples),
            "total_incorrect_examples": len(incorrect_examples),
            "rank": predicate_accuracies.index(pred_info) + 1,
            "category": "low_accuracy"
        }
        
        summary_path = os.path.join(pred_dir, "predicate_info.json")
        with open(summary_path, "w") as f:
            json.dump(summary_info, f, indent=4)
    
    print(f"✅ Created visualizations:")
    print(f"  High accuracy predicates: {high_acc_dir}")
    print(f"  Low accuracy predicates: {low_acc_dir}")
    print(f"  Each predicate folder contains up to 5 INCORRECTLY PREDICTED examples with gt_{{gt_value}}_pred_{{pred_value}} naming")
    print(f"  Predicates with no incorrect predictions are automatically skipped")


def run_predicate_visualization_gpt4(predicate_dataset, engine:str="gpt-4o", verbose:bool=False, retry_times:int=3, save_dir:str=""):
    """
    Run inference using GPT on all examples for each predicate and compute per-predicate accuracies.
    Create visualizations for highest and lowest accuracy predicates.
    
    Args:
        predicate_dataset: PredicateDataset instance
        engine: GPT engine to use for inference (e.g., "gpt-4o", "o3")
        verbose: Whether to print verbose output
        retry_times: Number of retry attempts for inference
        save_dir: Directory to save results and visualizations
    """
    
    print("*" * 20)
    print(f"Starting predicate visualization analysis using GPT engine: {engine}...")
    print("*" * 20)
    
    # Group examples by predicate
    predicate_to_examples = {}
    for idx, example in enumerate(predicate_dataset.examples):
        predicate = example["predicate"]
        if predicate not in predicate_to_examples:
            predicate_to_examples[predicate] = []
        predicate_to_examples[predicate].append((idx, example))
    
    print(f"Found {len(predicate_to_examples)} unique predicates")
    
    # Run inference for each predicate and compute accuracy
    predicate_accuracies = []
    detailed_results = {}  # Store detailed results for each predicate
    
    for predicate in tqdm(sorted(predicate_to_examples.keys()), desc="Computing per-predicate accuracies with GPT"):
        examples_info = predicate_to_examples[predicate]
        correct_predictions = 0
        total_predictions = 0
        predicate_results = []  # Store results for this predicate
        
        for idx, example in examples_info:
            image_file = example["image_file"]
            prompt_str = PROMPT_TEMPLATE.format(predicate=example["predicate"])
            gt_label = example["gt_label"]
            
            # Try to get prediction with retries using GPT
            prediction_success = False
            pred_label = None
            output_str = ""
            
            for _ in range(retry_times):
                try:
                    completions = multimodal_query(text_prompt=prompt_str,
                                                   images=[image_file], engine=engine)
                    output_str = completions[0]
                    pred_label = parse_json(output_str)["answer"]
                    
                    # Convert to boolean for comparison
                    pred_bool = str_to_bool(pred_label)
                    gt_bool = str_to_bool(gt_label)
                    
                    if pred_bool == gt_bool:
                        correct_predictions += 1
                    total_predictions += 1
                    prediction_success = True
                    break
                    
                except Exception as e:
                    if verbose:
                        print(f"Error for predicate '{predicate}', example {idx}: {e}")
                    continue
            
            if not prediction_success:
                if verbose:
                    print(f"Failed to get prediction for predicate '{predicate}', example {idx}")
                # Still count as total prediction with incorrect result
                total_predictions += 1
                pred_label = "unknown"  # Mark as failed prediction
            
            # Store detailed result for this example
            predicate_results.append({
                "example_idx": idx,
                "example": example,
                "gt_label": gt_label,
                "pred_label": pred_label,
                "output_str": output_str,
                "prediction_success": prediction_success,
                "is_correct": str_to_bool(pred_label) == str_to_bool(gt_label) if prediction_success else False
            })
        
        # Store results for this predicate
        detailed_results[predicate] = predicate_results
        
        # Compute accuracy for this predicate
        accuracy = correct_predictions / total_predictions if total_predictions > 0 else 0.0
        predicate_accuracies.append({
            "predicate": predicate,
            "accuracy": accuracy,
            "correct": correct_predictions,
            "total": total_predictions
        })
        
        if verbose:
            print(f"Predicate '{predicate}': {correct_predictions}/{total_predictions} = {accuracy:.3f}")
    
    # Sort by accuracy (descending)
    predicate_accuracies.sort(key=lambda x: x["accuracy"], reverse=True)
    
    # Save predicate accuracies as JSON
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        accuracies_path = os.path.join(save_dir, "predicate_accuracies.json")
        with open(accuracies_path, "w") as f:
            json.dump(predicate_accuracies, f, indent=4)
        print(f"Saved predicate accuracies to {accuracies_path}")
        
        # Create and save histogram plot of predicate accuracies
        plot_predicate_accuracy_histogram(predicate_accuracies, save_dir)
    
    # Create visualizations for top 20 and bottom 20 predicates
    _create_predicate_visualizations(
        predicate_dataset, predicate_accuracies, predicate_to_examples, save_dir, detailed_results
    )
    
    return predicate_accuracies


def str_to_bool(s):
    if isinstance(s, bool):
        return s
    if isinstance(s, str):
        if s.lower() in ["true", "yes"]:
            return True
        elif s.lower() in ["false", "no"]:
            return False
        else:
            return True if random.randint(1, 100) % 2 == 0 else False
    raise ValueError(f"Invalid input (expected 'true'/'false' or bool): {s}")


def plot_predicate_accuracy_histogram(predicate_accuracies, save_dir):
    """
    Create and save a histogram plot of predicate classification accuracies.
    
    Args:
        predicate_accuracies: List of predicate accuracy dictionaries
        save_dir: Directory to save the plot
    """
    
    if not MATPLOTLIB_AVAILABLE:
        print("matplotlib not available, skipping histogram plot")
        return
    
    if not predicate_accuracies:
        print("No predicate accuracies to plot")
        return
    
    # Extract accuracy values
    accuracies = [pred_info["accuracy"] for pred_info in predicate_accuracies]
    
    # Create histogram
    plt.figure(figsize=(10, 6))
    plt.hist(accuracies, bins=20, color='orange', alpha=0.8, edgecolor='black', linewidth=0.5)
    
    # Customize plot
    plt.xlabel('Accuracy', fontsize=12)
    plt.ylabel('Number of Predicates', fontsize=12)
    plt.title('Histogram of Predicate Classification Accuracies', fontsize=14, fontweight='bold')
    plt.grid(True, alpha=0.3)
    
    # Set x-axis limits and ticks
    plt.xlim(0.0, 1.0)
    plt.xticks(np.arange(0.0, 1.1, 0.2))
    
    # Add some statistics as text
    mean_acc = np.mean(accuracies)
    median_acc = np.median(accuracies)
    std_acc = np.std(accuracies)
    
    stats_text = f'Mean: {mean_acc:.3f}\nMedian: {median_acc:.3f}\nStd: {std_acc:.3f}\nTotal Predicates: {len(accuracies)}'
    plt.text(0.02, 0.98, stats_text, transform=plt.gca().transAxes, 
             verticalalignment='top', fontsize=10, 
             bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    
    # Save plot
    plot_path = os.path.join(save_dir, "predicate_accuracy_histogram.png")
    plt.tight_layout()
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    plt.close()  # Important: close the figure to free memory
    
    print(f"✅ Saved accuracy histogram plot to {plot_path}")
    print(f"   Statistics: Mean={mean_acc:.3f}, Median={median_acc:.3f}, Std={std_acc:.3f}")
    print(f"   Total predicates: {len(accuracies)}")


def compute_scores(results, save_dir:str="", experiment_postfix:str=""):

    gt_labels = [data_point["gt_label"] for data_point in results]
    pred_labels = [data_point["pred_label"] for data_point in results]

    pred_labels = [str_to_bool(label) for label in pred_labels]
    gt_labels = [str_to_bool(label) for label in gt_labels]

    pred_labels = np.array(pred_labels)
    gt_labels = np.array(gt_labels)

    # compute accuracy
    accuracy = np.mean(pred_labels == gt_labels)
    print(f"Accuracy: {accuracy}")

    # generate classification report
    report = classification_report(gt_labels, pred_labels, output_dict=True)
    print(json.dumps(report, indent=4))

    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        if experiment_postfix:
            save_path = os.path.join(save_dir, f"scores_{experiment_postfix}.json")
        else:
            save_path = os.path.join(save_dir, f"scores.json")
        with open(save_path, "w") as f:
            json.dump(report, f, indent=4)
        print(f"Saved scores to {save_path}")



def main(cfg):

    random.seed(cfg.random_seed)
    np.random.seed(cfg.random_seed)
    torch.manual_seed(cfg.random_seed)

    # make a experiment dir (rank0 only) + broadcast
    exp_info = None
    if is_rank0():
        experiment_time = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        experiment_dir = os.path.join(cfg.experiment_dir, experiment_time)
        if os.path.exists(experiment_dir):
            while True:
                time.sleep(1)
                experiment_time = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
                experiment_dir = os.path.join(cfg.experiment_dir, experiment_time)
                if not os.path.exists(experiment_dir):
                    break
        if cfg.mode == "finetune":
            experiment_dir = experiment_dir+f"_{cfg.TRAIN_TEST_SPLIT.generalization_type}_{cfg.SFT.num_train_epochs}epoch"
        elif cfg.mode == "inference":
            experiment_dir = experiment_dir+f"_{cfg.TRAIN_TEST_SPLIT.generalization_type}_{cfg.mode}"
        elif cfg.mode == "inference_gpt4":
            engine = getattr(cfg.INFERENCE, 'engine', 'gpt-4o')
            experiment_dir = experiment_dir+f"_{cfg.TRAIN_TEST_SPLIT.generalization_type}_{cfg.mode}_{engine}"
        elif cfg.mode == "visualization":
            # Add evaluation method to experiment directory name
            evaluation_method = getattr(cfg.INFERENCE, 'evaluation_method', 'fine_tuned')
            if evaluation_method == "gpt4":
                engine = getattr(cfg.INFERENCE, 'engine', 'gpt-4o')
                experiment_dir = experiment_dir+f"_{cfg.mode}_{evaluation_method}_{engine}"
            else:
                experiment_dir = experiment_dir+f"_{cfg.mode}_{evaluation_method}"
        else:
            raise ValueError(f"Invalid mode: {cfg.mode}")

        exp_info = {"experiment_time": experiment_time, "experiment_dir": experiment_dir}

    exp_info = ddp_broadcast_object(exp_info, src=0)
    experiment_time = exp_info["experiment_time"]
    experiment_dir = exp_info["experiment_dir"]

    rank0_makedirs(experiment_dir, exist_ok=True)

    # save the config (rank0 only)
    if is_rank0():
        with open(os.path.join(experiment_dir, "config.yaml"), "w") as f:
            OmegaConf.save(cfg, f)
    ddp_barrier()

    # load data
    predicate_dataset = PredicateDataset(**cfg.DATASET)
    
    # Only create train/test split for modes that need it (not visualization)
    if cfg.mode != "visualization":
        split_result = predicate_dataset.create_train_test_split(**cfg.TRAIN_TEST_SPLIT)
        train_idxs = split_result["train_idxs"]
        val_idxs = split_result.get("val_idxs", [])
        test_idxs = split_result["test_idxs"]

        if cfg.TRAIN_TEST_SPLIT.generalization_type == "random":
            rank0_print(f"\n{'='*50}")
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
            if split_result.get("predicate_splits"):
                rank0_print(f"Predicate-wise splits: {split_result['predicate_splits']}")
            rank0_print(f"{'='*50}")

        if cfg.debug:
            test_idxs = test_idxs[:3]
            val_idxs = val_idxs[:3]
            train_idxs = train_idxs[:3]
            print(f"# Test idxs: {len(test_idxs)}")
            print(f"# Val idxs: {len(val_idxs)}")
            print(f"# Train idxs: {len(train_idxs)}")

        # Filter out unreadable/truncated images to avoid dataloader crashes
        train_idxs = filter_invalid_image_indices(predicate_dataset, train_idxs, "train", experiment_dir)
        val_idxs = filter_invalid_image_indices(predicate_dataset, val_idxs, "val", experiment_dir)
        test_idxs = filter_invalid_image_indices(predicate_dataset, test_idxs, "test", experiment_dir)
        if not train_idxs:
            raise ValueError("No valid training images after filtering.")

    if cfg.mode == "visualization":
        if not is_rank0():
            ddp_barrier()
            return
        # Check evaluation method - default to "fine_tuned" for backward compatibility
        evaluation_method = getattr(cfg.INFERENCE, 'evaluation_method', 'fine_tuned')
        
        if evaluation_method == "gpt4":
            # Use GPT for visualization analysis
            engine = getattr(cfg.INFERENCE, 'engine', 'gpt-4o')
            print(f"Using GPT evaluation with engine: {engine}")
            
            # Extract inference parameters without evaluation_method and engine
            inference_params = {k: v for k, v in cfg.INFERENCE.items() 
                              if k not in ['evaluation_method', 'engine']}
            
            predicate_accuracies = run_predicate_visualization_gpt4(
                predicate_dataset, engine=engine, save_dir=experiment_dir, **inference_params
            )
        else:
            # Use fine-tuned model for visualization analysis (default)
            print("Using fine-tuned model evaluation")
            predicator = UnslothVLMPredicator(**cfg.MODEL)
            
            # Extract inference parameters without evaluation_method
            inference_params = {k: v for k, v in cfg.INFERENCE.items() 
                              if k != 'evaluation_method'}
            
            predicate_accuracies = run_predicate_visualization(
                predicate_dataset, predicator, save_dir=experiment_dir, **inference_params
            )
        
        print(f"✅ Visualization analysis complete! Results saved to {experiment_dir}")
        ddp_barrier()

    elif cfg.mode == "inference":
        # load model
        predicator = UnslothVLMPredicator(**cfg.MODEL)
        # and then run inference on test set
        test_results = run_inference_ddp(predicate_dataset, test_idxs, predicator, save_dir=experiment_dir, **cfg.INFERENCE)
        if is_rank0():
            compute_scores(test_results, save_dir=experiment_dir, experiment_postfix="test")
        ddp_barrier()

        # subsample train idxs to be the same size as test idxs
        subsampled_train_idxs = train_idxs[:len(test_idxs)]
        # subsampled_train_idxs = random.sample(train_idxs, len(test_idxs))
        subsampled_train_results = run_inference_ddp(predicate_dataset, subsampled_train_idxs, predicator, save_dir=experiment_dir, **cfg.INFERENCE)
        if is_rank0():
            compute_scores(subsampled_train_results, save_dir=experiment_dir, experiment_postfix="subsampled_train")
        ddp_barrier()

    elif cfg.mode == "inference_gpt4":
        test_results = run_inference_gpt4_ddp(predicate_dataset, test_idxs, save_dir=experiment_dir, **cfg.INFERENCE)
        if is_rank0():
            compute_scores(test_results, save_dir=experiment_dir, experiment_postfix="test")
        ddp_barrier(group=get_gloo_group())

        subsampled_train_idxs = train_idxs[:len(test_idxs)]
        # subsampled_train_idxs = random.sample(train_idxs, len(test_idxs))
        subsampled_train_results = run_inference_gpt4_ddp(predicate_dataset, subsampled_train_idxs, save_dir=experiment_dir, **cfg.INFERENCE)
        if is_rank0():
            compute_scores(subsampled_train_results, save_dir=experiment_dir, experiment_postfix="subsampled_train")
        ddp_barrier(group=get_gloo_group())

    elif cfg.mode == "finetune":
        # load model
        predicator = UnslothVLMPredicator(**cfg.MODEL)
        predicator.prepare_model_for_finetuning(cfg.FINETUNE)
        ft_dataset = predicate_dataset.get_ft_dataset(train_idxs)
        val_dataset = predicate_dataset.get_ft_dataset(val_idxs) if val_idxs else None

        sft_cfg = dict(cfg.SFT)
        sft_cfg["output_dir"] = os.path.join(experiment_dir, "sft_outputs")
        rank0_makedirs(sft_cfg["output_dir"], exist_ok=True)
        sft_cfg["run_name"] = experiment_time
        sft_cfg["report_to"] = "wandb" if is_rank0() else "none"
        if not val_idxs:
            sft_cfg["eval_strategy"] = "no"

        predicator.finetune(ft_dataset, sft_cfg, eval_dataset=val_dataset)
        ddp_barrier()

        # and then run inference on test set
        test_results = run_inference_ddp(predicate_dataset, test_idxs, predicator, save_dir=experiment_dir, **cfg.INFERENCE)
        if is_rank0():
            compute_scores(test_results, save_dir=experiment_dir, experiment_postfix="test")
        ddp_barrier()

        # subsample train idxs to be the same size as test idxs
        subsampled_train_idxs = train_idxs[:len(test_idxs)]
        # subsampled_train_idxs = random.sample(train_idxs, len(test_idxs))
        subsampled_train_results = run_inference_ddp(predicate_dataset, subsampled_train_idxs, predicator, save_dir=experiment_dir, **cfg.INFERENCE)
        if is_rank0():
            compute_scores(subsampled_train_results, save_dir=experiment_dir, experiment_postfix="subsampled_train")
        ddp_barrier()
    
    else:
        raise ValueError(f"Invalid mode: {cfg.mode}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="train")
    parser.add_argument(
        "--base_config_file", help="base config yaml file", default="../../configs/base.yaml", type=str
    )
    parser.add_argument(
        "--config_file",
        help="config yaml file",
        default="../../configs/predicate_classification/qwen25vl.yaml",
        type=str,
    )
    args = parser.parse_args()
    base_cfg = OmegaConf.load(args.base_config_file)
    cfg = OmegaConf.load(args.config_file)
    cfg = OmegaConf.merge(base_cfg, cfg)

    main(cfg)

    if IS_DIST and torch.distributed.is_initialized():
        torch.distributed.barrier()
        torch.distributed.destroy_process_group()



    # implement other models