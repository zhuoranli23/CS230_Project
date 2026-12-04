#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Scan dataset folders for missing/corrupted img_current_observation.png files.

Expected dataset structure:
  <root>/
    <TASK_ID>/
      plan_step_X_to_plan_step_Y/
        img_current_observation.png

Usage:
  python scripts/playground/check_corrupt_images.py \
    --root /path/to/data/boil_water/experiments/planner_sft_data_generation/generate_all_sub_state_action_sequences_belief_predictor_gpt/v20_171743 \
    --output_dir /path/to/data/boil_water/experiments/planner_sft_data_generation/generate_all_sub_state_action_sequences_belief_predictor_gpt/v20_171743
"""

from __future__ import annotations

import argparse
import os
import sys
from typing import Iterable, Tuple

try:
    from tqdm import tqdm
except Exception:
    tqdm = None

from PIL import Image


def iter_plan_dirs(root: str, scan_all: bool = False) -> Iterable[Tuple[str, str, str]]:
    """Yield (task_id, plan_folder, img_path) for all plan folders."""
    for task_id in sorted(os.listdir(root)):
        task_path = os.path.join(root, task_id)
        if not os.path.isdir(task_path):
            continue

        for plan_folder in sorted(os.listdir(task_path)):
            plan_path = os.path.join(task_path, plan_folder)
            if not os.path.isdir(plan_path):
                continue

            if not scan_all:
                if not plan_folder.startswith("plan_step_"):
                    continue
                if "_to_plan_step_" not in plan_folder:
                    continue

            img_path = os.path.join(plan_path, "img_current_observation.png")
            yield task_id, plan_folder, img_path


def is_image_ok(path: str) -> Tuple[bool, str]:
    """Try to open and fully load/convert an image."""
    try:
        with Image.open(path) as img:
            img.verify()
        with Image.open(path) as img:
            img.convert("RGB")
        return True, ""
    except Exception as e:
        return False, f"{type(e).__name__}: {e}"


def main() -> int:
    parser = argparse.ArgumentParser(description="Check dataset for corrupted/missing images.")
    parser.add_argument("--root", required=True, help="Dataset root directory")
    parser.add_argument("--output_dir", default=".", help="Where to write bad/missing lists")
    parser.add_argument(
        "--scan_all",
        action="store_true",
        help="Scan all subfolders, not only plan_step_*_to_plan_step_*",
    )
    args = parser.parse_args()

    root = args.root
    if not os.path.isdir(root):
        print(f"[Error] Root directory not found: {root}")
        return 2

    os.makedirs(args.output_dir, exist_ok=True)
    bad_path = os.path.join(args.output_dir, "bad_images.txt")
    missing_path = os.path.join(args.output_dir, "missing_images.txt")

    entries = list(iter_plan_dirs(root, scan_all=args.scan_all))
    iterator = entries
    if tqdm is not None:
        iterator = tqdm(entries, desc="Checking images")

    total = 0
    bad = []
    missing = []

    for task_id, plan_folder, img_path in iterator:
        total += 1
        if not os.path.exists(img_path):
            missing.append((task_id, plan_folder, img_path, "missing"))
            continue

        ok, err = is_image_ok(img_path)
        if not ok:
            bad.append((task_id, plan_folder, img_path, err))

    if missing:
        with open(missing_path, "w") as f:
            for task_id, plan_folder, img_path, err in missing:
                f.write(f"{task_id}\t{plan_folder}\t{img_path}\t{err}\n")

    if bad:
        with open(bad_path, "w") as f:
            for task_id, plan_folder, img_path, err in bad:
                f.write(f"{task_id}\t{plan_folder}\t{img_path}\t{err}\n")

    print(f"[Summary] Scanned {total} plan folders")
    print(f"[Summary] Missing images: {len(missing)}")
    print(f"[Summary] Corrupted images: {len(bad)}")
    print(f"[Summary] Missing list: {missing_path}")
    print(f"[Summary] Bad list: {bad_path}")

    return 1 if (missing or bad) else 0


if __name__ == "__main__":
    sys.exit(main())
