import json
import copy
import hashlib
import html
import os
import pickle
import subprocess
import sys
import time
import shutil
import json
import click
import h5py
import numpy as np
import zarr
from termcolor import cprint
from tqdm import tqdm
import re
import asyncio
from typing import Optional
import cv2
import matplotlib.pyplot as plt
import random
import heapq
from datetime import datetime
from collections import Counter
import ffmpeg

from google import genai
from google.genai import types

from typing import List, Dict, Optional, Union, Tuple, Any

import paw.utils.env
from paw.foundation_model.gemini import (
    query_gemini,
    remove_video_from_gemini,
    upload_video_to_gemini,
)
from paw.foundation_model.gpt import get_chat_completions, paraphrase_negation, multimodal_query, create_jsonl_file, upload_finetuning_file

from paw.foundation_model.parsing import parse_json, extract_python_program
from paw.foundation_model.prompts.temporal_segmentation import *
from paw.foundation_model.prompts.operator_generation import *

from paw.utils.video_processing import load_frames_from_folder, get_video_fps, compile_frames, annotate_image, from_mmss_to_seconds, get_frame_indices_from_start_and_end_seconds, compress_video_with_ffmpeg, compress_and_downsample_video_with_ffmpeg, extract_frames, save_frames_to_folder

# set a list of target videos to process and experiment on first if there are too many videos to do all of them
# TARGET_VIDEOS = ["IMG_5864", "IMG_5866", "IMG_5893", "IMG_5900", "IMG_5910"]
# TARGET_VIDEOS = ["P01_01_13_to_P01_01_28", "P01_01_49_to_P01_01_56"]
# TARGET_VIDEOS = ["P01_05_134_to_P01_05_144", "P02_01_17_to_P02_01_34"]
# TARGET_VIDEOS = ["P02_01_17_to_P02_01_34"]
# TARGET_VIDEOS = ["P01_01_13_to_P01_01_28", "P01_01_49_to_P01_01_56", "P01_05_134_to_P01_05_144", "P02_01_17_to_P02_01_34"]
# TARGET_VIDEOS = ["P01_05_134_to_P01_05_144"] # means processing all videos in the data_dir, DO NOT CHANGE IT
TARGET_VIDEOS = []


_PRIMITIVE_PATTERN = re.compile(
    r"^(move_free|make_contact|move_object|break_contact|"
    r"make_contact_tool|move_object_tool|break_contact_tool)\((.*)\)$"
)
_TOOL_CONTACT_PRIMITIVES = {"make_contact_tool", "move_object_tool", "break_contact_tool"}
_TEMPORAL_SEGMENTATION_MODEL = "gemini-3.5-flash"


def _parse_mmss(value, field_name):
    if not isinstance(value, str) or not re.fullmatch(r"\d+:[0-5]\d(?:\.\d+)?", value):
        raise ValueError(f"{field_name} must use MM:SS or MM:SS.sss format, got {value!r}")
    return from_mmss_to_seconds(value)


def _seconds_to_mmss(value):
    minutes = int(value // 60)
    seconds = value - minutes * 60
    if float(seconds).is_integer():
        return f"{minutes:02d}:{int(seconds):02d}"
    seconds_text = f"{seconds:06.3f}".rstrip("0").rstrip(".")
    return f"{minutes:02d}:{seconds_text}"


def _parse_primitive_type(value):
    if not isinstance(value, str):
        raise ValueError(f"primitive_type must be a string, got {value!r}")
    match = _PRIMITIVE_PATTERN.fullmatch(value.strip())
    if not match:
        raise ValueError(f"Unsupported primitive_type: {value!r}")
    return match.group(1), [arg.strip() for arg in match.group(2).split(",")]


def _intervals_overlap(start_a, end_a, start_b, end_b):
    return max(start_a, start_b) < min(end_a, end_b)


def _merge_intervals(intervals):
    merged = []
    for start, end in sorted(intervals):
        if start >= end:
            continue
        if not merged or start > merged[-1][1]:
            merged.append([start, end])
        else:
            merged[-1][1] = max(merged[-1][1], end)
    return [tuple(interval) for interval in merged]


def _interval_complement(intervals, horizon):
    complement = []
    cursor = 0
    for start, end in _merge_intervals(intervals):
        start = max(0, min(start, horizon))
        end = max(0, min(end, horizon))
        if cursor < start:
            complement.append((cursor, start))
        cursor = max(cursor, end)
    if cursor < horizon:
        complement.append((cursor, horizon))
    return complement


def _with_validation_feedback(prompt, validation_feedback, previous_output=None):
    if not validation_feedback:
        return prompt
    repair_context = ""
    if previous_output is not None:
        if isinstance(previous_output, str):
            previous_text = previous_output
        else:
            previous_text = json.dumps(previous_output, indent=2)
        repair_context = (
            "\n\n### Previous Attempt JSON To Repair\n"
            "Repair this previous attempt in place. Preserve every field and value that is "
            "not implicated by the validation feedback, correct every implicated field, and "
            "then return the complete corrected JSON result:\n"
            "```json\n"
            + previous_text[:60000]
            + "\n```"
        )
    failed_output_reference = (
        "The JSON above" if previous_output is not None else "The previous JSON"
    )
    return (
        prompt
        + repair_context
        + "\n\n### Previous Attempt Validation Feedback\n"
        + failed_output_reference
        + " failed deterministic validation. Correct every listed issue in this "
        + "attempt without regressing fields that already satisfy the prompt. Re-run every "
        + "step gate and return the complete corrected JSON only:\n"
        + validation_feedback[:12000]
    )


def _load_optional_domain_examples(domain_examples_path=None):
    """Load explicit user-provided examples without implicit task discovery."""
    if domain_examples_path is None:
        return {}, "{}", "none"
    resolved_path = os.path.abspath(os.path.expanduser(domain_examples_path))
    if not os.path.isfile(resolved_path):
        raise ValueError(
            f"Optional domain examples file does not exist: {resolved_path}"
        )
    with open(resolved_path) as file:
        examples = json.load(file)
    if not isinstance(examples, dict):
        raise ValueError("Optional domain examples must be one JSON object")
    forbidden_keys = {
        "action_definition_schemas",
        "canonical_actions",
        "canonical_predicates",
        "action_occurrence_overrides",
    }
    def _find_forbidden_keys(value, path="$"):
        found = []
        if isinstance(value, dict):
            for key, child in value.items():
                child_path = f"{path}.{key}"
                if key in forbidden_keys:
                    found.append(child_path)
                found.extend(_find_forbidden_keys(child, child_path))
        elif isinstance(value, list):
            for index, child in enumerate(value):
                found.extend(_find_forbidden_keys(child, f"{path}[{index}]"))
        return found

    present_forbidden = sorted(_find_forbidden_keys(examples))
    if present_forbidden:
        raise ValueError(
            "Optional domain examples may illustrate behavior but may not "
            "predefine the generated domain model: "
            + ", ".join(present_forbidden)
        )
    naming_conventions = examples.get("object_naming_conventions", {})
    if not isinstance(naming_conventions, dict):
        raise ValueError(
            "Optional domain examples object_naming_conventions must be an object"
        )
    required_aliases = naming_conventions.get("required_aliases", {})
    if not isinstance(required_aliases, dict) or not all(
        isinstance(source, str)
        and source.strip() == source
        and source
        and isinstance(target, str)
        and target.strip() == target
        and target
        and source.casefold() != target.casefold()
        for source, target in required_aliases.items()
    ):
        raise ValueError(
            "Optional domain examples object_naming_conventions.required_aliases "
            "must map non-empty alias strings to different non-empty canonical strings"
        )
    return examples, json.dumps(examples, indent=2), _sha256_file(resolved_path)


def _load_optional_semantic_review_feedback(review_feedback_path=None):
    """Load explicit per-video review notes for transparent targeted reruns.

    The artifact is deliberately limited to evidence and correction notes. It
    may not prescribe a generated action/predicate catalog or exact output
    schemas, so the general-purpose prompt and validators remain unchanged.
    """
    if review_feedback_path is None:
        return {}, "none", None
    resolved_path = os.path.abspath(os.path.expanduser(review_feedback_path))
    if not os.path.isfile(resolved_path):
        raise ValueError(
            f"Semantic review feedback file does not exist: {resolved_path}"
        )
    with open(resolved_path) as file:
        payload = json.load(file)
    if not isinstance(payload, dict):
        raise ValueError("Semantic review feedback must be one JSON object")
    videos = payload.get("videos")
    if not isinstance(videos, dict):
        raise ValueError(
            "Semantic review feedback must contain a videos object"
        )
    forbidden_keys = {
        "action_definition_schemas",
        "canonical_actions",
        "canonical_predicates",
        "target_semantic_segmentation",
        "exact_output",
    }

    def _find_forbidden_keys(value, path="$"):
        found = []
        if isinstance(value, dict):
            for key, child in value.items():
                child_path = f"{path}.{key}"
                if key in forbidden_keys:
                    found.append(child_path)
                found.extend(_find_forbidden_keys(child, child_path))
        elif isinstance(value, list):
            for index, child in enumerate(value):
                found.extend(_find_forbidden_keys(child, f"{path}[{index}]"))
        return found

    present_forbidden = sorted(_find_forbidden_keys(payload))
    if present_forbidden:
        raise ValueError(
            "Semantic review feedback may describe evidence and defects but "
            "may not prescribe generated domain-model schemas or exact output: "
            + ", ".join(present_forbidden)
        )
    normalized = {}
    for video_name, items in videos.items():
        if not isinstance(video_name, str) or not video_name.strip():
            raise ValueError(
                "Semantic review feedback video names must be non-empty strings"
            )
        if not isinstance(items, list) or not items:
            raise ValueError(
                f"Semantic review feedback for {video_name} must be a non-empty list"
            )
        normalized_items = []
        for item_index, item in enumerate(items):
            if not isinstance(item, dict):
                raise ValueError(
                    f"Semantic review feedback {video_name}[{item_index}] must be an object"
                )
            segment_index = item.get("segment_index")
            feedback = item.get("feedback")
            if not isinstance(segment_index, int) or segment_index < 0:
                raise ValueError(
                    f"Semantic review feedback {video_name}[{item_index}].segment_index "
                    "must be a non-negative integer"
                )
            if not isinstance(feedback, str) or not feedback.strip():
                raise ValueError(
                    f"Semantic review feedback {video_name}[{item_index}].feedback "
                    "must be a non-empty string"
                )
            normalized_items.append(
                {
                    "segment_index": segment_index,
                    "feedback": feedback.strip(),
                }
            )
        if len({item["segment_index"] for item in normalized_items}) != len(
            normalized_items
        ):
            raise ValueError(
                f"Semantic review feedback for {video_name} contains duplicate segment_index values"
            )
        normalized[video_name] = normalized_items
    return normalized, _sha256_file(resolved_path), resolved_path


def _with_semantic_review_feedback(prompt, video_name, feedback, current_output):
    """Attach explicit review evidence without changing the shared prompt."""
    if not feedback:
        return prompt
    current_output_text = ""
    if current_output is not None:
        current_output_text = (
            "\n\n### Existing Validator-Complete Output To Revise\n"
            "Use this as the starting point. Preserve every unaffected segment and "
            "field. Revise only what the evidence-based review notes implicate, then "
            "return the complete segmentation JSON:\n```json\n"
            + json.dumps(current_output, indent=2)[:60000]
            + "\n```"
        )
    return (
        prompt
        + "\n\n### Independent Evidence-Based Semantic Review\n"
        + f"These notes apply only to video {video_name}. They were produced by "
        "directly comparing the current segmentation with video frames, converted "
        "manual contact annotation, and an archived sanity-check reference. The "
        "archived output is not an answer source. Correct each evidenced defect while "
        "preserving all unaffected segments, observed boundaries, and nested action "
        "structures:\n"
        + json.dumps(feedback, indent=2)
        + current_output_text
    )


def _extend_object_vocabulary_with_explicit_examples(
    object_vocabulary, domain_examples
):
    """Add only explicitly enumerated example object names to a vocabulary."""
    additional_names = domain_examples.get("additional_object_names", [])
    if not isinstance(additional_names, list) or not all(
        isinstance(name, str) and name.strip() == name and name
        for name in additional_names
    ):
        raise ValueError(
            "Optional domain examples additional_object_names must be a list "
            "of non-empty strings without surrounding whitespace"
        )
    if len(set(additional_names)) != len(additional_names):
        raise ValueError(
            "Optional domain examples additional_object_names contains duplicates"
        )
    extended = copy.deepcopy(object_vocabulary)
    extended["explicit_example_object_names"] = sorted(
        additional_names, key=str.casefold
    )
    extended["canonical_object_names"] = sorted(
        set(extended.get("canonical_object_names", [])) | set(additional_names),
        key=str.casefold,
    )
    if additional_names:
        extended["source"] = (
            "converted_manual_contact_annotations+explicit_user_examples"
        )
    return extended


def _explicit_object_aliases(domain_examples, object_vocabulary):
    """Return validated user-supplied aliases targeting the closed vocabulary."""
    naming_conventions = domain_examples.get("object_naming_conventions", {})
    aliases = naming_conventions.get("required_aliases", {})
    canonical_names = set(object_vocabulary.get("canonical_object_names", []))
    unknown_targets = sorted(
        target for target in aliases.values() if target not in canonical_names
    )
    if unknown_targets:
        raise ValueError(
            "Every required object alias must target an exact closed-vocabulary "
            "identity; unknown targets: " + ", ".join(unknown_targets)
        )
    return dict(aliases)


def _apply_explicit_object_aliases(value, domain_examples, object_vocabulary):
    """Canonicalize model prose using only explicit, fingerprinted user aliases."""
    aliases = _explicit_object_aliases(domain_examples, object_vocabulary)
    ordered_aliases = sorted(
        aliases.items(), key=lambda item: (-len(item[0]), item[0].casefold())
    )
    canonical_names = object_vocabulary.get("canonical_object_names", [])
    canonical_prefix_pairs = sorted(
        (
            (short_name, long_name)
            for short_name in canonical_names
            for long_name in canonical_names
            if long_name.casefold().startswith(short_name.casefold() + " ")
        ),
        key=lambda pair: (-len(pair[1]), -len(pair[0])),
    )

    def _collapse_duplicate_canonical_prefixes(text):
        collapsed = text
        for short_name, long_name in canonical_prefix_pairs:
            collapsed = re.sub(
                rf"(?<![a-z0-9]){re.escape(short_name)}\s+"
                rf"{re.escape(long_name)}(?![a-z0-9])",
                long_name,
                collapsed,
                flags=re.IGNORECASE,
            )
        return collapsed

    def _rewrite(node):
        if isinstance(node, dict):
            return {key: _rewrite(child) for key, child in node.items()}
        if isinstance(node, list):
            return [_rewrite(child) for child in node]
        if not isinstance(node, str):
            return node
        rewritten = node
        seen = {rewritten}
        # Restart from the longest alias after every successful replacement.
        # This prevents a newly formed longer alias from being partially
        # rewritten by a shorter alias later in the same pass.
        for _ in range(max(1, len(ordered_aliases) * 2 + 1)):
            for source, target in ordered_aliases:
                candidate = re.sub(
                    rf"(?<![a-z0-9]){re.escape(source)}(?![a-z0-9])",
                    target,
                    rewritten,
                    flags=re.IGNORECASE,
                )
                if candidate == rewritten:
                    continue
                rewritten = candidate
                if rewritten in seen:
                    raise ValueError(
                        "Explicit object aliases form a replacement cycle while "
                        f"canonicalizing {node!r}"
                    )
                seen.add(rewritten)
                break
            else:
                return _collapse_duplicate_canonical_prefixes(rewritten)
        else:
            raise ValueError(
                "Explicit object aliases did not reach a fixed point while "
                f"canonicalizing {node!r}"
            )

    return _rewrite(value)


def _is_nonretryable_api_error(exc):
    """Return True when another identical API attempt cannot fix the failure."""
    message = str(exc).casefold()
    return any(
        marker in message
        for marker in (
            "monthly spending cap",
            "billing account",
            "insufficient_quota",
            "payment required",
        )
    )


_ACTION_DEFINITION_BASE_FIELDS = {
    "action_name",
    "manuality",
    "precondition",
    "effect",
}

_MUTABLE_OBJECT_STATE_MODIFIERS = {
    "clean",
    "damp",
    "dirty",
    "dry",
    "greasy",
    "soiled",
    "stained",
    "wet",
}
_NONCANONICAL_CLEANLINESS_RE = re.compile(
    r"\b(?:dirty|dirt|stain|stains|stained|soiled|unclean|grimy|grime)\b",
    flags=re.IGNORECASE,
)
_EVENTIVE_SWITCH_STATE_RE = re.compile(
    r"\b(?:am|is|are|was|were|be|been|being)\s+(?:being\s+)?"
    r"turned\s+(?:on|off)\b",
    flags=re.IGNORECASE,
)
_COUNTERTOP_TO_SINK_TRANSFER_RE = re.compile(
    r"^(?:move|transfer|take|carry|place|put)\s+(?:the\s+)?"
    r"(?P<object>.+?)\s+from\s+(?:the\s+)?countertop\s+"
    r"(?:into|to)\s+(?:the\s+)?sink$",
    flags=re.IGNORECASE,
)
_TO_DISH_RACK_TRANSFER_RE = re.compile(
    r"^(?:move|transfer|take|carry|place|put)\s+(?:the\s+)?"
    r"(?P<object>.+?)\s+from\s+.+?\s+(?:into|onto|to)\s+"
    r"(?:the\s+)?dish\s+rack$",
    flags=re.IGNORECASE,
)
def _normalize_action_predicate(predicate):
    return re.sub(r"\s+", " ", predicate.strip().rstrip(".")).casefold()


def _find_action_name_identity_state_modifier(action_name):
    """Return a mutable adjective used as part of an action-name object noun."""
    tokens = re.findall(r"[a-z]+(?:-[a-z]+)?", str(action_name).casefold())
    result_predecessors = {"be", "become", "becomes", "is", "make", "makes"}
    non_noun_followers = {
        "and",
        "at",
        "before",
        "from",
        "in",
        "into",
        "of",
        "off",
        "on",
        "onto",
        "to",
        "until",
        "using",
        "with",
    }
    state_verbs = {"clean", "dry", "wet"}

    for index, token in enumerate(tokens):
        if token not in _MUTABLE_OBJECT_STATE_MODIFIERS:
            continue
        if token in state_verbs:
            previous = tokens[index - 1] if index > 0 else None
            following = tokens[index + 1] if index + 1 < len(tokens) else None
            if index == 0 or previous in {
                "and",
                "hand",
                "hands",
                "help",
                "helping",
                "helps",
                "human",
                "person",
                "then",
                "they",
                "to",
            } or following in {"a", "an", "the"}:
                continue
        if index > 0 and tokens[index - 1] in result_predecessors:
            continue
        if index + 1 >= len(tokens) or tokens[index + 1] in non_noun_followers:
            continue
        return token
    return None


def _find_predicate_identity_state_modifier(predicate):
    """Find mutable state inside any determiner-led object noun phrase."""
    tokens = re.findall(r"[a-z]+(?:-[a-z]+)?", str(predicate).casefold())
    phrase_boundaries = {
        "are",
        "at",
        "beside",
        "contains",
        "does",
        "from",
        "has",
        "have",
        "holds",
        "in",
        "into",
        "is",
        "on",
        "onto",
        "over",
        "to",
        "under",
        "was",
        "were",
        "with",
    }
    for index, token in enumerate(tokens):
        if token not in {"a", "an", "the"}:
            continue
        for candidate in tokens[index + 1 : index + 7]:
            if candidate in phrase_boundaries:
                break
            if candidate in _MUTABLE_OBJECT_STATE_MODIFIERS:
                return candidate
    return None


def _has_cleanliness_predicate(predicates, *, is_clean):
    expected = r"\bis clean\b" if is_clean else r"\bis not clean\b"
    return any(
        isinstance(predicate, str)
        and re.search(expected, _normalize_action_predicate(predicate))
        for predicate in predicates or []
    )


def _has_object_cleanliness_predicate(predicates, object_name, *, is_clean):
    object_name = re.sub(r"\s+", " ", str(object_name).strip()).casefold()
    state = "clean" if is_clean else "not clean"
    expected = {
        f"the {object_name} is {state}",
        f"the {object_name} are {state}",
    }
    return any(
        isinstance(predicate, str)
        and _normalize_action_predicate(predicate) in expected
        for predicate in predicates or []
    )


def _has_object_wetness_predicate(predicates, object_name):
    object_name = re.sub(r"\s+", " ", str(object_name).strip()).casefold()
    subject = f"the {object_name}"
    return any(
        isinstance(predicate, str)
        and subject in _normalize_action_predicate(predicate)
        and re.search(r"\bwet(?:ness)?\b", _normalize_action_predicate(predicate))
        for predicate in predicates or []
    )


_HAND_ENTITY_PATTERNS = tuple(
    re.compile(pattern, flags=re.IGNORECASE)
    for pattern in (
        r"\b(?:left|right|both|either|each|one|two|free|available)\s+"
        r"(?:hand|hands|arm|arms|gripper|grippers)\b",
        r"\b(?:hand|hands|arm|arms|gripper|grippers)\s+"
        r"(?:is|are|must|can|should|needs?|remains?|becomes?|has|have|holds?|"
        r"grasps?|grips?|touches?|contacts?)\b",
        r"\b(?:by|from|in|to|using|with)\s+(?:(?:the|a|an)\s+)?"
        r"(?:(?:left|right|both|either|each|one|two)\s+)?"
        r"(?:hand|hands|arm|arms|gripper|grippers)\b",
        r"\b(?:person|human|robot|agent|operator|user)(?:'s|\s+)\s*"
        r"(?:(?:left|right)\s+)?"
        r"(?:hand|hands|arm|arms|gripper|grippers)\b",
        r"\b(?:finger|fingers|palm|palms|wrist|wrists)\b",
    )
)


def _is_hand_related_action_predicate(predicate):
    if not isinstance(predicate, str):
        return False
    compact = _normalize_action_predicate(predicate)
    return any(pattern.search(compact) for pattern in _HAND_ENTITY_PATTERNS)


def _iter_action_definition_objects(value, path="output"):
    if isinstance(value, dict):
        if "precondition" in value and "effect" in value:
            yield path, value
        for key, nested_value in value.items():
            yield from _iter_action_definition_objects(
                nested_value, f"{path}.{key}"
            )
    elif isinstance(value, list):
        for index, nested_value in enumerate(value):
            yield from _iter_action_definition_objects(
                nested_value, f"{path}[{index}]"
            )


def remove_hand_related_predicates_from_typed_action_definition(output):
    """Return a deep-copied output with hand-related predicates removed."""
    cleaned_output = copy.deepcopy(output)
    removals = []
    for definition_path, definition in _iter_action_definition_objects(
        cleaned_output
    ):
        for field in ("precondition", "effect"):
            predicates = definition.get(field)
            if not isinstance(predicates, list):
                continue
            kept_predicates = []
            for predicate in predicates:
                if _is_hand_related_action_predicate(predicate):
                    removals.append(
                        {
                            "path": f"{definition_path}.{field}",
                            "predicate": predicate,
                        }
                    )
                else:
                    kept_predicates.append(predicate)
            definition[field] = kept_predicates
    return cleaned_output, removals


_NORMALIZED_NEGATION_PREFIX = "It is not that "
_SOURCE_NEGATIVE_STATE_RE = re.compile(
    r"\b(?:closed|shut|off|unplugged|unlocked|unknown|outside|unavailable|"
    r"nonempty|dirty|stained|soiled|unclean)\b",
    flags=re.IGNORECASE,
)
_NORMALIZED_FORBIDDEN_NEGATIVE_RE = re.compile(
    r"\b(?:not|never|closed|shut|off|unplugged|unlocked|unknown|outside|"
    r"unavailable|nonempty|dirty|stained|soiled|unclean)\b|n't\b|"
    r"\bno\s+(?:longer|more)\b",
    flags=re.IGNORECASE,
)
_NORMALIZATION_TEMPORAL_RE = re.compile(
    r"\b(?:current|currently|previous|previously|still|already|"
    r"afterwards?|beforehand|no\s+longer|no\s+more)\b",
    flags=re.IGNORECASE,
)
_NORMALIZATION_MODAL_RE = re.compile(
    r"\b(?:can(?:not)?|could|may|might|must|should|would|will|shall)\b|"
    r"\bcan['’]t\b",
    flags=re.IGNORECASE,
)
_NORMALIZATION_PROGRESSIVE_RE = re.compile(
    r"\b(?:am|is|are|was|were|be|been|being)\s+[a-z]+ing\b",
    flags=re.IGNORECASE,
)
_NORMALIZATION_PASSIVE_RE = re.compile(
    r"\b(?:am|is|are|was|were|be|been|being)\s+"
    r"(?:being\s+)?(?:filled|held|inserted|located|placed|removed|seated|taken)\b",
    flags=re.IGNORECASE,
)
_NORMALIZATION_GENERIC_PASSIVE_RE = re.compile(
    r"\b(?:am|is|are|was|were|be|been|being|has\s+been|have\s+been|"
    r"had\s+been|will\s+be)\s+(?:being\s+)?"
    r"(?:[a-z]+(?:ed|en)|held|known|made|put|taken|torn|worn)\s+by\b",
    flags=re.IGNORECASE,
)
_NORMALIZATION_NON_PRESENT_AUXILIARY_RE = re.compile(
    r"\b(?:was|were|had)\b|\b(?:has|have)\s+(?:been\s+)?"
    r"[a-z]+(?:ed|en)\b",
    flags=re.IGNORECASE,
)
_NORMALIZATION_PROCESS_LANGUAGE_RE = re.compile(
    r"\b(?:after\s+inspection|found|observed|inspection\s+(?:finds|shows))\b",
    flags=re.IGNORECASE,
)
_GENERIC_PASSIVE_CLAUSE_RE = re.compile(
    r"^(?P<patient>.+?)\s+"
    r"(?P<aux>am|is|are|was|were|be|been|being|has\s+been|have\s+been|"
    r"had\s+been|will\s+be)\s+(?:being\s+)?"
    r"(?P<participle>[a-z]+(?:ed|en)|held|known|made|put|taken|torn|worn)"
    r"\s+by\s+(?P<agent>.+)$",
    flags=re.IGNORECASE,
)
_NORMALIZATION_ENTITY_PHRASE_RE = re.compile(
    r"\b(?:the|a|an)\s+"
    r"(?P<entity>[a-z0-9][a-z0-9 -]*?)"
    r"(?=\s+(?:am|is|are|was|were|be|been|being|has|have|had|do|does|did|"
    r"can|could|may|might|must|should|would|will|shall|contains?|holds?|"
    r"flows?|rests?|secures?|supports?|stabilizes?|opens?|closes?|"
    r"in|inside|on|onto|at|from|into|to|with|without|by)\b|[.,;]|$)",
    flags=re.IGNORECASE,
)
_NORMALIZATION_NOUN_CAN_ENTITY_RE = re.compile(
    r"\b(?:the|a|an)\s+"
    r"(?P<entity>[a-z0-9][a-z0-9 -]*?\bcan)\b"
    r"(?=\s+(?:is|are|was|were|has|contains?|holds?|rests?|sits?|stands?|"
    r"in|inside|on|onto|at|from|into|to|with|without|by)\b|[.,;]|$)",
    flags=re.IGNORECASE,
)
_PREDICATE_IRREGULAR_LEMMAS = {
    "am": "be",
    "are": "be",
    "been": "be",
    "being": "be",
    "did": "do",
    "does": "do",
    "flowed": "flow",
    "flowing": "flow",
    "flows": "flow",
    "had": "have",
    "has": "have",
    "held": "hold",
    "holds": "hold",
    "is": "be",
    "known": "known",
    "made": "make",
    "put": "put",
    "ran": "run",
    "taken": "take",
    "took": "take",
    "torn": "tear",
    "was": "be",
    "went": "go",
    "were": "be",
    "worn": "wear",
}
_PAST_TENSE_IRREGULAR_TOKENS = {
    "became",
    "began",
    "broke",
    "came",
    "did",
    "fell",
    "found",
    "gave",
    "got",
    "had",
    "made",
    "put",
    "ran",
    "saw",
    "took",
    "was",
    "went",
    "were",
}
def build_typed_action_normalization_request(source_operator):
    """Build a stable predicate-ID request without exposing operator mutation."""
    records_by_source = {}
    records = []
    for definition_path, definition in _iter_action_definition_objects(
        source_operator
    ):
        for field in ("precondition", "effect"):
            predicates = definition.get(field)
            if not isinstance(predicates, list):
                raise ValueError(
                    f"{definition_path}.{field} must be a list before normalization"
                )
            for predicate in predicates:
                if not isinstance(predicate, str) or not predicate.strip():
                    raise ValueError(
                        f"{definition_path}.{field} contains an invalid predicate"
                    )
                source_key = _normalize_action_predicate(predicate)
                if source_key not in records_by_source:
                    record = {
                        "predicate_id": f"p{len(records):03d}",
                        "source_predicate": predicate.strip(),
                        "occurrences": [],
                    }
                    records_by_source[source_key] = record
                    records.append(record)
                records_by_source[source_key]["occurrences"].append(
                    {
                        "definition_path": definition_path,
                        "action_name": definition.get("action_name", ""),
                        "field": field,
                    }
                )
    if not records:
        raise ValueError("Typed action definition contains no predicates to normalize")
    return {"predicates": records}


def _validated_typed_normalization_mapping(request, response):
    errors = []
    expected_records = request.get("predicates")
    if not isinstance(expected_records, list) or not expected_records:
        raise ValueError("Normalization request must contain predicate records")
    expected_ids = [record.get("predicate_id") for record in expected_records]

    if not isinstance(response, dict):
        raise ValueError("Normalization response must be an object")
    if set(response) != {"normalized_predicates"}:
        errors.append(
            "response fields must be exactly ['normalized_predicates']"
        )
    output_records = response.get("normalized_predicates")
    if not isinstance(output_records, list):
        errors.append("normalized_predicates must be a list")
        output_records = []

    output_ids = []
    mapping = {}
    for index, record in enumerate(output_records):
        label = f"normalized_predicates[{index}]"
        if not isinstance(record, dict):
            errors.append(f"{label} must be an object")
            continue
        if set(record) != {"predicate_id", "normalized_predicate"}:
            errors.append(
                f"{label} fields must be exactly predicate_id and normalized_predicate"
            )
        predicate_id = record.get("predicate_id")
        normalized_predicate = record.get("normalized_predicate")
        output_ids.append(predicate_id)
        if predicate_id in mapping:
            errors.append(f"duplicate predicate_id {predicate_id!r}")
        if not isinstance(normalized_predicate, str) or not normalized_predicate.strip():
            errors.append(f"{label}.normalized_predicate must be a non-empty string")
        else:
            mapping[predicate_id] = normalized_predicate.strip()

    if output_ids != expected_ids:
        errors.append(
            "normalized predicate IDs must exactly match input order: "
            f"expected={expected_ids}, got={output_ids}"
        )
    if errors:
        raise ValueError(
            "Typed normalization response validation failed:\n- "
            + "\n- ".join(errors[:25])
        )
    return mapping


def reconstruct_typed_action_from_normalized_predicates(
    source_operator,
    request,
    response,
):
    """Replace only predicate strings in a deep copy of a typed operator."""
    mapping = _validated_typed_normalization_mapping(request, response)
    source_id_by_key = {
        _normalize_action_predicate(record["source_predicate"]): record[
            "predicate_id"
        ]
        for record in request["predicates"]
    }
    normalized_operator = copy.deepcopy(source_operator)
    for _, definition in _iter_action_definition_objects(normalized_operator):
        for field in ("precondition", "effect"):
            definition[field] = [
                mapping[source_id_by_key[_normalize_action_predicate(predicate)]]
                for predicate in definition[field]
            ]
    return normalized_operator


def _predicate_is_semantically_negative(predicate):
    compact = _normalize_action_predicate(predicate)
    if compact.startswith("it is not that ") or compact.startswith(
        "it is not true that "
    ):
        return True
    parity = 0
    if re.search(r"\b(?:not|never|no)\b|n't\b|\bwithout\b", compact):
        parity ^= 1
    if _SOURCE_NEGATIVE_STATE_RE.search(compact):
        parity ^= 1
    if re.search(
        r"\b(?:is|are|was|were)\s+(?:removed\s+from|taken\s+out\s+of)\b",
        compact,
    ):
        parity ^= 1
    return bool(parity)


def _light_predicate_lemma(token):
    """Return a conservative morphology key for predicate comparison."""
    token = token.casefold()
    if token in _PREDICATE_IRREGULAR_LEMMAS:
        return _PREDICATE_IRREGULAR_LEMMAS[token]
    if len(token) > 4 and token.endswith("ies"):
        token = token[:-3] + "y"
    elif len(token) > 5 and token.endswith("ing"):
        token = token[:-3]
        if len(token) > 2 and token[-1] == token[-2]:
            token = token[:-1]
    elif len(token) > 4 and token.endswith("ied"):
        token = token[:-3] + "y"
    elif len(token) > 4 and token.endswith("ed"):
        token = token[:-2]
        if len(token) > 2 and token[-1] == token[-2]:
            token = token[:-1]
    elif len(token) > 4 and token.endswith(("ches", "shes", "sses", "xes", "zes")):
        token = token[:-2]
    elif len(token) > 3 and token.endswith("s") and not token.endswith("ss"):
        token = token[:-1]
    if len(token) >= 4 and token.endswith("e"):
        token = token[:-1]
    return token


def _canonicalize_generic_passive(compact):
    match = _GENERIC_PASSIVE_CLAUSE_RE.fullmatch(compact)
    if not match:
        return compact
    patient = match.group("patient").strip()
    agent = match.group("agent").strip()
    verb = _light_predicate_lemma(match.group("participle"))
    return f"{agent} {verb} {patient}"


def _predicate_affirmative_signature(predicate):
    """Canonical meaning signature for allowed language-only rewrites."""
    compact = _normalize_action_predicate(predicate)
    for prefix in ("it is not true that ", "it is not that "):
        if compact.startswith(prefix):
            compact = compact[len(prefix):].strip()
            break

    unknown_match = re.fullmatch(r"whether (.+) is unknown", compact)
    if unknown_match:
        compact = f"it is known whether {unknown_match.group(1)}"

    known_match = re.fullmatch(r"whether (.+) is known", compact)
    if known_match:
        compact = f"it is known whether {known_match.group(1)}"

    substitutions = (
        (r"\bis\s+not\s+(?:closed|shut)\b", "is open"),
        (r"\bis\s+not\s+off\b", "is on"),
        (r"\bis\s+not\s+unplugged\b", "is plugged in"),
        (r"\bis\s+not\s+unlocked\b", "is locked"),
        (r"\bis\s+not\s+unknown\b", "is known"),
        (r"\bis\s+not\s+outside\b", "is inside"),
        (r"\bis\s+not\s+unavailable\b", "is available"),
        (r"\bis\s+not\s+nonempty\b", "is empty"),
        (
            r"\bis\s+not\s+(?:dirty|stained|soiled|unclean)\b",
            "is clean",
        ),
        (r"\bis\s+not\s+clean\b", "is clean"),
        (r"\bis\s+(?:dirty|stained|soiled|unclean)\b", "is clean"),
        (r"\bis\s+(?:closed|shut)\b", "is open"),
        (r"\bis\s+off\b", "is on"),
        (r"\bis\s+unplugged\b", "is plugged in"),
        (r"\bis\s+unlocked\b", "is locked"),
        (r"\bis\s+outside\b", "is inside"),
        (r"\bis\s+unavailable\b", "is available"),
        (r"\bis\s+nonempty\b", "is empty"),
        (r"\b(?:do|does|did)\s+not\s+have\b", "has"),
        (r"\b(?:do|does|did)\s+not\s+contain\b", "contains"),
        (r"\bis\s+not\s+on\b", "is on"),
        (r"\bis\s+not\s+inside\b", "is inside"),
        (r"\bis\s+not\s+in\b", "is in"),
        (r"\bis\s+not\s+empty\b", "is empty"),
        (r"\bis\s+not\s+open\b", "is open"),
        (r"\bis\s+not\s+turned\s+on\b", "is on"),
        (r"\bis\s+turned\s+off\b", "is on"),
        (r"\bis\s+turned\s+on\b", "is on"),
        (r"\bis\s+(?:being\s+)?(?:seated|placed|located)\s+on\b", "is on"),
        (r"\b(?:rests|is\s+resting)\s+on\b", "is on"),
        (r"\bis\s+filled\s+with\b", "contains"),
        (r"\bis\s+(?:being\s+)?(?:inserted|put)\s+into\b", "is inside"),
        (r"\bis\s+(?:being\s+)?removed\s+from\b", "is inside"),
        (r"\bis\s+taken\s+out\s+of\b", "is inside"),
    )
    for pattern, replacement in substitutions:
        compact = re.sub(pattern, replacement, compact)

    compact = _canonicalize_generic_passive(compact)
    compact = re.sub(
        r"\b(?:no\s+longer|no\s+more|current|currently|previous|previously|"
        r"still|already|afterwards?|beforehand)\b",
        " ",
        compact,
    )
    compact = re.sub(
        r"\b(?:has|have|had)\s+been\s+([a-z]+(?:ing|ed|en))\b",
        r"\1",
        compact,
    )
    compact = re.sub(
        r"\b(?:has|have|had)\s+([a-z]+(?:ed|en))\b",
        r"\1",
        compact,
    )
    compact = re.sub(
        r"\b(?:am|is|are|was|were|be|been|being)\s+([a-z]+ing)\b",
        r"\1",
        compact,
    )
    compact = _NORMALIZATION_MODAL_RE.sub(" ", compact)
    compact = re.sub(
        r"\b(?:do|does|did)\s+not\s+([a-z]+)\b",
        r"\1",
        compact,
    )
    compact = re.sub(r"\b(?:not|never)\b", " ", compact)
    compact = re.sub(r"[^a-z0-9]+", " ", compact)
    tokens = [
        _light_predicate_lemma(token)
        for token in compact.split()
        if token
    ]
    return " ".join(tokens)


def _predicate_protected_entity_phrases(predicate):
    """Extract determiner-led entity phrases that normalization must preserve."""
    compact = _normalize_action_predicate(predicate)
    phrases = {
        re.sub(r"\s+", " ", match.group("entity")).strip()
        for match in _NORMALIZATION_ENTITY_PHRASE_RE.finditer(compact)
    }
    phrases.update(
        re.sub(r"\s+", " ", match.group("entity")).strip()
        for match in _NORMALIZATION_NOUN_CAN_ENTITY_RE.finditer(compact)
    )
    passive_match = _GENERIC_PASSIVE_CLAUSE_RE.fullmatch(compact)
    if passive_match:
        for group_name in ("patient", "agent"):
            phrase = re.sub(
                r"^(?:the|a|an)\s+",
                "",
                passive_match.group(group_name).strip(),
            )
            if phrase:
                phrases.add(phrase)
    return {phrase for phrase in phrases if phrase not in {"it"}}


def _contains_likely_past_tense(predicate):
    tokens = re.findall(r"[a-z]+", str(predicate).casefold())
    copulas = {"am", "are", "be", "been", "being", "is", "was", "were"}
    for index, token in enumerate(tokens):
        if token in _PAST_TENSE_IRREGULAR_TOKENS:
            return True
        if len(token) > 4 and token.endswith("ed"):
            previous = tokens[index - 1] if index else ""
            if previous not in copulas:
                return True
    return False


def _mask_typed_action_predicates(operator):
    masked = copy.deepcopy(operator)
    for _, definition in _iter_action_definition_objects(masked):
        for field in ("precondition", "effect"):
            predicates = definition.get(field)
            if isinstance(predicates, list):
                definition[field] = ["<predicate>"] * len(predicates)
    return masked


def _validate_normalized_predicate(source_predicate, normalized_predicate, label, errors):
    compact = normalized_predicate.strip()
    if not compact.endswith("."):
        errors.append(f"{label} must end with a period")
    if not compact or not compact[0].isupper():
        errors.append(f"{label} must begin with a capital letter")
    if _is_hand_related_action_predicate(compact):
        errors.append(f"{label} must not contain a hand-related predicate")
    if _NORMALIZATION_TEMPORAL_RE.search(compact):
        errors.append(f"{label} contains temporal or history language")
    modal_check_text = compact
    for entity_phrase in _predicate_protected_entity_phrases(source_predicate):
        if not re.search(r"\bcan\b", entity_phrase, flags=re.IGNORECASE):
            continue
        modal_check_text = re.sub(
            rf"(?<![a-z0-9]){re.escape(entity_phrase)}(?![a-z0-9])",
            "<protected entity>",
            modal_check_text,
            flags=re.IGNORECASE,
        )
    if _NORMALIZATION_MODAL_RE.search(modal_check_text):
        errors.append(f"{label} contains a modal")
    if _NORMALIZATION_PROGRESSIVE_RE.search(compact):
        errors.append(f"{label} contains a progressive construction")
    if _NORMALIZATION_PASSIVE_RE.search(
        compact
    ) or _NORMALIZATION_GENERIC_PASSIVE_RE.search(compact):
        errors.append(f"{label} contains a true passive construction")
    if _NORMALIZATION_NON_PRESENT_AUXILIARY_RE.search(
        compact
    ) or _contains_likely_past_tense(compact):
        errors.append(f"{label} is not in simple present tense")
    if _NORMALIZATION_PROCESS_LANGUAGE_RE.search(compact):
        errors.append(f"{label} contains inspection-process language")
    if _EVENTIVE_SWITCH_STATE_RE.search(compact):
        errors.append(
            f"{label} describes an event-like 'turned on/off' condition; use "
            "the state predicate 'is on/off'"
        )

    source_is_negative = _predicate_is_semantically_negative(source_predicate)
    has_prefix = compact.startswith(_NORMALIZED_NEGATION_PREFIX)
    if source_is_negative and not has_prefix:
        errors.append(
            f"{label} must express the negative source fact with "
            f"{_NORMALIZED_NEGATION_PREFIX!r}"
        )
    if not source_is_negative and has_prefix:
        errors.append(f"{label} adds a negation absent from the source predicate")

    base_clause = compact[len(_NORMALIZED_NEGATION_PREFIX):] if has_prefix else compact
    if _NORMALIZED_FORBIDDEN_NEGATIVE_RE.search(base_clause):
        errors.append(
            f"{label} contains direct negation or negative-form vocabulary in "
            "its affirmative base clause"
        )

    source_signature = _predicate_affirmative_signature(source_predicate)
    output_signature = _predicate_affirmative_signature(compact)
    if source_signature != output_signature:
        errors.append(
            f"{label} changes predicate meaning or position: "
            f"source_signature={source_signature!r}, "
            f"output_signature={output_signature!r}"
        )

    output_for_entity_check = _normalize_action_predicate(compact)
    missing_entities = sorted(
        phrase
        for phrase in _predicate_protected_entity_phrases(source_predicate)
        if not re.search(
            rf"(?<![a-z0-9]){re.escape(phrase)}(?![a-z0-9])",
            output_for_entity_check,
        )
    )
    if missing_entities:
        errors.append(
            f"{label} changes or removes protected entity names: "
            f"{missing_entities}"
        )


def _validate_normalized_uncoordinated_serial_plan(output, errors):
    parent = output.get("bimanual_action_definition")
    nested = output.get("sequential_unimanual_action_definitions")
    if not isinstance(parent, dict) or not isinstance(nested, list) or len(nested) != 2:
        return
    if not all(isinstance(definition, dict) for definition in nested):
        return

    def normalized_set(definition, field):
        return {
            _normalize_action_predicate(predicate)
            for predicate in definition.get(field, [])
            if isinstance(predicate, str)
        }

    parent_preconditions = normalized_set(parent, "precondition")
    first_preconditions = normalized_set(nested[0], "precondition")
    first_effects = normalized_set(nested[0], "effect")
    second_preconditions = normalized_set(nested[1], "precondition")
    second_effects = normalized_set(nested[1], "effect")

    missing_initial = first_preconditions - parent_preconditions
    if missing_initial:
        backwards = missing_initial & second_effects
        if backwards:
            errors.append(
                "normalized serial order is backwards; the first action depends "
                f"on the second action effects: {sorted(backwards)}"
            )
        remaining = missing_initial - backwards
        if remaining:
            errors.append(
                "normalized parent preconditions omit first-action requirements: "
                f"{sorted(remaining)}"
            )

    unmet_second = second_preconditions - (parent_preconditions | first_effects)
    if unmet_second:
        errors.append(
            "normalized second action has unmet preconditions: "
            f"{sorted(unmet_second)}"
        )

    leaked_intermediate = (
        first_effects & second_preconditions & parent_preconditions
    )
    if leaked_intermediate:
        errors.append(
            "normalized parent preconditions contain intermediate state: "
            f"{sorted(leaked_intermediate)}"
        )


def validate_typed_action_definition_normalization(source_operator, normalized_operator):
    """Raise unless normalization changed predicate strings and nothing else."""
    errors = []
    if not isinstance(source_operator, dict) or not isinstance(normalized_operator, dict):
        raise ValueError("Source and normalized operators must both be objects")

    if _mask_typed_action_predicates(source_operator) != _mask_typed_action_predicates(
        normalized_operator
    ):
        errors.append(
            "normalization changed schema, action metadata, action names, predicate "
            "list cardinality, or nested execution order"
        )

    source_definitions = list(_iter_action_definition_objects(source_operator))
    output_definitions = list(_iter_action_definition_objects(normalized_operator))
    if [path for path, _ in source_definitions] != [
        path for path, _ in output_definitions
    ]:
        errors.append("normalized action-definition paths do not match the source")

    normalized_by_source = {}
    for (source_path, source_definition), (output_path, output_definition) in zip(
        source_definitions, output_definitions
    ):
        if source_path != output_path:
            continue
        for field in ("precondition", "effect"):
            source_predicates = source_definition.get(field)
            output_predicates = output_definition.get(field)
            label = f"{output_path}.{field}"
            if not isinstance(source_predicates, list) or not isinstance(
                output_predicates, list
            ):
                errors.append(f"{label} must remain a list")
                continue
            if len(source_predicates) != len(output_predicates):
                errors.append(f"{label} must preserve predicate count and order")
                continue
            _validate_action_predicate_list(output_predicates, label, errors)
            for index, (source_predicate, normalized_predicate) in enumerate(
                zip(source_predicates, output_predicates)
            ):
                predicate_label = f"{label}[{index}]"
                if not isinstance(source_predicate, str) or not isinstance(
                    normalized_predicate, str
                ):
                    errors.append(f"{predicate_label} must map strings one-to-one")
                    continue
                _validate_normalized_predicate(
                    source_predicate,
                    normalized_predicate,
                    predicate_label,
                    errors,
                )
                source_key = _normalize_action_predicate(source_predicate)
                normalized_key = _normalize_action_predicate(normalized_predicate)
                previous = normalized_by_source.setdefault(
                    source_key, normalized_key
                )
                if previous != normalized_key:
                    errors.append(
                        f"identical source predicate {source_predicate!r} was "
                        "normalized inconsistently across occurrences"
                    )

    if set(source_operator) == {
        "bimanual_action_definition",
        "sequential_unimanual_action_definitions",
    }:
        _validate_normalized_uncoordinated_serial_plan(
            normalized_operator, errors
        )

    if errors:
        raise ValueError(
            "Typed action-definition normalization validation failed:\n- "
            + "\n- ".join(errors[:25])
        )


def _write_json_atomically(path, value):
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    temporary_path = f"{path}.tmp"
    try:
        with open(temporary_path, "w") as f:
            json.dump(value, f, indent=4)
        os.replace(temporary_path, path)
    finally:
        if os.path.exists(temporary_path):
            os.remove(temporary_path)


def _write_json_bundle_atomically(items, manifest_path):
    """Serialize a complete artifact bundle before committing its manifest."""
    paths = [path for path, _ in items]
    if len(paths) != len(set(paths)):
        raise ValueError("Atomic JSON bundle contains duplicate paths")
    if manifest_path not in paths:
        raise ValueError("Atomic JSON bundle must include its manifest path")

    temporary_paths = {path: f"{path}.tmp" for path in paths}
    try:
        for path, value in items:
            with open(temporary_paths[path], "w") as file:
                json.dump(value, file, indent=4)
        for path in paths:
            if path != manifest_path:
                os.replace(temporary_paths[path], path)
        os.replace(temporary_paths[manifest_path], manifest_path)
    finally:
        for temporary_path in temporary_paths.values():
            if os.path.exists(temporary_path):
                os.remove(temporary_path)


def _validate_action_predicate_list(value, label, errors):
    if not isinstance(value, list) or not value:
        errors.append(f"{label} must be a non-empty list")
        return

    normalized = []
    for index, predicate in enumerate(value):
        predicate_label = f"{label}[{index}]"
        if not isinstance(predicate, str) or not predicate.strip():
            errors.append(f"{predicate_label} must be a non-empty string")
            continue
        compact = predicate.strip()
        if "\n" in compact or ";" in compact:
            errors.append(f"{predicate_label} must contain exactly one atomic fact")
        atomicity_text = compact
        if atomicity_text.startswith(_NORMALIZED_NEGATION_PREFIX):
            atomicity_text = atomicity_text[len(_NORMALIZED_NEGATION_PREFIX):]
        if re.search(
            r"\b(?:is|are|has|have|contains|holds)\b.*\band\b.*"
            r"\b(?:is|are|has|have|contains|holds|does|do)\b",
            atomicity_text,
            flags=re.IGNORECASE,
        ):
            errors.append(f"{predicate_label} joins multiple state facts with 'and'")
        if re.search(r"\b(?:is|are)\s+(?:true|false)\b", compact, re.IGNORECASE):
            errors.append(
                f"{predicate_label} encodes a meta-level true/false claim; "
                "state the atomic world fact directly"
            )
        identity_state = _find_predicate_identity_state_modifier(compact)
        if identity_state:
            errors.append(
                f"{predicate_label} embeds mutable state "
                f"{identity_state!r} in an object identity; use a "
                "stable object name and a separate state predicate"
            )
        if _NONCANONICAL_CLEANLINESS_RE.search(compact):
            errors.append(
                f"{predicate_label} uses noncanonical cleanliness wording; use "
                "only 'The [object] is clean' or 'The [object] is not clean'"
            )
        if _EVENTIVE_SWITCH_STATE_RE.search(compact):
            errors.append(
                f"{predicate_label} uses event-like 'turned on/off' wording; "
                "predicates must use the state forms 'is on' or 'is off'"
            )
        normalized.append(_normalize_action_predicate(compact))

    duplicates = [
        predicate
        for predicate, count in Counter(normalized).items()
        if predicate and count > 1
    ]
    if duplicates:
        errors.append(f"{label} contains duplicate predicates: {duplicates}")


def _validate_action_definition_object(
    definition,
    label,
    expected_manuality,
    errors,
    expected_bimanual_type=None,
    expected_source_hand=None,
):
    if not isinstance(definition, dict):
        errors.append(f"{label} must be an object")
        return

    expected_fields = set(_ACTION_DEFINITION_BASE_FIELDS)
    if expected_bimanual_type is not None:
        expected_fields.add("bimanual_type")
    if expected_source_hand is not None:
        expected_fields.add("source_hand")
    actual_fields = set(definition)
    if actual_fields != expected_fields:
        missing = sorted(expected_fields - actual_fields)
        extra = sorted(actual_fields - expected_fields)
        errors.append(f"{label} fields mismatch: missing={missing}, extra={extra}")

    action_name = definition.get("action_name")
    if not isinstance(action_name, str) or not action_name.strip():
        errors.append(f"{label}.action_name must be a non-empty string")
    elif state_modifier := _find_action_name_identity_state_modifier(action_name):
        errors.append(
            f"{label}.action_name embeds mutable state {state_modifier!r} in an "
            "object identity; remove the modifier and represent it as a predicate"
        )
    if definition.get("manuality") != expected_manuality:
        errors.append(f"{label}.manuality must be {expected_manuality!r}")
    if expected_bimanual_type is not None and definition.get(
        "bimanual_type"
    ) != expected_bimanual_type:
        errors.append(
            f"{label}.bimanual_type must be {expected_bimanual_type!r}"
        )
    if expected_source_hand is not None and definition.get(
        "source_hand"
    ) != expected_source_hand:
        errors.append(f"{label}.source_hand must be {expected_source_hand!r}")

    _validate_action_predicate_list(
        definition.get("precondition"), f"{label}.precondition", errors
    )
    _validate_action_predicate_list(
        definition.get("effect"), f"{label}.effect", errors
    )

def _operator_text_mentions_primary_object(text, primary_object):
    text_tokens = set(re.findall(r"[a-z0-9]+", str(text).casefold()))
    object_tokens = set(re.findall(r"[a-z0-9]+", str(primary_object).casefold()))
    ignored = {
        "a",
        "an",
        "and",
        "object",
        "of",
        "the",
        "with",
    }
    return bool((text_tokens - ignored) & (object_tokens - ignored))


_INFORMATION_STATE_PREDICATE_RE = re.compile(
    r"^whether\s+(?P<property>.+?)\s+is\s+"
    r"(?P<knowledge_state>unknown|known)\s*\.?$",
    flags=re.IGNORECASE,
)
_INFORMATION_PROCESS_LANGUAGE_RE = re.compile(
    r"\b(?:after\s+inspection|found|observed|inspection\s+(?:finds|shows))\b",
    flags=re.IGNORECASE,
)


def _parse_information_state_predicate(predicate):
    if not isinstance(predicate, str):
        return None
    match = _INFORMATION_STATE_PREDICATE_RE.fullmatch(predicate.strip())
    if not match:
        return None
    property_text = match.group("property").strip()
    return {
        "property": property_text,
        "property_key": _normalize_action_predicate(property_text),
        "knowledge_state": match.group("knowledge_state").casefold(),
    }


def _mentions_information_state_language(predicate):
    return isinstance(predicate, str) and bool(
        re.search(
            r"\bwhether\b|\bunknown\b|\bknown\b",
            predicate,
            flags=re.IGNORECASE,
        )
    )


def _validate_information_gathering_definition(
    definition,
    label,
    expected_action_type,
    errors,
):
    if expected_action_type not in {"manipulation", "information_gathering"}:
        errors.append(
            f"{label} has no valid source action_type for deterministic "
            "information-gathering validation"
        )
        return
    if not isinstance(definition, dict):
        return

    preconditions = definition.get("precondition")
    effects = definition.get("effect")
    if not isinstance(preconditions, list) or not isinstance(effects, list):
        return

    all_predicates = [
        (f"{label}.precondition[{index}]", predicate)
        for index, predicate in enumerate(preconditions)
    ] + [
        (f"{label}.effect[{index}]", predicate)
        for index, predicate in enumerate(effects)
    ]

    if expected_action_type == "manipulation":
        epistemic_predicates = [
            predicate_label
            for predicate_label, predicate in all_predicates
            if _mentions_information_state_language(predicate)
        ]
        if epistemic_predicates:
            errors.append(
                f"{label} is a manipulation definition but contains epistemic "
                f"unknown/known predicates at {epistemic_predicates}"
            )
        return

    for predicate_label, predicate in all_predicates:
        if isinstance(predicate, str) and _INFORMATION_PROCESS_LANGUAGE_RE.search(
            predicate
        ):
            errors.append(
                f"{predicate_label} describes the inspection process; encode only "
                "the knowledge state and observed property value"
            )

    unknown_by_property = {}
    for index, predicate in enumerate(preconditions):
        predicate_label = f"{label}.precondition[{index}]"
        parsed = _parse_information_state_predicate(predicate)
        if parsed is None:
            if _mentions_information_state_language(predicate):
                errors.append(
                    f"{predicate_label} uses malformed epistemic syntax; use "
                    "'Whether ... is unknown'"
                )
            continue
        if parsed["knowledge_state"] != "unknown":
            errors.append(
                f"{predicate_label} must describe unknown information before "
                "an information-gathering action"
            )
            continue
        unknown_by_property[parsed["property_key"]] = parsed["property"]

    known_by_property = {}
    observed_effects = []
    for index, predicate in enumerate(effects):
        predicate_label = f"{label}.effect[{index}]"
        parsed = _parse_information_state_predicate(predicate)
        if parsed is None:
            if _mentions_information_state_language(predicate):
                errors.append(
                    f"{predicate_label} uses malformed epistemic syntax; use "
                    "'Whether ... is known'"
                )
            else:
                observed_effects.append((predicate_label, predicate))
            continue
        if parsed["knowledge_state"] != "known":
            errors.append(
                f"{predicate_label} must describe known information after an "
                "information-gathering action"
            )
            continue
        known_by_property[parsed["property_key"]] = parsed["property"]

    if not unknown_by_property:
        errors.append(
            f"{label}.precondition must contain at least one "
            "'Whether ... is unknown' predicate"
        )
    if not known_by_property:
        errors.append(
            f"{label}.effect must contain at least one matching "
            "'Whether ... is known' predicate"
        )

    missing_known = sorted(set(unknown_by_property) - set(known_by_property))
    if missing_known:
        errors.append(
            f"{label}.effect is missing known-state updates for queried "
            f"properties: {missing_known}"
        )
    orphan_known = sorted(set(known_by_property) - set(unknown_by_property))
    if orphan_known:
        errors.append(
            f"{label}.effect contains known-state updates with no matching "
            f"unknown precondition: {orphan_known}"
        )

    for property_key, property_text in unknown_by_property.items():
        if property_key not in known_by_property:
            continue
        property_signature = _predicate_affirmative_signature(property_text)
        property_is_negative = _predicate_is_semantically_negative(property_text)
        matching_observations = []
        for predicate_label, predicate in observed_effects:
            if not isinstance(predicate, str):
                continue
            if _predicate_affirmative_signature(predicate) != property_signature:
                continue
            observed_truth = (
                _predicate_is_semantically_negative(predicate)
                == property_is_negative
            )
            matching_observations.append(
                (predicate_label, predicate, observed_truth)
            )

        if not matching_observations:
            errors.append(
                f"{label}.effect must include the observed value of queried "
                f"property {property_text!r}, either affirmatively or negatively"
            )
            continue
        observed_truth_values = {
            observed_truth
            for _, _, observed_truth in matching_observations
        }
        if len(observed_truth_values) > 1:
            errors.append(
                f"{label}.effect contains contradictory observed values for "
                f"queried property {property_text!r}"
            )


def validate_typed_action_definition_generation(
    target_action, output, task_domain_ontology=None
):
    """Raise when an action-definition response violates the typed output contract."""
    if not isinstance(target_action, dict):
        raise ValueError("Target action must be an object")

    errors = []
    hands = target_action.get("hands")
    bimanual_type = target_action.get("bimanual_type")
    top_level_definition = None
    definition_action_types = []

    if hands in {"left", "right"}:
        top_level_definition = output
        _validate_action_definition_object(
            output,
            "output",
            expected_manuality="unimanual",
            errors=errors,
        )
        definition_action_types.append(
            (output, "output", target_action.get("action_type"))
        )
    elif hands == "both" and bimanual_type == "coordinated":
        top_level_definition = output
        _validate_action_definition_object(
            output,
            "output",
            expected_manuality="bimanual",
            expected_bimanual_type="coordinated",
            errors=errors,
        )
        definition_action_types.append(
            (output, "output", target_action.get("action_type"))
        )
    elif hands == "both" and bimanual_type == "uncoordinated":
        expected_outer_fields = {
            "bimanual_action_definition",
            "sequential_unimanual_action_definitions",
        }
        if not isinstance(output, dict):
            errors.append("output must be an object")
        else:
            actual_outer_fields = set(output)
            if actual_outer_fields != expected_outer_fields:
                errors.append(
                    "output fields mismatch for uncoordinated bimanual action: "
                    f"missing={sorted(expected_outer_fields - actual_outer_fields)}, "
                    f"extra={sorted(actual_outer_fields - expected_outer_fields)}"
                )

            parent = output.get("bimanual_action_definition")
            top_level_definition = parent
            _validate_action_definition_object(
                parent,
                "output.bimanual_action_definition",
                expected_manuality="bimanual",
                expected_bimanual_type="uncoordinated",
                errors=errors,
            )
            definition_action_types.append(
                (
                    parent,
                    "output.bimanual_action_definition",
                    target_action.get("action_type"),
                )
            )

            nested_definitions = output.get(
                "sequential_unimanual_action_definitions"
            )
            if not isinstance(nested_definitions, list) or len(nested_definitions) != 2:
                errors.append(
                    "output.sequential_unimanual_action_definitions must contain "
                    "exactly two definitions"
                )
            else:
                source_hands = [
                    definition.get("source_hand")
                    if isinstance(definition, dict)
                    else None
                    for definition in nested_definitions
                ]
                if Counter(source_hands) != Counter({"left": 1, "right": 1}):
                    errors.append(
                        "sequential nested definitions must cover source hands left "
                        "and right exactly once"
                    )

                target_nested = target_action.get("unimanual_actions")
                if not isinstance(target_nested, dict):
                    errors.append(
                        "target uncoordinated action must contain unimanual_actions"
                    )
                    target_nested = {}

                for index, definition in enumerate(nested_definitions):
                    source_hand = source_hands[index]
                    _validate_action_definition_object(
                        definition,
                        f"output.sequential_unimanual_action_definitions[{index}]",
                        expected_manuality="unimanual",
                        expected_source_hand=source_hand,
                        errors=errors,
                    )
                    nested_source = target_nested.get(f"{source_hand}_hand")
                    definition_action_types.append(
                        (
                            definition,
                            f"output.sequential_unimanual_action_definitions[{index}]",
                            nested_source.get("action_type")
                            if isinstance(nested_source, dict)
                            else None,
                        )
                    )
                    if (
                        isinstance(definition, dict)
                        and isinstance(nested_source, dict)
                        and nested_source.get("primary_object")
                        and not _operator_text_mentions_primary_object(
                            definition.get("action_name", ""),
                            nested_source["primary_object"],
                        )
                    ):
                        errors.append(
                            f"nested definition {index} action_name does not mention "
                            f"the {source_hand}-hand primary object"
                        )

                if isinstance(parent, dict) and all(
                    isinstance(definition, dict)
                    for definition in nested_definitions
                ):
                    parent_preconditions = {
                        _normalize_action_predicate(predicate)
                        for predicate in parent.get("precondition", [])
                        if isinstance(predicate, str)
                    }
                    first_preconditions = {
                        _normalize_action_predicate(predicate)
                        for predicate in nested_definitions[0].get(
                            "precondition", []
                        )
                        if isinstance(predicate, str)
                    }
                    first_effects = {
                        _normalize_action_predicate(predicate)
                        for predicate in nested_definitions[0].get("effect", [])
                        if isinstance(predicate, str)
                    }
                    second_preconditions = {
                        _normalize_action_predicate(predicate)
                        for predicate in nested_definitions[1].get(
                            "precondition", []
                        )
                        if isinstance(predicate, str)
                    }
                    second_effects = {
                        _normalize_action_predicate(predicate)
                        for predicate in nested_definitions[1].get("effect", [])
                        if isinstance(predicate, str)
                    }

                    missing_initial = first_preconditions - parent_preconditions
                    if missing_initial:
                        backwards = missing_initial & second_effects
                        if backwards:
                            errors.append(
                                "invalid serial order: the first nested action requires "
                                "state produced only by the second action: "
                                f"{sorted(backwards)}"
                            )
                        remaining = missing_initial - backwards
                        if remaining:
                            errors.append(
                                "parent preconditions omit initial requirements of the "
                                f"first nested action: {sorted(remaining)}"
                            )

                    unmet_second = second_preconditions - (
                        parent_preconditions | first_effects
                    )
                    if unmet_second:
                        errors.append(
                            "second nested action has preconditions supplied by neither "
                            "the parent initial state nor the first action effects: "
                            f"{sorted(unmet_second)}"
                        )

                    intermediate_states = first_effects & second_preconditions
                    leaked_intermediate = intermediate_states & parent_preconditions
                    if leaked_intermediate:
                        errors.append(
                            "parent preconditions incorrectly include intermediate state "
                            f"created by the first nested action: {sorted(leaked_intermediate)}"
                        )

                    def fact_map(predicates):
                        result = {}
                        for predicate in predicates:
                            if not isinstance(predicate, str):
                                continue
                            fact_key, truth_value = _action_chain_fact(predicate)
                            if fact_key:
                                result[fact_key] = truth_value
                        return result

                    first_pre_map = fact_map(
                        nested_definitions[0].get("precondition", [])
                    )
                    first_effect_map = fact_map(
                        nested_definitions[0].get("effect", [])
                    )
                    second_pre_map = fact_map(
                        nested_definitions[1].get("precondition", [])
                    )
                    second_effect_map = fact_map(
                        nested_definitions[1].get("effect", [])
                    )
                    expected_initial_map = dict(first_pre_map)
                    for fact_key, truth_value in second_pre_map.items():
                        if first_effect_map.get(fact_key) == truth_value:
                            continue
                        expected_initial_map[fact_key] = truth_value

                    final_state_map = dict(expected_initial_map)
                    final_state_map.update(first_effect_map)
                    final_state_map.update(second_effect_map)
                    touched_facts = set(first_effect_map) | set(second_effect_map)
                    expected_net_effect_map = {
                        fact_key: final_state_map[fact_key]
                        for fact_key in touched_facts
                        if expected_initial_map.get(fact_key)
                        != final_state_map[fact_key]
                    }
                    parent_pre_map = fact_map(parent.get("precondition", []))
                    parent_effect_map = fact_map(parent.get("effect", []))
                    if parent_pre_map != expected_initial_map:
                        errors.append(
                            "uncoordinated parent preconditions must equal the "
                            "complete initial requirements of the ordered nested "
                            "serial plan"
                        )
                    if parent_effect_map != expected_net_effect_map:
                        errors.append(
                            "uncoordinated parent effects must equal the complete "
                            "net state change of the ordered nested serial plan"
                        )
    else:
        errors.append(
            "Target action must be standalone hands=left/right or typed "
            "hands=both with bimanual_type=coordinated/uncoordinated"
        )

    target_primary_object = target_action.get("primary_object")
    if (
        isinstance(top_level_definition, dict)
        and isinstance(target_primary_object, str)
        and target_primary_object.strip()
        and not _operator_text_mentions_primary_object(
            top_level_definition.get("action_name", ""),
            target_primary_object,
        )
    ):
        errors.append(
            "top-level action_name changes or omits the target's stable primary "
            "object identity"
        )

    for definition, label, expected_action_type in definition_action_types:
        _validate_information_gathering_definition(
            definition,
            label,
            expected_action_type,
            errors,
        )

    for definition_path, definition in _iter_action_definition_objects(output):
        precondition_map = {
            _action_chain_fact(predicate)
            for predicate in definition.get("precondition", [])
            if isinstance(predicate, str)
        }
        effect_map = {
            _action_chain_fact(predicate)
            for predicate in definition.get("effect", [])
            if isinstance(predicate, str)
        }
        unchanged_facts = sorted(precondition_map & effect_map)
        if unchanged_facts:
            errors.append(
                f"{definition_path}.effect repeats unchanged precondition "
                f"facts instead of only net state changes: {unchanged_facts}"
            )


    relocation_clause_re = re.compile(
        r"(?:^|\band\s+)(?:move|place|put|throw|discard|dispose(?:\s+of)?)\b",
        re.IGNORECASE,
    )
    source_clause_re = re.compile(
        r"\bfrom\s+(?P<source>.+?)\s+(?:into|to|onto|in)\s+",
        re.IGNORECASE,
    )
    for definition_path, definition in _iter_action_definition_objects(output):
        action_name = str(definition.get("action_name", ""))
        if not relocation_clause_re.search(action_name):
            continue
        source_match = source_clause_re.search(action_name)
        if source_match is None:
            errors.append(
                f"{definition_path}.action_name is an under-specified "
                "transfer/disposal action; explicitly name both source and "
                f"destination using 'from ... to/into ...': {action_name!r}"
            )
            continue
        source = source_match.group("source").strip()
        preconditions = definition.get("precondition", []) or []
        effects = definition.get("effect", []) or []
        if not any(
            isinstance(predicate, str)
            and re.search(
                rf"(?<![a-z0-9]){re.escape(source)}(?![a-z0-9])",
                predicate,
                re.IGNORECASE,
            )
            for predicate in preconditions
        ):
            errors.append(
                f"{definition_path}.precondition omits the named source "
                f"location {source!r}"
            )
        if not any(
            isinstance(predicate, str)
            and _predicate_is_semantically_negative(predicate)
            and re.search(
                rf"(?<![a-z0-9]){re.escape(source)}(?![a-z0-9])",
                predicate,
                re.IGNORECASE,
            )
            for predicate in effects
        ):
            errors.append(
                f"{definition_path}.effect omits removal from the named "
                f"source location {source!r}"
            )

    if isinstance(top_level_definition, dict):
        target_identity_text = " ".join(
            str(target_action.get(field, ""))
            for field in ("summary", "primary_object")
        ).casefold()
        action_name = str(top_level_definition.get("action_name", ""))
        preconditions = top_level_definition.get("precondition", [])
        effects = top_level_definition.get("effect", [])
        is_cleaning_action = bool(
            re.search(r"\b(?:clean|scrub|wash|wipe)\b", action_name, re.IGNORECASE)
        )
        target_indicates_not_clean = bool(
            re.search(
                r"\b(?:dirty|stained|soiled|unclean)\b|\bnot\s+clean\b",
                target_identity_text,
            )
        )
        target_indicates_clean = bool(
            re.search(r"\bclean\b", target_identity_text)
        ) and not target_indicates_not_clean

        if is_cleaning_action:
            if not _has_cleanliness_predicate(preconditions, is_clean=False):
                errors.append(
                    "a cleaning/washing action must include 'The [object] is not "
                    "clean' in its preconditions"
                )
            if not _has_cleanliness_predicate(effects, is_clean=True):
                errors.append(
                    "a cleaning/washing action must include 'The [object] is clean' "
                    "in its effects"
                )
        elif target_indicates_not_clean and not _has_cleanliness_predicate(
            preconditions, is_clean=False
        ):
            errors.append(
                "the target's dirty/stained input descriptor is mutable state; "
                "represent it as a separate 'The [object] is not clean' precondition"
            )
        elif target_indicates_clean and not _has_cleanliness_predicate(
            preconditions, is_clean=True
        ):
            errors.append(
                "the target's clean input descriptor is mutable state; represent it "
                "as a separate 'The [object] is clean' precondition"
            )

    if errors:
        raise ValueError(
            "Typed action-definition validation failed:\n- "
            + "\n- ".join(errors[:25])
        )


def _top_level_action_definition(output):
    if not isinstance(output, dict):
        return None
    if "bimanual_action_definition" in output:
        return output.get("bimanual_action_definition")
    return output


def _action_chain_fact(predicate):
    """Return a polarity-independent state key and truth value."""
    return (
        _predicate_affirmative_signature(predicate),
        not _predicate_is_semantically_negative(predicate),
    )


def validate_typed_action_definition_sequence(
    semantic_segments, operators, *, validate_entries=True
):
    """Validate that one video's top-level action definitions form a feasible chain.

    Preconditions for facts that no earlier action has touched are treated as
    initial-state assumptions. Once an action changes a fact, every later
    precondition for that fact must agree with the resulting state. Typed
    bimanual parents participate as one top-level transition; the ordered
    nested plan of each uncoordinated parent is validated by the per-entry
    generation validator.
    """
    errors = []
    if not isinstance(semantic_segments, list) or not isinstance(operators, list):
        raise ValueError(
            "Action-definition chain validation requires semantic and operator lists"
        )
    if len(semantic_segments) != len(operators):
        raise ValueError(
            "Action-definition chain length mismatch: "
            f"{len(semantic_segments)} semantic segments vs {len(operators)} operators"
        )

    state = {}
    initial_assumptions = []
    transitions = []
    for action_index, (semantic_segment, operator) in enumerate(
        zip(semantic_segments, operators)
    ):
        if validate_entries:
            try:
                validate_typed_action_definition_generation(
                    semantic_segment, operator
                )
            except ValueError as exc:
                errors.append(f"operator[{action_index}] is invalid: {exc}")

        definition = _top_level_action_definition(operator)
        if not isinstance(definition, dict):
            errors.append(
                f"operator[{action_index}] has no top-level action definition"
            )
            continue

        transition = {
            "action_index": action_index,
            "action_name": definition.get("action_name"),
            "manuality": definition.get("manuality"),
            "preconditions": [],
            "effects": [],
        }
        if definition.get("manuality") == "bimanual":
            transition["bimanual_type"] = definition.get("bimanual_type")

        precondition_facts = {}
        for predicate_index, predicate in enumerate(
            definition.get("precondition", [])
        ):
            fact_key, truth_value = _action_chain_fact(predicate)
            if not fact_key:
                errors.append(
                    f"operator[{action_index}].precondition[{predicate_index}] "
                    "has no usable state signature"
                )
                continue
            if (
                fact_key in precondition_facts
                and precondition_facts[fact_key] != truth_value
            ):
                errors.append(
                    f"operator[{action_index}] has contradictory preconditions "
                    f"for state {fact_key!r}"
                )
                continue
            precondition_facts[fact_key] = truth_value

            prior = state.get(fact_key)
            if prior is None:
                state[fact_key] = {
                    "truth": truth_value,
                    "predicate": predicate,
                    "source": "initial_state",
                    "action_index": None,
                }
                initial_assumptions.append(predicate)
                satisfaction = "initial_state"
            elif prior["truth"] != truth_value:
                errors.append(
                    f"operator[{action_index}].precondition[{predicate_index}] "
                    f"{predicate!r} conflicts with the current state established "
                    f"by {prior['source']}: {prior['predicate']!r}"
                )
                satisfaction = "conflict"
            elif prior["source"] == "initial_state":
                satisfaction = "persistent_initial_state"
            else:
                satisfaction = prior["source"]
            transition["preconditions"].append(
                {
                    "predicate": predicate,
                    "satisfied_by": satisfaction,
                }
            )

        effect_facts = {}
        for predicate_index, predicate in enumerate(definition.get("effect", [])):
            fact_key, truth_value = _action_chain_fact(predicate)
            if not fact_key:
                errors.append(
                    f"operator[{action_index}].effect[{predicate_index}] has no "
                    "usable state signature"
                )
                continue
            if fact_key in effect_facts and effect_facts[fact_key] != truth_value:
                errors.append(
                    f"operator[{action_index}] has contradictory effects for "
                    f"state {fact_key!r}"
                )
                continue
            effect_facts[fact_key] = truth_value
            state[fact_key] = {
                "truth": truth_value,
                "predicate": predicate,
                "source": f"operator[{action_index}].effect[{predicate_index}]",
                "action_index": action_index,
            }
            transition["effects"].append({"predicate": predicate})

        transitions.append(transition)

    for transition in transitions:
        linked = []
        for record in transition.get("preconditions", []):
            match = re.match(
                r"operator\[(?P<index>\d+)\]\.effect\[\d+\]$",
                record.get("satisfied_by", ""),
            )
            if match:
                linked.append(
                    {
                        "action_index": int(match.group("index")),
                        "reason": "matching state producer",
                        "satisfied": True,
                    }
                )
        transition["required_predecessor_links"] = linked

    if errors:
        raise ValueError(
            "Typed action-definition sequence is not chainable:\n- "
            + "\n- ".join(errors[:50])
        )

    return {
        "chainable": True,
        "action_count": len(operators),
        "initial_state_assumptions": initial_assumptions,
        "transitions": transitions,
    }


def audit_typed_action_definition_domain(
    data_dir,
    segmentation_version_name,
    operator_version_name,
    video_base_names,
):
    """Audit every selected video's action chain and persist one proof report."""
    segmentation_dir = os.path.join(data_dir, segmentation_version_name)
    operator_dir = os.path.join(data_dir, operator_version_name)
    video_reports = {}
    for video_base_name in sorted(video_base_names):
        segmentation_path = os.path.join(
            segmentation_dir, f"{video_base_name}.json"
        )
        operator_path = os.path.join(operator_dir, f"{video_base_name}.json")
        if not os.path.exists(segmentation_path) or not os.path.exists(operator_path):
            raise ValueError(
                f"Cannot audit {video_base_name}: missing semantic or operator JSON"
            )
        with open(segmentation_path) as file:
            semantic_segments = json.load(file)
        with open(operator_path) as file:
            operators = json.load(file)
        for index, (segment, operator) in enumerate(
            zip(semantic_segments, operators)
        ):
            try:
                validate_typed_action_definition_generation(
                    segment,
                    operator,
                )
            except ValueError as exc:
                raise ValueError(
                    f"Cannot audit {video_base_name}: operator[{index}] failed "
                    f"typed generation validation: {exc}"
                ) from exc
        video_reports[video_base_name] = validate_typed_action_definition_sequence(
            semantic_segments, operators
        )

    report = {
        "schema_version": 1,
        "all_videos_chainable": True,
        "video_count": len(video_reports),
        "videos": video_reports,
    }
    report_path = os.path.join(
        operator_dir, "action_definition_chainability_audit.json"
    )
    _write_json_atomically(report_path, report)
    print(
        "Typed action-definition chainability audit passed for "
        f"{len(video_reports)} video(s): {report_path}"
    )
    return report


_ACTION_SEQUENCE_SEMANTIC_AUDIT_VERSION = (
    "general-purpose-typed-action-sequence-audit-v2"
)


def _validate_action_sequence_semantic_audit_response(response, action_count):
    expected_fields = {"audited_indices", "reviews", "overall_verdict"}
    if not isinstance(response, dict) or set(response) != expected_fields:
        raise ValueError(
            "Action-sequence audit response must use exactly "
            f"{sorted(expected_fields)}"
        )
    indices = list(range(action_count))
    if response.get("audited_indices") != indices:
        raise ValueError("Action-sequence audit must cover every index in order")
    reviews = response.get("reviews")
    if not isinstance(reviews, list) or len(reviews) != action_count:
        raise ValueError("Action-sequence audit must return one review per index")
    for expected_index, review in enumerate(reviews):
        if not isinstance(review, dict) or set(review) != {
            "index",
            "verdict",
            "issues",
            "evidence",
        }:
            raise ValueError("Action-sequence audit review has invalid schema")
        if review.get("index") != expected_index:
            raise ValueError("Action-sequence audit review indices are out of order")
        verdict = review.get("verdict")
        if verdict not in {"pass", "needs_correction"}:
            raise ValueError("Action-sequence audit verdict is invalid")
        issues = review.get("issues")
        if not isinstance(issues, list) or any(
            not isinstance(issue, str) or not issue.strip() for issue in issues
        ):
            raise ValueError("Action-sequence audit issues must be strings")
        if verdict == "pass" and issues:
            raise ValueError("Passing action-sequence audit review has issues")
        if verdict == "needs_correction" and not issues:
            raise ValueError("Failed action-sequence audit review has no issue")
        if not isinstance(review.get("evidence"), str) or not review[
            "evidence"
        ].strip():
            raise ValueError("Action-sequence audit evidence must be non-empty")
    expected_overall = (
        "needs_correction"
        if any(review["verdict"] == "needs_correction" for review in reviews)
        else "pass"
    )
    if response.get("overall_verdict") != expected_overall:
        raise ValueError(
            "Action-sequence audit overall verdict disagrees with reviews"
        )
    return response


def _audit_typed_action_definition_sequence_with_model(
    temporal_segments,
    operators,
    *,
    object_vocabulary,
    domain_examples_str,
    writer_engine,
    reasoning_effort,
):
    validate_typed_action_definition_sequence(temporal_segments, operators)
    records = [
        {
            "index": index,
            "semantic_target": semantic,
            "generated_action_definition": operator,
        }
        for index, (semantic, operator) in enumerate(
            zip(temporal_segments, operators)
        )
    ]
    base_prompt = (
        zhuoran_prompt_general_purpose_typed_action_sequence_audit.format(
            object_vocabulary=json.dumps(object_vocabulary, indent=2),
            domain_examples=domain_examples_str,
            sequence_records=json.dumps(records, indent=2),
        )
    )
    validation_feedback = ""
    previous_output = None
    for _ in range(10):
        try:
            response = get_chat_completions(
                [
                    {
                        "role": "user",
                        "content": _with_validation_feedback(
                            base_prompt,
                            validation_feedback,
                            previous_output,
                        ),
                    }
                ],
                engine=writer_engine,
                reasoning_effort=reasoning_effort,
            )
            previous_output = parse_json(response[0])
            return _validate_action_sequence_semantic_audit_response(
                previous_output, len(operators)
            )
        except Exception as exc:
            validation_feedback = str(exc)
    raise RuntimeError(
        "Action-sequence semantic audit failed response validation after 10 "
        f"attempts: {validation_feedback}"
    )


def _generate_typed_action_definition_candidate(
    *,
    video_base_name,
    operator_index,
    temporal_segments,
    domain_examples_str,
    writer_engine,
    reasoning_effort,
    initial_feedback="",
    previous_output=None,
    chain_sequence=None,
):
    segment = temporal_segments[operator_index]
    context_actions = [
        temporal_segments[index]
        for index in range(len(temporal_segments))
        if index != operator_index
    ]
    task_prompt_str = json.dumps(
        {"target_action": segment, "context_actions": context_actions},
        indent=4,
    )
    base_prompt = (
        zhuoran_prompt_general_purpose_typed_bimanual_operator_generation.format(
            input=task_prompt_str,
            domain_examples=domain_examples_str,
        )
    )
    if chain_sequence is not None:
        base_prompt += (
            "\n\n### Current Video-Level Action-Definition Sequence\n"
            "Repair only the target operator. Preserve every correct field and "
            "make its planning semantics consistent with the complete sequence:\n"
            "```json\n"
            + json.dumps(
                [
                    {"action_index": index, "definition": definition}
                    for index, definition in enumerate(chain_sequence)
                ],
                indent=2,
            )
            + "\n```"
        )

    validation_feedback = initial_feedback
    for attempt in range(20):
        response_text = None
        try:
            response = get_chat_completions(
                [
                    {
                        "role": "user",
                        "content": _with_validation_feedback(
                            base_prompt,
                            validation_feedback,
                            previous_output,
                        ),
                    }
                ],
                engine=writer_engine,
                reasoning_effort=reasoning_effort,
            )
            response_text = response[0]
            candidate = parse_json(response_text)
            previous_output = candidate
            validate_typed_action_definition_generation(segment, candidate)
            candidate, removals = (
                remove_hand_related_predicates_from_typed_action_definition(
                    candidate
                )
            )
            validate_typed_action_definition_generation(segment, candidate)
            if removals:
                print(
                    f"[{video_base_name}] Removed {len(removals)} hand-related "
                    f"predicates from operator {operator_index}."
                )
            return candidate
        except Exception as exc:
            if previous_output is None:
                previous_output = response_text
            validation_feedback = str(exc)
            print(
                f"[{video_base_name}] Error generating operator {operator_index} "
                f"attempt {attempt + 1}: {exc}"
            )
    raise RuntimeError(
        f"Failed to generate operator {operator_index} for {video_base_name}"
    )


def audit_and_repair_typed_action_definition_sequences(
    *,
    data_dir,
    segmentation_version_name,
    operator_version_name,
    manual_contact_version_name="manual_contact_annotation",
    domain_examples_path=None,
    writer_engine="gpt-5.6-sol",
    reasoning_effort="medium",
    max_concurrency=4,
    max_repair_rounds=6,
):
    """Independently audit and self-correct every per-video action sequence.

    This gate is deliberately domain-model agnostic. It uses only the trusted
    semantic sequence, annotation-derived object names, and an explicitly
    supplied optional examples file. No canonical action or predicate catalog
    is accepted. Operator files are replaced only after the repaired sequence
    passes both deterministic validation and a fresh independent model audit.
    """
    import concurrent.futures

    data_dir = os.path.abspath(os.path.expanduser(data_dir))
    semantic_dir = os.path.join(data_dir, segmentation_version_name)
    operator_dir = os.path.join(data_dir, operator_version_name)
    report_dir = os.path.join(
        operator_dir, "action_definition_semantic_sequence_audit"
    )
    os.makedirs(report_dir, exist_ok=True)
    domain_examples, domain_examples_str, domain_examples_fingerprint = (
        _load_optional_domain_examples(domain_examples_path)
    )
    vocabulary_payload = build_temporal_segmentation_object_vocabulary(
        data_dir, manual_contact_version_name
    )
    vocabulary_payload = _extend_object_vocabulary_with_explicit_examples(
        vocabulary_payload, domain_examples
    )
    object_vocabulary = vocabulary_payload["canonical_object_names"]
    audit_identity = {
        "version": _ACTION_SEQUENCE_SEMANTIC_AUDIT_VERSION,
        "prompt_hash": _sha256_text(
            zhuoran_prompt_general_purpose_typed_action_sequence_audit
        ),
        "writer_engine": writer_engine,
        "reasoning_effort": reasoning_effort,
        "domain_examples_mode": (
            "explicit_user_file" if domain_examples_path else "none"
        ),
        "domain_examples_fingerprint": domain_examples_fingerprint,
        "object_vocabulary_sha256": _sha256_text(
            _stable_json_dumps(object_vocabulary)
        ),
    }
    video_names = sorted(
        filename[: -len(".json")]
        for filename in os.listdir(semantic_dir)
        if filename.endswith(".json")
        and (not TARGET_VIDEOS or filename[: -len(".json")] in TARGET_VIDEOS)
    )

    def _audit_one(video_base_name):
        semantic_path = os.path.join(semantic_dir, f"{video_base_name}.json")
        operator_path = os.path.join(operator_dir, f"{video_base_name}.json")
        report_path = os.path.join(report_dir, f"{video_base_name}.json")
        with open(semantic_path) as file:
            temporal_segments = json.load(file)
        with open(operator_path) as file:
            source_operators = json.load(file)
        validate_typed_action_definition_sequence(
            temporal_segments, source_operators
        )
        source_semantic_sha = _sha256_file(semantic_path)
        source_operator_sha = _sha256_file(operator_path)
        if os.path.exists(report_path):
            try:
                with open(report_path) as file:
                    existing_report = json.load(file)
                for key, value in audit_identity.items():
                    if existing_report.get(key) != value:
                        raise ValueError(f"stale {key}")
                if existing_report.get("semantic_sha256") != source_semantic_sha:
                    raise ValueError("stale semantic fingerprint")
                if existing_report.get("operator_sha256") != source_operator_sha:
                    raise ValueError("stale operator fingerprint")
                _validate_action_sequence_semantic_audit_response(
                    {
                        key: existing_report[key]
                        for key in (
                            "audited_indices",
                            "reviews",
                            "overall_verdict",
                        )
                    },
                    len(source_operators),
                )
                if existing_report.get("overall_verdict") != "pass":
                    raise ValueError("cached audit did not pass")
                return {
                    "operators": source_operators,
                    "report": existing_report,
                }
            except Exception as exc:
                print(f"[{video_base_name}] Semantic sequence audit is stale: {exc}")

        working_operators = copy.deepcopy(source_operators)
        repair_history = []
        for repair_round in range(max_repair_rounds + 1):
            audit = _audit_typed_action_definition_sequence_with_model(
                temporal_segments,
                working_operators,
                object_vocabulary=object_vocabulary,
                domain_examples_str=domain_examples_str,
                writer_engine=writer_engine,
                reasoning_effort=reasoning_effort,
            )
            if audit["overall_verdict"] == "pass":
                validate_typed_action_definition_sequence(
                    temporal_segments, working_operators
                )
                operator_sha256 = _sha256_text(
                    json.dumps(working_operators, indent=4)
                )
                report = {
                    **audit_identity,
                    "semantic_sha256": _sha256_file(semantic_path),
                    "operator_sha256": operator_sha256,
                    "repair_round_count": len(repair_history),
                    "repair_history": repair_history,
                    **audit,
                }
                return {
                    "operators": working_operators,
                    "report": report,
                }
            if repair_round == max_repair_rounds:
                break

            failing_reviews = [
                review
                for review in audit["reviews"]
                if review["verdict"] == "needs_correction"
            ]
            if not failing_reviews:
                raise RuntimeError(
                    f"{video_base_name} audit failed without repairable indices"
                )
            before_round = copy.deepcopy(working_operators)
            for review in failing_reviews:
                operator_index = review["index"]
                feedback = (
                    "An independent full-sequence planning-semantic audit found "
                    "the following concrete issues in this target definition. "
                    "Correct only genuine semantic errors, preserve all valid "
                    "typed metadata, and ensure every producer-consumer state is "
                    "represented by a consistent entity and predicate.\n- "
                    + "\n- ".join(review["issues"])
                    + "\nAudit evidence: "
                    + review["evidence"]
                )
                working_operators[operator_index] = (
                    _generate_typed_action_definition_candidate(
                        video_base_name=video_base_name,
                        operator_index=operator_index,
                        temporal_segments=temporal_segments,
                        domain_examples_str=domain_examples_str,
                        writer_engine=writer_engine,
                        reasoning_effort=reasoning_effort,
                        initial_feedback=feedback,
                        previous_output=working_operators[operator_index],
                        chain_sequence=working_operators,
                    )
                )
            validate_typed_action_definition_sequence(
                temporal_segments, working_operators
            )
            repair_history.append(
                {
                    "round": repair_round + 1,
                    "repaired_indices": [
                        review["index"] for review in failing_reviews
                    ],
                    "issues": {
                        str(review["index"]): review["issues"]
                        for review in failing_reviews
                    },
                    "changed": working_operators != before_round,
                }
            )

        raise RuntimeError(
            f"{video_base_name} did not pass semantic sequence audit after "
            f"{max_repair_rounds} repair rounds"
        )

    results = {}
    errors = []
    with concurrent.futures.ThreadPoolExecutor(
        max_workers=max_concurrency
    ) as executor:
        futures = {
            executor.submit(_audit_one, video_name): video_name
            for video_name in video_names
        }
        for future in concurrent.futures.as_completed(futures):
            video_name = futures[future]
            try:
                results[video_name] = future.result()
                print(
                    f"[{video_name}] Independent semantic sequence audit passed."
                )
            except Exception as exc:
                errors.append(f"[{video_name}] {exc}")
    if errors:
        raise RuntimeError(
            "Typed action semantic sequence audit/repair failed:\n"
            + "\n".join(errors)
        )

    reports = {
        video_name: results[video_name]["report"]
        for video_name in video_names
    }

    manifest = {
        **audit_identity,
        "video_count": len(video_names),
        "all_videos_pass": True,
        "videos": {
            video_name: {
                "overall_verdict": reports[video_name]["overall_verdict"],
                "semantic_sha256": reports[video_name]["semantic_sha256"],
                "operator_sha256": reports[video_name]["operator_sha256"],
                "repair_round_count": reports[video_name][
                    "repair_round_count"
                ],
                "report_sha256": _sha256_text(
                    json.dumps(reports[video_name], indent=4)
                ),
            }
            for video_name in video_names
        },
    }
    manifest_path = os.path.join(
        operator_dir, "action_definition_semantic_sequence_audit.json"
    )
    bundle_items = []
    for video_name in video_names:
        bundle_items.extend(
            [
                (
                    os.path.join(operator_dir, f"{video_name}.json"),
                    results[video_name]["operators"],
                ),
                (
                    os.path.join(report_dir, f"{video_name}.json"),
                    reports[video_name],
                ),
            ]
        )
    bundle_items.append((manifest_path, manifest))
    _write_json_bundle_atomically(
        bundle_items,
        manifest_path,
    )
    return manifest


def validate_low_level_contact_segmentation(
    segment_content,
    hand_object_contacts,
    object_object_contacts,
    task_domain_ontology=None,
):
    """Raise when generated contact primitives contradict manual contact evidence."""
    errors = []
    if not isinstance(segment_content, dict):
        raise ValueError("Low-level segmentation must be a JSON object")

    parsed_by_hand = {}
    canonical_object_names = set()
    forbidden_object_phrases = []
    if isinstance(task_domain_ontology, dict):
        canonical_object_names = set(
            task_domain_ontology.get("canonical_objects", [])
        )
        forbidden_object_phrases = task_domain_ontology.get(
            "forbidden_phrases", []
        )
    all_annotation_ends = [
        _parse_mmss(annotation["end"], "annotation.end")
        for annotation in hand_object_contacts + object_object_contacts
    ]
    annotation_horizon = max(all_annotation_ends, default=0)

    for hand in ("left", "right"):
        key = f"{hand}_hand"
        segments = segment_content.get(key)
        if not isinstance(segments, list) or not segments:
            errors.append(f"{key} must be a non-empty list covering the contact-free timeline")
            parsed_by_hand[hand] = []
            continue

        parsed_segments = []
        previous_start = None
        for index, segment in enumerate(segments):
            label = f"{key}[{index}]"
            if not isinstance(segment, dict):
                errors.append(f"{label} must be an object")
                continue
            if segment.get("hand") != hand:
                errors.append(f"{label}.hand must be {hand!r}")
            try:
                start = _parse_mmss(segment.get("start_time"), f"{label}.start_time")
                end = _parse_mmss(segment.get("end_time"), f"{label}.end_time")
                primitive_name, primitive_args = _parse_primitive_type(segment.get("primitive_type"))
            except ValueError as exc:
                errors.append(str(exc))
                continue

            boundary_event = primitive_name in {
                "make_contact",
                "break_contact",
                "make_contact_tool",
                "break_contact_tool",
            }
            if start > end or (start == end and not boundary_event):
                errors.append(f"{label} has invalid duration for {primitive_name}")
            if previous_start is not None and start < previous_start:
                errors.append(f"{label} is not ordered chronologically by start_time")
            previous_start = start

            expected_arg_count = 1 if primitive_name == "move_free" else 3 if primitive_name in _TOOL_CONTACT_PRIMITIVES else 2
            if len(primitive_args) != expected_arg_count:
                errors.append(
                    f"{label}.primitive_type expects {expected_arg_count} arguments, got {len(primitive_args)}"
                )
            elif primitive_args[0] != hand:
                errors.append(f"{label}.primitive_type attributes the primitive to {primitive_args[0]!r}")

            object_name = segment.get("object", "")
            target_object = segment.get("target_object", "")
            if primitive_name == "move_free":
                if object_name or target_object:
                    errors.append(
                        f"{label} move_free must have empty object and target_object"
                    )
            else:
                if canonical_object_names and object_name not in canonical_object_names:
                    errors.append(
                        f"{label}.object {object_name!r} is outside the closed "
                        "task-domain object vocabulary"
                    )
                if (
                    target_object
                    and canonical_object_names
                    and target_object not in canonical_object_names
                ):
                    errors.append(
                        f"{label}.target_object {target_object!r} is outside the "
                        "closed task-domain object vocabulary"
                    )
            if primitive_name not in _TOOL_CONTACT_PRIMITIVES and target_object:
                errors.append(
                    f"{label}.target_object must be empty for {primitive_name}"
                )
            if primitive_name != "move_free" and len(primitive_args) >= 2 and object_name != primitive_args[1]:
                errors.append(f"{label}.object does not match primitive_type")
            if primitive_name in _TOOL_CONTACT_PRIMITIVES and len(primitive_args) == 3:
                if target_object != primitive_args[2]:
                    errors.append(f"{label}.target_object does not match primitive_type")

            prose_values = []
            if isinstance(segment.get("summary"), str):
                prose_values.append((f"{label}.summary", segment["summary"]))
            detailed_description = segment.get("detailed_description")
            if isinstance(detailed_description, dict):
                prose_values.extend(
                    (f"{label}.detailed_description.{field}", value)
                    for field, value in detailed_description.items()
                    if isinstance(value, str)
                )
            for prose_label, prose_value in prose_values:
                for phrase in forbidden_object_phrases:
                    if re.search(
                        rf"(?<![a-z0-9]){re.escape(phrase)}(?![a-z0-9])",
                        prose_value,
                        flags=re.IGNORECASE,
                    ):
                        errors.append(
                            f"{prose_label} uses forbidden non-canonical object "
                            f"phrase {phrase!r}"
                        )

            parsed_segments.append(
                {
                    "index": index,
                    "start": start,
                    "end": end,
                    "primitive_name": primitive_name,
                    "object": object_name,
                    "target_object": target_object,
                }
            )

        if parsed_segments:
            if min(segment["start"] for segment in parsed_segments) != 0:
                errors.append(f"{key} must begin at 00:00 with contact or move_free")
            if max(segment["end"] for segment in parsed_segments) < annotation_horizon:
                errors.append(f"{key} ends before the final manual annotation")
        parsed_by_hand[hand] = parsed_segments

    parsed_hand_annotations = []
    for index, annotation in enumerate(hand_object_contacts):
        try:
            start = _parse_mmss(annotation.get("start"), f"hand annotation {index}.start")
            end = _parse_mmss(annotation.get("end"), f"hand annotation {index}.end")
        except ValueError as exc:
            errors.append(str(exc))
            continue
        hand = annotation.get("hand")
        objects = annotation.get("objects")
        if hand not in {"left", "right"} or not isinstance(objects, list) or not objects:
            errors.append(f"hand annotation {index} has invalid hand or objects")
            continue
        parsed_hand_annotations.append(
            {"index": index, "hand": hand, "objects": set(objects), "start": start, "end": end}
        )

    parsed_object_annotations = []
    for index, annotation in enumerate(object_object_contacts):
        try:
            start = _parse_mmss(annotation.get("start"), f"object annotation {index}.start")
            end = _parse_mmss(annotation.get("end"), f"object annotation {index}.end")
        except ValueError as exc:
            errors.append(str(exc))
            continue
        objects = annotation.get("objects")
        if not isinstance(objects, list) or len(objects) < 2:
            errors.append(f"object annotation {index} must contain at least two objects")
            continue
        parsed_object_annotations.append({"objects": set(objects), "start": start, "end": end})

    for hand, segments in parsed_by_hand.items():
        hand_annotations = [annotation for annotation in parsed_hand_annotations if annotation["hand"] == hand]
        for segment in segments:
            if segment["primitive_name"] == "move_free":
                for annotation in hand_annotations:
                    if _intervals_overlap(
                        segment["start"], segment["end"], annotation["start"], annotation["end"]
                    ):
                        errors.append(
                            f"{hand}_hand[{segment['index']}] move_free overlaps manual contact annotation "
                            f"{annotation['index']}"
                        )
                continue

            matching_hand_annotations = [
                annotation
                for annotation in hand_annotations
                if segment["object"] in annotation["objects"]
                and annotation["start"] <= segment["start"]
                and segment["end"] <= annotation["end"]
            ]
            if not matching_hand_annotations:
                errors.append(
                    f"{hand}_hand[{segment['index']}] contact has no containing manual hand-object annotation"
                )

            if segment["primitive_name"] in _TOOL_CONTACT_PRIMITIVES:
                matching_object_annotations = [
                    annotation
                    for annotation in parsed_object_annotations
                    if {segment["object"], segment["target_object"]} <= annotation["objects"]
                    and annotation["start"] <= segment["start"]
                    and segment["end"] <= annotation["end"]
                ]
                if not matching_object_annotations:
                    errors.append(
                        f"{hand}_hand[{segment['index']}] tool primitive has no containing tool-target annotation"
                    )

        for annotation in hand_annotations:
            relevant = sorted(
                [
                    segment
                    for segment in segments
                    if segment["primitive_name"] != "move_free"
                    and segment["object"] in annotation["objects"]
                    and annotation["start"] <= segment["start"]
                    and segment["end"] <= annotation["end"]
                ],
                key=lambda segment: (segment["start"], segment["end"]),
            )
            if not relevant:
                errors.append(f"manual hand-object annotation {annotation['index']} is not represented")
                continue
            if min(segment["start"] for segment in relevant) != annotation["start"] or max(
                segment["end"] for segment in relevant
            ) != annotation["end"]:
                errors.append(f"manual hand-object annotation {annotation['index']} envelope is shifted")
            covered = _merge_intervals(
                [
                    (segment["start"], segment["end"])
                    for segment in relevant
                    if segment["start"] < segment["end"]
                ]
            )
            if covered != [(annotation["start"], annotation["end"])]:
                errors.append(f"manual hand-object annotation {annotation['index']} is not tiled continuously")
            if not any(
                segment["primitive_name"] == "make_contact"
                and segment["start"] == annotation["start"]
                for segment in relevant
            ):
                errors.append(f"manual hand-object annotation {annotation['index']} must begin with make_contact")
            if not any(
                segment["primitive_name"] == "break_contact"
                and segment["end"] == annotation["end"]
                for segment in relevant
            ):
                errors.append(f"manual hand-object annotation {annotation['index']} must end with break_contact")

        contact_union = _merge_intervals(
            [(annotation["start"], annotation["end"]) for annotation in hand_annotations]
        )
        expected_free = _interval_complement(contact_union, annotation_horizon)
        free_segments = sorted(
            [
                (max(0, segment["start"]), min(annotation_horizon, segment["end"]))
                for segment in segments
                if segment["primitive_name"] == "move_free"
                and segment["start"] < annotation_horizon
                and segment["end"] > 0
            ]
        )
        for previous, current in zip(free_segments, free_segments[1:]):
            if current[0] < previous[1]:
                errors.append(f"{hand}_hand contains overlapping move_free segments")
                break
        actual_free = _merge_intervals(free_segments)
        if actual_free != expected_free:
            errors.append(
                f"{hand}_hand move_free coverage {actual_free} does not equal contact complement {expected_free}"
            )

    if errors:
        raise ValueError("Low-level annotation-alignment validation failed:\n- " + "\n- ".join(errors[:25]))


def complete_low_level_trailing_move_free(
    segment_content,
    hand_object_contacts,
    object_object_contacts,
):
    """Extend only the annotation-determined contact-free tail to the horizon."""
    if not isinstance(segment_content, dict):
        return segment_content

    annotation_ends = []
    for annotation in hand_object_contacts + object_object_contacts:
        try:
            annotation_ends.append(_parse_mmss(annotation.get("end"), "annotation.end"))
        except ValueError:
            continue
    if not annotation_ends:
        return segment_content
    annotation_horizon = max(annotation_ends)

    for hand in ("left", "right"):
        hand_key = f"{hand}_hand"
        hand_segments = segment_content.get(hand_key)
        if not isinstance(hand_segments, list) or not hand_segments:
            continue

        parsed = []
        for index, primitive in enumerate(hand_segments):
            if not isinstance(primitive, dict):
                continue
            try:
                parsed.append(
                    (
                        index,
                        _parse_mmss(primitive.get("start_time"), f"{hand_key}[{index}].start_time"),
                        _parse_mmss(primitive.get("end_time"), f"{hand_key}[{index}].end_time"),
                        _parse_primitive_type(primitive.get("primitive_type"))[0],
                    )
                )
            except ValueError:
                continue
        if not parsed:
            continue

        last_end = max(record[2] for record in parsed)
        if last_end >= annotation_horizon:
            continue
        terminal_records = [record for record in parsed if record[2] == last_end]
        terminal_move_free = next(
            (record for record in terminal_records if record[3] == "move_free"),
            None,
        )
        if terminal_move_free is not None:
            hand_segments[terminal_move_free[0]]["end_time"] = _seconds_to_mmss(
                annotation_horizon
            )
            continue

        hand_segments.append(
            {
                "hand": hand,
                "start_time": _seconds_to_mmss(last_end),
                "end_time": _seconds_to_mmss(annotation_horizon),
                "primitive_type": f"move_free({hand})",
                "object": "",
                "summary": f"{hand.capitalize()} hand moves freely after its final contact.",
                "detailed_description": {
                    "action_what": (
                        f"The {hand} hand remains free of object contact through the "
                        "manual-annotation horizon."
                    )
                },
            }
        )

    return segment_content


def complete_low_level_contact_boundary_events(segment_content, hand_object_contacts):
    """Add annotation-implied zero-duration hand-contact boundary events."""
    if not isinstance(segment_content, dict):
        return segment_content

    for annotation in hand_object_contacts:
        hand = annotation.get("hand")
        objects = annotation.get("objects")
        if hand not in {"left", "right"} or not isinstance(objects, list) or not objects:
            continue
        try:
            annotation_start = _parse_mmss(annotation.get("start"), "annotation.start")
            annotation_end = _parse_mmss(annotation.get("end"), "annotation.end")
        except ValueError:
            continue

        hand_segments = segment_content.get(f"{hand}_hand")
        if not isinstance(hand_segments, list):
            continue
        parsed_relevant = []
        for index, primitive in enumerate(hand_segments):
            if not isinstance(primitive, dict) or primitive.get("object") not in objects:
                continue
            try:
                start = _parse_mmss(primitive.get("start_time"), "primitive.start_time")
                end = _parse_mmss(primitive.get("end_time"), "primitive.end_time")
                primitive_name = _parse_primitive_type(primitive.get("primitive_type"))[0]
            except ValueError:
                continue
            if annotation_start <= start and end <= annotation_end:
                parsed_relevant.append((index, start, end, primitive_name, primitive))

        positive_interiors = [
            (start, end)
            for _, start, end, primitive_name, _ in parsed_relevant
            if start < end and primitive_name != "move_free"
        ]
        if _merge_intervals(positive_interiors) != [(annotation_start, annotation_end)]:
            continue

        object_name = next(
            (
                primitive.get("object")
                for _, _, _, primitive_name, primitive in parsed_relevant
                if primitive_name != "move_free" and primitive.get("object") in objects
            ),
            objects[0],
        )
        boundary_specs = (
            ("make_contact", annotation_start, "makes contact with"),
            ("break_contact", annotation_end, "breaks contact with"),
        )
        for primitive_name, timestamp, verb in boundary_specs:
            if any(
                existing_name == primitive_name
                and (
                    existing_start == timestamp
                    if primitive_name == "make_contact"
                    else existing_end == timestamp
                )
                for _, existing_start, existing_end, existing_name, _ in parsed_relevant
            ):
                continue
            hand_segments.append(
                {
                    "hand": hand,
                    "start_time": _seconds_to_mmss(timestamp),
                    "end_time": _seconds_to_mmss(timestamp),
                    "primitive_type": f"{primitive_name}({hand}, {object_name})",
                    "object": object_name,
                    "summary": f"{hand.capitalize()} hand {verb} {object_name}.",
                    "detailed_description": {
                        "action_what": (
                            f"The {hand} hand {verb} {object_name} at the "
                            "manual contact boundary."
                        )
                    },
                }
            )

    primitive_order = {
        "make_contact": 0,
        "make_contact_tool": 1,
        "move_object": 2,
        "move_object_tool": 3,
        "break_contact_tool": 4,
        "break_contact": 5,
        "move_free": 6,
    }
    for hand in ("left", "right"):
        hand_segments = segment_content.get(f"{hand}_hand")
        if not isinstance(hand_segments, list):
            continue

        def _sort_key(primitive):
            try:
                start = _parse_mmss(primitive.get("start_time"), "primitive.start_time")
                end = _parse_mmss(primitive.get("end_time"), "primitive.end_time")
                primitive_name = _parse_primitive_type(primitive.get("primitive_type"))[0]
            except (AttributeError, ValueError):
                return (float("inf"), float("inf"), 99)
            return (start, end, primitive_order.get(primitive_name, 50))

        hand_segments.sort(key=_sort_key)

    return segment_content


def complete_low_level_coincident_manual_contacts(
    segment_content,
    hand_object_contacts,
):
    """Restore annotation-proven co-contacts with identical hand/time envelopes.

    A hand can hold two annotated parts of an assembly at once. Models
    occasionally emit only one of two manual contact tracks
    that have the exact same hand, start, and end. In that narrow case, the
    missing track is determined entirely by the annotation rather than inferred
    from the video, so add its contact-preserving interior. Boundary events are
    added by ``complete_low_level_contact_boundary_events`` afterwards.
    """
    if not isinstance(segment_content, dict):
        return segment_content

    parsed_annotations = []
    for index, annotation in enumerate(hand_object_contacts):
        hand = annotation.get("hand")
        objects = annotation.get("objects")
        if hand not in {"left", "right"} or not isinstance(objects, list) or not objects:
            continue
        try:
            start = _parse_mmss(annotation.get("start"), "annotation.start")
            end = _parse_mmss(annotation.get("end"), "annotation.end")
        except ValueError:
            continue
        if start >= end:
            continue
        parsed_annotations.append(
            {
                "index": index,
                "hand": hand,
                "objects": objects,
                "start": start,
                "end": end,
            }
        )

    def _represented(annotation):
        intervals = []
        for primitive in segment_content.get(f"{annotation['hand']}_hand", []):
            if not isinstance(primitive, dict):
                continue
            if primitive.get("object") not in annotation["objects"]:
                continue
            try:
                primitive_name, _ = _parse_primitive_type(
                    primitive.get("primitive_type")
                )
                start = _parse_mmss(primitive.get("start_time"), "primitive.start_time")
                end = _parse_mmss(primitive.get("end_time"), "primitive.end_time")
            except ValueError:
                continue
            if (
                primitive_name != "move_free"
                and annotation["start"] <= start < end <= annotation["end"]
            ):
                intervals.append((start, end))
        return _merge_intervals(intervals) == [
            (annotation["start"], annotation["end"])
        ]

    for annotation in parsed_annotations:
        if _represented(annotation):
            continue
        has_represented_coincident_track = any(
            sibling is not annotation
            and sibling["hand"] == annotation["hand"]
            and sibling["start"] == annotation["start"]
            and sibling["end"] == annotation["end"]
            and _represented(sibling)
            for sibling in parsed_annotations
        )
        if not has_represented_coincident_track:
            continue

        hand = annotation["hand"]
        object_name = annotation["objects"][0]
        segment_content.setdefault(f"{hand}_hand", []).append(
            {
                "hand": hand,
                "start_time": _seconds_to_mmss(annotation["start"]),
                "end_time": _seconds_to_mmss(annotation["end"]),
                "primitive_type": f"move_object({hand}, {object_name})",
                "object": object_name,
                "summary": (
                    f"{hand.capitalize()} hand maintains the annotation-confirmed "
                    f"co-contact with {object_name}."
                ),
                "detailed_description": {
                    "action_what": (
                        f"The {hand} hand remains in contact with {object_name} for "
                        "the complete manual co-contact envelope."
                    )
                },
            }
        )

    return segment_content


def build_unimanual_contact_episodes(segment_content, object_object_contacts=None):
    """Compile per-hand contact components separated by positive hand-free gaps."""
    episodes_by_hand = {"left_hand": [], "right_hand": []}
    if not isinstance(segment_content, dict):
        return episodes_by_hand

    parsed_object_relations = []
    for annotation in object_object_contacts or []:
        try:
            relation_start = _parse_mmss(annotation.get("start"), "object relation.start")
            relation_end = _parse_mmss(annotation.get("end"), "object relation.end")
        except ValueError:
            continue
        objects = annotation.get("objects")
        if isinstance(objects, list) and len(objects) >= 2:
            parsed_object_relations.append(
                {
                    "start": relation_start,
                    "end": relation_end,
                    "objects": objects,
                }
            )

    for hand in ("left", "right"):
        hand_key = f"{hand}_hand"
        records = []
        for index, segment in enumerate(segment_content.get(hand_key, [])):
            if not isinstance(segment, dict):
                continue
            try:
                start = _parse_mmss(segment.get("start_time"), f"{hand_key}[{index}].start_time")
                end = _parse_mmss(segment.get("end_time"), f"{hand_key}[{index}].end_time")
                primitive_name, _ = _parse_primitive_type(segment.get("primitive_type"))
            except ValueError:
                continue
            records.append(
                {
                    "index": index,
                    "start": start,
                    "end": end,
                    "primitive_name": primitive_name,
                    "primitive_type": segment["primitive_type"],
                    "object": segment.get("object", ""),
                    "target_object": segment.get("target_object", ""),
                }
            )

        contact_components = _merge_intervals(
            [
                (record["start"], record["end"])
                for record in records
                if record["primitive_name"] != "move_free" and record["start"] < record["end"]
            ]
        )
        free_records = [record for record in records if record["primitive_name"] == "move_free"]

        for episode_index, (core_start, core_end) in enumerate(contact_components, start=1):
            contact_records = sorted(
                [
                    record
                    for record in records
                    if record["primitive_name"] != "move_free"
                    and core_start <= record["start"]
                    and record["end"] <= core_end
                ],
                key=lambda record: (record["start"], record["end"], record["index"]),
            )
            leading_free = [
                record for record in free_records if record["end"] == core_start and record["start"] < record["end"]
            ]
            trailing_free = [
                record for record in free_records if record["start"] == core_end and record["start"] < record["end"]
            ]
            contact_objects = sorted(
                {
                    object_name
                    for record in contact_records
                    for object_name in (record["object"], record["target_object"])
                    if object_name
                }
            )
            direct_relations = [
                relation
                for relation in parsed_object_relations
                if set(contact_objects) & set(relation["objects"])
                and (
                    _intervals_overlap(core_start, core_end, relation["start"], relation["end"])
                    or core_start <= relation["start"] <= core_end
                    or core_start <= relation["end"] <= core_end
                )
            ]
            transition_bridge_objects = {
                object_name
                for relation in direct_relations
                if core_start <= relation["start"] <= core_end
                or core_start <= relation["end"] <= core_end
                for object_name in relation["objects"]
                if object_name not in contact_objects
            }
            transition_relations = [
                relation
                for relation in parsed_object_relations
                if relation not in direct_relations
                and transition_bridge_objects & set(relation["objects"])
                and _intervals_overlap(core_start, core_end, relation["start"], relation["end"])
                and (
                    core_start <= relation["start"] <= core_end
                    or core_start <= relation["end"] <= core_end
                )
            ]
            related_object_relations = [
                {
                    "relation_kind": "direct" if relation in direct_relations else "transition_linked",
                    "start_time": _seconds_to_mmss(relation["start"]),
                    "end_time": _seconds_to_mmss(relation["end"]),
                    "objects": relation["objects"],
                }
                for relation in direct_relations + transition_relations
            ]
            relation_transitions = []
            seen_relation_transitions = set()
            contacted_objects_casefold = {
                object_name.casefold() for object_name in contact_objects
            }
            candidate_relations = direct_relations + transition_relations
            for source_relation in candidate_relations:
                if not core_start <= source_relation["end"] <= core_end:
                    continue
                for destination_relation in candidate_relations:
                    if source_relation is destination_relation:
                        continue
                    if not core_start <= destination_relation["start"] <= core_end:
                        continue
                    shared_objects = set(source_relation["objects"]) & set(
                        destination_relation["objects"]
                    )
                    for transferred_object in shared_objects:
                        source_objects = [
                            obj for obj in source_relation["objects"] if obj != transferred_object
                        ]
                        destination_objects = [
                            obj for obj in destination_relation["objects"] if obj != transferred_object
                        ]
                        if not source_objects or not destination_objects:
                            continue
                        source_object = source_objects[0]
                        destination_object = destination_objects[0]
                        if source_object == destination_object:
                            continue
                        transferred_is_contacted = (
                            transferred_object.casefold()
                            in contacted_objects_casefold
                        )
                        source_is_contacted = (
                            source_object.casefold() in contacted_objects_casefold
                        )
                        if not transferred_is_contacted and not source_is_contacted:
                            continue
                        if source_relation["start"] > destination_relation["start"]:
                            continue
                        transition_key = (
                            transferred_object,
                            source_object,
                            destination_object,
                            source_relation["end"],
                            destination_relation["start"],
                        )
                        if transition_key in seen_relation_transitions:
                            continue
                        seen_relation_transitions.add(transition_key)
                        relation_transitions.append(
                            {
                                "transferred_object": transferred_object,
                                "source_object": source_object,
                                "destination_object": destination_object,
                                "source_relation_end": _seconds_to_mmss(source_relation["end"]),
                                "destination_relation_start": _seconds_to_mmss(
                                    destination_relation["start"]
                                ),
                                "relations_overlap_in_time": _intervals_overlap(
                                    source_relation["start"],
                                    source_relation["end"],
                                    destination_relation["start"],
                                    destination_relation["end"],
                                ),
                                "transferred_object_directly_contacted": (
                                    transferred_is_contacted
                                ),
                                "source_object_directly_contacted": (
                                    source_is_contacted
                                ),
                            }
                        )
            episodes_by_hand[hand_key].append(
                {
                    "episode_id": f"{hand}_episode_{episode_index}",
                    "hand": hand,
                    "contact_core_start": _seconds_to_mmss(core_start),
                    "contact_core_end": _seconds_to_mmss(core_end),
                    "contact_primitives": [record["primitive_type"] for record in contact_records],
                    "contact_objects": contact_objects,
                    "related_object_relations": related_object_relations,
                    "relation_transition_candidates": relation_transitions,
                    "leading_move_free_bounds": [
                        {
                            "start_time": _seconds_to_mmss(record["start"]),
                            "end_time": _seconds_to_mmss(record["end"]),
                        }
                        for record in leading_free
                    ],
                    "trailing_move_free_bounds": [
                        {
                            "start_time": _seconds_to_mmss(record["start"]),
                            "end_time": _seconds_to_mmss(record["end"]),
                        }
                        for record in trailing_free
                    ],
                }
            )

    return episodes_by_hand


def canonicalize_high_level_contact_primitives(
    semantic_segments,
    low_level_segments,
    object_object_contacts=None,
):
    """Attach each semantic candidate to one deterministic contact episode.

    The model decides semantic grouping and bimanual type. Python copies the
    immutable primitive sequence and, when candidate/episode counts agree,
    canonicalizes only the hand-free boundary points. This removes arbitrary
    overlap caused by two adjacent actions selecting different points inside the
    same free interval while preserving any already-valid independent boundary.
    """

    canonicalized = copy.deepcopy(semantic_segments)
    if not isinstance(canonicalized, list) or not isinstance(low_level_segments, dict):
        return canonicalized

    episodes_by_hand = build_unimanual_contact_episodes(
        low_level_segments,
        object_object_contacts,
    )

    def _candidate_records():
        records_by_hand = {"left": [], "right": []}
        for action_index, action in enumerate(canonicalized):
            if not isinstance(action, dict):
                continue
            hands = action.get("hands")
            if hands in {"left", "right"}:
                records_by_hand[hands].append(
                    {
                        "action_index": action_index,
                        "action": action,
                        "candidate": action,
                        "hand": hands,
                    }
                )
            elif hands == "both" and isinstance(
                action.get("unimanual_actions"), dict
            ):
                for hand in ("left", "right"):
                    candidate = action["unimanual_actions"].get(f"{hand}_hand")
                    if isinstance(candidate, dict):
                        records_by_hand[hand].append(
                            {
                                "action_index": action_index,
                                "action": action,
                                "candidate": candidate,
                                "hand": hand,
                            }
                        )
        return records_by_hand

    def _copy_uniquely_contained_candidate(candidate, hand):
        if not isinstance(candidate, dict):
            return None
        try:
            candidate_start = _parse_mmss(
                candidate.get("start_time"),
                f"{hand} candidate.start_time",
            )
            candidate_end = _parse_mmss(
                candidate.get("end_time"),
                f"{hand} candidate.end_time",
            )
        except ValueError:
            return None
        contained = []
        for episode in episodes_by_hand.get(f"{hand}_hand", []):
            core_start = _parse_mmss(
                episode["contact_core_start"],
                f"{episode['episode_id']}.contact_core_start",
            )
            core_end = _parse_mmss(
                episode["contact_core_end"],
                f"{episode['episode_id']}.contact_core_end",
            )
            if candidate_start <= core_start and core_end <= candidate_end:
                contained.append(episode)
        if len(contained) != 1:
            return None
        primitives = [
            f"move_free({hand})",
            *contained[0]["contact_primitives"],
            f"move_free({hand})",
        ]
        candidate["contact_primitives"] = primitives
        return primitives

    records_by_hand = _candidate_records()
    mapped_records = []
    complete_mapping = True
    for hand in ("left", "right"):
        records = records_by_hand[hand]
        episodes = episodes_by_hand.get(f"{hand}_hand", [])
        if len(records) != len(episodes):
            complete_mapping = False
            for record in records:
                primitives = _copy_uniquely_contained_candidate(
                    record["candidate"], hand
                )
                if primitives is not None:
                    action = record["action"]
                    if action.get("hands") == hand:
                        action["contact_primitives"] = {
                            f"{hand}_hand": primitives
                        }
                    elif isinstance(action.get("contact_primitives"), dict):
                        action["contact_primitives"][f"{hand}_hand"] = primitives
            continue
        for record, episode in zip(records, episodes):
            record["episode"] = episode
            record["core_start"] = _parse_mmss(
                episode["contact_core_start"],
                f"{episode['episode_id']}.contact_core_start",
            )
            record["core_end"] = _parse_mmss(
                episode["contact_core_end"],
                f"{episode['episode_id']}.contact_core_end",
            )
            mapped_records.append(record)

    # When every model candidate has a one-to-one chronological episode match,
    # attach the immutable contact structure immediately. This per-hand repair
    # is intentionally independent of the later cross-hand grouping audit: an
    # incorrect bimanual grouping should be rejected as a semantic error, but it
    # must not leave otherwise mappable candidates with copied or incomplete
    # primitive sequences.
    if complete_mapping:
        local_plans_by_hand = {"left": [], "right": []}
        for record in mapped_records:
            candidate = record["candidate"]
            episode = record["episode"]
            hand = record["hand"]
            core_start = record["core_start"]
            core_end = record["core_end"]
            leading_bounds = [
                (
                    _parse_mmss(bounds["start_time"], "leading.start_time"),
                    _parse_mmss(bounds["end_time"], "leading.end_time"),
                )
                for bounds in episode["leading_move_free_bounds"]
                if _parse_mmss(bounds["end_time"], "leading.end_time")
                == core_start
            ]
            trailing_bounds = [
                (
                    _parse_mmss(bounds["start_time"], "trailing.start_time"),
                    _parse_mmss(bounds["end_time"], "trailing.end_time"),
                )
                for bounds in episode["trailing_move_free_bounds"]
                if _parse_mmss(bounds["start_time"], "trailing.start_time")
                == core_end
            ]
            if not leading_bounds or not trailing_bounds:
                complete_mapping = False
                break
            leading_start = min(bounds[0] for bounds in leading_bounds)
            trailing_end = max(bounds[1] for bounds in trailing_bounds)
            if not (leading_start < core_start < core_end < trailing_end):
                complete_mapping = False
                break
            try:
                original_start = _parse_mmss(
                    candidate.get("start_time"), "candidate.start_time"
                )
                original_end = _parse_mmss(
                    candidate.get("end_time"), "candidate.end_time"
                )
            except ValueError:
                original_start = original_end = None
            local_plans_by_hand[hand].append(
                {
                    "record": record,
                    "start": (
                        original_start
                        if original_start is not None
                        and leading_start <= original_start < core_start
                        else (leading_start + core_start) / 2
                    ),
                    "end": (
                        original_end
                        if original_end is not None
                        and core_end < original_end <= trailing_end
                        else (core_end + trailing_end) / 2
                    ),
                    "leading_start": leading_start,
                    "trailing_end": trailing_end,
                    "core_start": core_start,
                    "core_end": core_end,
                }
            )

        if complete_mapping:
            for hand, plans in local_plans_by_hand.items():
                plans.sort(key=lambda plan: plan["core_start"])
                for previous, current in zip(plans, plans[1:]):
                    if previous["end"] <= current["start"]:
                        continue
                    lower = max(
                        previous["core_end"], current["leading_start"]
                    )
                    upper = min(
                        current["core_start"], previous["trailing_end"]
                    )
                    if not lower < upper:
                        complete_mapping = False
                        break
                    boundary = (lower + upper) / 2
                    previous["end"] = boundary
                    current["start"] = boundary
                if not complete_mapping:
                    break

        if complete_mapping:
            for plans in local_plans_by_hand.values():
                for plan in plans:
                    record = plan["record"]
                    candidate = record["candidate"]
                    hand = record["hand"]
                    primitives = [
                        f"move_free({hand})",
                        *record["episode"]["contact_primitives"],
                        f"move_free({hand})",
                    ]
                    candidate["start_time"] = _seconds_to_mmss(plan["start"])
                    candidate["end_time"] = _seconds_to_mmss(plan["end"])
                    candidate["contact_primitives"] = primitives
                    action = record["action"]
                    if action.get("hands") == hand:
                        action["contact_primitives"] = {
                            f"{hand}_hand": primitives
                        }
                    else:
                        if not isinstance(action.get("contact_primitives"), dict):
                            action["contact_primitives"] = {}
                        action["contact_primitives"][f"{hand}_hand"] = primitives

            action_records = {}
            for record in mapped_records:
                action_records.setdefault(record["action_index"], []).append(
                    record
                )
            for action_index, records in action_records.items():
                action = canonicalized[action_index]
                if action.get("hands") != "both":
                    continue
                action["start_time"] = _seconds_to_mmss(
                    min(
                        _parse_mmss(
                            record["candidate"]["start_time"],
                            "nested.start_time",
                        )
                        for record in records
                    )
                )
                action["end_time"] = _seconds_to_mmss(
                    max(
                        _parse_mmss(
                            record["candidate"]["end_time"],
                            "nested.end_time",
                        )
                        for record in records
                    )
                )

    if not complete_mapping:
        for hand, records in records_by_hand.items():
            for record in records:
                primitives = _copy_uniquely_contained_candidate(
                    record["candidate"], hand
                )
                if primitives is None:
                    continue
                action = record["action"]
                if action.get("hands") == hand:
                    action["contact_primitives"] = {
                        f"{hand}_hand": primitives
                    }
                elif isinstance(action.get("contact_primitives"), dict):
                    action["contact_primitives"][f"{hand}_hand"] = primitives
        return canonicalized

    action_cores = {}
    canonical_plans = []
    if complete_mapping:
        for record in mapped_records:
            action_cores.setdefault(record["action_index"], []).append(record)
        complete_mapping = len(action_cores) == len(canonicalized)

    partition_bounds = {}
    if complete_mapping:
        ordered_actions = sorted(
            action_cores,
            key=lambda action_index: min(
                record["core_start"] for record in action_cores[action_index]
            ),
        )
        core_envelopes = {
            action_index: (
                min(record["core_start"] for record in action_cores[action_index]),
                max(record["core_end"] for record in action_cores[action_index]),
            )
            for action_index in ordered_actions
        }
        for previous_index, current_index in zip(
            ordered_actions, ordered_actions[1:]
        ):
            previous_end = core_envelopes[previous_index][1]
            current_start = core_envelopes[current_index][0]
            if previous_end >= current_start:
                # Preserve the model's grouping decision for the semantic
                # validator to diagnose. A later invalid core-overlap pair must
                # not prevent safe free-margin projection for unrelated
                # adjacent pairs elsewhere in the timeline.
                continue
            boundary = (previous_end + current_start) / 2
            partition_bounds.setdefault(previous_index, {})["next"] = boundary
            partition_bounds.setdefault(current_index, {})["previous"] = boundary

    if complete_mapping:
        for record in mapped_records:
            candidate = record["candidate"]
            episode = record["episode"]
            hand = record["hand"]
            core_start = record["core_start"]
            core_end = record["core_end"]
            leading_bounds = [
                (
                    _parse_mmss(bounds["start_time"], "leading.start_time"),
                    _parse_mmss(bounds["end_time"], "leading.end_time"),
                )
                for bounds in episode["leading_move_free_bounds"]
                if _parse_mmss(bounds["end_time"], "leading.end_time")
                == core_start
            ]
            trailing_bounds = [
                (
                    _parse_mmss(bounds["start_time"], "trailing.start_time"),
                    _parse_mmss(bounds["end_time"], "trailing.end_time"),
                )
                for bounds in episode["trailing_move_free_bounds"]
                if _parse_mmss(bounds["start_time"], "trailing.start_time")
                == core_end
            ]
            if not leading_bounds or not trailing_bounds:
                complete_mapping = False
                break
            leading_start = max(
                leading_bounds[0][0],
                partition_bounds.get(record["action_index"], {}).get(
                    "previous", leading_bounds[0][0]
                ),
            )
            trailing_end = min(
                trailing_bounds[0][1],
                partition_bounds.get(record["action_index"], {}).get(
                    "next", trailing_bounds[0][1]
                ),
            )
            if not (leading_start < core_start < core_end < trailing_end):
                complete_mapping = False
                break
            try:
                original_start = _parse_mmss(
                    candidate.get("start_time"), "candidate.start_time"
                )
                original_end = _parse_mmss(
                    candidate.get("end_time"), "candidate.end_time"
                )
            except ValueError:
                original_start = original_end = None
            canonical_start = (
                original_start
                if original_start is not None
                and leading_start <= original_start < core_start
                else (leading_start + core_start) / 2
            )
            canonical_end = (
                original_end
                if original_end is not None
                and core_end < original_end <= trailing_end
                else (core_end + trailing_end) / 2
            )
            primitives = [
                f"move_free({hand})",
                *episode["contact_primitives"],
                f"move_free({hand})",
            ]
            canonical_plans.append(
                (record, canonical_start, canonical_end, primitives)
            )

    if complete_mapping:
        for record, canonical_start, canonical_end, primitives in canonical_plans:
            candidate = record["candidate"]
            hand = record["hand"]
            candidate["start_time"] = _seconds_to_mmss(canonical_start)
            candidate["end_time"] = _seconds_to_mmss(canonical_end)
            candidate["contact_primitives"] = primitives
            action = record["action"]
            if action.get("hands") == hand:
                action["contact_primitives"] = {f"{hand}_hand": primitives}
            elif isinstance(action.get("contact_primitives"), dict):
                action["contact_primitives"][f"{hand}_hand"] = primitives

    if complete_mapping:
        for action_index, records in action_cores.items():
            action = canonicalized[action_index]
            if action.get("hands") == "both":
                action["start_time"] = _seconds_to_mmss(
                    min(
                        _parse_mmss(
                            record["candidate"]["start_time"],
                            "nested.start_time",
                        )
                        for record in records
                    )
                )
                action["end_time"] = _seconds_to_mmss(
                    max(
                        _parse_mmss(
                            record["candidate"]["end_time"],
                            "nested.end_time",
                        )
                        for record in records
                    )
                )
        canonicalized.sort(
            key=lambda action: _parse_mmss(
                action.get("start_time"), "semantic.start_time"
            )
        )

    return canonicalized


def _validate_complete_hand_free_sequence(primitives, hand, label, errors):
    if not isinstance(primitives, list) or not primitives:
        errors.append(f"{label} must contain a non-empty primitive sequence")
        return
    if primitives[0] != f"move_free({hand})" or primitives[-1] != f"move_free({hand})":
        errors.append(f"{label} must begin and end with move_free({hand})")
    internal_move_free = [
        index
        for index, primitive in enumerate(primitives[1:-1], start=1)
        if primitive.startswith("move_free(")
    ]
    if internal_move_free:
        errors.append(
            f"{label} contains internal move_free({hand}) at indices {internal_move_free}; "
            "each unimanual candidate must contain exactly one continuous contact episode"
        )
    if not any(not primitive.startswith("move_free(") for primitive in primitives):
        errors.append(f"{label} contains no contact primitive")


def _validate_semantic_detailed_analysis(value, label, errors):
    expected_fields = {"description", "signal", "context"}
    if not isinstance(value, dict):
        errors.append(f"{label} must be an object")
        return
    if set(value) != expected_fields:
        errors.append(
            f"{label} fields mismatch: "
            f"missing={sorted(expected_fields - set(value))}, "
            f"extra={sorted(set(value) - expected_fields)}"
        )
    for field in sorted(expected_fields):
        field_value = value.get(field)
        if not isinstance(field_value, str) or not field_value.strip():
            errors.append(f"{label}.{field} must be a non-empty string")


def _text_mentions_object(text, object_name):
    normalized_text = re.sub(r"[_-]+", " ", str(text).lower())
    normalized_object = re.sub(r"[_-]+", " ", str(object_name).lower()).strip()
    if not normalized_object:
        return False
    if normalized_object in normalized_text:
        return True

    object_tokens = set(re.findall(r"[a-z0-9]+", normalized_object))
    text_tokens = set(re.findall(r"[a-z0-9]+", normalized_text))
    ignored_tokens = {"the", "a", "an", "of", "and", "object"}
    meaningful_tokens = {
        token for token in object_tokens if token not in ignored_tokens and len(token) >= 4
    }
    return bool(meaningful_tokens) and meaningful_tokens <= text_tokens


def _openable_state_transition(summary):
    """Return a coarse openable-object transition encoded by an action summary."""
    text = re.sub(r"[_-]+", " ", str(summary).casefold())
    # Match an action-clause verb, rather than an object-state adjective such as
    # "closed enclosure". The target noun phrase is recovered from the
    # supplied summary instead of a task-domain object allowlist.
    clause_prefix = r"(?:^|(?:\band\b|\bthen\b|[,;])\s*)"
    match = re.search(
        clause_prefix
        + r"(?P<verb>opens?|closes?)\s+and\s+"
        + r"(?:holds?|keeps?|secures?)\s+(?:the\s+)?"
        + r"(?P<target>.+?)\s+(?:open|closed)"
        + r"(?=\s+(?:and|then|while|to|from|with|using|by|for|before|after)\b|"
        + r"[,.;]|$)",
        text,
    )
    if match is None:
        match = re.search(
            clause_prefix
            + r"(?P<verb>opens?|closes?)\s+(?:the\s+)?"
            + r"(?P<target>.+?)"
            + r"(?=\s+(?:and|then|while|to|from|with|using|by|for|before|after)\b|"
            + r"[,.;]|$)",
            text,
        )
    if match is None:
        return None
    target = re.sub(r"\s+", " ", match.group("target")).strip(" ,.;:")
    if not target:
        return None
    return target, "open" if match.group("verb").startswith("open") else "closed"


def _validate_openable_state_transition_sequence(semantic_segments, errors):
    """Reject repeated same-direction transitions without an inverse transition."""
    known_states = {}
    for index, action in enumerate(semantic_segments):
        if not isinstance(action, dict):
            continue
        transition = _openable_state_transition(action.get("summary", ""))
        if transition is None:
            continue
        target, resulting_state = transition
        previous_state = known_states.get(target)
        if previous_state == resulting_state:
            verb = "opens" if resulting_state == "open" else "closes"
            inverse = "close" if resulting_state == "open" else "open"
            errors.append(
                f"semantic[{index}] {verb} {target} even though the preceding top-level "
                f"timeline already establishes it as {resulting_state} and contains no "
                f"intervening {inverse} transition; compare the visible state immediately "
                "before contact and after release, then correct the direction verb"
            )
        known_states[target] = resulting_state


def _bimanual_rationale_evidence(value):
    """Extract general serialization/dependency evidence from free-form prose."""
    rationale = re.sub(r"\s+", " ", str(value).strip().casefold())
    serialization_failure = bool(
        re.search(
            r"\b(?:cannot|can't|could not|would fail|fails|unsafe|"
            r"not sequentially decomposable|cannot be serialized|"
            r"does not reproduce|would change the outcome)\b",
            rationale,
        )
        or re.search(
            r"\b(?:sequential(?:ly)?|serial(?:ly|iz(?:e|ed|ation))?|"
            r"in sequence)\b[^.]{0,120}\b(?:impossible|infeasible|"
            r"unsafe|fail(?:s|ed)?|cannot|can't|does not work)\b",
            rationale,
        )
    )
    serialization_success = bool(
        re.search(
            r"\b(?:can|could|may)\b[^.]{0,120}\b(?:sequential|"
            r"sequentially|serially|serializ|in sequence|"
            r"one after (?:the )?other|one after another)\b",
            rationale,
        )
        or re.search(
            r"\b(?:sequential|sequentially|serially|serializ|in sequence|"
            r"one after (?:the )?other|one after another)"
            r"\b[^.]{0,120}\b(?:same|equivalent|unchanged)\b",
            rationale,
        )
    )
    simultaneous_dependency = bool(
        re.search(
            r"\b(?:simultaneous|simultaneously|concurrent|concurrently|"
            r"stabili[sz](?:e|es|ed|ing|ation)?|support|alignment|"
            r"counter[- ]?force|tension|load sharing|depends on|"
            r"requires both hands|two-sided)\b",
            rationale,
        )
    )
    return {
        "serialization_failure": serialization_failure,
        "serialization_success": serialization_success,
        "simultaneous_dependency": simultaneous_dependency,
    }


_SEMANTIC_TRANSFER_CLAUSE_RE = re.compile(
    r"(?:^|\b(?:and|then)\b|,\s*(?:and\s+)?then\b)\s*"
    r"(?:the\s+)?(?:left\s+hand\s+|right\s+hand\s+)?"
    r"(?:move(?:s|d|ing)?|plac(?:e|es|ed|ing)|put(?:s|ting)?|"
    r"stor(?:e|es|ed|ing)|throw(?:s|n|ing)?|discard(?:s|ed|ing)?|"
    r"dispos(?:e|es|ed|ing)|pour(?:s|ed|ing)?|dump(?:s|ed|ing)?|"
    r"empt(?:y|ies|ied|ying)|load(?:s|ed|ing)?|insert(?:s|ed|ing)?)\b",
    flags=re.IGNORECASE,
)

_SEMANTIC_MATERIAL_APPLICATION_CLAUSE_RE = re.compile(
    r"(?:^|\b(?:and|then)\b|,\s*(?:and\s+)?then\b)\s*"
    r"(?:the\s+)?(?:left\s+hand\s+|right\s+hand\s+)?"
    r"(?:add(?:s|ed|ing)?|appl(?:y|ies|ied|ying)|"
    r"dispens(?:e|es|ed|ing)|squeez(?:e|es|ed|ing)|"
    r"spray(?:s|ed|ing)?|spread(?:s|ing)?)\b",
    flags=re.IGNORECASE,
)
_SEMANTIC_CONTAINER_AS_TRANSFERRED_MATERIAL_RE = re.compile(
    r"\b(?:pour(?:s|ed|ing)?|appl(?:y|ies|ied|ying)|"
    r"dispens(?:e|es|ed|ing)|spray(?:s|ed|ing)?|"
    r"spread(?:s|ing)?|pump(?:s|ed|ing)?)\s+(?:the\s+)?"
    r"[^,;]{0,80}\b(?:bottle|container|dispenser|can|jar|tube)\b"
    r"\s+from\s+[^,;]+\s+(?:to|onto|into|over)\b",
    flags=re.IGNORECASE,
)

_SEMANTIC_ACQUISITION_ONLY_RE = re.compile(
    r"^\s*(?:the\s+)?(?:left\s+hand\s+|right\s+hand\s+)?"
    r"(?:pick(?:s|ed|ing)?\s+up|tak(?:e|es|en|ing)|acquir(?:e|es|ed|ing)|"
    r"grasp(?:s|ed|ing)|retriev(?:e|es|ed|ing)|lift(?:s|ed|ing))\b",
    flags=re.IGNORECASE,
)
_SEMANTIC_ACQUISITION_EVENT_RE = re.compile(
    r"\b(?:pick(?:s|ed|ing)?\s+up|tak(?:e|es|en|ing)|"
    r"acquir(?:e|es|ed|ing)|grasp(?:s|ed|ing)|retriev(?:e|es|ed|ing)|"
    r"lift(?:s|ed|ing))\b",
    flags=re.IGNORECASE,
)
_SEMANTIC_POST_ACQUISITION_OUTCOME_RE = re.compile(
    r"\b(?:appl(?:y|ies|ied|ying)|dispens(?:e|es|ed|ing)|"
    r"squeez(?:e|es|ed|ing)|spray(?:s|ed|ing)?|spread(?:s|ing)?|"
    r"pour(?:s|ed|ing)?|wash(?:es|ed|ing)?|clean(?:s|ed|ing)?|"
    r"wip(?:e|es|ed|ing)|scrub(?:s|bed|bing)?|stir(?:s|red|ring)?|"
    r"cut(?:s|ting)?|fasten(?:s|ed|ing)?|attach(?:es|ed|ing)?|"
    r"insert(?:s|ed|ing)?|plac(?:e|es|ed|ing)|put(?:s|ting)?|"
    r"throw(?:s|n|ing)?|discard(?:s|ed|ing)?|stor(?:e|es|ed|ing)|"
    r"open(?:s|ed|ing)?|clos(?:e|es|ed|ing)|turn(?:s|ed|ing)?\s+"
    r"(?:on|off))\b",
    flags=re.IGNORECASE,
)
_SEMANTIC_SUPPORT_CONTRIBUTION_RE = re.compile(
    r"\b(?:hold(?:s|ing)?|stabiliz(?:e|es|ed|ing)|support(?:s|ed|ing)?|"
    r"brac(?:e|es|ed|ing)|counter[- ]?force|maintain(?:s|ed|ing)?\s+"
    r"(?:alignment|tension|position)|secure(?:s|d|ing)?\s+in\s+place)\b",
    flags=re.IGNORECASE,
)
_SEMANTIC_ACTIVE_OPERATION_RE = re.compile(
    r"\b(?:appl(?:y|ies|ied|ying)|dispens(?:e|es|ed|ing)|"
    r"wash(?:es|ed|ing)?|clean(?:s|ed|ing)?|wip(?:e|es|ed|ing)|"
    r"scrub(?:s|bed|bing)?|stir(?:s|red|ring)?|cut(?:s|ting)?|"
    r"drill(?:s|ed|ing)?|fasten(?:s|ed|ing)?|turn(?:s|ed|ing)?|"
    r"pour(?:s|ed|ing)?)\b",
    flags=re.IGNORECASE,
)


def _iter_semantic_free_text_fields(action, label):
    """Yield semantic prose fields while excluding primitives and schema metadata."""
    for field in ("summary", "primary_object", "bimanual_type_rationale"):
        if field in action:
            yield f"{label}.{field}", action[field]
    detailed_analysis = action.get("detailed_analysis")
    if isinstance(detailed_analysis, dict):
        for field in ("description", "signal", "context"):
            if field in detailed_analysis:
                yield (
                    f"{label}.detailed_analysis.{field}",
                    detailed_analysis[field],
                )


def _validate_semantic_text_contract(action, label, ontology, errors):
    """Validate canonical identity and source-complete transfer semantics."""
    if isinstance(ontology, dict):
        forbidden_phrases = ontology.get("forbidden_phrases", [])
        for field_label, value in _iter_semantic_free_text_fields(action, label):
            if not isinstance(value, str):
                continue
            for phrase in forbidden_phrases:
                pattern = re.compile(
                    rf"(?<![a-z0-9]){re.escape(phrase)}(?![a-z0-9])",
                    flags=re.IGNORECASE,
                )
                if pattern.search(value):
                    errors.append(
                        f"{field_label} uses forbidden non-canonical object phrase "
                        f"{phrase!r}; reuse the task-domain canonical identity"
                    )

        primary_object = action.get("primary_object")
        canonical_objects = sorted(
            ontology.get("canonical_objects", []),
            key=lambda value: (-len(value), value.casefold()),
        )
        if isinstance(primary_object, str) and canonical_objects:
            object_pattern = re.compile(
                r"(?<![a-z0-9])(?:"
                + "|".join(re.escape(value) for value in canonical_objects)
                + r")(?![a-z0-9])"
            )
            remainder = object_pattern.sub(" ", primary_object)
            remainder = re.sub(r"(?:\band\b|[,;/&])", " ", remainder)
            remainder = re.sub(r"\s+", " ", remainder).strip()
            if remainder:
                errors.append(
                    f"{label}.primary_object contains non-canonical identity text "
                    f"{remainder!r}; list only exact task-domain object names"
                )
            if object_pattern.search(primary_object) is None:
                errors.append(
                    f"{label}.primary_object must contain at least one exact "
                    "task-domain object name"
                )

    summary = action.get("summary")
    if not isinstance(summary, str):
        return
    detailed_analysis = action.get("detailed_analysis")
    if isinstance(detailed_analysis, dict):
        outcome_evidence = str(detailed_analysis.get("description", ""))
        acquisition_evidence = _SEMANTIC_ACQUISITION_EVENT_RE.search(
            outcome_evidence
        )
        post_acquisition_outcome = (
            _SEMANTIC_POST_ACQUISITION_OUTCOME_RE.search(
                outcome_evidence,
                acquisition_evidence.end(),
            )
            if acquisition_evidence is not None
            else None
        )
        evidence_bridge = (
            outcome_evidence[
                acquisition_evidence.end() : post_acquisition_outcome.start()
            ]
            if acquisition_evidence is not None
            and post_acquisition_outcome is not None
            else ""
        )
        delegated_or_background_use = re.search(
            r"\b(?:assist|help|during|while)\b|"
            r"\b(?:left|right|other)\s+hand(?:'s)?\b",
            evidence_bridge,
            flags=re.IGNORECASE,
        )
        if (
            _SEMANTIC_ACQUISITION_ONLY_RE.search(summary)
            and post_acquisition_outcome is not None
            and delegated_or_background_use is None
            and not _SEMANTIC_POST_ACQUISITION_OUTCOME_RE.search(summary)
        ):
            errors.append(
                f"{label}.summary names only object/tool acquisition even though "
                "the same complete episode's description or context records a "
                "later task outcome; summarize the use or final state change"
            )
    if isinstance(ontology, dict):
        mutable_modifier = _find_action_name_identity_state_modifier(summary)
        if mutable_modifier:
            errors.append(
                f"{label}.summary embeds mutable state in object identity "
                f"({mutable_modifier!r}); keep the object name stable and "
                "represent its state separately in semantic analysis"
            )
    if _SEMANTIC_CONTAINER_AS_TRANSFERRED_MATERIAL_RE.search(summary):
        errors.append(
            f"{label}.summary treats a handled container/dispenser as the "
            "material transferred from a source to a target; keep the "
            "container identity stable and name the transferred contents as "
            "'[apply/pour/dispense] [material] from [container] onto/into "
            "[target]'"
        )
    material_match = _SEMANTIC_MATERIAL_APPLICATION_CLAUSE_RE.search(summary)
    if material_match is not None:
        material_clause = summary[material_match.start() :]
        if re.search(
            r"\b(?:to|onto|into|over|on)\s+(?:the\s+)?[a-z0-9]",
            material_clause,
            re.IGNORECASE,
        ) is None:
            errors.append(
                f"{label}.summary contains a material-application action but "
                "omits the explicit recipient or target; name the applied "
                "material and the evidenced destination"
            )
    match = _SEMANTIC_TRANSFER_CLAUSE_RE.search(summary)
    if match is None:
        return
    transfer_clause = summary[match.start() :]
    # The source may be established by an immediately preceding acquisition
    # clause (for example, "pick up X from A and throw X into B").  Require
    # explicit source evidence in the complete semantic summary rather than
    # forcing one surface-word order around the transfer verb.
    if re.search(r"\bfrom\s+", summary, re.IGNORECASE) is None:
        errors.append(
            f"{label}.summary contains a transfer, placement, or disposal action "
            "but omits the explicit source; name the visible outcome as "
            "'[action] [object/material] from [source/container] "
            "to/into/onto [destination]'. When a container or dispenser is "
            "handled to transfer its contents, name the transferred material "
            "as the action object and the handled container as its source; do "
            "not describe the container itself as being poured/applied"
        )
        return
    if re.search(
        r"\b(?:to|into|onto|inside|in|on)\s+[^,;]+",
        transfer_clause,
        re.IGNORECASE,
    ) is None:
        errors.append(
            f"{label}.summary contains a transfer, placement, or disposal action "
            "but omits the explicit destination"
        )


def validate_high_level_semantic_segmentation(
    semantic_segments,
    low_level_segments=None,
    object_object_contacts=None,
    task_domain_ontology=None,
):
    """Raise when the final typed-bimanual timeline violates mechanical invariants."""
    if not isinstance(semantic_segments, list) or not semantic_segments:
        raise ValueError("High-level segmentation must be a non-empty JSON array")

    errors = []
    represented_non_free_primitives = Counter()
    unimanual_candidates = {"left": [], "right": []}
    previous_end = None
    for index, action in enumerate(semantic_segments):
        label = f"semantic[{index}]"
        if not isinstance(action, dict):
            errors.append(f"{label} must be an object")
            continue

        required = {
            "hands",
            "start_time",
            "end_time",
            "action_type",
            "summary",
            "primary_object",
            "contact_primitives",
            "detailed_analysis",
        }
        missing = sorted(required - set(action))
        if missing:
            errors.append(f"{label} is missing fields: {missing}")
            continue

        try:
            start = _parse_mmss(action["start_time"], f"{label}.start_time")
            end = _parse_mmss(action["end_time"], f"{label}.end_time")
        except ValueError as exc:
            errors.append(str(exc))
            continue
        if start >= end:
            errors.append(f"{label} must have positive duration")
        if previous_end is not None and start < previous_end:
            errors.append(f"{label} overlaps the previous top-level action")
        previous_end = end

        if action["action_type"] not in {"manipulation", "information_gathering"}:
            errors.append(f"{label}.action_type is invalid")
        if not isinstance(action["summary"], str) or not action["summary"].strip():
            errors.append(f"{label}.summary must be non-empty")
        if not isinstance(action["primary_object"], str) or not action[
            "primary_object"
        ].strip():
            errors.append(f"{label}.primary_object must be non-empty")
        _validate_semantic_detailed_analysis(
            action["detailed_analysis"],
            f"{label}.detailed_analysis",
            errors,
        )
        _validate_semantic_text_contract(
            action,
            label,
            task_domain_ontology,
            errors,
        )

        hands = action["hands"]
        contact_primitives = action["contact_primitives"]
        if not isinstance(contact_primitives, dict):
            errors.append(f"{label}.contact_primitives must be an object")
            continue

        if hands in {"left", "right"}:
            forbidden = {"bimanual_type", "unimanual_actions", "bimanual_type_rationale"} & set(action)
            if forbidden:
                errors.append(f"{label} standalone action contains typed-bimanual fields")
            if set(action) != required:
                errors.append(
                    f"{label} standalone fields mismatch: "
                    f"missing={sorted(required - set(action))}, "
                    f"extra={sorted(set(action) - required)}"
                )
            expected_key = f"{hands}_hand"
            if set(contact_primitives) != {expected_key}:
                errors.append(f"{label}.contact_primitives must contain only {expected_key}")
            else:
                _validate_complete_hand_free_sequence(
                    contact_primitives[expected_key], hands, f"{label}.{expected_key}", errors
                )
                unimanual_candidates[hands].append(
                    {
                        "label": label,
                        "start": start,
                        "end": end,
                        "contact_primitives": contact_primitives[expected_key],
                        "summary": action["summary"],
                        "primary_object": action["primary_object"],
                        "top_level_index": index,
                        "nested": False,
                    }
                )
                represented_non_free_primitives.update(
                    primitive
                    for primitive in contact_primitives[expected_key]
                    if not primitive.startswith("move_free(")
                )
            continue

        if hands != "both":
            errors.append(f"{label}.hands must be left, right, or both")
            continue

        typed_required = {"bimanual_type", "unimanual_actions", "bimanual_type_rationale"}
        typed_missing = sorted(typed_required - set(action))
        if typed_missing:
            errors.append(f"{label} is missing typed-bimanual fields: {typed_missing}")
            continue
        expected_typed_fields = required | typed_required
        if set(action) != expected_typed_fields:
            errors.append(
                f"{label} typed-bimanual fields mismatch: "
                f"missing={sorted(expected_typed_fields - set(action))}, "
                f"extra={sorted(set(action) - expected_typed_fields)}"
            )
        if action["bimanual_type"] not in {"uncoordinated", "coordinated"}:
            errors.append(f"{label}.bimanual_type is invalid")
        if not isinstance(action["bimanual_type_rationale"], str) or not action[
            "bimanual_type_rationale"
        ].strip():
            errors.append(f"{label}.bimanual_type_rationale must be non-empty")
        else:
            rationale_evidence = _bimanual_rationale_evidence(
                action["bimanual_type_rationale"]
            )
            serialization_failure = rationale_evidence[
                "serialization_failure"
            ]
            serialization_success = rationale_evidence[
                "serialization_success"
            ]
            simultaneous_dependency = rationale_evidence[
                "simultaneous_dependency"
            ]
            if action["bimanual_type"] == "uncoordinated":
                if serialization_failure:
                    errors.append(
                        f"{label}.bimanual_type_rationale contradicts "
                        "uncoordinated classification by asserting serialization "
                        "failure"
                    )
                elif not serialization_success:
                    errors.append(
                        f"{label}.bimanual_type_rationale must explicitly state "
                        "that sequential execution preserves the same outcome"
                    )
            elif action["bimanual_type"] == "coordinated":
                if serialization_success and not serialization_failure:
                    errors.append(
                        f"{label}.bimanual_type_rationale contradicts coordinated "
                        "classification by asserting equivalent serialization"
                    )
                elif not (serialization_failure or simultaneous_dependency):
                    errors.append(
                        f"{label}.bimanual_type_rationale must identify a "
                        "simultaneous dependency or serialization failure"
                    )

        nested_actions = action["unimanual_actions"]
        if not isinstance(nested_actions, dict) or set(nested_actions) != {"left_hand", "right_hand"}:
            errors.append(f"{label}.unimanual_actions must contain left_hand and right_hand")
            continue

        nested_bounds = {}
        nested_types = {}
        for hand in ("left", "right"):
            nested_key = f"{hand}_hand"
            nested = nested_actions[nested_key]
            nested_label = f"{label}.unimanual_actions.{nested_key}"
            nested_required = {
                "hand",
                "start_time",
                "end_time",
                "action_type",
                "summary",
                "primary_object",
                "contact_primitives",
                "detailed_analysis",
            }
            if not isinstance(nested, dict) or not nested_required <= set(nested):
                errors.append(f"{nested_label} has an incomplete schema")
                continue
            if set(nested) != nested_required:
                errors.append(
                    f"{nested_label} fields mismatch: "
                    f"missing={sorted(nested_required - set(nested))}, "
                    f"extra={sorted(set(nested) - nested_required)}"
                )
            if nested["hand"] != hand:
                errors.append(f"{nested_label}.hand must be {hand}")
            if nested["action_type"] not in {"manipulation", "information_gathering"}:
                errors.append(f"{nested_label}.action_type is invalid")
            if not isinstance(nested["summary"], str) or not nested[
                "summary"
            ].strip():
                errors.append(f"{nested_label}.summary must be non-empty")
            if not isinstance(nested["primary_object"], str) or not nested[
                "primary_object"
            ].strip():
                errors.append(
                    f"{nested_label}.primary_object must be non-empty"
                )
            detailed_analysis = nested.get("detailed_analysis")
            _validate_semantic_detailed_analysis(
                detailed_analysis,
                f"{nested_label}.detailed_analysis",
                errors,
            )
            _validate_semantic_text_contract(
                nested,
                nested_label,
                task_domain_ontology,
                errors,
            )
            signal = (
                detailed_analysis.get("signal", "")
                if isinstance(detailed_analysis, dict)
                else ""
            )
            normalized_signal = signal.lower()
            forbidden_boundary_evidence = (
                "shared boundary",
                "partitioned boundary",
                "parent boundary",
                "sibling boundary",
            )
            if any(phrase in normalized_signal for phrase in forbidden_boundary_evidence):
                errors.append(
                    f"{nested_label}.detailed_analysis.signal uses a shared/derived boundary "
                    "instead of independent hand evidence"
                )
            try:
                nested_start = _parse_mmss(nested["start_time"], f"{nested_label}.start_time")
                nested_end = _parse_mmss(nested["end_time"], f"{nested_label}.end_time")
            except ValueError as exc:
                errors.append(str(exc))
                continue
            if nested_start >= nested_end:
                errors.append(f"{nested_label} must have positive duration")
            nested_bounds[hand] = (nested_start, nested_end)
            nested_types[hand] = nested["action_type"]
            _validate_complete_hand_free_sequence(
                nested["contact_primitives"], hand, f"{nested_label}.contact_primitives", errors
            )
            unimanual_candidates[hand].append(
                {
                    "label": nested_label,
                    "start": nested_start,
                    "end": nested_end,
                    "contact_primitives": nested["contact_primitives"],
                    "summary": nested["summary"],
                    "primary_object": nested["primary_object"],
                    "top_level_index": index,
                    "nested": True,
                }
            )
            represented_non_free_primitives.update(
                primitive
                for primitive in nested["contact_primitives"]
                if not primitive.startswith("move_free(")
            )
            if contact_primitives.get(nested_key) != nested["contact_primitives"]:
                errors.append(f"{label}.{nested_key} primitives differ from the nested action")

        if set(contact_primitives) != {"left_hand", "right_hand"}:
            errors.append(f"{label}.contact_primitives must contain left_hand and right_hand")
        if len(nested_bounds) == 2:
            expected_start = min(bounds[0] for bounds in nested_bounds.values())
            expected_end = max(bounds[1] for bounds in nested_bounds.values())
            if (start, end) != (expected_start, expected_end):
                errors.append(f"{label} interval is not the exact nested-action union")
            left_start, left_end = nested_bounds["left"]
            right_start, right_end = nested_bounds["right"]
            if not _intervals_overlap(left_start, left_end, right_start, right_end):
                errors.append(f"{label} nested action envelopes do not have positive-duration overlap")

        if len(nested_types) == 2:
            expected_type = (
                "information_gathering"
                if "information_gathering" in nested_types.values()
                else "manipulation"
            )
            if action["action_type"] != expected_type:
                errors.append(f"{label}.action_type violates nested action-type precedence")

        if action.get("bimanual_type") == "coordinated":
            parent_summary = re.sub(
                r"\s+", " ", str(action.get("summary", "")).strip()
            ).casefold()
            for hand, sibling_hand in (("left", "right"), ("right", "left")):
                nested = nested_actions.get(f"{hand}_hand")
                sibling = nested_actions.get(f"{sibling_hand}_hand")
                if not isinstance(nested, dict) or not isinstance(sibling, dict):
                    continue
                nested_summary = re.sub(
                    r"\s+", " ", str(nested.get("summary", "")).strip()
                ).casefold()
                nested_analysis = nested.get("detailed_analysis", {})
                sibling_analysis = sibling.get("detailed_analysis", {})
                nested_role_text = " ".join(
                    str(nested_analysis.get(field, ""))
                    for field in ("description", "context")
                )
                nested_description = str(
                    nested_analysis.get("description", "")
                )
                nested_direct_actions = re.split(
                    r"\bduring\b",
                    nested_description,
                    maxsplit=1,
                    flags=re.IGNORECASE,
                )[0]
                sibling_role_text = str(
                    sibling_analysis.get("description", "")
                )
                if (
                    nested_summary == parent_summary
                    and _SEMANTIC_SUPPORT_CONTRIBUTION_RE.search(nested_role_text)
                    and _SEMANTIC_ACTIVE_OPERATION_RE.search(sibling_role_text)
                    and not _SEMANTIC_ACTIVE_OPERATION_RE.search(
                        nested_direct_actions
                    )
                ):
                    errors.append(
                        f"{label}.unimanual_actions.{hand}_hand.summary copies the "
                        "joint parent outcome even though its evidence describes a "
                        "supporting/stabilizing contribution; name that hand's own "
                        "physical contribution"
                    )

        nested_summaries = " ".join(
            str(nested_actions[key].get("summary", ""))
            for key in ("left_hand", "right_hand")
            if isinstance(nested_actions.get(key), dict)
        ).lower()
        access_terms = ("door", "drawer", "lid", "gate", "cover", "flap")
        access_action_pattern = r"\b(?:open(?:s|ed|ing)?|remov(?:e|es|ed|ing)|hold(?:s|ing)?|pull(?:s|ed|ing)?|lift(?:s|ed|ing)?)\b"
        transfer_action_pattern = (
            r"\b(?:plac(?:e|es|ed|ing)|put(?:s|ting)?|insert(?:s|ed|ing)?|"
            r"pour(?:s|ed|ing)?|dump(?:s|ed|ing)?|tak(?:e|es|en|ing)|"
            r"retriev(?:e|es|ed|ing)|mov(?:e|es|ed|ing)|stor(?:e|es|ed|ing)|"
            r"load(?:s|ed|ing)?|empt(?:y|ies|ied|ying)|fill(?:s|ed|ing)?)\b"
        )
        is_access_transfer_pair = (
            any(term in nested_summaries for term in access_terms)
            and re.search(access_action_pattern, nested_summaries) is not None
            and re.search(transfer_action_pattern, nested_summaries) is not None
        )

        if action.get("bimanual_type") == "coordinated":
            rationale = str(action.get("bimanual_type_rationale", "")).lower()
            non_persistence_evidence = (
                "spring-loaded",
                "spring loaded",
                "self-closing",
                "self closing",
                "closes when released",
                "closing when released",
                "falls when released",
                "shifts when released",
                "rebounds when released",
                "release causes",
                "upon release",
            )
            if is_access_transfer_pair and not any(
                marker in rationale for marker in non_persistence_evidence
            ):
                errors.append(
                    f"{label} classifies an access-structure plus transfer pair as coordinated "
                    "without positive release/non-persistence evidence; prerequisite ordering "
                    "alone requires the uncoordinated serialization test"
                )

        if action.get("bimanual_type") == "uncoordinated" and is_access_transfer_pair:
            parent_summary = str(action.get("summary", "")).lower()
            access_match = re.search(r"\b(?:open(?:s|ed|ing)?|remov(?:e|es|ed|ing))\b", parent_summary)
            transfer_match = re.search(transfer_action_pattern, parent_summary)
            if (
                access_match is None
                or transfer_match is None
                or access_match.start() > transfer_match.start()
            ):
                errors.append(
                    f"{label} uncoordinated access-transfer summary must state the executable "
                    "access action before the dependent transfer, regardless of observed hand-onset order"
                )

    if isinstance(low_level_segments, dict):
        expected_episodes_by_hand = build_unimanual_contact_episodes(
            low_level_segments,
            object_object_contacts,
        )
        for hand in ("left", "right"):
            hand_key = f"{hand}_hand"
            candidates = sorted(
                unimanual_candidates[hand],
                key=lambda candidate: (candidate["start"], candidate["end"]),
            )
            for previous, current in zip(candidates, candidates[1:]):
                if current["start"] < previous["end"]:
                    errors.append(
                        f"{current['label']} overlaps previous {hand}-hand unimanual candidate "
                        f"{previous['label']}"
                    )

            expected_episodes = expected_episodes_by_hand[hand_key]
            matched_episode_ids = []
            for candidate in candidates:
                contained_episodes = [
                    episode
                    for episode in expected_episodes
                    if candidate["start"] <= _parse_mmss(
                        episode["contact_core_start"], f"{episode['episode_id']}.contact_core_start"
                    )
                    and _parse_mmss(
                        episode["contact_core_end"], f"{episode['episode_id']}.contact_core_end"
                    )
                    <= candidate["end"]
                ]
                if len(contained_episodes) != 1:
                    errors.append(
                        f"{candidate['label']} contains {len(contained_episodes)} deterministic "
                        f"{hand}-hand contact episodes; exactly one is required"
                    )
                    continue

                episode = contained_episodes[0]
                candidate["matched_episode_id"] = episode["episode_id"]
                core_start = _parse_mmss(
                    episode["contact_core_start"], f"{episode['episode_id']}.contact_core_start"
                )
                core_end = _parse_mmss(
                    episode["contact_core_end"], f"{episode['episode_id']}.contact_core_end"
                )
                if not (candidate["start"] < core_start and core_end < candidate["end"]):
                    errors.append(
                        f"{candidate['label']} must contain positive-duration leading and trailing "
                        f"move_free around {episode['episode_id']}"
                    )
                leading_bounds = [
                    (
                        _parse_mmss(bounds["start_time"], f"{episode['episode_id']}.leading.start_time"),
                        _parse_mmss(bounds["end_time"], f"{episode['episode_id']}.leading.end_time"),
                    )
                    for bounds in episode["leading_move_free_bounds"]
                ]
                trailing_bounds = [
                    (
                        _parse_mmss(bounds["start_time"], f"{episode['episode_id']}.trailing.start_time"),
                        _parse_mmss(bounds["end_time"], f"{episode['episode_id']}.trailing.end_time"),
                    )
                    for bounds in episode["trailing_move_free_bounds"]
                ]
                if not any(
                    free_start <= candidate["start"] < free_end == core_start
                    for free_start, free_end in leading_bounds
                ):
                    errors.append(
                        f"{candidate['label']}.start_time is outside the supplied leading move_free "
                        f"bounds for {episode['episode_id']}"
                    )
                if not any(
                    core_end == free_start < candidate["end"] <= free_end
                    for free_start, free_end in trailing_bounds
                ):
                    errors.append(
                        f"{candidate['label']}.end_time is outside the supplied trailing move_free "
                        f"bounds for {episode['episode_id']}"
                    )

                candidate_non_free = Counter(
                    primitive
                    for primitive in candidate["contact_primitives"]
                    if not primitive.startswith("move_free(")
                )
                expected_non_free = Counter(episode["contact_primitives"])
                if candidate_non_free != expected_non_free:
                    errors.append(
                        f"{candidate['label']} does not exactly represent {episode['episode_id']}: "
                        f"missing={dict(expected_non_free - candidate_non_free)}, "
                        f"extra={dict(candidate_non_free - expected_non_free)}"
                    )

                relation_transitions = episode.get("relation_transitions", [])
                contact_objects = {
                    str(object_name).lower() for object_name in episode.get("contact_objects", [])
                }
                has_tool_use = any(
                    "_tool(" in primitive for primitive in episode.get("contact_primitives", [])
                )
                semantic_transitions = [
                    transition
                    for transition in relation_transitions
                    if not (
                        has_tool_use
                        and str(transition.get("transferred_object", "")).lower()
                        in contact_objects
                    )
                ]
                content_transitions = [
                    transition
                    for transition in semantic_transitions
                    if str(transition.get("transferred_object", "")).lower()
                    not in contact_objects
                ]
                if content_transitions:
                    semantic_transitions = content_transitions

                summary_text = str(candidate.get("summary", ""))
                summary_and_objects = f"{summary_text} {candidate.get('primary_object', '')}"
                concrete_outcome_pattern = (
                    r"\b(?:open(?:s|ed|ing)?|remov(?:e|es|ed|ing)|clos(?:e|es|ed|ing)|"
                    r"mov(?:e|es|ed|ing)|plac(?:e|es|ed|ing)|put(?:s|ting)?|"
                    r"pour(?:s|ed|ing)?|dump(?:s|ed|ing)?|transfer(?:s|red|ring)?|"
                    r"load(?:s|ed|ing)?|empt(?:y|ies|ied|ying)|throw(?:s|n|ing)?|"
                    r"carr(?:y|ies|ied|ying)|stor(?:e|es|ed|ing)|insert(?:s|ed|ing)?|"
                    r"tak(?:e|es|en|ing)|add(?:s|ed|ing)?|dispens(?:e|es|ed|ing))\b"
                )
                for transition in semantic_transitions:
                    transferred_object = str(transition.get("transferred_object", ""))
                    source_object = str(transition.get("source_object", ""))
                    destination_object = str(transition.get("destination_object", ""))
                    is_access_structure_transition = any(
                        term in transferred_object.lower()
                        for term in ("door", "drawer", "lid", "gate", "cover", "flap")
                    )
                    if re.search(concrete_outcome_pattern, summary_text.lower()) is None:
                        errors.append(
                            f"{candidate['label']} weakens deterministic relation transition "
                            f"{transferred_object}: {source_object} -> {destination_object}; "
                            "summary must use a concrete transfer/state-change verb"
                        )
                    if (
                        not is_access_structure_transition
                        and not _text_mentions_object(summary_and_objects, destination_object)
                    ):
                        errors.append(
                            f"{candidate['label']} omits destination '{destination_object}' for "
                            f"deterministic transition of '{transferred_object}'"
                        )
                    if (
                        transferred_object.lower() not in contact_objects
                        and not _text_mentions_object(summary_and_objects, source_object)
                    ):
                        errors.append(
                            f"{candidate['label']} omits source '{source_object}' for content/material "
                            f"transition of '{transferred_object}'"
                        )
                matched_episode_ids.append(episode["episode_id"])

            expected_episode_ids = [episode["episode_id"] for episode in expected_episodes]
            if Counter(matched_episode_ids) != Counter(expected_episode_ids):
                errors.append(
                    f"{hand}-hand unimanual episode coverage mismatch: "
                    f"expected={expected_episode_ids}, matched={matched_episode_ids}"
                )

        candidates_by_episode = {
            hand: {
                candidate.get("matched_episode_id"): candidate
                for candidate in unimanual_candidates[hand]
                if candidate.get("matched_episode_id")
            }
            for hand in ("left", "right")
        }
        expected_left = expected_episodes_by_hand["left_hand"]
        expected_right = expected_episodes_by_hand["right_hand"]
        for left_episode in expected_left:
            left_start = _parse_mmss(
                left_episode["contact_core_start"],
                f"{left_episode['episode_id']}.contact_core_start",
            )
            left_end = _parse_mmss(
                left_episode["contact_core_end"],
                f"{left_episode['episode_id']}.contact_core_end",
            )
            for right_episode in expected_right:
                right_start = _parse_mmss(
                    right_episode["contact_core_start"],
                    f"{right_episode['episode_id']}.contact_core_start",
                )
                right_end = _parse_mmss(
                    right_episode["contact_core_end"],
                    f"{right_episode['episode_id']}.contact_core_end",
                )
                if not _intervals_overlap(
                    left_start, left_end, right_start, right_end
                ):
                    continue
                left_candidate = candidates_by_episode["left"].get(
                    left_episode["episode_id"]
                )
                right_candidate = candidates_by_episode["right"].get(
                    right_episode["episode_id"]
                )
                if left_candidate is None or right_candidate is None:
                    continue
                same_typed_parent = (
                    left_candidate["nested"]
                    and right_candidate["nested"]
                    and left_candidate["top_level_index"]
                    == right_candidate["top_level_index"]
                )
                if not same_typed_parent:
                    errors.append(
                        "Positive-duration task-active-core overlap between "
                        f"{left_episode['episode_id']} ({left_candidate['label']}) "
                        f"and {right_episode['episode_id']} "
                        f"({right_candidate['label']}) must be represented by "
                        "one shared typed bimanual parent"
                    )

        nested_by_parent = {}
        for hand in ("left", "right"):
            for candidate in unimanual_candidates[hand]:
                if candidate.get("nested") and candidate.get(
                    "matched_episode_id"
                ):
                    nested_by_parent.setdefault(
                        candidate["top_level_index"], {}
                    )[hand] = candidate
        episode_lookup = {
            episode["episode_id"]: episode
            for episode in expected_left + expected_right
        }
        for parent_index, nested_candidates in nested_by_parent.items():
            if set(nested_candidates) != {"left", "right"}:
                continue
            left_episode = episode_lookup[
                nested_candidates["left"]["matched_episode_id"]
            ]
            right_episode = episode_lookup[
                nested_candidates["right"]["matched_episode_id"]
            ]
            if not _intervals_overlap(
                _parse_mmss(
                    left_episode["contact_core_start"], "left core start"
                ),
                _parse_mmss(left_episode["contact_core_end"], "left core end"),
                _parse_mmss(
                    right_episode["contact_core_start"], "right core start"
                ),
                _parse_mmss(
                    right_episode["contact_core_end"], "right core end"
                ),
            ):
                errors.append(
                    f"semantic[{parent_index}] pairs "
                    f"{left_episode['episode_id']} and "
                    f"{right_episode['episode_id']} even though their "
                    "task-active contact cores do not overlap"
                )

        expected_non_free_primitives = Counter(
            segment["primitive_type"]
            for hand_key in ("left_hand", "right_hand")
            for segment in low_level_segments.get(hand_key, [])
            if isinstance(segment, dict)
            and isinstance(segment.get("primitive_type"), str)
            and not segment["primitive_type"].startswith("move_free(")
        )
        if represented_non_free_primitives != expected_non_free_primitives:
            missing = expected_non_free_primitives - represented_non_free_primitives
            extra = represented_non_free_primitives - expected_non_free_primitives
            errors.append(
                "high-level primitive coverage mismatch: "
                f"missing={dict(missing)}, extra={dict(extra)}"
            )

    if errors:
        raise ValueError("High-level invariant validation failed:\n- " + "\n- ".join(errors[:25]))


def segment_video_hierarchically(data_dir=None, output_name="temporal_segmentation_gemini_2.5_fps_20_hierarchical", manual_contact_version_name="manual_contact_annotation", new_fps=None, compress_video=True, compress_video_crf=30, downsample_video=True, downsample_video_fps=3):
    """
    Perform two-stage hierarchical video segmentation: contact-level then semantic-level.
    Uses the new bimanual tool use prompts with both hand-object and object-object contact annotations.

    Args:
        data_dir: Directory containing video files and processed folders
        output_name: Base name for output segmentation directories
        manual_contact_version_name: Name of the manual contact annotation folder (required)
        new_fps: Target FPS for video processing (creates new video if specified)
        compress_video: Whether to compress videos with FFmpeg
        compress_video_crf: Compression quality factor for FFmpeg
        downsample_video: Whether to downsample video frame rate
        downsample_video_fps: Target FPS for downsampling

    Process:
        1. Load manual contact annotations (hand-object and object-object) - REQUIRED
        2. Contact segmentation: Generate contact primitives for both hands using Gemini
           - Uses low_level_contact_segmentation
           - Supports both direct hand-object and tool use actions
           - Retry logic (3 attempts) for robustness
        3. Semantic segmentation: Group contact primitives into semantic actions
           - Uses high_level_semantic_action_segmentation_bimanual
           - Supports typed bimanual actions and information-gathering vs manipulation
           - Retry logic (3 attempts) for robustness

    Creates:
        {output_name}_contact/: Contact-level segmentation results (primitives for both hands)
        {output_name}_semantic/: Semantic-level segmentation results (grouped actions)

    Requires:
        Manual contact annotation must exist for each video before running this function.
    """

    video_id_mapping_json = f"{data_dir}/gemini_video_id_mapping_zhuoran_api.json"
    video_filenames = sorted(
        f for f in os.listdir(data_dir) if f.endswith("_processed")
    )

    contact_segmentation_dir = os.path.join(data_dir, output_name + "_contact")
    semantic_segmentation_dir = os.path.join(data_dir, output_name + "_semantic")

    os.makedirs(contact_segmentation_dir, exist_ok=True)
    os.makedirs(semantic_segmentation_dir, exist_ok=True)
    try:
        object_vocabulary = build_temporal_segmentation_object_vocabulary(
            data_dir,
            manual_contact_version_name,
        )
    except Exception as exc:
        raise RuntimeError(
            "Temporal segmentation preflight failed:\n- " + str(exc)
        ) from exc
    object_validation_context = _closed_object_vocabulary_validation_context(
        object_vocabulary
    )
    object_vocabulary_str = json.dumps(object_vocabulary, indent=4)

    for video_filename in video_filenames:

        video_base_name = video_filename.split("_processed")[0]

        if TARGET_VIDEOS and video_base_name not in TARGET_VIDEOS:
            continue

        original_video_path = os.path.join(data_dir, f"{video_base_name}_fps_20.mp4")
        if not os.path.exists(original_video_path):
            print(f"Video {original_video_path} does not exist, skipping")
            continue

        video_frame_dir = os.path.join(data_dir, f"{video_base_name}_processed")

        if new_fps is None:
            video_id = upload_video_to_gemini(original_video_path, video_id_mapping_json)
        else:
            new_video_path = os.path.join(data_dir, f"{video_base_name}_fps_{new_fps}.mp4")
            if not os.path.exists(new_video_path):
                print(f"Video {new_video_path} does not exist, creating it")
                frames = load_frames_from_folder(video_frame_dir)
                compile_frames(frames, new_video_path, new_fps)
            else:
                print(f"Video {new_video_path} already exists, skipping")
            if compress_video:
                if downsample_video:
                    compressed_video_path = os.path.join(data_dir, f"{video_base_name}_fps_{new_fps}_downsp_{downsample_video_fps}_compressed_crf_{compress_video_crf}.mp4")
                    if not os.path.exists(compressed_video_path):
                        compress_and_downsample_video_with_ffmpeg(new_video_path, compressed_video_path, crf=compress_video_crf, fps=downsample_video_fps)
                    else:
                        print(f"Compressed and downsampled video {compressed_video_path} already exists, skipping")
                else:
                    compressed_video_path = os.path.join(data_dir, f"{video_base_name}_fps_{new_fps}_compressed_crf_{compress_video_crf}.mp4")
                    if not os.path.exists(compressed_video_path):
                        compress_video_with_ffmpeg(new_video_path, compressed_video_path, crf=compress_video_crf)
                    else:
                        print(f"Compressed video {compressed_video_path} already exists, skipping")
                new_video_path = compressed_video_path
            video_id = upload_video_to_gemini(new_video_path, video_id_mapping_json)

        # Load manual contact annotation (required)
        manual_contact_annotation_path = os.path.join(data_dir, manual_contact_version_name, f"{video_base_name}_contact_manual.json")
        assert os.path.exists(manual_contact_annotation_path), f"Manual contact annotation not found: {manual_contact_annotation_path}. Please create manual annotations first."

        print(f"Loading manual contact annotation from {manual_contact_annotation_path}")
        with open(manual_contact_annotation_path, "r") as f:
            manual_contact_annotation = json.load(f)

        # Separate hand-object and object-object contact annotations
        hand_object_contacts = [c for c in manual_contact_annotation if c.get("type") == "hand-object"]
        object_object_contacts = [c for c in manual_contact_annotation if c.get("type") == "object-object"]

        print(f"Found {len(hand_object_contacts)} hand-object contacts and {len(object_object_contacts)} object-object contacts")

        # Format separated annotations as JSON strings for the prompt
        hand_object_contact_annotation_str = json.dumps(hand_object_contacts, indent=4)
        object_object_contact_annotation_str = json.dumps(object_object_contacts, indent=4)

        # Contact segmentation with retry logic
        retry_times = 5
        segment_content = None
        contact_validation_feedback = ""
        for attempt in range(retry_times):
            try:
                print(f"\nContact segmentation attempt {attempt + 1}/{retry_times} for {video_base_name}")

                # Use new bimanual tool use prompt with separated annotations
                response = query_gemini(video_id,
                                        _with_validation_feedback(
                                            low_level_contact_segmentation.format(
                                                hand_object_contact_annotation=hand_object_contact_annotation_str,
                                                object_object_contact_annotation=object_object_contact_annotation_str,
                                                object_vocabulary=object_vocabulary_str,
                                            ),
                                            contact_validation_feedback,
                                        ),
                                        model=_TEMPORAL_SEGMENTATION_MODEL,
                                        verbose=True,
                                        # temperature=0.1,
                                        thinking_budget=0)

                # Parse the response
                # print(response.text)
                segment_content = complete_low_level_contact_boundary_events(
                    complete_low_level_coincident_manual_contacts(
                        complete_low_level_trailing_move_free(
                            parse_json(response.text),
                            hand_object_contacts,
                            object_object_contacts,
                        ),
                        hand_object_contacts,
                    ),
                    hand_object_contacts,
                )
                validate_low_level_contact_segmentation(
                    segment_content,
                    hand_object_contacts,
                    object_object_contacts,
                    object_validation_context,
                )

                # Save the segment content to a json file
                with open(os.path.join(contact_segmentation_dir, f"{video_base_name}.json"), "w") as f:
                    json.dump(segment_content, f, indent=4)

                print(f"Contact segmentation completed successfully for {video_base_name}")
                break  # Success, exit retry loop

            except Exception as e:
                segment_content = None
                contact_validation_feedback = str(e) if isinstance(e, ValueError) else ""
                print(f"Error in contact segmentation attempt {attempt + 1}: {e}")
                if attempt == retry_times - 1:
                    print(f"Failed after {retry_times} attempts for {video_base_name}. Skipping this video.")
                    continue  # Skip to next video
                else:
                    print(f"Retrying...")
                    continue

        # If contact segmentation failed after all retries, skip semantic segmentation
        if segment_content is None:
            raise ValueError(f"Contact segmentation failed for {video_base_name}")

        unimanual_contact_episodes = build_unimanual_contact_episodes(
            segment_content,
            object_object_contacts,
        )
        unimanual_contact_episodes_str = json.dumps(unimanual_contact_episodes, indent=4)

        # Semantic segmentation with retry logic
        retry_times = 10
        semantic_segment_content = None
        semantic_validation_feedback = ""
        for attempt in range(retry_times):
            try:
                print(f"\nSemantic segmentation attempt {attempt + 1}/{retry_times} for {video_base_name}")

                # Format contact primitives for semantic segmentation
                contact_primitives_str = json.dumps(segment_content, indent=4)

                # Use typed bimanual semantic prompt
                response = query_gemini(video_id,
                                        _with_validation_feedback(
                                            high_level_semantic_action_segmentation_bimanual.format(
                                                contact_primitives=contact_primitives_str,
                                                hand_object_contact_annotation=hand_object_contact_annotation_str,
                                                object_object_contact_annotation=object_object_contact_annotation_str,
                                                unimanual_contact_episodes=unimanual_contact_episodes_str,
                                                object_vocabulary=object_vocabulary_str,
                                            ),
                                            semantic_validation_feedback,
                                        ),
                                        model=_TEMPORAL_SEGMENTATION_MODEL,
                                        verbose=True,
                                        temperature=0.1,
                                        thinking_budget=0)

                # Parse the response
                # print(response.text)
                semantic_segment_content = canonicalize_high_level_contact_primitives(
                    parse_json(response.text),
                    segment_content,
                    object_object_contacts,
                )
                validate_high_level_semantic_segmentation(
                    semantic_segment_content,
                    segment_content,
                    object_object_contacts,
                    object_validation_context,
                )

                # Save the semantic segment content to a json file
                with open(os.path.join(semantic_segmentation_dir, f"{video_base_name}.json"), "w") as f:
                    json.dump(semantic_segment_content, f, indent=4)

                print(f"Semantic segmentation completed successfully for {video_base_name}")
                break  # Success, exit retry loop

            except Exception as e:
                semantic_segment_content = None
                semantic_validation_feedback = str(e) if isinstance(e, ValueError) else ""
                print(f"Error in semantic segmentation attempt {attempt + 1}: {e}")
                if attempt == retry_times - 1:
                    print(f"Failed after {retry_times} attempts for {video_base_name}. Continuing to next video.")
                else:
                    print(f"Retrying...")
                    continue

        if semantic_segment_content is None:
            raise ValueError(f"Semantic segmentation failed for {video_base_name}")


def segment_video_hierarchically_async(
    data_dir=None,
    output_name="temporal_segmentation_gemini_2.5_fps_20_hierarchical",
    manual_contact_version_name="manual_contact_annotation",
    new_fps=None,
    compress_video=True,
    compress_video_crf=30,
    downsample_video=True,
    downsample_video_fps=3,
    max_concurrency=4,
    domain_examples_path=None,
    semantic_review_feedback_path=None,
):
    """
    Asynchronous version of hierarchical segmentation that runs contact + semantic
    segmentation across videos concurrently (threaded execution for blocking calls).
    Does not modify the original synchronous function.
    """

    segmentation_retry_times = int(
        os.environ.get("PAW_SEGMENTATION_RETRY_TIMES", "20")
    )
    if segmentation_retry_times < 1:
        raise ValueError("PAW_SEGMENTATION_RETRY_TIMES must be at least 1")
    video_id_mapping_json = f"{data_dir}/gemini_video_id_mapping_zhuoran_api.json"
    video_filenames = sorted(
        f for f in os.listdir(data_dir) if f.endswith("_processed")
    )

    contact_segmentation_dir = os.path.join(data_dir, output_name + "_contact")
    semantic_segmentation_dir = os.path.join(data_dir, output_name + "_semantic")
    os.makedirs(contact_segmentation_dir, exist_ok=True)
    os.makedirs(semantic_segmentation_dir, exist_ok=True)
    domain_examples, domain_examples_str, domain_examples_fingerprint = (
        _load_optional_domain_examples(domain_examples_path)
    )
    (
        semantic_review_feedback,
        semantic_review_feedback_fingerprint,
        resolved_semantic_review_feedback_path,
    ) = _load_optional_semantic_review_feedback(
        semantic_review_feedback_path
    )
    try:
        object_vocabulary = build_temporal_segmentation_object_vocabulary(
            data_dir,
            manual_contact_version_name,
        )
        object_vocabulary = _extend_object_vocabulary_with_explicit_examples(
            object_vocabulary, domain_examples
        )
    except Exception as exc:
        raise RuntimeError(
            "Temporal segmentation preflight failed:\n- " + str(exc)
        ) from exc
    object_validation_context = _closed_object_vocabulary_validation_context(
        object_vocabulary, domain_examples
    )
    object_vocabulary_str = json.dumps(object_vocabulary, indent=4)
    segmentation_manifest_path = os.path.join(
        data_dir, f"{output_name}_manifest.json"
    )
    segmentation_identity = {
        "version": "general-purpose-typed-bimanual-segmentation-v1",
        "model": _TEMPORAL_SEGMENTATION_MODEL,
        "low_level_prompt_hash": _sha256_text(
            low_level_contact_segmentation_general_purpose
            + domain_examples_str
        ),
        "high_level_prompt_hash": _sha256_text(
            high_level_semantic_action_segmentation_bimanual_general_purpose
            + domain_examples_str
        ),
        "object_vocabulary_sha256": _sha256_text(
            _stable_json_dumps(object_vocabulary)
        ),
        "domain_examples_fingerprint": domain_examples_fingerprint,
        "domain_examples_mode": (
            "explicit_user_file" if domain_examples_path else "none"
        ),
        "domain_examples_path": (
            os.path.abspath(os.path.expanduser(domain_examples_path))
            if domain_examples_path
            else None
        ),
        "semantic_review_feedback_fingerprint": (
            semantic_review_feedback_fingerprint
        ),
        "semantic_review_feedback_mode": (
            "explicit_review_file"
            if semantic_review_feedback_path
            else "none"
        ),
        "semantic_review_feedback_path": (
            resolved_semantic_review_feedback_path
        ),
    }
    trusted_contact_manifest = None
    trusted_segmentation_manifest = None
    if os.path.exists(segmentation_manifest_path):
        try:
            with open(segmentation_manifest_path) as file:
                candidate_manifest = json.load(file)
            if not isinstance(candidate_manifest.get("videos"), dict):
                raise ValueError("segmentation manifest videos must be an object")
            low_level_identity_keys = {
                "version",
                "model",
                "low_level_prompt_hash",
                "object_vocabulary_sha256",
                "domain_examples_fingerprint",
                "domain_examples_mode",
                "domain_examples_path",
            }
            for key in low_level_identity_keys:
                value = segmentation_identity[key]
                if candidate_manifest.get(key) != value:
                    raise ValueError(
                        f"low-level segmentation manifest {key} is stale"
                    )
            trusted_contact_manifest = candidate_manifest
            for key, value in segmentation_identity.items():
                if candidate_manifest.get(key) != value:
                    raise ValueError(
                        f"high-level segmentation manifest {key} is stale"
                    )
            trusted_segmentation_manifest = candidate_manifest
        except Exception as exc:
            print(f"Existing segmentation manifest is stale: {exc}")

    def _build_segmentation_manifest(video_names):
        return {
            **segmentation_identity,
            "video_count": len(video_names),
            "videos": {
                video_name: {
                    "manual_contact_sha256": _sha256_file(
                        os.path.join(
                            data_dir,
                            manual_contact_version_name,
                            f"{video_name}_contact_manual.json",
                        )
                    ),
                    "contact_sha256": _sha256_file(
                        os.path.join(
                            contact_segmentation_dir, f"{video_name}.json"
                        )
                    ),
                    "semantic_sha256": _sha256_file(
                        os.path.join(
                            semantic_segmentation_dir, f"{video_name}.json"
                        )
                    ),
                }
                for video_name in sorted(video_names)
            },
        }

    def _ready_manifest_video_names(fallback_names):
        """Preserve full-domain provenance during a targeted semantic rerun."""
        ready_names = []
        for frame_dir_name in video_filenames:
            video_name = frame_dir_name.split("_processed")[0]
            required_paths = (
                os.path.join(
                    data_dir,
                    manual_contact_version_name,
                    f"{video_name}_contact_manual.json",
                ),
                os.path.join(contact_segmentation_dir, f"{video_name}.json"),
                os.path.join(semantic_segmentation_dir, f"{video_name}.json"),
            )
            if all(os.path.isfile(path) for path in required_paths):
                ready_names.append(video_name)
        return sorted(ready_names or fallback_names)

    targets = []
    selected_video_base_names = []
    preflight_errors = []
    for video_filename in video_filenames:
        video_base_name = video_filename.split("_processed")[0]
        if TARGET_VIDEOS and video_base_name not in TARGET_VIDEOS:
            continue
        selected_video_base_names.append(video_base_name)
        contact_path = os.path.join(
            contact_segmentation_dir, f"{video_base_name}.json"
        )
        semantic_path = os.path.join(
            semantic_segmentation_dir, f"{video_base_name}.json"
        )
        manual_contact_annotation_path = os.path.join(
            data_dir,
            manual_contact_version_name,
            f"{video_base_name}_contact_manual.json",
        )
        manifest_video = (
            trusted_segmentation_manifest.get("videos", {}).get(video_base_name)
            if isinstance(trusted_segmentation_manifest, dict)
            else None
        )
        if (
            manifest_video
            and os.path.exists(contact_path)
            and os.path.exists(semantic_path)
            and os.path.exists(manual_contact_annotation_path)
        ):
            try:
                if manifest_video.get("manual_contact_sha256") != _sha256_file(
                    manual_contact_annotation_path
                ):
                    raise ValueError("manual contact fingerprint is stale")
                if manifest_video.get("contact_sha256") != _sha256_file(
                    contact_path
                ):
                    raise ValueError("low-level output fingerprint is stale")
                if manifest_video.get("semantic_sha256") != _sha256_file(
                    semantic_path
                ):
                    raise ValueError("high-level output fingerprint is stale")
                with open(manual_contact_annotation_path) as file:
                    manual_contact_annotation = json.load(file)
                hand_object_contacts = [
                    contact
                    for contact in manual_contact_annotation
                    if contact.get("type") == "hand-object"
                ]
                object_object_contacts = [
                    contact
                    for contact in manual_contact_annotation
                    if contact.get("type") == "object-object"
                ]
                with open(contact_path) as file:
                    existing_contact_segments = json.load(file)
                with open(semantic_path) as file:
                    existing_semantic_segments = json.load(file)
                canonical_contact_segments = _apply_explicit_object_aliases(
                    existing_contact_segments,
                    domain_examples,
                    object_vocabulary,
                )
                canonical_semantic_segments = _apply_explicit_object_aliases(
                    existing_semantic_segments,
                    domain_examples,
                    object_vocabulary,
                )
                validate_low_level_contact_segmentation(
                    canonical_contact_segments,
                    hand_object_contacts,
                    object_object_contacts,
                    object_validation_context,
                )
                validate_high_level_semantic_segmentation(
                    canonical_semantic_segments,
                    canonical_contact_segments,
                    object_object_contacts,
                    object_validation_context,
                )
                if canonical_contact_segments != existing_contact_segments:
                    _write_json_atomically(contact_path, canonical_contact_segments)
                if canonical_semantic_segments != existing_semantic_segments:
                    _write_json_atomically(semantic_path, canonical_semantic_segments)
                print(
                    f"Video [{video_base_name}] validated contact and semantic "
                    "segmentation already exist, skipping"
                )
                continue
            except Exception as exc:
                print(
                    f"[{video_base_name}] Existing segmentation will be "
                    f"regenerated: {exc}"
                )

        original_video_path = os.path.join(data_dir, f"{video_base_name}_fps_20.mp4")
        if not os.path.exists(original_video_path):
            preflight_errors.append(
                f"[{video_base_name}] Video does not exist: {original_video_path}"
            )
            continue
        targets.append(video_base_name)

    available_video_base_names = {
        video_filename.split("_processed")[0]
        for video_filename in video_filenames
    }
    unknown_review_videos = sorted(
        set(semantic_review_feedback) - available_video_base_names
    )
    if unknown_review_videos:
        preflight_errors.append(
            "Semantic review feedback contains videos outside the available input set: "
            + ", ".join(unknown_review_videos)
        )

    if preflight_errors:
        raise RuntimeError(
            "Hierarchical segmentation preflight failed:\n"
            + "\n".join(preflight_errors)
        )
    if not targets:
        print("No videos to process; all selected outputs are validator-complete.")
        audit_typed_bimanual_segmentation_domain(
            data_dir,
            output_name,
            manual_contact_version_name=manual_contact_version_name,
            expected_video_count=(
                len(selected_video_base_names) if not TARGET_VIDEOS else None
            ),
            domain_examples_path=domain_examples_path,
        )
        _write_json_atomically(
            segmentation_manifest_path,
            _build_segmentation_manifest(
                _ready_manifest_video_names(selected_video_base_names)
            ),
        )
        return

    uploaded_video_ids = {}

    def _remember_uploaded_video(video_base_name, video_id):
        uploaded_video_ids[video_base_name] = video_id

    def _process_one_video(video_base_name: str):
        original_video_path = os.path.join(data_dir, f"{video_base_name}_fps_20.mp4")
        if not os.path.exists(original_video_path):
            raise FileNotFoundError(f"Video {original_video_path} does not exist")

        video_frame_dir = os.path.join(data_dir, f"{video_base_name}_processed")

        if new_fps is None:
            video_id = upload_video_to_gemini(original_video_path, video_id_mapping_json)
        else:
            new_video_path = os.path.join(data_dir, f"{video_base_name}_fps_{new_fps}.mp4")
            if not os.path.exists(new_video_path):
                print(f"[{video_base_name}] Video {new_video_path} does not exist, creating it")
                frames = load_frames_from_folder(video_frame_dir)
                compile_frames(frames, new_video_path, new_fps)
            else:
                print(f"[{video_base_name}] Video {new_video_path} already exists, skipping")
            if compress_video:
                if downsample_video:
                    compressed_video_path = os.path.join(
                        data_dir,
                        f"{video_base_name}_fps_{new_fps}_downsp_{downsample_video_fps}_compressed_crf_{compress_video_crf}.mp4",
                    )
                    if not os.path.exists(compressed_video_path):
                        compress_and_downsample_video_with_ffmpeg(
                            new_video_path, compressed_video_path, crf=compress_video_crf, fps=downsample_video_fps
                        )
                    else:
                        print(f"[{video_base_name}] Compressed and downsampled video already exists, skipping")
                else:
                    compressed_video_path = os.path.join(
                        data_dir, f"{video_base_name}_fps_{new_fps}_compressed_crf_{compress_video_crf}.mp4"
                    )
                    if not os.path.exists(compressed_video_path):
                        compress_video_with_ffmpeg(new_video_path, compressed_video_path, crf=compress_video_crf)
                    else:
                        print(f"[{video_base_name}] Compressed video already exists, skipping")
                new_video_path = compressed_video_path
            video_id = upload_video_to_gemini(new_video_path, video_id_mapping_json)

        _remember_uploaded_video(video_base_name, video_id)

        manual_contact_annotation_path = os.path.join(
            data_dir, manual_contact_version_name, f"{video_base_name}_contact_manual.json"
        )
        assert os.path.exists(manual_contact_annotation_path), (
            f"Manual contact annotation not found: {manual_contact_annotation_path}. Please create manual annotations first."
        )

        print(f"[{video_base_name}] Loading manual contact annotation from {manual_contact_annotation_path}")
        with open(manual_contact_annotation_path, "r") as f:
            manual_contact_annotation = json.load(f)

        hand_object_contacts = [c for c in manual_contact_annotation if c.get("type") == "hand-object"]
        object_object_contacts = [c for c in manual_contact_annotation if c.get("type") == "object-object"]

        hand_object_contact_annotation_str = json.dumps(hand_object_contacts, indent=4)
        object_object_contact_annotation_str = json.dumps(object_object_contacts, indent=4)

        # Contact segmentation with retry logic. A validator-complete contact
        # result is reusable even when the paired semantic result is missing,
        # which makes semantic-only retries deterministic and avoids duplicate
        # low-level model calls after an interruption.
        retry_times = segmentation_retry_times
        segment_content = None
        contact_validation_feedback = ""
        contact_output_path = os.path.join(
            contact_segmentation_dir, f"{video_base_name}.json"
        )
        contact_manifest_video = (
            trusted_contact_manifest.get("videos", {}).get(video_base_name)
            if isinstance(trusted_contact_manifest, dict)
            else None
        )
        if contact_manifest_video and os.path.exists(contact_output_path):
            try:
                if contact_manifest_video.get(
                    "manual_contact_sha256"
                ) != _sha256_file(manual_contact_annotation_path):
                    raise ValueError("manual contact fingerprint is stale")
                if contact_manifest_video.get("contact_sha256") != _sha256_file(
                    contact_output_path
                ):
                    raise ValueError("low-level output fingerprint is stale")
                with open(contact_output_path) as file:
                    segment_content = json.load(file)
                canonical_segment_content = _apply_explicit_object_aliases(
                    segment_content,
                    domain_examples,
                    object_vocabulary,
                )
                validate_low_level_contact_segmentation(
                    canonical_segment_content,
                    hand_object_contacts,
                    object_object_contacts,
                    object_validation_context,
                )
                if canonical_segment_content != segment_content:
                    _write_json_atomically(
                        contact_output_path,
                        canonical_segment_content,
                    )
                segment_content = canonical_segment_content
                print(
                    f"[{video_base_name}] Reusing validator-complete contact segmentation"
                )
            except Exception as exc:
                print(
                    f"[{video_base_name}] Existing contact segmentation will be "
                    f"regenerated: {exc}"
                )
                segment_content = None

        if segment_content is None:
            contact_previous_output = None
            for attempt in range(retry_times):
                response = None
                attempt_output = None
                try:
                    print(f"[{video_base_name}] Contact segmentation attempt {attempt + 1}/{retry_times}")
                    response = query_gemini(
                        video_id,
                        _with_validation_feedback(
                            low_level_contact_segmentation_general_purpose.format(
                                hand_object_contact_annotation=hand_object_contact_annotation_str,
                                object_object_contact_annotation=object_object_contact_annotation_str,
                                object_vocabulary=object_vocabulary_str,
                                domain_examples=domain_examples_str,
                            ),
                            contact_validation_feedback,
                            contact_previous_output,
                        ),
                        model=_TEMPORAL_SEGMENTATION_MODEL,
                        verbose=False,
                        # thinking_budget=0,
                    )
                    attempt_output = _apply_explicit_object_aliases(
                        parse_json(response.text),
                        domain_examples,
                        object_vocabulary,
                    )
                    segment_content = complete_low_level_contact_boundary_events(
                        complete_low_level_coincident_manual_contacts(
                            complete_low_level_trailing_move_free(
                                attempt_output,
                                hand_object_contacts,
                                object_object_contacts,
                            ),
                            hand_object_contacts,
                        ),
                        hand_object_contacts,
                    )
                    attempt_output = segment_content
                    validate_low_level_contact_segmentation(
                        segment_content,
                        hand_object_contacts,
                        object_object_contacts,
                        object_validation_context,
                    )
                    _write_json_atomically(
                        contact_output_path,
                        segment_content,
                    )
                    print(f"[{video_base_name}] Contact segmentation completed")
                    break
                except Exception as e:
                    if attempt_output is not None:
                        contact_previous_output = attempt_output
                    elif response is not None:
                        contact_previous_output = getattr(response, "text", None)
                    segment_content = None
                    if isinstance(e, ValueError):
                        contact_validation_feedback = str(e)
                    print(f"[{video_base_name}] Error in contact segmentation attempt {attempt + 1}: {e}")
                    if _is_nonretryable_api_error(e):
                        raise
                    if attempt == retry_times - 1:
                        raise
                    continue

        if not segment_content:
            raise ValueError(f"Contact segmentation failed for {video_base_name}")

        unimanual_contact_episodes = build_unimanual_contact_episodes(
            segment_content,
            object_object_contacts,
        )
        unimanual_contact_episodes_str = json.dumps(unimanual_contact_episodes, indent=4)

        retry_times = segmentation_retry_times
        semantic_segment_content = None
        semantic_validation_feedback = ""
        semantic_previous_output = None
        video_review_feedback = semantic_review_feedback.get(
            video_base_name, []
        )
        current_semantic_output = None
        semantic_output_path = os.path.join(
            semantic_segmentation_dir, f"{video_base_name}.json"
        )
        if video_review_feedback and os.path.exists(semantic_output_path):
            try:
                with open(semantic_output_path) as file:
                    current_semantic_output = json.load(file)
                current_semantic_output = _apply_explicit_object_aliases(
                    current_semantic_output,
                    domain_examples,
                    object_vocabulary,
                )
                validate_high_level_semantic_segmentation(
                    current_semantic_output,
                    segment_content,
                    object_object_contacts,
                    object_validation_context,
                )
            except Exception as exc:
                print(
                    f"[{video_base_name}] Existing semantic output cannot be "
                    f"used as the review repair baseline: {exc}"
                )
                current_semantic_output = None
        for attempt in range(retry_times):
            response = None
            attempt_output = None
            try:
                print(f"[{video_base_name}] Semantic segmentation attempt {attempt + 1}/{retry_times}")
                contact_primitives_str = json.dumps(segment_content, indent=4)
                semantic_prompt = (
                    high_level_semantic_action_segmentation_bimanual_general_purpose.format(
                        contact_primitives=contact_primitives_str,
                        hand_object_contact_annotation=hand_object_contact_annotation_str,
                        object_object_contact_annotation=object_object_contact_annotation_str,
                        unimanual_contact_episodes=unimanual_contact_episodes_str,
                        object_vocabulary=object_vocabulary_str,
                        domain_examples=domain_examples_str,
                    )
                )
                semantic_prompt = _with_semantic_review_feedback(
                    semantic_prompt,
                    video_base_name,
                    video_review_feedback,
                    current_semantic_output if attempt == 0 else None,
                )
                response = query_gemini(
                    video_id,
                    _with_validation_feedback(
                        semantic_prompt,
                        semantic_validation_feedback,
                        semantic_previous_output,
                    ),
                    model=_TEMPORAL_SEGMENTATION_MODEL,
                    verbose=False,
                    # temperature=0.1,
                    # thinking_budget=0,
                )
                attempt_output = _apply_explicit_object_aliases(
                    parse_json(response.text),
                    domain_examples,
                    object_vocabulary,
                )
                semantic_segment_content = canonicalize_high_level_contact_primitives(
                    attempt_output,
                    segment_content,
                    object_object_contacts,
                )
                attempt_output = semantic_segment_content
                validate_high_level_semantic_segmentation(
                    semantic_segment_content,
                    segment_content,
                    object_object_contacts,
                    object_validation_context,
                )
                _write_json_atomically(
                    os.path.join(
                        semantic_segmentation_dir, f"{video_base_name}.json"
                    ),
                    semantic_segment_content,
                )
                print(f"[{video_base_name}] Semantic segmentation completed")
                break
            except Exception as e:
                if attempt_output is not None:
                    semantic_previous_output = attempt_output
                elif response is not None:
                    semantic_previous_output = getattr(response, "text", None)
                if (
                    os.environ.get(
                        "PAW_PERSIST_SEGMENTATION_FAILURES", "0"
                    )
                    == "1"
                ):
                    failure_dir = os.path.join(
                        data_dir, f"{output_name}_failed_attempts"
                    )
                    os.makedirs(failure_dir, exist_ok=True)
                    _write_json_atomically(
                        os.path.join(
                            failure_dir,
                            f"{video_base_name}_semantic_attempt_"
                            f"{attempt + 1:02d}.json",
                        ),
                        {
                            "video": video_base_name,
                            "attempt": attempt + 1,
                            "model": _TEMPORAL_SEGMENTATION_MODEL,
                            "validation_error": str(e),
                            "canonicalized_attempt": attempt_output,
                        },
                    )
                semantic_segment_content = None
                if isinstance(e, ValueError):
                    semantic_validation_feedback = str(e)
                print(f"[{video_base_name}] Error in semantic segmentation attempt {attempt + 1}: {e}")
                if _is_nonretryable_api_error(e):
                    raise
                if attempt == retry_times - 1:
                    raise
                continue

        if not semantic_segment_content:
            raise ValueError(f"Semantic segmentation failed for {video_base_name}")

    async def _runner():
        sem = asyncio.Semaphore(max_concurrency)
        error_logs = []

        async def _wrapped(video_base_name: str):
            async with sem:
                try:
                    await asyncio.to_thread(_process_one_video, video_base_name)
                except Exception as e:
                    error_msg = f"[{video_base_name}] Error: {e}"
                    print(error_msg)
                    error_logs.append(error_msg)
                finally:
                    video_id = uploaded_video_ids.pop(video_base_name, None)
                    if video_id is not None:
                        try:
                            await asyncio.to_thread(
                                remove_video_from_gemini,
                                video_id,
                                video_id_mapping_json,
                            )
                        except Exception as exc:
                            error_msg = (
                                f"[{video_base_name}] Error releasing Gemini "
                                f"video {video_id.name}: {exc}"
                            )
                            print(error_msg)
                            error_logs.append(error_msg)

        tasks = [_wrapped(v) for v in targets]
        await asyncio.gather(*tasks)
        return error_logs

    print(f"Starting async hierarchical segmentation for {len(targets)} videos with concurrency={max_concurrency}")
    error_logs = asyncio.run(_runner())
    # Persist error logs if any
    if error_logs:
        log_path = os.path.join(data_dir, "segmentation_error_logs.txt")
        try:
            with open(log_path, "w") as f:
                for line in error_logs:
                    f.write(f"{line}\n")
            print(f"Saved segmentation error logs to {log_path}")
        except Exception as e:
            print(f"Failed to write segmentation error logs: {e}")
        raise RuntimeError(
            f"Typed hierarchical segmentation failed for "
            f"{len(error_logs)} video(s)"
        )
    audit_typed_bimanual_segmentation_domain(
        data_dir,
        output_name,
        manual_contact_version_name=manual_contact_version_name,
        expected_video_count=(
            len(selected_video_base_names) if not TARGET_VIDEOS else None
        ),
        domain_examples_path=domain_examples_path,
    )
    _write_json_atomically(
        segmentation_manifest_path,
        _build_segmentation_manifest(
            _ready_manifest_video_names(selected_video_base_names)
        ),
    )
    print("Async hierarchical segmentation completed.")


def audit_typed_bimanual_segmentation_domain(
    data_dir,
    output_name,
    manual_contact_version_name="manual_contact_annotation",
    expected_video_count=None,
    require_manipulation_only=False,
    task_domain_ontology_path=None,
    domain_examples_path=None,
):
    """Audit every low/high-level result and the domain-wide output coverage."""
    if task_domain_ontology_path is not None:
        raise ValueError(
            "task_domain_ontology_path is no longer supported by the "
            "general-purpose temporal pipeline; object identities are derived "
            "only from converted manual contact annotations"
        )
    source_stems = sorted(
        filename[: -len("_processed")]
        for filename in os.listdir(data_dir)
        if filename.endswith("_processed")
        and os.path.isdir(os.path.join(data_dir, filename))
    )
    if TARGET_VIDEOS:
        source_stems = [
            stem for stem in source_stems if stem in TARGET_VIDEOS
        ]
    if expected_video_count is not None and len(source_stems) != expected_video_count:
        raise RuntimeError(
            f"Expected {expected_video_count} processed videos, found {len(source_stems)}"
        )

    contact_dir = os.path.join(data_dir, output_name + "_contact")
    semantic_dir = os.path.join(data_dir, output_name + "_semantic")
    manual_dir = os.path.join(data_dir, manual_contact_version_name)
    object_vocabulary = build_temporal_segmentation_object_vocabulary(
        data_dir,
        manual_contact_version_name,
    )
    domain_examples, _, _ = _load_optional_domain_examples(
        domain_examples_path
    )
    object_vocabulary = _extend_object_vocabulary_with_explicit_examples(
        object_vocabulary, domain_examples
    )
    object_validation_context = _closed_object_vocabulary_validation_context(
        object_vocabulary, domain_examples
    )
    errors = []
    expected_files = {f"{stem}.json" for stem in source_stems}
    for label, directory in (("contact", contact_dir), ("semantic", semantic_dir)):
        actual_files = {
            filename
            for filename in os.listdir(directory)
            if filename.endswith(".json")
        } if os.path.isdir(directory) else set()
        if TARGET_VIDEOS:
            actual_files &= expected_files
        if actual_files != expected_files:
            errors.append(
                f"{label} output coverage mismatch: "
                f"missing={sorted(expected_files - actual_files)}, "
                f"extra={sorted(actual_files - expected_files)}"
            )

    totals = Counter()
    per_video = {}
    fingerprints = {}
    for stem in source_stems:
        contact_path = os.path.join(contact_dir, f"{stem}.json")
        semantic_path = os.path.join(semantic_dir, f"{stem}.json")
        manual_path = os.path.join(
            manual_dir, f"{stem}_contact_manual.json"
        )
        try:
            with open(contact_path) as file:
                contact_segments = json.load(file)
            with open(semantic_path) as file:
                semantic_segments = json.load(file)
            with open(manual_path) as file:
                manual_contacts = json.load(file)
        except Exception as exc:
            errors.append(f"[{stem}] segmentation audit read failure: {exc}")
            continue

        hand_object_contacts = [
            contact
            for contact in manual_contacts
            if contact.get("type") == "hand-object"
        ]
        object_object_contacts = [
            contact
            for contact in manual_contacts
            if contact.get("type") == "object-object"
        ]
        try:
            validate_low_level_contact_segmentation(
                contact_segments,
                hand_object_contacts,
                object_object_contacts,
                object_validation_context,
            )
            validate_high_level_semantic_segmentation(
                semantic_segments,
                contact_segments,
                object_object_contacts,
                object_validation_context,
            )
        except Exception as exc:
            errors.append(f"[{stem}] invariant validation failed: {exc}")
            continue

        video_counts = Counter()
        for index, action in enumerate(semantic_segments):
            action_type = action.get("action_type")
            video_counts[f"top_level_{action_type}"] += 1
            totals[f"top_level_{action_type}"] += 1
            hands = action.get("hands")
            if hands == "both":
                bimanual_type = action.get("bimanual_type")
                video_counts[f"bimanual_{bimanual_type}"] += 1
                totals[f"bimanual_{bimanual_type}"] += 1
                nested_actions = action.get("unimanual_actions", {})
                for nested_key in ("left_hand", "right_hand"):
                    nested = nested_actions.get(nested_key, {})
                    nested_type = nested.get("action_type")
                    video_counts[f"nested_{nested_type}"] += 1
                    totals[f"nested_{nested_type}"] += 1
                    if require_manipulation_only and nested_type != "manipulation":
                        errors.append(
                            f"[{stem}] semantic[{index}].{nested_key} is "
                            f"{nested_type!r}; this domain contains only manipulation actions"
                        )
            else:
                video_counts[f"standalone_{hands}"] += 1
                totals[f"standalone_{hands}"] += 1
            if require_manipulation_only and action_type != "manipulation":
                errors.append(
                    f"[{stem}] semantic[{index}] is {action_type!r}; "
                    "this domain contains only manipulation actions"
                )

        per_video[stem] = {
            "top_level_segments": len(semantic_segments),
            **dict(sorted(video_counts.items())),
        }
        fingerprints[stem] = {
            "manual_contact_sha256": _sha256_file(manual_path),
            "contact_segmentation_sha256": _sha256_file(contact_path),
            "semantic_segmentation_sha256": _sha256_file(semantic_path),
        }

    if errors:
        raise RuntimeError(
            "Typed-bimanual domain segmentation audit failed:\n- "
            + "\n- ".join(errors[:100])
        )

    report = {
        "schema_version": 1,
        "output_name": output_name,
        "video_count": len(source_stems),
        "require_manipulation_only": require_manipulation_only,
        "totals": dict(sorted(totals.items())),
        "per_video": per_video,
        "fingerprints": fingerprints,
    }
    audit_path = os.path.join(
        data_dir, f"{output_name}_domain_audit.json"
    )
    _write_json_atomically(audit_path, report)
    print(
        "Typed-bimanual domain segmentation audit passed: "
        + json.dumps(
            {
                "videos": report["video_count"],
                **report["totals"],
            },
            sort_keys=True,
        )
    )
    return report


def canonicalize_temporal_segmentation_object_aliases(
    data_dir,
    output_name,
    manual_contact_version_name="manual_contact_annotation",
    domain_examples_path=None,
):
    """Apply only explicit object aliases to a complete validated corpus.

    This is an atomic, auditable migration for model-generated prose. It never
    changes timestamps, schemas, action types, contact evidence, or any value
    except strings containing user-supplied aliases.
    """
    if domain_examples_path is None:
        raise ValueError(
            "domain_examples_path is required for explicit alias canonicalization"
        )
    domain_examples, _, domain_examples_fingerprint = (
        _load_optional_domain_examples(domain_examples_path)
    )
    object_vocabulary = build_temporal_segmentation_object_vocabulary(
        data_dir, manual_contact_version_name
    )
    object_vocabulary = _extend_object_vocabulary_with_explicit_examples(
        object_vocabulary, domain_examples
    )
    aliases = _explicit_object_aliases(domain_examples, object_vocabulary)
    if not aliases:
        raise ValueError("The explicit domain examples contain no required aliases")
    validation_context = _closed_object_vocabulary_validation_context(
        object_vocabulary, domain_examples
    )
    contact_dir = os.path.join(data_dir, output_name + "_contact")
    semantic_dir = os.path.join(data_dir, output_name + "_semantic")
    manual_dir = os.path.join(data_dir, manual_contact_version_name)
    manifest_path = os.path.join(data_dir, f"{output_name}_manifest.json")
    if not os.path.exists(manifest_path):
        raise ValueError(f"Segmentation manifest does not exist: {manifest_path}")
    with open(manifest_path) as file:
        source_manifest = json.load(file)
    if source_manifest.get("version") != (
        "general-purpose-typed-bimanual-segmentation-v1"
    ):
        raise ValueError("Alias canonicalization requires the current segmentation schema")

    def _changed_string_paths(before, after, path="$"):
        if isinstance(before, dict) and isinstance(after, dict):
            paths = []
            for key in before:
                paths.extend(
                    _changed_string_paths(
                        before[key], after[key], f"{path}.{key}"
                    )
                )
            return paths
        if isinstance(before, list) and isinstance(after, list):
            paths = []
            for index, (left, right) in enumerate(zip(before, after)):
                paths.extend(
                    _changed_string_paths(left, right, f"{path}[{index}]")
                )
            return paths
        if isinstance(before, str) and isinstance(after, str) and before != after:
            return [path]
        if before != after:
            raise ValueError(
                f"Alias canonicalization changed a non-string value at {path}"
            )
        return []

    staged = {}
    file_records = {}
    stems = sorted(source_manifest.get("videos", {}))
    for stem in stems:
        manual_path = os.path.join(manual_dir, f"{stem}_contact_manual.json")
        contact_path = os.path.join(contact_dir, f"{stem}.json")
        semantic_path = os.path.join(semantic_dir, f"{stem}.json")
        with open(manual_path) as file:
            manual_contacts = json.load(file)
        with open(contact_path) as file:
            contact_before = json.load(file)
        with open(semantic_path) as file:
            semantic_before = json.load(file)
        contact_after = _apply_explicit_object_aliases(
            contact_before, domain_examples, object_vocabulary
        )
        semantic_after = _apply_explicit_object_aliases(
            semantic_before, domain_examples, object_vocabulary
        )
        hand_contacts = [
            contact
            for contact in manual_contacts
            if contact.get("type") == "hand-object"
        ]
        object_contacts = [
            contact
            for contact in manual_contacts
            if contact.get("type") == "object-object"
        ]
        validate_low_level_contact_segmentation(
            contact_after,
            hand_contacts,
            object_contacts,
            validation_context,
        )
        validate_high_level_semantic_segmentation(
            semantic_after,
            contact_after,
            object_contacts,
            validation_context,
        )
        contact_paths = _changed_string_paths(contact_before, contact_after)
        semantic_paths = _changed_string_paths(semantic_before, semantic_after)
        staged[contact_path] = contact_after
        staged[semantic_path] = semantic_after
        file_records[stem] = {
            "contact_before_sha256": _sha256_file(contact_path),
            "semantic_before_sha256": _sha256_file(semantic_path),
            "contact_changed_string_count": len(contact_paths),
            "semantic_changed_string_count": len(semantic_paths),
            "contact_changed_paths": contact_paths,
            "semantic_changed_paths": semantic_paths,
        }

    source_manifest_sha256 = _sha256_file(manifest_path)
    for path, value in staged.items():
        _write_json_atomically(path, value)

    updated_manifest = copy.deepcopy(source_manifest)
    for stem in stems:
        contact_path = os.path.join(contact_dir, f"{stem}.json")
        semantic_path = os.path.join(semantic_dir, f"{stem}.json")
        updated_manifest["videos"][stem]["contact_sha256"] = _sha256_file(
            contact_path
        )
        updated_manifest["videos"][stem]["semantic_sha256"] = _sha256_file(
            semantic_path
        )
        file_records[stem]["contact_after_sha256"] = _sha256_file(contact_path)
        file_records[stem]["semantic_after_sha256"] = _sha256_file(semantic_path)
    report_path = os.path.join(
        data_dir,
        f"{output_name}_object_alias_canonicalization_"
        f"{domain_examples_fingerprint[:12]}_report.json",
    )
    report = {
        "version": "explicit-object-alias-canonicalization-v1",
        "source_segmentation_manifest_sha256": source_manifest_sha256,
        "domain_examples_path": os.path.abspath(
            os.path.expanduser(domain_examples_path)
        ),
        "domain_examples_fingerprint": domain_examples_fingerprint,
        "aliases": aliases,
        "video_count": len(stems),
        "changed_contact_string_count": sum(
            record["contact_changed_string_count"]
            for record in file_records.values()
        ),
        "changed_semantic_string_count": sum(
            record["semantic_changed_string_count"]
            for record in file_records.values()
        ),
        "files": file_records,
    }
    _write_json_atomically(report_path, report)
    updated_manifest["postprocessing"] = {
        "version": report["version"],
        "source_segmentation_manifest_sha256": source_manifest_sha256,
        "domain_examples_fingerprint": domain_examples_fingerprint,
        "report_path": report_path,
        "report_sha256": _sha256_file(report_path),
    }
    _write_json_atomically(manifest_path, updated_manifest)
    audit_typed_bimanual_segmentation_domain(
        data_dir,
        output_name,
        manual_contact_version_name=manual_contact_version_name,
        expected_video_count=len(stems),
        domain_examples_path=domain_examples_path,
    )
    return report


def visualize_segments(data_dir=None, segmentation_version_name="temporal_segmentation_gemini_2.5_fps_20_hierarchical_semantic", new_fps=20):
    """
    Create annotated video segments from temporal segmentation results.

    Args:
        data_dir: Directory containing video files and segmentation results
        segmentation_version_name: Name of the segmentation results directory
        new_fps: FPS for video processing and output

    Creates:
        Annotated video segments with overlaid text showing segment information
        (action type, objects, descriptions, etc.) for each temporal segment.
    """

    video_id_mapping_json = f"{data_dir}/gemini_video_id_mapping_zhuoran_api.json"
    video_filenames = sorted(
        f for f in os.listdir(data_dir) if f.endswith("_processed")
    )
    segmentation_dir = os.path.join(data_dir, segmentation_version_name)

    segmentation_version_name = os.path.basename(segmentation_dir)

    # save the segment frames to a video
    segmentation_visualization_dir = os.path.join(data_dir, f"visualization_{segmentation_version_name}")
    if os.path.exists(segmentation_visualization_dir):
        shutil.rmtree(segmentation_visualization_dir)
    os.makedirs(segmentation_visualization_dir, exist_ok=True)

    for video_filename in video_filenames:
        video_base_name = video_filename.split("_processed")[0]

        if TARGET_VIDEOS and video_base_name not in TARGET_VIDEOS:
            continue

        original_video_path = os.path.join(data_dir, f"{video_base_name}_fps_20.mp4")
        if not os.path.exists(original_video_path):
            print(f"Video {original_video_path} does not exist, skipping")
            continue

        segmentation_json_file = os.path.join(segmentation_dir, f"{video_base_name}.json")
        if not os.path.exists(segmentation_json_file):
            print(f"Segmentation json file {segmentation_json_file} does not exist, skipping")
            continue

        print("processing video: ", video_base_name)

        original_video_path = os.path.join(data_dir, f"{video_base_name}_fps_{new_fps}.mp4")
        video_frame_dir = os.path.join(data_dir, f"{video_base_name}_processed")
        fps = get_video_fps(original_video_path)
        print("fps: ", fps)
        frames = load_frames_from_folder(video_frame_dir)

        temporal_segments = json.load(open(segmentation_json_file))
        if "left_hand" in temporal_segments:
            num_left_hand_segments = len(temporal_segments["left_hand"])
            num_right_hand_segments = len(temporal_segments["right_hand"])
            temporal_segments = temporal_segments["left_hand"] + temporal_segments["right_hand"]
            video_segmentation_visualization_path_left_hand = os.path.join(segmentation_visualization_dir, f"{video_base_name}", "left_hand")
            video_segmentation_visualization_path_right_hand = os.path.join(segmentation_visualization_dir, f"{video_base_name}", "right_hand")
            os.makedirs(video_segmentation_visualization_path_left_hand, exist_ok=True)
            os.makedirs(video_segmentation_visualization_path_right_hand, exist_ok=True)

        video_segmentation_visualization_path = os.path.join(segmentation_visualization_dir, f"{video_base_name}")
        os.makedirs(video_segmentation_visualization_path, exist_ok=True)

        for si, segment in enumerate(temporal_segments):
            # arm = segment["arm"]
            start_time = segment["start_time"]
            end_time = segment["end_time"]
            summary = segment["summary"]
            if "primitive_type" in segment:
                hand = segment["hand"]
                object = segment["object"]
                primitive_type = segment["primitive_type"]
                if "tool" in primitive_type:
                    target_object = segment["target_object"]
                detailed_description = segment["detailed_description"]
                action_what = detailed_description["action_what"]
            else:
                hands = segment["hands"]
                primary_object = segment["primary_object"]
                action_type = segment.get("action_type", "")
                contact_primitives = segment["contact_primitives"]
                detailed_analysis = segment["detailed_analysis"]
                description = detailed_analysis["description"]
                signal = detailed_analysis["signal"]
                context = detailed_analysis["context"]

            # parse time from mm:ss to seconds
            start_time = from_mmss_to_seconds(start_time)
            end_time = from_mmss_to_seconds(end_time)
            # get the start and end frame index
            start_frame_index, end_frame_index = get_frame_indices_from_start_and_end_seconds(start_time, end_time, int(fps))

            segment_frames = frames[start_frame_index:end_frame_index]

            annotated_frames = []
            for frame in segment_frames:
                if "primitive_type" in segment:
                    if "tool" in primitive_type:
                        annotated_frame = annotate_image(frame, {
                            # "arm": arm,
                            "hand": hand,
                            "object": object,
                            "target_object": target_object,
                            "primitive_type": primitive_type,
                            "summary": summary,
                            "action_what": action_what,
                        },  font_scale=0.3, line_spacing=2, color=(255, 255, 255))
                    else:
                        annotated_frame = annotate_image(frame, {
                            # "arm": arm,
                            "hand": hand,
                            "object": object,
                            "primitive_type": primitive_type,
                            "summary": summary,
                            "action_what": action_what,
                        },  font_scale=0.3, line_spacing=2, color=(255, 255, 255))
                else:
                    annotated_frame = annotate_image(frame, {
                        # "arm": arm,
                        "hands": hands,
                        "action_type": action_type,
                        "summary": summary,
                        "primary_object": primary_object,
                        "description": description,
                        "signal": signal,
                        "context": context
                    },  font_scale=0.3, line_spacing=2, color=(255, 255, 255))
                annotated_frames.append(annotated_frame)

            # segment_video_path = os.path.join(video_segmentation_visualization_path, f"{si}.mp4")
            # compile_frames(segment_frames, segment_video_path, fps)
            if "primitive_type" in segment:
                index = si if hand == "left" else si - num_left_hand_segments
                annotated_video_path = os.path.join(video_segmentation_visualization_path_left_hand, f"{index}_annotated.mp4") if hand == "left" else os.path.join(video_segmentation_visualization_path_right_hand, f"{index}_annotated.mp4")
            else:
                annotated_video_path = os.path.join(video_segmentation_visualization_path, f"{si}_{action_type}.mp4")
            compile_frames(annotated_frames, annotated_video_path, fps)


def generate_action_description(data_dir=None, segmentation_version_name="temporal_segmentation_gemini_2.5_fps_20_hierarchical_semantic", operator_version_name="operators_o3", reasoning_effort="medium"):
    """
    Generate action operators with preconditions and effects from temporal segments.

    Args:
        data_dir: Directory containing video files and segmentation results
        segmentation_version_name: Name of the segmentation results directory
        operator_version_name: Name for the output operators directory

    Creates:
        JSON files containing action operators with preconditions and effects
        for each temporal segment, using context from surrounding segments.
    """

    video_filenames = [f for f in os.listdir(data_dir) if f.endswith("_processed")]
    segmentation_dir = os.path.join(data_dir, segmentation_version_name)
    operator_dir = os.path.join(data_dir, operator_version_name)
    os.makedirs(operator_dir, exist_ok=True)
    segmentation_version_name = os.path.basename(segmentation_dir)

    for video_filename in video_filenames:
        video_base_name = video_filename.split("_processed")[0]

        if TARGET_VIDEOS and video_base_name not in TARGET_VIDEOS:
            continue

        original_video_path = os.path.join(data_dir, f"{video_base_name}_fps_20.mp4")
        if not os.path.exists(original_video_path):
            print(f"Video {original_video_path} does not exist, skipping")
            continue

        print("Generating operators for video: ", video_base_name)
        print("-" * 20)
        operator_path = os.path.join(operator_dir, f"{video_base_name}.json")

        temporal_segments = json.load(open(os.path.join(segmentation_dir, f"{video_base_name}.json")))

        operators = []
        for si, segment in enumerate(temporal_segments):

            context_start_idxs = list(range(max(0, si - 20), si))
            context_end_idxs = list(range(si + 1, min(len(temporal_segments), si + 20)))
            context_actions = [temporal_segments[i] for i in context_start_idxs + context_end_idxs]

            # generate the string for the prompt
            prompt_dict = {
                "target_action": segment,
                "context_actions": context_actions,
            }
            task_prompt_str = json.dumps(prompt_dict, indent=4)

            # general_prompt_str = zhuoran_prompt_v6_natural_language_1
            general_prompt_str = zhuoran_prompt_v15_operator_generation

            all_prompt_str = general_prompt_str.format(input=task_prompt_str)

            retry_times = 10
            for attempt in range(retry_times):
                try:
                    # get the response from the model
                    if operator_version_name == "operators_o3":
                        response = get_chat_completions([{"role": "user", "content": all_prompt_str}], engine="o3")
                    elif operator_version_name == "operators_gpt4o":
                        response = get_chat_completions([{"role": "user", "content": all_prompt_str}], engine="gpt-4o")
                    elif operator_version_name == "operators_gpt5":
                        response = get_chat_completions([{"role": "user", "content": all_prompt_str}], engine="gpt-5.6-sol", reasoning_effort=reasoning_effort)
                    else:
                        raise ValueError(f"Operator version {operator_version_name} not supported")

                    response_text = response[0]

                    print(response_text)

                    response_dict = parse_json(response_text)
                    precondition = response_dict["precondition"]
                    effect = response_dict["effect"]

                    print(f"-" * 20)
                    print(f"precondition:")
                    for pre in precondition:
                        print(pre)
                    print(f"-" * 20)
                    print(f"effect:")
                    for ef in effect:
                        print(ef)
                    print(f"-" * 20)
                    print("\n")

                    operators.append(response_dict)
                    break

                except Exception as e:
                    print(f"Error: {e}")
                    continue
                    # import pdb; pdb.set_trace()

            # import pdb; pdb.set_trace()

        with open(operator_path, "w") as f:
            json.dump(operators, f, indent=4)


def generate_action_description_async(
    data_dir=None,
    segmentation_version_name="temporal_segmentation_gemini_2.5_fps_20_hierarchical_semantic",
    operator_version_name="operators_o3",
    reasoning_effort="medium",
    max_concurrency=4,
    writer_engine=None,
    domain_examples_path=None,
    manual_contact_version_name="manual_contact_annotation",
):
    """
    Generate typed action definitions from top-level semantic segments.

    Existing files are skipped only when every entry matches the corresponding
    standalone/coordinated/uncoordinated output contract. ``writer_engine`` can
    be supplied independently from ``operator_version_name`` so experiments can
    use versioned output directories without changing model selection.
    """
    import asyncio

    legacy_engines = {
        "operators_o3": "o3",
        "operators_gpt4o": "gpt-4o",
        "operators_gpt5": "gpt-5.6-sol",
    }
    resolved_writer_engine = writer_engine or legacy_engines.get(
        operator_version_name
    )
    if not resolved_writer_engine:
        raise ValueError(
            "writer_engine is required when operator_version_name is not one "
            f"of {sorted(legacy_engines)}"
        )

    video_filenames = sorted(
        f for f in os.listdir(data_dir) if f.endswith("_processed")
    )
    segmentation_dir = os.path.join(data_dir, segmentation_version_name)
    operator_dir = os.path.join(data_dir, operator_version_name)
    os.makedirs(operator_dir, exist_ok=True)
    if not segmentation_version_name.endswith("_semantic"):
        raise ValueError(
            "General-purpose action generation requires a semantic segmentation "
            "directory name ending in '_semantic'"
        )
    segmentation_output_name = segmentation_version_name[: -len("_semantic")]
    segmentation_manifest_path = os.path.join(
        data_dir, f"{segmentation_output_name}_manifest.json"
    )
    if not os.path.exists(segmentation_manifest_path):
        raise ValueError(
            "General-purpose typed-bimanual segmentation manifest is required "
            f"before action generation: {segmentation_manifest_path}"
        )
    with open(segmentation_manifest_path) as file:
        segmentation_manifest = json.load(file)
    if segmentation_manifest.get("version") != (
        "general-purpose-typed-bimanual-segmentation-v1"
    ):
        raise ValueError(
            "Semantic segmentation is not from the current general-purpose "
            "typed-bimanual pipeline"
        )
    _, domain_examples_str, domain_examples_fingerprint = (
        _load_optional_domain_examples(domain_examples_path)
    )

    generation_manifest_path = os.path.join(
        operator_dir, "action_definition_generation_manifest.json"
    )
    generation_identity = {
        "version": "general-purpose-typed-action-generation-v1",
        "prompt_hash": _sha256_text(
            zhuoran_prompt_general_purpose_typed_bimanual_operator_generation
            + domain_examples_str
        ),
        "writer_engine": resolved_writer_engine,
        "reasoning_effort": reasoning_effort,
        "domain_examples_fingerprint": domain_examples_fingerprint,
        "domain_examples_mode": (
            "explicit_user_file" if domain_examples_path else "none"
        ),
        "domain_examples_path": (
            os.path.abspath(os.path.expanduser(domain_examples_path))
            if domain_examples_path
            else None
        ),
        "segmentation_manifest_sha256": _sha256_file(
            segmentation_manifest_path
        ),
    }
    trusted_manifest = None
    if os.path.exists(generation_manifest_path):
        try:
            with open(generation_manifest_path) as file:
                candidate_manifest = json.load(file)
            for key, value in generation_identity.items():
                if candidate_manifest.get(key) != value:
                    raise ValueError(f"generation manifest {key} is stale")
            if not isinstance(candidate_manifest.get("videos"), dict):
                raise ValueError("generation manifest videos must be an object")
            trusted_manifest = candidate_manifest
        except Exception as exc:
            print(f"Existing action-generation manifest is stale: {exc}")

    targets = []
    selected_video_base_names = []
    for video_filename in video_filenames:
        video_base_name = video_filename.split("_processed")[0]
        if TARGET_VIDEOS and video_base_name not in TARGET_VIDEOS:
            continue
        selected_video_base_names.append(video_base_name)

        operator_path = os.path.join(operator_dir, f"{video_base_name}.json")
        segmentation_path = os.path.join(segmentation_dir, f"{video_base_name}.json")
        segmentation_video = segmentation_manifest.get("videos", {}).get(
            video_base_name
        )
        if not isinstance(segmentation_video, dict):
            raise ValueError(
                f"Segmentation manifest has no record for {video_base_name}"
            )
        if segmentation_video.get("semantic_sha256") != _sha256_file(
            segmentation_path
        ):
            raise ValueError(
                f"Segmentation manifest semantic fingerprint is stale for "
                f"{video_base_name}"
            )
        manifest_video = (
            trusted_manifest.get("videos", {}).get(video_base_name)
            if isinstance(trusted_manifest, dict)
            else None
        )
        if (
            manifest_video
            and os.path.exists(operator_path)
            and os.path.exists(segmentation_path)
        ):
            try:
                if manifest_video.get("semantic_sha256") != _sha256_file(
                    segmentation_path
                ):
                    raise ValueError("semantic input fingerprint is stale")
                if manifest_video.get("output_sha256") != _sha256_file(
                    operator_path
                ):
                    raise ValueError("operator output fingerprint is stale")
                with open(operator_path) as file:
                    existing_ops = json.load(file)
                with open(segmentation_path) as file:
                    sem_segments = json.load(file)
                if not isinstance(existing_ops, list) or len(existing_ops) != len(
                    sem_segments
                ):
                    raise ValueError(
                        "operator count does not match semantic segment count"
                    )
                cleaned_existing_ops = []
                existing_hand_predicate_removals = []
                for index, (segment, operator) in enumerate(
                    zip(sem_segments, existing_ops)
                ):
                    try:
                        validate_typed_action_definition_generation(
                            segment,
                            operator,
                        )
                        cleaned_operator, removals = (
                            remove_hand_related_predicates_from_typed_action_definition(
                                operator
                            )
                        )
                        validate_typed_action_definition_generation(
                            segment,
                            cleaned_operator,
                        )
                        cleaned_existing_ops.append(cleaned_operator)
                        existing_hand_predicate_removals.extend(
                            {
                                "operator_index": index,
                                **removal,
                            }
                            for removal in removals
                        )
                    except ValueError as exc:
                        raise ValueError(
                            f"existing operator {index} is stale or invalid: {exc}"
                        ) from exc
                if existing_hand_predicate_removals:
                    _write_json_atomically(operator_path, cleaned_existing_ops)
                    print(
                        f"[{video_base_name}] Removed "
                        f"{len(existing_hand_predicate_removals)} hand-related "
                        "predicates from the existing typed action definitions."
                    )
                validate_typed_action_definition_sequence(
                    sem_segments, cleaned_existing_ops
                )
                print(
                    f"[{video_base_name}] Typed action definitions already "
                    "complete, skipping."
                )
                continue
            except Exception as exc:
                print(
                    f"[{video_base_name}] Existing operator output will be "
                    f"regenerated: {exc}"
                )

        targets.append(video_base_name)

    if not targets:
        print("No videos to process for generate_action_description_async.")
        audit_and_repair_typed_action_definition_sequences(
            data_dir=data_dir,
            segmentation_version_name=segmentation_version_name,
            operator_version_name=operator_version_name,
            manual_contact_version_name=manual_contact_version_name,
            domain_examples_path=domain_examples_path,
            writer_engine=resolved_writer_engine,
            reasoning_effort=reasoning_effort,
            max_concurrency=max_concurrency,
        )
        audit_typed_action_definition_domain(
            data_dir,
            segmentation_version_name,
            operator_version_name,
            selected_video_base_names,
        )
        generation_manifest = {
            **generation_identity,
            "video_count": len(selected_video_base_names),
            "videos": {
                video_base_name: {
                    "semantic_sha256": _sha256_file(
                        os.path.join(
                            segmentation_dir, f"{video_base_name}.json"
                        )
                    ),
                    "output_sha256": _sha256_file(
                        os.path.join(operator_dir, f"{video_base_name}.json")
                    ),
                }
                for video_base_name in selected_video_base_names
            },
        }
        _write_json_atomically(generation_manifest_path, generation_manifest)
        return

    def _process_one_video(video_base_name: str):
        print(f"[generate_action_description_async] Processing video: {video_base_name}")
        operator_path = os.path.join(operator_dir, f"{video_base_name}.json")
        with open(
            os.path.join(segmentation_dir, f"{video_base_name}.json")
        ) as file:
            temporal_segments = json.load(file)

        def _generate_one_operator(
            si,
            *,
            initial_feedback="",
            previous_output=None,
            chain_sequence=None,
        ):
            return _generate_typed_action_definition_candidate(
                video_base_name=video_base_name,
                operator_index=si,
                temporal_segments=temporal_segments,
                domain_examples_str=domain_examples_str,
                writer_engine=resolved_writer_engine,
                reasoning_effort=reasoning_effort,
                initial_feedback=initial_feedback,
                previous_output=previous_output,
                chain_sequence=chain_sequence,
            )

        operators = [None] * len(temporal_segments)
        if trusted_manifest is not None and os.path.exists(operator_path):
            try:
                with open(operator_path) as file:
                    existing_operators = json.load(file)
                if (
                    isinstance(existing_operators, list)
                    and len(existing_operators) == len(temporal_segments)
                ):
                    for si, (segment, existing_operator) in enumerate(
                        zip(temporal_segments, existing_operators)
                    ):
                        try:
                            validate_typed_action_definition_generation(
                                segment,
                                existing_operator,
                            )
                            cleaned_operator, _ = (
                                remove_hand_related_predicates_from_typed_action_definition(
                                    existing_operator
                                )
                            )
                            validate_typed_action_definition_generation(
                                segment,
                                cleaned_operator,
                            )
                            operators[si] = cleaned_operator
                        except ValueError as exc:
                            print(
                                f"[{video_base_name}] Regenerating only stale "
                                f"operator {si}: {exc}"
                            )
            except Exception as exc:
                print(
                    f"[{video_base_name}] Existing operators cannot seed "
                    f"targeted regeneration: {exc}"
                )

        for si, operator in enumerate(operators):
            if operator is None:
                operators[si] = _generate_one_operator(si)

        # Sanity check: number of operators must match semantic segments
        assert len(operators) == len(temporal_segments), (
            f"Operator count mismatch for {video_base_name}: "
            f"{len(operators)} operators vs {len(temporal_segments)} semantic segments"
        )

        chain_retry_times = 10
        for chain_attempt in range(chain_retry_times):
            try:
                validate_typed_action_definition_sequence(
                    temporal_segments, operators
                )
                break
            except ValueError as exc:
                if chain_attempt == chain_retry_times - 1:
                    raise
                implicated_indices = sorted(
                    {
                        int(index)
                        for index in re.findall(r"operator\[(\d+)\]", str(exc))
                        if int(index) < len(operators)
                    }
                )
                if not implicated_indices:
                    raise
                print(
                    f"[{video_base_name}] Video-level chain repair attempt "
                    f"{chain_attempt + 1}: operators {implicated_indices}: {exc}"
                )
                for si in implicated_indices:
                    chain_feedback = (
                        "The complete video-level action-definition sequence failed "
                        "the deterministic chainability audit. Repair this target "
                        "operator so the cited producer effects and consumer "
                        "preconditions use the same stable entity identities and "
                        "matching state predicates. Do not alter unrelated semantics.\n"
                        + str(exc)
                    )
                    operators[si] = _generate_one_operator(
                        si,
                        initial_feedback=chain_feedback,
                        previous_output=operators[si],
                        chain_sequence=operators,
                    )
        else:
            raise ValueError(
                f"Failed to repair action-definition chain for {video_base_name}"
            )

        _write_json_atomically(operator_path, operators)

    async def _runner():
        sem = asyncio.Semaphore(max_concurrency)
        error_logs = []

        async def _wrapped(video_base_name: str):
            async with sem:
                try:
                    await asyncio.to_thread(_process_one_video, video_base_name)
                except Exception as e:
                    msg = f"[{video_base_name}] Error in generate_action_description_async: {e}"
                    print(msg)
                    error_logs.append(msg)

        await asyncio.gather(*[_wrapped(v) for v in targets])
        return error_logs

    print(f"Starting async generate_action_description for {len(targets)} videos with concurrency={max_concurrency}")
    error_logs = asyncio.run(_runner())
    if error_logs:
        log_path = os.path.join(data_dir, "generate_action_description_error_logs.txt")
        try:
            with open(log_path, "w") as f:
                for line in error_logs:
                    f.write(f"{line}\n")
            print(f"Saved generate_action_description error logs to {log_path}")
        except Exception as e:
            print(f"Failed to write generate_action_description error logs: {e}")
        raise RuntimeError(
            f"Typed action definition generation failed for "
            f"{len(error_logs)} video(s)"
        )
    stale_error_log = os.path.join(
        data_dir, "generate_action_description_error_logs.txt"
    )
    if os.path.exists(stale_error_log):
        os.remove(stale_error_log)
    audit_and_repair_typed_action_definition_sequences(
        data_dir=data_dir,
        segmentation_version_name=segmentation_version_name,
        operator_version_name=operator_version_name,
        manual_contact_version_name=manual_contact_version_name,
        domain_examples_path=domain_examples_path,
        writer_engine=resolved_writer_engine,
        reasoning_effort=reasoning_effort,
        max_concurrency=max_concurrency,
    )
    audit_typed_action_definition_domain(
        data_dir,
        segmentation_version_name,
        operator_version_name,
        selected_video_base_names,
    )
    generation_manifest = {
        **generation_identity,
        "video_count": len(selected_video_base_names),
        "videos": {
            video_base_name: {
                "semantic_sha256": _sha256_file(
                    os.path.join(
                        segmentation_dir, f"{video_base_name}.json"
                    )
                ),
                "output_sha256": _sha256_file(
                    os.path.join(operator_dir, f"{video_base_name}.json")
                ),
            }
            for video_base_name in selected_video_base_names
        },
    }
    _write_json_atomically(generation_manifest_path, generation_manifest)
    print("Async generate_action_description completed.")


def normalize_action_descriptions(data_dir=None, segmentation_version_name="temporal_segmentation_gemini_2.5_fps_20_hierarchical_semantic", operator_version_name="operators_o3", writer_engine: str = "gpt-5.6-sol", reasoning_effort="medium"):
    """
    Post-process previously generated operators to normalize language of preconditions/effects.

    This function reads operators for each video from `{operator_version_name}/{video_base_name}.json`,
    refines the natural language statements using an LLM according to the 7-step rules, and saves the
    normalized list to `{operator_version_name}/{video_base_name}_normalized.json`.

    Args:
        data_dir: Directory containing operator files.
        segmentation_version_name: Name of the segmentation results directory (unused here, kept for API parity).
        operator_version_name: Name of the operators directory to read/write.
        writer_engine: Engine name for the GPT model used to normalize language.
    """

    video_filenames = [f for f in os.listdir(data_dir) if f.endswith("_processed")]
    operator_dir = os.path.join(data_dir, operator_version_name)
    os.makedirs(operator_dir, exist_ok=True)

    for video_filename in video_filenames:
        video_base_name = video_filename.split("_processed")[0]

        if TARGET_VIDEOS and video_base_name not in TARGET_VIDEOS:
            continue

        original_video_path = os.path.join(data_dir, f"{video_base_name}_fps_20.mp4")
        if not os.path.exists(original_video_path):
            print(f"Video {original_video_path} does not exist, skipping")
            continue

        operator_path = os.path.join(operator_dir, f"{video_base_name}.json")
        if not os.path.exists(operator_path):
            print(f"Operators not found for {video_base_name}: {operator_path}. Skipping.")
            continue

        print("Normalizing operators for video: ", video_base_name)
        print("-" * 20)

        operators = json.load(open(operator_path))

        normalized_operators = []
        for oi, op in enumerate(operators):
            try:
                # Prepare input JSON for the refinement prompt
                input_obj = {
                    "action_name": op.get("action_name", op.get("summary", "")),
                    "precondition": op.get("precondition", []),
                    "effect": op.get("effect", []),
                }

                task_input = json.dumps(input_obj, indent=4)

                # # Keep verb + -ing forms or not
                # all_prompt_str = zhuoran_prompt_v10_operator_language_normalization_ing.format(input=task_input)
                all_prompt_str = zhuoran_prompt_v9_operator_language_normalization.format(input=task_input)

                retry_times = 10
                normalized = None
                for attempt in range(retry_times):
                    try:
                        response = get_chat_completions([{"role": "user", "content": all_prompt_str}], engine=writer_engine, reasoning_effort=reasoning_effort)
                        response_text = response[0]
                        normalized = parse_json(response_text)
                        break
                    except Exception as e:
                        print(f"Error normalizing operator {oi} attempt {attempt + 1} in {video_base_name}: {e}")
                        continue
                if normalized is None:
                    raise RuntimeError(f"Failed to normalize operator {oi} after {retry_times} attempts")

                # # Post-processing: convert "It is not that ..." → "It is not true that ..."
                # def rewrite_negation_prefix(sentence: str) -> str:
                #     s = sentence.strip()
                #     # Case-insensitive replacement at the beginning
                #     return re.sub(r'^(?i)\s*it\s+is\s+not\s+that\s+', 'It is not true that ', s)

                # if isinstance(normalized.get("precondition", None), list):
                #     normalized["precondition"] = [rewrite_negation_prefix(p) for p in normalized["precondition"]]
                # if isinstance(normalized.get("effect", None), list):
                #     normalized["effect"] = [rewrite_negation_prefix(p) for p in normalized["effect"]]

                # Keep the original action_name if model modified it
                if "action_name" in op and normalized.get("action_name") != op["action_name"]:
                    normalized["action_name"] = op["action_name"]

                normalized_operators.append(normalized)

                # Visual comparison: print original and normalized operator
                print("-" * 80)
                print(f"Video {video_base_name} - operator {oi}")
                print("Original operator (action_name, precondition, effect):")
                print(json.dumps(input_obj, indent=4))
                print("Normalized operator:")
                print(json.dumps(normalized, indent=4))
            except Exception as e:
                print(f"Error normalizing operator {oi} in {video_base_name}: {e}")
                # Fallback: append original operator unmodified
                normalized_operators.append(op)

        # Save normalized operators next to original file
        normalized_path = os.path.join(operator_dir, f"{video_base_name}_normalized.json")
        with open(normalized_path, "w") as f:
            json.dump(normalized_operators, f, indent=4)
        print(f"Saved normalized operators to {normalized_path}")


def normalize_action_descriptions_async(
    data_dir=None,
    segmentation_version_name="temporal_segmentation_gemini_2.5_fps_20_hierarchical_semantic",
    operator_version_name="operators_o3",
    writer_engine: str = "gpt-5.6-sol",
    reasoning_effort="medium",
    max_concurrency=4,
):
    """
    Normalize predicates while preserving the complete typed action schema.

    The model returns only predicate-ID mappings. Python reconstructs each output
    from a deep copy of its source action definition, so action names, manuality,
    bimanual metadata, wrapper structure, and nested ordering cannot be changed.
    """
    import asyncio

    video_filenames = sorted(
        f for f in os.listdir(data_dir) if f.endswith("_processed")
    )
    segmentation_dir = os.path.join(data_dir, segmentation_version_name)
    operator_dir = os.path.join(data_dir, operator_version_name)
    os.makedirs(operator_dir, exist_ok=True)
    generation_manifest_path = os.path.join(
        operator_dir, "action_definition_generation_manifest.json"
    )
    if not os.path.exists(generation_manifest_path):
        raise ValueError(
            "General-purpose action-definition generation manifest is required "
            "before predicate normalization"
        )
    with open(generation_manifest_path) as file:
        generation_manifest = json.load(file)
    if generation_manifest.get("version") != (
        "general-purpose-typed-action-generation-v1"
    ):
        raise ValueError(
            "Action-definition generation manifest is not from the current "
            "general-purpose pipeline"
        )
    semantic_audit_manifest_path = os.path.join(
        operator_dir, "action_definition_semantic_sequence_audit.json"
    )
    if not os.path.exists(semantic_audit_manifest_path):
        raise ValueError(
            "A passing independent action-sequence semantic audit is required "
            "before predicate normalization"
        )
    with open(semantic_audit_manifest_path) as file:
        semantic_audit_manifest = json.load(file)
    if semantic_audit_manifest.get("version") != (
        _ACTION_SEQUENCE_SEMANTIC_AUDIT_VERSION
    ) or semantic_audit_manifest.get("all_videos_pass") is not True:
        raise ValueError(
            "Action-sequence semantic audit manifest is invalid or incomplete"
        )
    normalization_manifest_path = os.path.join(
        operator_dir, "predicate_normalization_manifest.json"
    )
    normalization_identity = {
        "version": "general-purpose-typed-predicate-normalization-v1",
        "generation_manifest_sha256": _sha256_file(generation_manifest_path),
        "semantic_sequence_audit_sha256": _sha256_file(
            semantic_audit_manifest_path
        ),
        "prompt_hash": _sha256_text(
            zhuoran_prompt_general_purpose_typed_predicate_normalization
        ),
        "writer_engine": writer_engine,
        "reasoning_effort": reasoning_effort,
    }
    trusted_normalization_manifest = None
    if os.path.exists(normalization_manifest_path):
        try:
            with open(normalization_manifest_path) as file:
                candidate_manifest = json.load(file)
            for key, value in normalization_identity.items():
                if candidate_manifest.get(key) != value:
                    raise ValueError(f"normalization manifest {key} is stale")
            if not isinstance(candidate_manifest.get("videos"), dict):
                raise ValueError("normalization manifest videos must be an object")
            trusted_normalization_manifest = candidate_manifest
        except Exception as exc:
            print(f"Existing predicate-normalization manifest is stale: {exc}")

    def _load_and_validate_sources(video_base_name):
        operator_path = os.path.join(operator_dir, f"{video_base_name}.json")
        segmentation_path = os.path.join(
            segmentation_dir, f"{video_base_name}.json"
        )
        with open(operator_path) as file:
            operators = json.load(file)
        with open(segmentation_path) as file:
            semantic_segments = json.load(file)
        if (
            not isinstance(operators, list)
            or not isinstance(semantic_segments, list)
            or len(operators) != len(semantic_segments)
        ):
            raise ValueError(
                f"Source operator count mismatch for {video_base_name}: "
                f"{len(operators) if isinstance(operators, list) else 'invalid'} "
                f"operators vs "
                f"{len(semantic_segments) if isinstance(semantic_segments, list) else 'invalid'} "
                "semantic segments"
            )
        for index, (segment, operator) in enumerate(
            zip(semantic_segments, operators)
        ):
            try:
                validate_typed_action_definition_generation(
                    segment,
                    operator,
                )
                _, hand_predicate_removals = (
                    remove_hand_related_predicates_from_typed_action_definition(
                        operator
                    )
                )
                if hand_predicate_removals:
                    raise ValueError(
                        "source operator still contains hand-related predicates"
                    )
            except ValueError as exc:
                raise ValueError(
                    f"source operator {index} failed typed generation validation: "
                    f"{exc}"
                ) from exc
        validate_typed_action_definition_sequence(semantic_segments, operators)
        return operators, semantic_segments

    targets = []
    selected_video_base_names = []
    preflight_errors = []
    for video_filename in video_filenames:
        video_base_name = video_filename.split("_processed")[0]
        if TARGET_VIDEOS and video_base_name not in TARGET_VIDEOS:
            continue
        selected_video_base_names.append(video_base_name)

        operator_path = os.path.join(operator_dir, f"{video_base_name}.json")
        segmentation_path = os.path.join(
            segmentation_dir, f"{video_base_name}.json"
        )
        normalized_path = os.path.join(operator_dir, f"{video_base_name}_normalized.json")
        if not os.path.exists(operator_path):
            preflight_errors.append(
                f"[{video_base_name}] Source typed action definitions not "
                f"found: {operator_path}"
            )
            continue
        if not os.path.exists(segmentation_path):
            preflight_errors.append(
                f"[{video_base_name}] Semantic segmentation not found: "
                f"{segmentation_path}"
            )
            continue

        generation_video = generation_manifest.get("videos", {}).get(
            video_base_name
        )
        if not isinstance(generation_video, dict):
            preflight_errors.append(
                f"[{video_base_name}] generation manifest has no video record"
            )
            continue
        if generation_video.get("semantic_sha256") != _sha256_file(
            segmentation_path
        ) or generation_video.get("output_sha256") != _sha256_file(
            operator_path
        ):
            preflight_errors.append(
                f"[{video_base_name}] generation manifest fingerprints are stale"
            )
            continue
        semantic_audit_video = semantic_audit_manifest.get("videos", {}).get(
            video_base_name
        )
        if not isinstance(semantic_audit_video, dict) or (
            semantic_audit_video.get("semantic_sha256")
            != _sha256_file(segmentation_path)
            or semantic_audit_video.get("operator_sha256")
            != _sha256_file(operator_path)
        ):
            preflight_errors.append(
                f"[{video_base_name}] semantic sequence audit fingerprints are stale"
            )
            continue

        normalized_manifest_video = (
            trusted_normalization_manifest.get("videos", {}).get(video_base_name)
            if isinstance(trusted_normalization_manifest, dict)
            else None
        )
        if normalized_manifest_video and os.path.exists(normalized_path):
            try:
                if normalized_manifest_video.get("raw_sha256") != _sha256_file(
                    operator_path
                ):
                    raise ValueError("raw action-definition fingerprint is stale")
                if normalized_manifest_video.get(
                    "normalized_sha256"
                ) != _sha256_file(normalized_path):
                    raise ValueError("normalized output fingerprint is stale")
                with open(normalized_path) as file:
                    normalized_ops = json.load(file)
                source_ops, semantic_segments = _load_and_validate_sources(
                    video_base_name
                )
                if not isinstance(normalized_ops, list) or len(
                    normalized_ops
                ) != len(source_ops):
                    raise ValueError(
                        "normalized operator count does not match source count"
                    )
                for index, (source_operator, normalized_operator) in enumerate(
                    zip(source_ops, normalized_ops)
                ):
                    try:
                        validate_typed_action_definition_normalization(
                            source_operator, normalized_operator
                        )
                    except ValueError as exc:
                        raise ValueError(
                            f"normalized operator {index} is stale or invalid: "
                            f"{exc}"
                        ) from exc
                validate_typed_action_definition_sequence(
                    semantic_segments,
                    normalized_ops,
                    validate_entries=False,
                )
                print(
                    f"[{video_base_name}] Typed normalized action definitions "
                    "already complete, skipping."
                )
                continue
            except Exception as exc:
                print(
                    f"[{video_base_name}] Existing normalized output will be "
                    f"regenerated: {exc}"
                )

        targets.append(video_base_name)

    if preflight_errors:
        raise RuntimeError(
            "Typed action normalization preflight failed:\n"
            + "\n".join(preflight_errors)
        )
    if not targets:
        print("No videos to process for normalize_action_descriptions_async.")
        normalization_manifest = {
            **normalization_identity,
            "video_count": len(selected_video_base_names),
            "videos": {
                video_base_name: {
                    "raw_sha256": _sha256_file(
                        os.path.join(operator_dir, f"{video_base_name}.json")
                    ),
                    "normalized_sha256": _sha256_file(
                        os.path.join(
                            operator_dir,
                            f"{video_base_name}_normalized.json",
                        )
                    ),
                }
                for video_base_name in selected_video_base_names
            },
        }
        _write_json_atomically(
            normalization_manifest_path, normalization_manifest
        )
        return

    def _process_one_video(video_base_name: str):
        print(f"[normalize_action_descriptions_async] Processing video: {video_base_name}")
        operators, semantic_segments = _load_and_validate_sources(video_base_name)
        normalized_operators = []
        for oi, source_operator in enumerate(operators):
            normalization_request = build_typed_action_normalization_request(
                source_operator
            )
            task_input = json.dumps(normalization_request, indent=4)
            base_prompt_str = (
                zhuoran_prompt_general_purpose_typed_predicate_normalization.format(
                    input=task_input
                )
            )

            retry_times = 20
            normalized_operator = None
            validation_feedback = ""
            previous_output = None
            for attempt in range(retry_times):
                try:
                    attempt_prompt_str = _with_validation_feedback(
                        base_prompt_str,
                        validation_feedback,
                        previous_output,
                    )
                    response = get_chat_completions(
                        [{"role": "user", "content": attempt_prompt_str}],
                        engine=writer_engine,
                        reasoning_effort=reasoning_effort
                    )
                    response_text = response[0]
                    normalization_response = parse_json(response_text)
                    previous_output = normalization_response
                    normalized_operator = (
                        reconstruct_typed_action_from_normalized_predicates(
                            source_operator,
                            normalization_request,
                            normalization_response,
                        )
                    )
                    validate_typed_action_definition_normalization(
                        source_operator, normalized_operator
                    )
                    break
                except Exception as e:
                    if previous_output is None:
                        previous_output = locals().get("response_text")
                    normalized_operator = None
                    validation_feedback = str(e)
                    print(f"[{video_base_name}] Error normalizing operator {oi} attempt {attempt + 1}: {e}")
                    continue

            if not normalized_operator:
                raise ValueError(f"Failed to normalize operator {oi} in {video_base_name}")

            normalized_operators.append(normalized_operator)

        assert len(normalized_operators) == len(operators), (
            f"Normalized operator count mismatch for {video_base_name}: "
            f"{len(normalized_operators)} normalized vs {len(operators)} original"
        )
        for index, (source_operator, normalized_operator) in enumerate(
            zip(operators, normalized_operators)
        ):
            try:
                validate_typed_action_definition_normalization(
                    source_operator, normalized_operator
                )
            except ValueError as exc:
                raise ValueError(
                    f"final normalized operator {index} failed validation: {exc}"
                ) from exc

        validate_typed_action_definition_sequence(
            semantic_segments,
            normalized_operators,
            validate_entries=False,
        )

        return normalized_operators

    async def _runner():
        sem = asyncio.Semaphore(max_concurrency)
        error_logs = []
        completed = {}

        async def _wrapped(video_base_name: str):
            async with sem:
                try:
                    completed[video_base_name] = await asyncio.to_thread(
                        _process_one_video, video_base_name
                    )
                except Exception as e:
                    msg = f"[{video_base_name}] Error in normalize_action_descriptions_async: {e}"
                    print(msg)
                    error_logs.append(msg)

        await asyncio.gather(*[_wrapped(v) for v in targets])
        return error_logs, completed

    print(f"Starting async normalize_action_descriptions for {len(targets)} videos with concurrency={max_concurrency}")
    error_logs, completed = asyncio.run(_runner())
    if error_logs:
        log_path = os.path.join(data_dir, "normalize_action_descriptions_error_logs.txt")
        try:
            with open(log_path, "w") as f:
                for line in error_logs:
                    f.write(f"{line}\n")
            print(f"Saved normalize_action_descriptions error logs to {log_path}")
        except Exception as e:
            print(f"Failed to write normalize_action_descriptions error logs: {e}")
        raise RuntimeError(
            f"Typed action normalization failed for {len(error_logs)} video(s)"
        )

    output_items = [
        (
            os.path.join(
                operator_dir, f"{video_base_name}_normalized.json"
            ),
            normalized_operators,
        )
        for video_base_name, normalized_operators in sorted(completed.items())
    ]
    normalization_manifest = {
        **normalization_identity,
        "video_count": len(selected_video_base_names),
        "videos": {},
    }
    for video_base_name in selected_video_base_names:
        normalized_path = os.path.join(
            operator_dir, f"{video_base_name}_normalized.json"
        )
        if video_base_name in completed:
            normalized_sha256 = _sha256_text(
                json.dumps(completed[video_base_name], indent=4)
            )
        else:
            normalized_sha256 = _sha256_file(normalized_path)
        normalization_manifest["videos"][video_base_name] = {
            "raw_sha256": _sha256_file(
                os.path.join(operator_dir, f"{video_base_name}.json")
            ),
            "normalized_sha256": normalized_sha256,
        }
    output_items.append((normalization_manifest_path, normalization_manifest))
    _write_json_bundle_atomically(
        output_items, normalization_manifest_path
    )
    print("Async normalize_action_descriptions completed.")


def unify_action_descriptions_legacy(data_dir=None, segmentation_version_name="temporal_segmentation_gemini_2.5_fps_20_hierarchical_semantic", operator_version_name="operators_o3", writer_engine: str = "gpt-5.6-sol", reasoning_effort="medium"):
    """
    Unify predicate names across normalized operators so semantically equivalent predicates
    share a single canonical string. Operates progressively with a growing set.

    Reads operators from `{operator_version_name}/{video}_normalized.json` if present,
    otherwise falls back to `{operator_version_name}/{video}.json`. Writes unified results to
    `{operator_version_name}/{video}_unified.json`.
    """

    video_filenames = [f for f in os.listdir(data_dir) if f.endswith("_processed")]
    operator_dir = os.path.join(data_dir, operator_version_name)
    os.makedirs(operator_dir, exist_ok=True)

    # Global unified predicate set (progressively grows across videos)
    unified_predicate_set = set()

    def unify_predicate_with_set(predicate: str) -> str:
        # Query GPT with the target predicate and current unified set to find canonical
        unified_json = json.dumps(sorted(list(unified_predicate_set)), indent=4)
        all_prompt_str = zhuoran_prompt_v10_unify_predicate_names.format(
            target_predicate=predicate,
            unified_predicates_json=unified_json,
        )
        retry_times = 10
        for attempt in range(retry_times):
            try:
                response = get_chat_completions([{"role": "user", "content": all_prompt_str}], engine=writer_engine, reasoning_effort=reasoning_effort)
                response_text = response[0]
                result = parse_json(response_text)
                if not result.get("unified_predicate", ""):
                    continue
                return result.get("unified_predicate", predicate)
            except Exception as e:
                print(f"Error unifying predicate attempt {attempt + 1} for '{predicate}': {e}")
                continue
        return predicate

    for video_filename in video_filenames:
        video_base_name = video_filename.split("_processed")[0]

        if TARGET_VIDEOS and video_base_name not in TARGET_VIDEOS:
            continue

        original_video_path = os.path.join(data_dir, f"{video_base_name}_fps_20.mp4")
        if not os.path.exists(original_video_path):
            print(f"Video {original_video_path} does not exist, skipping")
            continue

        print("Unifying operators for video: ", video_base_name)
        print("-" * 20)

        operator_path_normalized = os.path.join(operator_dir, f"{video_base_name}_normalized.json")
        operator_path_original = os.path.join(operator_dir, f"{video_base_name}.json")

        assert os.path.exists(operator_path_normalized), f"Normalized operators not found for video {video_base_name}: {operator_path_normalized}"
        operator_path = operator_path_normalized
        print(f"Using normalized operators: {operator_path}")
        # else:
        #     operator_path = operator_path_original
        #     print(f"Normalized operators not found. Using original: {operator_path}")

        operators = json.load(open(operator_path))

        unified_operators = []
        for oi, op in enumerate(operators):
            try:
                # Build minimal view
                action_name = op.get("action_name", op.get("summary", ""))
                pre_list = op.get("precondition", [])
                eff_list = op.get("effect", [])

                # Unify preconditions (handle negative form by unifying the affirmative clause only)
                new_pre_list = []
                for p in pre_list:
                    if is_negative_sentence(p):
                        clause = extract_affirmative_clause(p)
                        unified_clause = unify_predicate_with_set(clause)
                        if unified_clause != clause:
                            new_p = recompose_negative_sentence(p, unified_clause)
                            new_pre_list.append(new_p)
                        else:
                            unified_predicate_set.add(clause)
                            new_p = recompose_negative_sentence(p, clause)
                            assert new_p == p, f"new_p: {new_p} != p: {p}"
                            new_pre_list.append(p)
                    else:
                        unified_p = unify_predicate_with_set(p)
                        if unified_p != p:
                            new_pre_list.append(unified_p)
                        else:
                            unified_predicate_set.add(p)
                            new_pre_list.append(p)

                # Unify effects (handle negative form by unifying the affirmative clause only)
                new_eff_list = []
                for e in eff_list:
                    if is_negative_sentence(e):
                        clause = extract_affirmative_clause(e)
                        unified_clause = unify_predicate_with_set(clause)
                        if unified_clause != clause:
                            new_e = recompose_negative_sentence(e, unified_clause)
                            new_eff_list.append(new_e)
                        else:
                            unified_predicate_set.add(clause)
                            new_e = recompose_negative_sentence(e, clause)
                            assert new_e == e, f"new_e: {new_e} != e: {e}"
                            new_eff_list.append(e)
                    else:
                        unified_e = unify_predicate_with_set(e)
                        if unified_e != e:
                            new_eff_list.append(unified_e)
                        else:
                            unified_predicate_set.add(e)
                            new_eff_list.append(e)

                unified_op = {
                    **op,
                    "action_name": action_name,
                    "precondition": list(dict.fromkeys(new_pre_list)),
                    "effect": list(dict.fromkeys(new_eff_list)),
                }

                unified_operators.append(unified_op)

                # Visual comparison for each operator
                print("-" * 80)
                print(f"Video {video_base_name} - operator {oi} unified")
                print("Before:")
                print(json.dumps({"precondition": pre_list, "effect": eff_list}, indent=4))
                print("After:")
                print(json.dumps({"precondition": unified_op["precondition"], "effect": unified_op["effect"]}, indent=4))

            except Exception as e:
                print(f"Error unifying operator {oi} in {video_base_name}: {e}")
                unified_operators.append(op)

        unified_path = os.path.join(operator_dir, f"{video_base_name}_unified.json")
        with open(unified_path, "w") as f:
            json.dump(unified_operators, f, indent=4)
        print(f"Saved unified operators to {unified_path}")

    # After processing all videos, save the unified predicate set for reference/reuse
    unified_predicate_list = sorted(list(unified_predicate_set))
    unified_set_path = os.path.join(operator_dir, "unified_predicates.json")
    with open(unified_set_path, "w") as f:
        json.dump(unified_predicate_list, f, indent=4)
    print(f"Saved unified predicate set to {unified_set_path} (size={len(unified_predicate_list)})")


def validate_actions_before_unify(data_dir=None, operator_version_name="operators_o3"):
    """
    Check predicate-unified operators for empty action_name, precondition, or effect.
    Raises ValueError if any invalid action is found.
    """
    video_filenames = [f for f in os.listdir(data_dir) if f.endswith("_processed")]
    operator_dir = os.path.join(data_dir, operator_version_name)

    for video_filename in video_filenames:
        video_base_name = video_filename.split("_processed")[0]

        if TARGET_VIDEOS and video_base_name not in TARGET_VIDEOS:
            continue

        original_video_path = os.path.join(data_dir, f"{video_base_name}_fps_20.mp4")
        if not os.path.exists(original_video_path):
            print(f"Video {original_video_path} does not exist, skipping")
            continue

        operator_path = os.path.join(operator_dir, f"{video_base_name}_unified.json")
        if not os.path.exists(operator_path):
            raise ValueError(f"Unified operators not found for video {video_base_name}: {operator_path}")

        operators = json.load(open(operator_path))
        for oi, op in enumerate(operators):
            action_name = str(op.get("action_name", op.get("summary", ""))).strip()
            pre_list = op.get("precondition", [])
            eff_list = op.get("effect", [])

            # if "close kettle lid" in action_name or "area" in action_name or "under" in action_name or "close pot" in action_name or "open the" in action_name:
            #     raise ValueError(f"Action name {action_name} in {video_base_name} operator {oi}")
            if not action_name:
                raise ValueError(f"Empty action_name in {video_base_name} operator {oi}")
            if not isinstance(pre_list, list) or len(pre_list) == 0:
                raise ValueError(f"Empty precondition in {video_base_name} operator {oi}")
            if not isinstance(eff_list, list) or len(eff_list) == 0:
                raise ValueError(f"Empty effect in {video_base_name} operator {oi}")


def unify_all_actions_legacy(data_dir=None, segmentation_version_name="temporal_segmentation_gemini_2.5_fps_20_hierarchical_semantic", operator_version_name="operators_o3", writer_engine: str = "gpt-5.6-sol", reasoning_effort="medium"):
    """
    Unify action definitions (action_name, precondition, effect) across predicate-unified operators.
    Operates progressively with a growing set of unified actions.

    Reads operators from `{operator_version_name}/{video}_unified.json` and writes unified results to
    `{operator_version_name}/{video}_action_unified.json`.
    """

    validate_actions_before_unify(data_dir=data_dir, operator_version_name=operator_version_name)

    video_filenames = [f for f in os.listdir(data_dir) if f.endswith("_processed")]
    operator_dir = os.path.join(data_dir, operator_version_name)
    os.makedirs(operator_dir, exist_ok=True)

    # Global unified action set (progressively grows across videos)
    unified_action_set: List[Dict[str, Any]] = []

    def build_action_view(op: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "action_name": op.get("action_name", op.get("summary", "")),
            "precondition": op.get("precondition", []),
            "effect": op.get("effect", []),
        }

    def action_name_overlaps(action_name: str, action_set: List[Dict[str, Any]]) -> bool:
        if not action_name:
            return False
        action_name_lower = action_name.lower()
        for existing in action_set:
            existing_name = str(existing.get("action_name", "")).strip()
            if not existing_name:
                continue
            existing_name_lower = existing_name.lower()
            if existing_name_lower in action_name_lower or action_name_lower in existing_name_lower:
                return True
        return False

    def unify_action_with_set(action: Dict[str, Any]) -> Tuple[Dict[str, Any], bool]:
        target_action_str = json.dumps(action, indent=4)
        unified_action_set_str = json.dumps(unified_action_set, indent=4)
        base_prompt_str = zhuoran_prompt_v19_unify_action_definitions.format(
            target_action=target_action_str,
            unified_action_set=unified_action_set_str,
        )
        warning_suffix = (
            "\n\nWARNING: The target action name overlaps with an action name in the unified action set. "
            "If the action names are semantically the same, you MUST return matching_action_found=true "
            "and the matching unified action. Only return false if the action names are genuinely different."
        )

        retry_times = 10
        use_warning = False
        for attempt in range(retry_times):
            try:
                prompt_str = base_prompt_str + (warning_suffix if use_warning else "")
                response = get_chat_completions(
                    [{"role": "user", "content": prompt_str}],
                    engine=writer_engine,
                    reasoning_effort=reasoning_effort,
                )
                response_text = response[0]
                result = parse_json(response_text)
                match_flag = result.get("matching_action_found", "")
                if isinstance(match_flag, bool):
                    match_flag = "true" if match_flag else "false"
                match_flag = str(match_flag).strip().lower()

                if match_flag == "true":
                    matching_action = result.get("matching_action")
                    if not matching_action:
                        raise ValueError("Missing matching_action in response")
                    return matching_action, True

                if match_flag == "false":
                    target_action = result.get("target_action") or action
                    target_name = str(target_action.get("action_name", "")).strip()
                    if unified_action_set and target_name and action_name_overlaps(target_name, unified_action_set):
                        use_warning = True
                        raise ValueError("Overlap with unified action name; re-prompting with warning")
                    return target_action, False

            except Exception as e:
                print(f"Error unifying action attempt {attempt + 1} for '{action.get('action_name', '')}': {e}")
                continue

        return action, False

    for video_filename in video_filenames:
        video_base_name = video_filename.split("_processed")[0]

        if TARGET_VIDEOS and video_base_name not in TARGET_VIDEOS:
            continue

        original_video_path = os.path.join(data_dir, f"{video_base_name}_fps_20.mp4")
        if not os.path.exists(original_video_path):
            print(f"Video {original_video_path} does not exist, skipping")
            continue

        print("Unifying actions for video: ", video_base_name)
        print("-" * 20)

        operator_path = os.path.join(operator_dir, f"{video_base_name}_unified.json")
        assert os.path.exists(operator_path), f"Unified operators not found for video {video_base_name}: {operator_path}"

        operators = json.load(open(operator_path))
        action_unified_operators = []

        for oi, op in enumerate(operators):
            try:
                target_action = build_action_view(op)
                unified_action, matched = unify_action_with_set(target_action)

                if not matched:
                    canonical_action = {
                        "action_name": unified_action.get("action_name", target_action.get("action_name", "")),
                        "precondition": unified_action.get("precondition", target_action.get("precondition", [])),
                        "effect": unified_action.get("effect", target_action.get("effect", [])),
                    }
                    unified_action_set.append(canonical_action)
                    unified_action = canonical_action

                unified_op = {
                    **op,
                    "action_name": unified_action.get("action_name", target_action.get("action_name", "")),
                    "precondition": unified_action.get("precondition", target_action.get("precondition", [])),
                    "effect": unified_action.get("effect", target_action.get("effect", [])),
                }
                action_unified_operators.append(unified_op)

                # Visual comparison for each operator
                print("-" * 80)
                print(f"Video {video_base_name} - operator {oi} action-unified ({'matched' if matched else 'added'})")
                print("Target action:")
                print(json.dumps(target_action, indent=4))
                print("Unified action:")
                print(json.dumps({
                    "action_name": unified_op["action_name"],
                    "precondition": unified_op["precondition"],
                    "effect": unified_op["effect"],
                }, indent=4))

            except Exception as e:
                print(f"Error action-unifying operator {oi} in {video_base_name}: {e}")
                action_unified_operators.append(op)

        action_unified_path = os.path.join(operator_dir, f"{video_base_name}_action_unified.json")
        with open(action_unified_path, "w") as f:
            json.dump(action_unified_operators, f, indent=4)
        print(f"Saved action-unified operators to {action_unified_path}")

    unified_action_set_path = os.path.join(operator_dir, "unified_actions.json")
    with open(unified_action_set_path, "w") as f:
        json.dump(unified_action_set, f, indent=4)
    print(f"Saved unified action set to {unified_action_set_path} (size={len(unified_action_set)})")

    unified_action_predicate_set = set()
    for action in unified_action_set:
        for p in action.get("precondition", []):
            unified_action_predicate_set.add(p)
        for e in action.get("effect", []):
            unified_action_predicate_set.add(e)
    unified_action_predicate_list = sorted(list(unified_action_predicate_set))
    unified_action_predicates_path = os.path.join(operator_dir, "unified_action_predicates.json")
    with open(unified_action_predicates_path, "w") as f:
        json.dump(unified_action_predicate_list, f, indent=4)
    print(f"Saved unified action predicate set to {unified_action_predicates_path} (size={len(unified_action_predicate_list)})")


_TYPED_PREDICATE_UNIFICATION_VERSION = "general-purpose-typed-predicate-unification-v1"
_TYPED_ACTION_UNIFICATION_VERSION = "general-purpose-typed-action-unification-v3"
_TYPED_UNIFICATION_MAX_RETRIES = 20
_ACTION_SEMANTIC_FIELDS = ("action_name", "precondition", "effect")


def _affirmative_base_predicate(predicate):
    """Return the affirmative base represented by a normalized signed literal."""
    if not isinstance(predicate, str) or not predicate.strip():
        raise ValueError("Predicate literal must be a non-empty string")
    literal = predicate.strip()
    if literal.startswith(_NORMALIZED_NEGATION_PREFIX):
        literal = literal[len(_NORMALIZED_NEGATION_PREFIX):].strip()
        if not literal:
            raise ValueError("Negated predicate is missing its affirmative clause")
        literal = literal[0].upper() + literal[1:]
    return literal


def _empty_task_domain_ontology():
    return {
        "version": "none",
        "canonical_objects": [],
        "aliases": {},
        "pre_rewrites": [],
        "post_rewrites": [],
        "forbidden_phrases": [],
    }


def _load_task_domain_ontology(data_dir, ontology_path=None):
    """Load an explicitly supplied legacy object-alias file.

    General-purpose production entrypoints never call this helper. In
    particular, it does not discover files from ``data_dir`` and it rejects
    exact action schemas, canonical action catalogs, and occurrence overrides.
    Those structures predefine the domain model instead of generating it.
    """
    del data_dir
    if ontology_path is None:
        return _empty_task_domain_ontology(), None
    path = os.path.abspath(os.path.expanduser(ontology_path))
    if not os.path.isfile(path):
        raise ValueError(f"Explicit object-alias file does not exist: {path}")
    with open(path) as file:
        ontology = json.load(file)
    forbidden_model_keys = {
        "action_definition_schemas",
        "canonical_actions",
        "canonical_predicates",
        "action_occurrence_overrides",
    }
    present_forbidden = sorted(forbidden_model_keys & set(ontology or {}))
    if present_forbidden:
        raise ValueError(
            "Object-alias configuration may not predefine the generated domain "
            f"model: {present_forbidden}"
        )
    required = {
        "version",
        "canonical_objects",
        "aliases",
        "pre_rewrites",
        "post_rewrites",
        "forbidden_phrases",
    }
    if (
        not isinstance(ontology, dict)
        or set(ontology) != required
    ):
        raise ValueError(
            f"Invalid explicit object-alias schema in {path}; expected exactly "
            f"{sorted(required)}"
        )
    if not isinstance(ontology["version"], str) or not ontology["version"]:
        raise ValueError("Task-domain ontology version must be non-empty")
    if not isinstance(ontology["canonical_objects"], list) or not all(
        isinstance(value, str) and value.strip()
        for value in ontology["canonical_objects"]
    ):
        raise ValueError("canonical_objects must be a list of non-empty strings")
    if len({value.casefold() for value in ontology["canonical_objects"]}) != len(
        ontology["canonical_objects"]
    ):
        raise ValueError("canonical_objects contains case-insensitive duplicates")
    if not isinstance(ontology["aliases"], dict) or not all(
        isinstance(source, str)
        and source.strip()
        and isinstance(target, str)
        and target.strip()
        for source, target in ontology["aliases"].items()
    ):
        raise ValueError("aliases must map non-empty strings to non-empty strings")
    for field in ("pre_rewrites", "post_rewrites"):
        rewrites = ontology[field]
        if not isinstance(rewrites, list) or not all(
            isinstance(item, dict)
            and set(item) == {"source", "target"}
            and isinstance(item["source"], str)
            and item["source"].strip()
            and isinstance(item["target"], str)
            for item in rewrites
        ):
            raise ValueError(
                f"{field} must contain source/target literal rewrite objects"
            )
    if not isinstance(ontology["forbidden_phrases"], list) or not all(
        isinstance(value, str) and value.strip()
        for value in ontology["forbidden_phrases"]
    ):
        raise ValueError("forbidden_phrases must be non-empty strings")
    return ontology, path


def build_temporal_segmentation_object_vocabulary(
    data_dir,
    manual_contact_version_name,
):
    """Compile one closed object vocabulary for every video in a task domain.

    Converted manual annotations are the only authoritative source for object
    identities. This general-purpose boundary deliberately does not discover or
    load aliases, action schemas, canonical actions, or occurrence overrides.
    """
    annotation_dir = os.path.join(data_dir, manual_contact_version_name)
    if not os.path.isdir(annotation_dir):
        raise ValueError(
            f"Manual contact annotation directory does not exist: {annotation_dir}"
        )

    annotation_paths = sorted(
        os.path.join(annotation_dir, filename)
        for filename in os.listdir(annotation_dir)
        if filename.endswith("_contact_manual.json")
    )
    if not annotation_paths:
        raise ValueError(
            f"No converted manual contact annotations found in {annotation_dir}"
        )

    observed_names = set()
    for annotation_path in annotation_paths:
        with open(annotation_path) as file:
            annotations = json.load(file)
        if not isinstance(annotations, list):
            raise ValueError(
                f"Manual contact annotation must be a JSON list: {annotation_path}"
            )
        for index, annotation in enumerate(annotations):
            objects = annotation.get("objects") if isinstance(annotation, dict) else None
            if not isinstance(objects, list) or not objects:
                raise ValueError(
                    f"{annotation_path}[{index}].objects must be a non-empty list"
                )
            for object_name in objects:
                if not isinstance(object_name, str) or not object_name.strip():
                    raise ValueError(
                        f"{annotation_path}[{index}].objects contains an invalid name"
                    )
                if object_name != object_name.strip():
                    raise ValueError(
                        f"{annotation_path}[{index}] object name has surrounding whitespace: "
                        f"{object_name!r}"
                    )
                observed_names.add(object_name)

    return {
        "source": "converted_manual_contact_annotations",
        "canonical_object_names": sorted(observed_names, key=str.casefold),
        "annotation_observed_object_names": sorted(observed_names, key=str.casefold),
        "annotation_file_count": len(annotation_paths),
        "annotation_fingerprints": {
            os.path.basename(path): _sha256_file(path) for path in annotation_paths
        },
    }


def _closed_object_vocabulary_validation_context(
    object_vocabulary, domain_examples=None
):
    """Build the minimal validator context from annotation-derived identities."""
    domain_examples = domain_examples or {}
    aliases = _explicit_object_aliases(domain_examples, object_vocabulary)
    return {
        "canonical_objects": list(
            object_vocabulary.get("canonical_object_names", [])
        ),
        "forbidden_phrases": sorted(
            aliases, key=lambda value: (-len(value), value.casefold())
        ),
    }


def canonicalize_low_level_contact_text(segment_content, ontology):
    """Canonicalize only descriptive low-level prose, never contact evidence."""
    canonicalized = copy.deepcopy(segment_content)
    if not isinstance(canonicalized, dict) or not isinstance(ontology, dict):
        return canonicalized
    for hand_key in ("left_hand", "right_hand"):
        segments = canonicalized.get(hand_key)
        if not isinstance(segments, list):
            continue
        for segment in segments:
            if not isinstance(segment, dict):
                continue
            if isinstance(segment.get("summary"), str):
                segment["summary"] = _canonicalize_domain_text(
                    segment["summary"], ontology
                )
            detailed = segment.get("detailed_description")
            if isinstance(detailed, dict):
                for field, value in list(detailed.items()):
                    if isinstance(value, str):
                        detailed[field] = _canonicalize_domain_text(value, ontology)
    return canonicalized


def _replace_domain_phrase(text, source, target):
    pattern = re.compile(
        rf"(?<![a-z0-9]){re.escape(source)}(?![a-z0-9])",
        re.IGNORECASE,
    )
    return pattern.sub(target, text)


def _canonicalize_domain_text(text, ontology):
    output = str(text)
    aliases = sorted(
        ontology.get("aliases", {}).items(),
        key=lambda item: (-len(item[0]), item[0].casefold()),
    )
    rewrite_budget = max(
        2,
        len(ontology.get("pre_rewrites", []))
        + len(aliases)
        + len(ontology.get("post_rewrites", []))
        + 1,
    )
    seen = set()
    for _ in range(rewrite_budget):
        if output in seen:
            raise ValueError("Task-domain ontology rewrites contain a cycle")
        seen.add(output)
        previous = output
        for rewrite in ontology.get("pre_rewrites", []):
            output = _replace_domain_phrase(
                output, rewrite["source"], rewrite["target"]
            )
        for source, target in aliases:
            output = _replace_domain_phrase(output, source, target)
        for rewrite in ontology.get("post_rewrites", []):
            output = _replace_domain_phrase(
                output, rewrite["source"], rewrite["target"]
            )
        if output == previous:
            break
    else:
        raise ValueError("Task-domain ontology rewrites did not converge")
    output = re.sub(r"\s+", " ", output).strip()
    output = re.sub(r"\s+([.,;:])", r"\1", output)
    return output


def canonicalize_high_level_semantic_text(semantic_segments, ontology):
    """Canonicalize semantic prose without changing temporal or contact evidence.

    The task-domain ontology is optional and external to the generic pipeline.
    Only free-text semantic fields are rewritten. Timestamps, hand/type fields,
    contact primitives, and all other structural values remain byte-for-byte
    equivalent after JSON serialization.
    """
    canonicalized = copy.deepcopy(semantic_segments)
    if not isinstance(canonicalized, list) or not isinstance(ontology, dict):
        return canonicalized

    def _canonicalize_action(action):
        if not isinstance(action, dict):
            return
        for field in ("summary", "primary_object", "bimanual_type_rationale"):
            if isinstance(action.get(field), str):
                action[field] = _canonicalize_domain_text(action[field], ontology)
        detailed_analysis = action.get("detailed_analysis")
        if isinstance(detailed_analysis, dict):
            for field in ("description", "signal", "context"):
                if isinstance(detailed_analysis.get(field), str):
                    detailed_analysis[field] = _canonicalize_domain_text(
                        detailed_analysis[field], ontology
                    )

    for action in canonicalized:
        _canonicalize_action(action)
        if not isinstance(action, dict) or action.get("hands") != "both":
            continue
        nested_actions = action.get("unimanual_actions")
        if not isinstance(nested_actions, dict):
            continue
        for hand_key in ("left_hand", "right_hand"):
            _canonicalize_action(nested_actions.get(hand_key))
    return canonicalized


def _canonicalize_action_name(action_name, ontology=None):
    """Normalize typography without changing task semantics.

    Semantic action canonicalization belongs to the learned action-unification
    stage. This helper deliberately contains no task-, object-, or verb-specific
    rewrite rules.
    """
    ontology = ontology or _empty_task_domain_ontology()
    name = _canonicalize_domain_text(action_name, ontology).casefold()
    return re.sub(r"\s+", " ", name.rstrip(".")).strip()


def _deduplicate_string_list(values):
    output = []
    seen = set()
    for value in values:
        key = value.casefold()
        if key in seen:
            continue
        seen.add(key)
        output.append(value)
    return output


def _canonicalize_action_definition_for_domain(definition, ontology):
    output = copy.deepcopy(definition)
    output["action_name"] = _canonicalize_action_name(
        output.get("action_name", ""), ontology
    )
    for field in ("precondition", "effect"):
        output[field] = _deduplicate_string_list(
            [
                _canonicalize_domain_text(predicate, ontology)
                for predicate in output.get(field, [])
            ]
        )
    return output


def _canonicalize_typed_operators_for_domain(operators, ontology):
    output = copy.deepcopy(operators)
    for operator in output:
        for _, definition in _iter_action_definition_objects(operator):
            canonical = _canonicalize_action_definition_for_domain(
                definition, ontology
            )
            definition.clear()
            definition.update(canonical)
    return output


def _canonicalize_video_operators_for_domain(
    video_name,
    operators,
    ontology,
):
    del video_name
    return _canonicalize_typed_operators_for_domain(operators, ontology)


def _validate_domain_canonicalized_operators(
    source,
    output,
    ontology,
    video_name=None,
):
    expected = (
        _canonicalize_video_operators_for_domain(
            video_name, source, ontology
        )
        if video_name is not None
        else _canonicalize_typed_operators_for_domain(source, ontology)
    )
    if expected != output:
        raise ValueError(
            "Domain-canonicalized operators do not equal deterministic "
            "semantic-field canonicalization"
        )
    source_paths = [
        path
        for operator in source
        for path, _ in _iter_action_definition_objects(operator)
    ]
    output_paths = [
        path
        for operator in output
        for path, _ in _iter_action_definition_objects(operator)
    ]
    if source_paths != output_paths:
        raise ValueError("Domain canonicalization changed typed definition paths")
    forbidden = ontology.get("forbidden_phrases", [])
    for operator_index, operator in enumerate(output):
        for path, definition in _iter_action_definition_objects(operator):
            for field in _ACTION_SEMANTIC_FIELDS:
                values = (
                    definition.get(field, [])
                    if field != "action_name"
                    else [definition.get(field, "")]
                )
                for value in values:
                    for phrase in forbidden:
                        if re.search(
                            rf"(?<![a-z0-9]){re.escape(phrase)}(?![a-z0-9])",
                            str(value),
                            re.IGNORECASE,
                        ):
                            raise ValueError(
                                f"operator[{operator_index}] {path}.{field} "
                                f"retains forbidden domain alias {phrase!r}"
                            )


def _stable_json_dumps(value):
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    )


def _sha256_text(value):
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _action_definition_fingerprint(definition):
    comparable = copy.deepcopy(definition)
    comparable.pop("source_hand", None)
    return _sha256_text(_stable_json_dumps(comparable))


def _action_definition_without_source_hand(definition):
    comparable = copy.deepcopy(definition)
    comparable.pop("source_hand", None)
    return comparable


def _mask_typed_action_predicate_lists(operator):
    masked = copy.deepcopy(operator)
    for _, definition in _iter_action_definition_objects(masked):
        for field in ("precondition", "effect"):
            if isinstance(definition.get(field), list):
                definition[field] = "<predicate-list>"
    return masked


def _call_typed_unification_json(
    prompt,
    response_validator,
    label,
    writer_engine,
    reasoning_effort,
):
    validation_feedback = None
    last_error = None
    for attempt in range(_TYPED_UNIFICATION_MAX_RETRIES):
        try:
            attempt_prompt = _with_validation_feedback(
                prompt, validation_feedback
            )
            response = get_chat_completions(
                [{"role": "user", "content": attempt_prompt}],
                engine=writer_engine,
                reasoning_effort=reasoning_effort,
            )
            parsed = parse_json(response[0])
            return response_validator(parsed)
        except Exception as exc:
            last_error = exc
            validation_feedback = str(exc)
            print(
                f"[{label}] Error attempt {attempt + 1}: "
                f"{validation_feedback}"
            )
    raise RuntimeError(
        f"{label} failed after {_TYPED_UNIFICATION_MAX_RETRIES} attempts: "
        f"{last_error}"
    )


def _load_typed_normalized_domain_inputs(
    data_dir,
    segmentation_version_name,
    operator_version_name,
):
    operator_dir = os.path.join(data_dir, operator_version_name)
    semantic_dir = os.path.join(data_dir, segmentation_version_name)
    if not os.path.isdir(operator_dir):
        raise ValueError(f"Operator directory does not exist: {operator_dir}")
    if not os.path.isdir(semantic_dir):
        raise ValueError(f"Semantic directory does not exist: {semantic_dir}")

    generation_manifest_path = os.path.join(
        operator_dir, "action_definition_generation_manifest.json"
    )
    normalization_manifest_path = os.path.join(
        operator_dir, "predicate_normalization_manifest.json"
    )
    semantic_audit_manifest_path = os.path.join(
        operator_dir, "action_definition_semantic_sequence_audit.json"
    )
    for label, path in (
        ("action-definition generation manifest", generation_manifest_path),
        ("action-sequence semantic audit manifest", semantic_audit_manifest_path),
        ("predicate-normalization manifest", normalization_manifest_path),
    ):
        if not os.path.exists(path):
            raise ValueError(f"Missing {label}: {path}")
    with open(generation_manifest_path) as file:
        generation_manifest = json.load(file)
    with open(semantic_audit_manifest_path) as file:
        semantic_audit_manifest = json.load(file)
    with open(normalization_manifest_path) as file:
        normalization_manifest = json.load(file)
    if generation_manifest.get("version") != (
        "general-purpose-typed-action-generation-v1"
    ):
        raise ValueError("Unsupported action-definition generation manifest")
    if normalization_manifest.get("version") != (
        "general-purpose-typed-predicate-normalization-v1"
    ):
        raise ValueError("Unsupported predicate-normalization manifest")
    if (
        semantic_audit_manifest.get("version")
        != _ACTION_SEQUENCE_SEMANTIC_AUDIT_VERSION
        or semantic_audit_manifest.get("all_videos_pass") is not True
    ):
        raise ValueError(
            "Action-sequence semantic audit manifest is invalid or incomplete"
        )
    if normalization_manifest.get(
        "generation_manifest_sha256"
    ) != _sha256_file(generation_manifest_path):
        raise ValueError(
            "Predicate-normalization manifest is stale for the current "
            "action-definition generation manifest"
        )
    if normalization_manifest.get(
        "semantic_sequence_audit_sha256"
    ) != _sha256_file(semantic_audit_manifest_path):
        raise ValueError(
            "Predicate-normalization manifest is stale for the current "
            "action-sequence semantic audit"
        )

    suffix = "_normalized.json"
    processed_video_names = sorted(
        filename[: -len("_processed")]
        for filename in os.listdir(data_dir)
        if filename.endswith("_processed")
    )
    if TARGET_VIDEOS:
        processed_video_names = [
            video_name
            for video_name in processed_video_names
            if video_name in TARGET_VIDEOS
        ]

    if processed_video_names:
        expected_video_names = processed_video_names
    else:
        expected_video_names = sorted(
            filename[: -len(suffix)]
            for filename in os.listdir(operator_dir)
            if filename.endswith(suffix)
            and (
                not TARGET_VIDEOS
                or filename[: -len(suffix)] in TARGET_VIDEOS
            )
        )
    if not expected_video_names:
        raise ValueError(
            f"No typed normalized operator files found in {operator_dir}"
        )
    expected_video_set = set(expected_video_names)
    for label, manifest in (
        ("generation", generation_manifest),
        ("action-sequence semantic audit", semantic_audit_manifest),
        ("normalization", normalization_manifest),
    ):
        manifest_videos = manifest.get("videos")
        if not isinstance(manifest_videos, dict) or not expected_video_set <= set(
            manifest_videos
        ):
            raise ValueError(
                f"{label} manifest does not cover the selected domain"
            )
        if manifest.get("video_count") != len(manifest_videos):
            raise ValueError(f"{label} manifest video_count is stale")

    inputs = {}
    for video_name in expected_video_names:
        normalized_filename = f"{video_name}{suffix}"
        raw_path = os.path.join(operator_dir, f"{video_name}.json")
        normalized_path = os.path.join(operator_dir, normalized_filename)
        semantic_path = os.path.join(semantic_dir, f"{video_name}.json")
        for label, path in (
            ("raw operator", raw_path),
            ("normalized operator", normalized_path),
            ("semantic segmentation", semantic_path),
        ):
            if not os.path.exists(path):
                raise ValueError(
                    f"Missing {label} for {video_name}: {path}"
                )

        generation_video = generation_manifest.get("videos", {}).get(video_name)
        semantic_audit_video = semantic_audit_manifest.get("videos", {}).get(
            video_name
        )
        normalization_video = normalization_manifest.get("videos", {}).get(
            video_name
        )
        if not all(
            isinstance(record, dict)
            for record in (
                generation_video,
                semantic_audit_video,
                normalization_video,
            )
        ):
            raise ValueError(
                f"Missing generation/audit/normalization provenance for {video_name}"
            )
        if generation_video.get("semantic_sha256") != _sha256_file(
            semantic_path
        ) or generation_video.get("output_sha256") != _sha256_file(raw_path):
            raise ValueError(
                f"Action-definition generation fingerprints are stale for {video_name}"
            )
        if (
            semantic_audit_video.get("overall_verdict") != "pass"
            or semantic_audit_video.get("semantic_sha256")
            != _sha256_file(semantic_path)
            or semantic_audit_video.get("operator_sha256")
            != _sha256_file(raw_path)
        ):
            raise ValueError(
                f"Action-sequence semantic audit is stale or failed for {video_name}"
            )
        if normalization_video.get("raw_sha256") != _sha256_file(
            raw_path
        ) or normalization_video.get("normalized_sha256") != _sha256_file(
            normalized_path
        ):
            raise ValueError(
                f"Predicate-normalization fingerprints are stale for {video_name}"
            )

        with open(raw_path) as file:
            raw_operators = json.load(file)
        with open(normalized_path) as file:
            normalized_operators = json.load(file)
        with open(semantic_path) as file:
            semantic_segments = json.load(file)
        if not (
            isinstance(raw_operators, list)
            and isinstance(normalized_operators, list)
            and isinstance(semantic_segments, list)
            and len(raw_operators)
            == len(normalized_operators)
            == len(semantic_segments)
        ):
            raise ValueError(
                f"{video_name} semantic/raw/normalized lists must have equal "
                "lengths"
            )
        for index, (segment, raw_operator, normalized_operator) in enumerate(
            zip(semantic_segments, raw_operators, normalized_operators)
        ):
            try:
                validate_typed_action_definition_generation(
                    segment,
                    raw_operator,
                )
                cleaned, removals = (
                    remove_hand_related_predicates_from_typed_action_definition(
                        raw_operator
                    )
                )
                if removals or cleaned != raw_operator:
                    raise ValueError(
                        "raw typed action definition contains hand-related "
                        "predicates"
                    )
                validate_typed_action_definition_normalization(
                    raw_operator, normalized_operator
                )
            except ValueError as exc:
                raise ValueError(
                    f"Invalid typed normalized input {video_name}[{index}]: "
                    f"{exc}"
                ) from exc

        inputs[video_name] = {
            "semantic": semantic_segments,
            "raw": raw_operators,
            "normalized": normalized_operators,
            "paths": {
                "semantic": semantic_path,
                "raw": raw_path,
                "normalized": normalized_path,
                "generation_manifest": generation_manifest_path,
                "normalization_manifest": normalization_manifest_path,
            },
        }
    return inputs


def _typed_domain_input_fingerprints(inputs):
    first_record = next(iter(inputs.values()))
    return {
        "generation_manifest": _sha256_file(
            first_record["paths"]["generation_manifest"]
        ),
        "normalization_manifest": _sha256_file(
            first_record["paths"]["normalization_manifest"]
        ),
        "videos": {
            video_name: {
                kind: _sha256_file(record["paths"][kind])
                for kind in ("semantic", "raw", "normalized")
            }
            for video_name, record in sorted(inputs.items())
        },
    }


def _validate_exact_unification_manifest(manifest, expected, label):
    if not isinstance(manifest, dict):
        raise ValueError(f"{label} manifest must be an object")
    if set(manifest) != set(expected):
        missing = sorted(set(expected) - set(manifest))
        extra = sorted(set(manifest) - set(expected))
        raise ValueError(
            f"{label} manifest fields mismatch: missing={missing}, "
            f"extra={extra}"
        )
    mismatches = [
        key for key, value in expected.items() if manifest.get(key) != value
    ]
    if mismatches:
        raise ValueError(
            f"{label} manifest values are stale or corrupt: {mismatches}"
        )


def _predicate_unification_manifest_statistics(
    inputs,
    groups,
    source_to_canonical,
    canonical_predicates,
):
    source_predicates = {
        predicate
        for record in inputs.values()
        for operator in record["normalized"]
        for _, definition in _iter_action_definition_objects(operator)
        for field in ("precondition", "effect")
        for predicate in definition[field]
    }
    deduplications = []
    for video_name, record in sorted(inputs.items()):
        for index, source_operator in enumerate(record["normalized"]):
            _, removed = _replace_predicates_in_typed_operator(
                source_operator,
                source_to_canonical,
                f"{video_name}[{index}]",
            )
            deduplications.extend(removed)
    return {
        "source_predicate_count": len(source_predicates),
        "canonical_predicate_count": len(canonical_predicates),
        "predicate_group_count": len(groups),
        "predicate_space_reduction": (
            len(source_predicates) - len(canonical_predicates)
        ),
        "deduplications": deduplications,
    }


def _action_unification_manifest_statistics(
    unique_actions,
    occurrences,
    groups,
    semantic_catalog,
    typed_catalog,
):
    source_semantics = {
        _action_semantic_fingerprint(action)
        for action in unique_actions.values()
    }
    return {
        "source_action_definition_count": len(unique_actions),
        "source_action_semantics_count": len(source_semantics),
        "canonical_action_semantics_count": len(semantic_catalog),
        "canonical_action_definition_count": len(typed_catalog),
        "action_group_count": len(groups),
        "action_space_reduction": (
            len(source_semantics) - len(semantic_catalog)
        ),
        "typed_definition_space_reduction": (
            len(unique_actions) - len(typed_catalog)
        ),
        "action_occurrence_count": len(occurrences),
    }


def _predicate_unification_profile(predicate):
    compact = _normalize_action_predicate(predicate)
    epistemic = "known whether" in compact or compact.startswith("whether ")
    return {
        "negative": _predicate_is_semantically_negative(predicate),
        "epistemic": epistemic,
    }


def _validate_group_match_response(response, known_group_ids, label):
    if not isinstance(response, dict):
        raise ValueError(f"{label} response must be an object")
    expected_fields = {"matching_group_ids", "equivalence_summary"}
    if set(response) != expected_fields:
        raise ValueError(
            f"{label} response fields must be exactly "
            f"{sorted(expected_fields)}"
        )
    group_ids = response.get("matching_group_ids")
    if not isinstance(group_ids, list) or any(
        not isinstance(group_id, str) for group_id in group_ids
    ):
        raise ValueError(f"{label}.matching_group_ids must be a string list")
    if len(group_ids) != len(set(group_ids)):
        raise ValueError(f"{label}.matching_group_ids contains duplicates")
    unknown = sorted(set(group_ids) - set(known_group_ids))
    if unknown:
        raise ValueError(f"{label} returned unknown group IDs: {unknown}")
    summary = response.get("equivalence_summary")
    if not isinstance(summary, str) or not summary.strip():
        raise ValueError(f"{label}.equivalence_summary must be non-empty")
    return group_ids


def _validate_action_group_partition_response(
    response,
    known_member_ids,
    label,
    must_separate_member_pairs=(),
):
    if not isinstance(response, dict) or set(response) != {
        "equivalence_classes"
    }:
        raise ValueError(
            f"{label} response fields must be exactly ['equivalence_classes']"
        )
    classes = response["equivalence_classes"]
    if not isinstance(classes, list) or not classes:
        raise ValueError(f"{label}.equivalence_classes must be non-empty")

    known_member_ids = set(known_member_ids)
    partitioned_ids = []
    validated_classes = []
    for class_index, equivalence_class in enumerate(classes):
        class_label = f"{label}.equivalence_classes[{class_index}]"
        if not isinstance(equivalence_class, dict) or set(
            equivalence_class
        ) != {"member_ids", "equivalence_summary"}:
            raise ValueError(
                f"{class_label} fields must be exactly member_ids and "
                "equivalence_summary"
            )
        member_ids = equivalence_class["member_ids"]
        if (
            not isinstance(member_ids, list)
            or not member_ids
            or any(not isinstance(member_id, str) for member_id in member_ids)
        ):
            raise ValueError(f"{class_label}.member_ids must be a non-empty string list")
        if len(member_ids) != len(set(member_ids)):
            raise ValueError(f"{class_label}.member_ids contains duplicates")
        unknown = sorted(set(member_ids) - known_member_ids)
        if unknown:
            raise ValueError(f"{class_label} contains unknown IDs: {unknown}")
        summary = equivalence_class["equivalence_summary"]
        if not isinstance(summary, str) or not summary.strip():
            raise ValueError(
                f"{class_label}.equivalence_summary must be non-empty"
            )
        partitioned_ids.extend(member_ids)
        validated_classes.append(sorted(member_ids))

    if len(partitioned_ids) != len(set(partitioned_ids)):
        raise ValueError(f"{label} assigns a member to more than one class")
    missing = sorted(known_member_ids - set(partitioned_ids))
    if missing:
        raise ValueError(f"{label} omits member IDs: {missing}")
    class_by_member_id = {
        member_id: class_index
        for class_index, member_ids in enumerate(validated_classes)
        for member_id in member_ids
    }
    violated_pairs = [
        sorted((first_id, second_id))
        for first_id, second_id in must_separate_member_pairs
        if first_id in class_by_member_id
        and second_id in class_by_member_id
        and class_by_member_id[first_id] == class_by_member_id[second_id]
    ]
    if violated_pairs:
        raise ValueError(
            f"{label} merged demonstrated serial producer-consumer pairs: "
            f"{sorted(violated_pairs)}"
        )
    return sorted(validated_classes, key=lambda values: tuple(values))


def _validate_canonical_member_response(
    response,
    known_member_ids,
    label,
    member_records=None,
):
    if not isinstance(response, dict):
        raise ValueError(f"{label} response must be an object")
    expected_fields = {"canonical_member_id", "selection_summary"}
    if set(response) != expected_fields:
        raise ValueError(
            f"{label} response fields must be exactly "
            f"{sorted(expected_fields)}"
        )
    member_id = response.get("canonical_member_id")
    if member_id not in known_member_ids:
        raise ValueError(
            f"{label} canonical_member_id must be one of "
            f"{sorted(known_member_ids)}, got {member_id!r}"
        )
    summary = response.get("selection_summary")
    if not isinstance(summary, str) or not summary.strip():
        raise ValueError(f"{label}.selection_summary must be non-empty")
    return member_id


def _merge_equivalence_groups(groups, matching_group_ids, new_member):
    if not matching_group_ids:
        next_index = 0
        existing_ids = {group["group_id"] for group in groups}
        while f"g{next_index:04d}" in existing_ids:
            next_index += 1
        groups.append(
            {"group_id": f"g{next_index:04d}", "members": [new_member]}
        )
        return

    matching = [
        group for group in groups if group["group_id"] in matching_group_ids
    ]
    survivor = min(matching, key=lambda group: group["group_id"])
    merged_members = []
    for group in matching:
        merged_members.extend(group["members"])
    merged_members.append(new_member)
    survivor["members"] = list(dict.fromkeys(merged_members))
    groups[:] = [
        group
        for group in groups
        if group is survivor or group["group_id"] not in matching_group_ids
    ]


def _predicate_affirmative_equivalence_key(predicate):
    compact = _normalize_action_predicate(predicate)
    negative_prefix = "it is not that "
    polarity = "negative" if compact.startswith(negative_prefix) else "positive"
    if polarity == "negative":
        compact = compact[len(negative_prefix) :]
    return polarity, compact


def _enforce_predicate_polarity_equivalence_closure(groups):
    """Make positive and canonical-negative equivalence decisions symmetric."""
    parent = {}

    def find(key):
        parent.setdefault(key, key)
        while parent[key] != key:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key

    def union(first, second):
        first_root = find(first)
        second_root = find(second)
        if first_root != second_root:
            parent[max(first_root, second_root)] = min(first_root, second_root)

    for group in groups:
        keys = [
            _predicate_affirmative_equivalence_key(predicate)[1]
            for predicate in group["members"]
        ]
        for key in keys:
            find(key)
        for key in keys[1:]:
            union(keys[0], key)

    buckets = {}
    for group in groups:
        for predicate in group["members"]:
            polarity, key = _predicate_affirmative_equivalence_key(predicate)
            buckets.setdefault((polarity, find(key)), []).append(predicate)

    closed_groups = []
    for index, members in enumerate(buckets.values()):
        closed_groups.append(
            {
                "group_id": f"g{index:04d}",
                "members": list(dict.fromkeys(members)),
            }
        )
    return closed_groups


def _align_predicate_canonicals_across_polarity(groups):
    """Use the same affirmative body for corresponding positive/negative groups."""
    by_base_members = {}
    for group in groups:
        keyed_members = [
            _predicate_affirmative_equivalence_key(predicate)
            for predicate in group["members"]
        ]
        polarities = {polarity for polarity, _ in keyed_members}
        if len(polarities) != 1:
            raise ValueError("Predicate group crosses polarity")
        polarity = next(iter(polarities))
        base_members = frozenset(key for _, key in keyed_members)
        by_base_members.setdefault(base_members, {})[polarity] = group

    for polarity_groups in by_base_members.values():
        positive = polarity_groups.get("positive")
        negative = polarity_groups.get("negative")
        if not positive or not negative:
            continue
        _, positive_key = _predicate_affirmative_equivalence_key(
            positive["canonical_predicate"]
        )
        matching_negative = [
            predicate
            for predicate in negative["members"]
            if _predicate_affirmative_equivalence_key(predicate)[1]
            == positive_key
        ]
        if not matching_negative:
            raise ValueError(
                "Corresponding negative predicate group has no member for "
                "the positive canonical body"
            )
        negative["canonical_predicate"] = matching_negative[0]


def _build_typed_predicate_groups(
    predicates,
    writer_engine,
    reasoning_effort,
    domain_examples_str="{}",
):
    predicate_ids = {
        predicate: f"p{index:04d}"
        for index, predicate in enumerate(sorted(predicates, key=str.casefold))
    }
    groups = []
    for predicate in sorted(predicates, key=str.casefold):
        profile = _predicate_unification_profile(predicate)
        candidate_groups = [
            group
            for group in groups
            if _predicate_unification_profile(group["members"][0]) == profile
        ]
        if not candidate_groups:
            _merge_equivalence_groups(groups, [], predicate)
            continue
        prompt_groups = [
            {
                "group_id": group["group_id"],
                "members": group["members"],
            }
            for group in candidate_groups
        ]
        known_ids = {group["group_id"] for group in candidate_groups}
        prompt = zhuoran_prompt_general_purpose_typed_predicate_equivalence_grouping.format(
            target_predicate=predicate,
            candidate_groups_json=json.dumps(prompt_groups, indent=2),
            domain_examples=domain_examples_str,
        )
        matched_ids = _call_typed_unification_json(
            prompt,
            lambda response, ids=known_ids: _validate_group_match_response(
                response, ids, "predicate grouping"
            ),
            f"predicate grouping: {predicate}",
            writer_engine,
            reasoning_effort,
        )
        _merge_equivalence_groups(groups, matched_ids, predicate)

    groups = _enforce_predicate_polarity_equivalence_closure(groups)

    for group in groups:
        member_records = [
            {
                "member_id": predicate_ids[predicate],
                "predicate": predicate,
            }
            for predicate in sorted(group["members"], key=str.casefold)
        ]
        if len(member_records) == 1:
            canonical_member_id = member_records[0]["member_id"]
        else:
            member_ids = {record["member_id"] for record in member_records}
            prompt = zhuoran_prompt_general_purpose_typed_predicate_canonical_selection.format(
                group_members_json=json.dumps(member_records, indent=2)
            )
            canonical_member_id = _call_typed_unification_json(
                prompt,
                lambda response, ids=member_ids, records=member_records: (
                    _validate_canonical_member_response(
                        response,
                        ids,
                        "predicate canonical selection",
                        member_records=records,
                    )
                ),
                f"predicate canonical selection: {group['group_id']}",
                writer_engine,
                reasoning_effort,
            )
        canonical = next(
            record["predicate"]
            for record in member_records
            if record["member_id"] == canonical_member_id
        )
        group["members"] = [record["predicate"] for record in member_records]
        group["canonical_predicate"] = canonical

    _align_predicate_canonicals_across_polarity(groups)

    groups.sort(key=lambda group: group["canonical_predicate"].casefold())
    source_to_canonical = {}
    output_groups = []
    for index, group in enumerate(groups):
        group_id = f"pg{index:04d}"
        output_groups.append(
            {
                "group_id": group_id,
                "canonical_predicate": group["canonical_predicate"],
                "members": group["members"],
            }
        )
        for member in group["members"]:
            source_to_canonical[member] = group["canonical_predicate"]
    return output_groups, source_to_canonical


def _replace_predicates_in_typed_operator(
    source_operator,
    source_to_canonical,
    occurrence_prefix,
):
    output = copy.deepcopy(source_operator)
    deduplications = []
    for definition_path, definition in _iter_action_definition_objects(output):
        for field in ("precondition", "effect"):
            predicates = definition.get(field)
            if not isinstance(predicates, list):
                raise ValueError(
                    f"{occurrence_prefix}:{definition_path}.{field} must be a list"
                )
            unified = []
            seen = set()
            for index, source_predicate in enumerate(predicates):
                if source_predicate not in source_to_canonical:
                    raise ValueError(
                        f"No predicate-unification mapping for "
                        f"{source_predicate!r}"
                    )
                canonical = source_to_canonical[source_predicate]
                if canonical in seen:
                    deduplications.append(
                        {
                            "occurrence": occurrence_prefix,
                            "path": f"{definition_path}.{field}",
                            "removed_index": index,
                            "source_predicate": source_predicate,
                            "canonical_predicate": canonical,
                        }
                    )
                    continue
                seen.add(canonical)
                unified.append(canonical)
            definition[field] = unified
    return output, deduplications


def validate_typed_predicate_unification(
    source_operator,
    unified_operator,
    source_to_canonical,
):
    errors = []
    if _mask_typed_action_predicate_lists(
        source_operator
    ) != _mask_typed_action_predicate_lists(unified_operator):
        errors.append(
            "predicate unification changed typed schema, action metadata, "
            "action names, or nested execution order"
        )
    try:
        expected, _ = _replace_predicates_in_typed_operator(
            source_operator,
            source_to_canonical,
            "validation",
        )
        if expected != unified_operator:
            errors.append(
                "unified predicate lists do not equal deterministic mapped and "
                "deduplicated source lists"
            )
    except ValueError as exc:
        errors.append(str(exc))

    for path, definition in _iter_action_definition_objects(unified_operator):
        for field in ("precondition", "effect"):
            _validate_action_predicate_list(
                definition.get(field), f"{path}.{field}", errors
            )
    if set(unified_operator) == {
        "bimanual_action_definition",
        "sequential_unimanual_action_definitions",
    }:
        _validate_normalized_uncoordinated_serial_plan(
            unified_operator, errors
        )
    if errors:
        raise ValueError(
            "Typed predicate-unification validation failed:\n- "
            + "\n- ".join(errors[:25])
        )


def _validate_predicate_unification_artifacts(
    inputs,
    unified_by_video,
    groups,
    map_artifact,
    canonical_predicates,
):
    if not isinstance(map_artifact, dict) or set(map_artifact) != {
        "version",
        "source_to_canonical",
    }:
        raise ValueError("Invalid predicate_unification_map.json schema")
    source_to_canonical = map_artifact["source_to_canonical"]
    if not isinstance(source_to_canonical, dict):
        raise ValueError("source_to_canonical must be an object")
    all_source_predicates = {
        predicate
        for record in inputs.values()
        for operator in record["normalized"]
        for _, definition in _iter_action_definition_objects(operator)
        for field in ("precondition", "effect")
        for predicate in definition[field]
    }
    if set(source_to_canonical) != all_source_predicates:
        raise ValueError("Predicate map does not cover the exact source space")
    if not isinstance(groups, list) or not groups:
        raise ValueError("Predicate groups must be a non-empty list")
    grouped_members = []
    group_canonicals = []
    for group in groups:
        expected_fields = {"group_id", "canonical_predicate", "members"}
        if not isinstance(group, dict) or set(group) != expected_fields:
            raise ValueError("Invalid predicate group schema")
        members = group["members"]
        canonical = group["canonical_predicate"]
        if not isinstance(members, list) or canonical not in members:
            raise ValueError("Predicate canonical must be an existing member")
        if len(members) != len(set(members)):
            raise ValueError("Predicate group contains duplicate members")
        profiles = {_stable_json_dumps(_predicate_unification_profile(p)) for p in members}
        if len(profiles) != 1:
            raise ValueError("Predicate group crosses polarity or epistemic class")
        grouped_members.extend(members)
        group_canonicals.append(canonical)
        for member in members:
            if source_to_canonical.get(member) != canonical:
                raise ValueError("Predicate map disagrees with group canonical")
    if set(grouped_members) != all_source_predicates or len(grouped_members) != len(
        all_source_predicates
    ):
        raise ValueError("Predicate groups do not partition the source space")
    expected_catalog = sorted(set(group_canonicals), key=str.casefold)
    if canonical_predicates != expected_catalog:
        raise ValueError("unified_predicates.json does not match group canonicals")
    if set(unified_by_video) != set(inputs):
        raise ValueError("Per-video predicate-unified outputs are incomplete")
    for video_name, record in inputs.items():
        outputs = unified_by_video[video_name]
        if len(outputs) != len(record["normalized"]):
            raise ValueError(f"{video_name} unified operator count mismatch")
        for source, output in zip(record["normalized"], outputs):
            validate_typed_predicate_unification(
                source, output, source_to_canonical
            )


def unify_action_descriptions(
    data_dir=None,
    segmentation_version_name="temporal_segmentation_gemini_2.5_fps_20_hierarchical_semantic",
    operator_version_name="operators_o3",
    writer_engine: str = "gpt-5.6-sol",
    reasoning_effort="medium",
    domain_examples_path=None,
):
    """Unify normalized predicates across videos while preserving typed trees."""
    inputs = _load_typed_normalized_domain_inputs(
        data_dir, segmentation_version_name, operator_version_name
    )
    operator_dir = os.path.join(data_dir, operator_version_name)
    _, domain_examples_str, domain_examples_sha256 = (
        _load_optional_domain_examples(domain_examples_path)
    )
    input_fingerprints = _typed_domain_input_fingerprints(inputs)
    input_fingerprints["optional_domain_examples"] = domain_examples_sha256
    prompt_hash = _sha256_text(
        zhuoran_prompt_general_purpose_typed_predicate_equivalence_grouping
        + zhuoran_prompt_general_purpose_typed_predicate_canonical_selection
        + domain_examples_str
    )
    manifest_path = os.path.join(
        operator_dir, "predicate_unification_manifest.json"
    )
    expected_manifest_identity = {
        "version": _TYPED_PREDICATE_UNIFICATION_VERSION,
        "input_fingerprints": input_fingerprints,
        "prompt_hash": prompt_hash,
        "writer_engine": writer_engine,
        "reasoning_effort": reasoning_effort,
        "domain_examples_mode": (
            "explicit_user_file" if domain_examples_path else "none"
        ),
        "domain_examples_path": (
            os.path.abspath(os.path.expanduser(domain_examples_path))
            if domain_examples_path
            else None
        ),
    }

    if os.path.exists(manifest_path):
        try:
            with open(manifest_path) as file:
                manifest = json.load(file)
            for key, value in expected_manifest_identity.items():
                if manifest.get(key) != value:
                    raise ValueError(f"manifest {key} is stale")
            with open(os.path.join(operator_dir, "predicate_unification_groups.json")) as file:
                groups = json.load(file)
            with open(os.path.join(operator_dir, "predicate_unification_map.json")) as file:
                map_artifact = json.load(file)
            with open(os.path.join(operator_dir, "unified_predicates.json")) as file:
                canonical_predicates = json.load(file)
            unified_by_video = {}
            for video_name in inputs:
                with open(os.path.join(operator_dir, f"{video_name}_unified.json")) as file:
                    unified_by_video[video_name] = json.load(file)
            _validate_predicate_unification_artifacts(
                inputs,
                unified_by_video,
                groups,
                map_artifact,
                canonical_predicates,
            )
            expected_manifest = {
                **expected_manifest_identity,
                **_predicate_unification_manifest_statistics(
                    inputs,
                    groups,
                    map_artifact["source_to_canonical"],
                    canonical_predicates,
                ),
            }
            _validate_exact_unification_manifest(
                manifest,
                expected_manifest,
                "predicate unification",
            )
            print(
                "Typed predicate unification already complete and fully "
                "validated, skipping."
            )
            return
        except Exception as exc:
            print(f"Existing predicate unification will be regenerated: {exc}")

    source_predicates = {
        predicate
        for record in inputs.values()
        for operator in record["normalized"]
        for _, definition in _iter_action_definition_objects(operator)
        for field in ("precondition", "effect")
        for predicate in definition[field]
    }
    groups, source_to_canonical = _build_typed_predicate_groups(
        source_predicates,
        writer_engine,
        reasoning_effort,
        domain_examples_str,
    )
    unified_by_video = {}
    deduplications = []
    for video_name, record in sorted(inputs.items()):
        unified_operators = []
        for index, source_operator in enumerate(record["normalized"]):
            unified, removed = _replace_predicates_in_typed_operator(
                source_operator,
                source_to_canonical,
                f"{video_name}[{index}]",
            )
            validate_typed_predicate_unification(
                source_operator, unified, source_to_canonical
            )
            unified_operators.append(unified)
            deduplications.extend(removed)
        unified_by_video[video_name] = unified_operators

    map_artifact = {
        "version": _TYPED_PREDICATE_UNIFICATION_VERSION,
        "source_to_canonical": dict(sorted(source_to_canonical.items())),
    }
    canonical_predicates = sorted(
        {group["canonical_predicate"] for group in groups},
        key=str.casefold,
    )
    _validate_predicate_unification_artifacts(
        inputs,
        unified_by_video,
        groups,
        map_artifact,
        canonical_predicates,
    )

    manifest = {
        **expected_manifest_identity,
        **_predicate_unification_manifest_statistics(
            inputs,
            groups,
            source_to_canonical,
            canonical_predicates,
        ),
    }
    if manifest["deduplications"] != deduplications:
        raise ValueError(
            "Predicate deduplication audit disagrees with generated records"
        )
    output_items = [
        (
            os.path.join(operator_dir, f"{video_name}_unified.json"),
            operators,
        )
        for video_name, operators in sorted(unified_by_video.items())
    ]
    output_items.extend(
        [
            (
                os.path.join(operator_dir, "unified_predicates.json"),
                canonical_predicates,
            ),
            (
                os.path.join(
                    operator_dir, "predicate_unification_groups.json"
                ),
                groups,
            ),
            (
                os.path.join(operator_dir, "predicate_unification_map.json"),
                map_artifact,
            ),
            (manifest_path, manifest),
        ]
    )
    _write_json_bundle_atomically(output_items, manifest_path)
    print(
        "Saved typed predicate unification: "
        f"{len(source_predicates)} source predicates -> "
        f"{len(canonical_predicates)} canonical predicates"
    )


def _action_semantic_payload(action):
    missing = [field for field in _ACTION_SEMANTIC_FIELDS if field not in action]
    if missing:
        raise ValueError(f"Action is missing semantic fields: {missing}")
    return {
        field: copy.deepcopy(action[field])
        for field in _ACTION_SEMANTIC_FIELDS
    }


def _action_semantic_fingerprint(action):
    return _sha256_text(_stable_json_dumps(_action_semantic_payload(action)))


def _action_nonsemantic_metadata(action):
    return {
        key: copy.deepcopy(value)
        for key, value in action.items()
        if key not in _ACTION_SEMANTIC_FIELDS
    }


def _action_contains_epistemic_predicates(action):
    return any(
        "known whether" in _normalize_action_predicate(predicate)
        for field in ("precondition", "effect")
        for predicate in action.get(field, [])
    )


def _normalize_action_name_surface(action_name):
    """Normalize typography only; never apply task- or verb-specific rewrites."""
    return re.sub(
        r"\s+",
        " ",
        re.sub(r"[._-]+", " ", str(action_name).casefold()),
    ).strip()


def _collect_typed_action_occurrences(unified_by_video):
    occurrences = []
    unique_actions = {}
    for video_name, operators in sorted(unified_by_video.items()):
        for operator_index, operator in enumerate(operators):
            for definition_path, definition in _iter_action_definition_objects(
                operator
            ):
                comparable = _action_definition_without_source_hand(definition)
                fingerprint = _action_definition_fingerprint(comparable)
                unique_actions.setdefault(fingerprint, comparable)
                occurrences.append(
                    {
                        "occurrence_id": (
                            f"{video_name}[{operator_index}]::{definition_path}"
                        ),
                        "video_name": video_name,
                        "operator_index": operator_index,
                        "definition_path": definition_path,
                        "source_hand": definition.get("source_hand"),
                        "source_fingerprint": fingerprint,
                    }
                )
    return unique_actions, occurrences


def _serial_nested_action_separation_constraints(source_by_video):
    """Return source-fingerprint pairs that must remain distinct actions.

    A demonstrated uncoordinated serial plan provides direct causal evidence
    when step 1 establishes a normalized state required by step 2. Collapsing
    those two different source triples into one semantic group erases the
    producer-consumer transition and makes canonical substitution impossible.
    """
    constraints = set()
    for operators in source_by_video.values():
        for operator in operators:
            nested = operator.get(
                "sequential_unimanual_action_definitions"
            )
            if not isinstance(nested, list) or len(nested) != 2:
                continue
            first, second = nested
            links = {
                _action_chain_fact(predicate)
                for predicate in first.get("effect", [])
            } & {
                _action_chain_fact(predicate)
                for predicate in second.get("precondition", [])
            }
            if not links:
                continue
            first_fingerprint = _action_definition_fingerprint(
                _action_definition_without_source_hand(first)
            )
            second_fingerprint = _action_definition_fingerprint(
                _action_definition_without_source_hand(second)
            )
            if first_fingerprint != second_fingerprint:
                constraints.add((first_fingerprint, second_fingerprint))
    return constraints


def _action_group_prompt_record(group, unique_actions, *, max_representatives=4):
    """Build compact, semantics-bearing evidence for one proposed group."""
    members = sorted(
        group["members"],
        key=lambda fingerprint: (
            len(str(unique_actions[fingerprint].get("action_name", ""))),
            len(unique_actions[fingerprint].get("precondition", []))
            + len(unique_actions[fingerprint].get("effect", [])),
            str(unique_actions[fingerprint].get("action_name", "")).casefold(),
            fingerprint,
        ),
    )
    representatives = []
    represented_names = set()
    for fingerprint in members:
        semantics = _action_semantic_payload(unique_actions[fingerprint])
        normalized_name = _normalize_action_name_surface(
            semantics.get("action_name", "")
        )
        if normalized_name in represented_names:
            continue
        represented_names.add(normalized_name)
        representatives.append(semantics)
        if len(representatives) >= max_representatives:
            break
    return {
        "group_id": group["group_id"],
        "action_names": sorted(
            {
                unique_actions[member].get("action_name", "")
                for member in group["members"]
            },
            key=str.casefold,
        ),
        "representative_action_semantics": representatives,
    }


def _build_typed_action_groups(
    unique_actions,
    writer_engine,
    reasoning_effort,
    domain_examples_str="{}",
):
    sorted_fingerprints = sorted(
        unique_actions,
        key=lambda fingerprint: (
            unique_actions[fingerprint].get("action_name", "").casefold(),
            fingerprint,
        ),
    )
    member_ids = {
        fingerprint: f"a{index:04d}"
        for index, fingerprint in enumerate(sorted_fingerprints)
    }
    groups = []
    for fingerprint in sorted_fingerprints:
        action = unique_actions[fingerprint]
        action_semantics = _action_semantic_payload(action)
        candidate_groups = list(groups)
        if not candidate_groups:
            _merge_equivalence_groups(groups, [], fingerprint)
            continue
        normalized_action_name = _normalize_action_name_surface(
            action.get("action_name", "")
        )
        exact_matching_group_ids = [
            group["group_id"]
            for group in candidate_groups
            if any(
                _normalize_action_name_surface(
                    unique_actions[member].get("action_name", "")
                )
                == normalized_action_name
                for member in group["members"]
            )
        ]
        if exact_matching_group_ids:
            _merge_equivalence_groups(
                groups,
                exact_matching_group_ids,
                fingerprint,
            )
            continue
        prompt_groups = [
            _action_group_prompt_record(group, unique_actions)
            for group in candidate_groups
        ]
        known_ids = {group["group_id"] for group in candidate_groups}
        prompt = zhuoran_prompt_general_purpose_typed_action_equivalence_grouping.format(
            target_action_json=json.dumps(action_semantics, indent=2),
            candidate_groups_json=json.dumps(prompt_groups, indent=2),
            domain_examples=domain_examples_str,
        )
        def validate_action_grouping_response(response, ids=known_ids):
            return _validate_group_match_response(
                response, ids, "action grouping"
            )

        matched_ids = _call_typed_unification_json(
            prompt,
            validate_action_grouping_response,
            f"action grouping: {action.get('action_name', '')}",
            writer_engine,
            reasoning_effort,
        )
        _merge_equivalence_groups(groups, matched_ids, fingerprint)

    return groups, member_ids


def _consolidate_typed_action_groups(
    groups,
    unique_actions,
    writer_engine,
    reasoning_effort,
    must_separate_fingerprint_pairs=(),
    prompt_template=None,
    audit_label="cross-group action consolidation",
):
    """Merge semantically equivalent groups using one exhaustive group audit."""
    if len(groups) < 2:
        return copy.deepcopy(groups)
    records = [
        _action_group_prompt_record(
            group,
            unique_actions,
            max_representatives=6,
        )
        for group in sorted(groups, key=lambda record: record["group_id"])
    ]
    known_ids = {record["group_id"] for record in records}
    group_id_by_fingerprint = {
        fingerprint: group["group_id"]
        for group in groups
        for fingerprint in group["members"]
    }
    must_separate_group_pairs = set()
    for first_fingerprint, second_fingerprint in (
        must_separate_fingerprint_pairs
    ):
        first_group_id = group_id_by_fingerprint[first_fingerprint]
        second_group_id = group_id_by_fingerprint[second_fingerprint]
        if first_group_id == second_group_id:
            raise ValueError(
                "Cross-group consolidation received a group that already "
                "merges demonstrated serial producer and consumer actions"
            )
        must_separate_group_pairs.add(
            tuple(sorted((first_group_id, second_group_id)))
        )
    constraint_records = [
        {
            "first_group_id": first_group_id,
            "second_group_id": second_group_id,
        }
        for first_group_id, second_group_id in sorted(
            must_separate_group_pairs
        )
    ]
    if prompt_template is None:
        prompt_template = (
            zhuoran_prompt_general_purpose_typed_action_cross_group_consolidation
        )
    prompt = (
        prompt_template.format(
            group_records_json=json.dumps(records, indent=2),
            serial_separation_constraints_json=json.dumps(
                constraint_records, indent=2
            ),
        )
    )
    equivalence_classes = _call_typed_unification_json(
        prompt,
        lambda response, ids=known_ids: (
            _validate_action_group_partition_response(
                response,
                ids,
                audit_label,
                must_separate_group_pairs,
            )
        ),
        audit_label,
        writer_engine,
        reasoning_effort,
    )
    by_group_id = {group["group_id"]: group for group in groups}
    consolidated = []
    for index, group_id_class in enumerate(equivalence_classes):
        members = []
        for group_id in group_id_class:
            members.extend(by_group_id[group_id]["members"])
        consolidated.append(
            {
                "group_id": f"g{index:04d}",
                "members": sorted(set(members)),
            }
        )
    flattened = [
        member for group in consolidated for member in group["members"]
    ]
    if len(flattened) != len(set(flattened)) or set(flattened) != set(
        unique_actions
    ):
        raise ValueError(
            "Cross-group action consolidation did not preserve the exact "
            "source action space"
        )
    return consolidated


def _refine_typed_action_group_partitions(
    groups,
    unique_actions,
    member_ids,
    writer_engine,
    reasoning_effort,
    domain_examples_str="{}",
    must_separate_fingerprint_pairs=(),
):
    """Split conjunction-risk groups using complete member triples."""
    fingerprint_by_member_id = {
        member_id: fingerprint for fingerprint, member_id in member_ids.items()
    }
    refined_member_lists = []
    for group in sorted(groups, key=lambda record: record["group_id"]):
        members = sorted(
            group["members"], key=lambda fingerprint: member_ids[fingerprint]
        )
        needs_partition_audit = len(members) > 1
        if not needs_partition_audit:
            refined_member_lists.append(members)
            continue
        records = [
            {
                "member_id": member_ids[fingerprint],
                "action_semantics": _action_semantic_payload(
                    unique_actions[fingerprint]
                ),
            }
            for fingerprint in members
        ]
        known_ids = {record["member_id"] for record in records}
        member_set = set(members)
        must_separate_member_pairs = {
            tuple(
                sorted(
                    (
                        member_ids[first_fingerprint],
                        member_ids[second_fingerprint],
                    )
                )
            )
            for first_fingerprint, second_fingerprint in (
                must_separate_fingerprint_pairs
            )
            if first_fingerprint in member_set
            and second_fingerprint in member_set
        }
        constraint_records = [
            {
                "first_member_id": first_member_id,
                "second_member_id": second_member_id,
            }
            for first_member_id, second_member_id in sorted(
                must_separate_member_pairs
            )
        ]
        prompt = (
            zhuoran_prompt_general_purpose_typed_action_group_partition.format(
                group_members_json=json.dumps(records, indent=2),
                domain_examples=domain_examples_str,
                serial_separation_constraints_json=json.dumps(
                    constraint_records, indent=2
                ),
            )
        )
        partition = _call_typed_unification_json(
            prompt,
            lambda response, ids=known_ids: (
                _validate_action_group_partition_response(
                    response,
                    ids,
                    f"action group partition {group['group_id']}",
                    must_separate_member_pairs,
                )
            ),
            f"action group partition: {group['group_id']}",
            writer_engine,
            reasoning_effort,
        )
        for member_id_class in partition:
            refined_member_lists.append(
                [fingerprint_by_member_id[member_id] for member_id in member_id_class]
            )

    refined_member_lists.sort(
        key=lambda members: tuple(sorted(member_ids[member] for member in members))
    )
    refined_groups = [
        {"group_id": f"g{index:04d}", "members": members}
        for index, members in enumerate(refined_member_lists)
    ]
    flattened = [
        member for group in refined_groups for member in group["members"]
    ]
    if len(flattened) != len(set(flattened)) or set(flattened) != set(
        unique_actions
    ):
        raise ValueError(
            "Action group partition refinement did not preserve the exact "
            "source action space"
        )
    return refined_groups


def _select_action_group_canonicals(
    groups,
    unique_actions,
    member_ids,
    writer_engine,
    reasoning_effort,
):
    selected = []
    for group in groups:
        eligible_members = list(group["members"])
        records = [
            {
                "member_id": member_ids[member],
                "action_semantics": _action_semantic_payload(
                    unique_actions[member]
                ),
            }
            for member in eligible_members
        ]
        if len(records) == 1:
            selected_id = records[0]["member_id"]
        else:
            known_ids = {record["member_id"] for record in records}
            prompt = zhuoran_prompt_general_purpose_typed_action_canonical_selection.format(
                group_members_json=json.dumps(records, indent=2)
            )
            selected_id = _call_typed_unification_json(
                prompt,
                lambda response, ids=known_ids: (
                    _validate_canonical_member_response(
                        response, ids, "action canonical selection"
                    )
                ),
                f"action canonical selection: {group['group_id']}",
                writer_engine,
                reasoning_effort,
            )
        canonical_fingerprint = next(
            fingerprint
            for fingerprint in eligible_members
            if member_ids[fingerprint] == selected_id
        )
        selected.append(
            {
                **group,
                "canonical_fingerprint": canonical_fingerprint,
                "canonical_action_semantics": _action_semantic_payload(
                    unique_actions[canonical_fingerprint]
                ),
            }
        )
    return selected


def _replace_actions_in_typed_operator(source_operator, canonical_by_source):
    output = copy.deepcopy(source_operator)
    for _, definition in _iter_action_definition_objects(output):
        fingerprint = _action_definition_fingerprint(definition)
        if fingerprint not in canonical_by_source:
            raise ValueError(
                f"No action-unification mapping for fingerprint {fingerprint}"
            )
        canonical_semantics = canonical_by_source[fingerprint]
        if set(canonical_semantics) != set(_ACTION_SEMANTIC_FIELDS):
            raise ValueError(
                "Canonical action payload must contain only action_name, "
                "precondition, and effect"
            )
        for field in _ACTION_SEMANTIC_FIELDS:
            definition[field] = copy.deepcopy(canonical_semantics[field])
    return output


def validate_typed_action_unification(
    source_operator,
    unified_operator,
    canonical_by_source,
):
    expected = _replace_actions_in_typed_operator(
        source_operator, canonical_by_source
    )
    errors = []
    if expected != unified_operator:
        errors.append(
            "action-unified tree does not equal deterministic canonical "
            "substitution"
        )
    if set(source_operator) != set(unified_operator):
        errors.append("action unification changed top-level typed wrapper fields")
    source_paths = [path for path, _ in _iter_action_definition_objects(source_operator)]
    output_paths = [path for path, _ in _iter_action_definition_objects(unified_operator)]
    if source_paths != output_paths:
        errors.append("action unification changed definition paths or nested order")
    source_definitions = dict(_iter_action_definition_objects(source_operator))
    output_definitions = dict(_iter_action_definition_objects(unified_operator))
    for path, definition in output_definitions.items():
        if path in source_definitions and _action_nonsemantic_metadata(
            definition
        ) != _action_nonsemantic_metadata(source_definitions[path]):
            errors.append(
                f"{path} action unification changed execution or traceability "
                "metadata"
            )
        for field in ("precondition", "effect"):
            _validate_action_predicate_list(
                definition.get(field), f"{path}.{field}", errors
            )
    if set(unified_operator) == {
        "bimanual_action_definition",
        "sequential_unimanual_action_definitions",
    }:
        source_hands = [
            definition.get("source_hand")
            for definition in unified_operator[
                "sequential_unimanual_action_definitions"
            ]
        ]
        expected_source_hands = [
            definition.get("source_hand")
            for definition in source_operator[
                "sequential_unimanual_action_definitions"
            ]
        ]
        if source_hands != expected_source_hands:
            errors.append("action unification changed nested source_hand metadata")
        source_nested = source_operator[
            "sequential_unimanual_action_definitions"
        ]
        output_nested = unified_operator[
            "sequential_unimanual_action_definitions"
        ]
        source_links = {
            _action_chain_fact(effect)
            for effect in source_nested[0].get("effect", [])
        } & {
            _action_chain_fact(precondition)
            for precondition in source_nested[1].get("precondition", [])
        }
        output_links = {
            _action_chain_fact(effect)
            for effect in output_nested[0].get("effect", [])
        } & {
            _action_chain_fact(precondition)
            for precondition in output_nested[1].get("precondition", [])
        }
        if source_links and not output_links:
            errors.append(
                "action unification removed the executable state link from "
                "serial step 1 to serial step 2"
            )
    if errors:
        raise ValueError(
            "Typed action-unification validation failed:\n- "
            + "\n- ".join(errors[:25])
        )


def _finalize_action_groups(
    groups,
    unique_actions,
    member_ids,
    writer_engine,
    reasoning_effort,
):
    selected_groups = _select_action_group_canonicals(
        groups,
        unique_actions,
        member_ids,
        writer_engine,
        reasoning_effort,
    )
    selected_groups.sort(
        key=lambda group: (
            group["canonical_action_semantics"].get(
                "action_name", ""
            ).casefold(),
            group["canonical_fingerprint"],
        )
    )
    output_groups = []
    canonical_by_source = {}
    source_to_group = {}
    for index, group in enumerate(selected_groups):
        group_id = f"ag{index:04d}"
        members = sorted(
            group["members"],
            key=lambda member: (
                unique_actions[member].get("action_name", "").casefold(),
                member,
            ),
        )
        output_groups.append(
            {
                "group_id": group_id,
                "canonical_action_semantics": group[
                    "canonical_action_semantics"
                ],
                "members": [
                    {
                        "member_id": member_ids[member],
                        "fingerprint": member,
                        "action_semantics": _action_semantic_payload(
                            unique_actions[member]
                        ),
                        "metadata": _action_nonsemantic_metadata(
                            unique_actions[member]
                        ),
                    }
                    for member in members
                ],
            }
        )
        for member in members:
            canonical_by_source[member] = group[
                "canonical_action_semantics"
            ]
            source_to_group[member] = group_id
    return output_groups, canonical_by_source, source_to_group


def _canonical_map_from_output_groups(groups):
    return {
        member["fingerprint"]: group["canonical_action_semantics"]
        for group in groups
        for member in group["members"]
    }


def _evaluate_action_group_canonicals(
    source_by_video,
    semantic_by_video,
    groups,
):
    canonical_by_source = _canonical_map_from_output_groups(groups)
    source_to_group = {
        member["fingerprint"]: group["group_id"]
        for group in groups
        for member in group["members"]
    }
    outputs_by_video = {}
    issues = []
    for video_name, operators in sorted(source_by_video.items()):
        outputs = []
        for operator_index, operator in enumerate(operators):
            output = _replace_actions_in_typed_operator(
                operator, canonical_by_source
            )
            try:
                validate_typed_action_unification(
                    operator, output, canonical_by_source
                )
            except ValueError as exc:
                issues.append(
                    {
                        "message": (
                            f"{video_name}[{operator_index}] entry: {exc}"
                        ),
                        "group_ids": sorted(
                            {
                                source_to_group[
                                    _action_definition_fingerprint(definition)
                                ]
                                for _, definition in (
                                    _iter_action_definition_objects(operator)
                                )
                            }
                        ),
                    }
                )
            outputs.append(output)
        try:
            validate_typed_action_definition_sequence(
                semantic_by_video[video_name],
                outputs,
                validate_entries=False,
            )
        except ValueError as exc:
            issues.append(
                {
                    "message": f"{video_name} chain: {exc}",
                    "group_ids": sorted(
                        {
                            source_to_group[
                                _action_definition_fingerprint(definition)
                            ]
                            for operator in operators
                            for _, definition in (
                                _iter_action_definition_objects(operator)
                            )
                        }
                    ),
                }
            )
        outputs_by_video[video_name] = outputs
    return outputs_by_video, issues


def _select_chain_safe_action_group_canonicals(
    source_by_video,
    semantic_by_video,
    output_groups,
):
    """Choose existing group members that preserve every demonstrated chain.

    Canonical choices can be coupled: changing either of two linked actions in
    isolation may leave the same number of validation failures, while changing
    both restores the chain. Use conflict-directed best-first search so those
    equal-score intermediate states remain reachable.
    """
    base_groups = copy.deepcopy(output_groups)
    group_index_by_id = {
        group["group_id"]: index for index, group in enumerate(base_groups)
    }
    candidates = []
    initial_state = []
    for group in base_groups:
        unique_candidates = {}
        for member in group["members"]:
            semantics = member["action_semantics"]
            unique_candidates.setdefault(_stable_json_dumps(semantics), semantics)
        ordered = [
            copy.deepcopy(unique_candidates[key])
            for key in sorted(unique_candidates)
        ]
        selected_key = _stable_json_dumps(
            group["canonical_action_semantics"]
        )
        if selected_key not in unique_candidates:
            raise ValueError(
                f"Group {group['group_id']} canonical action is not an "
                "existing complete member"
            )
        candidates.append(ordered)
        initial_state.append(
            next(
                index
                for index, semantics in enumerate(ordered)
                if _stable_json_dumps(semantics) == selected_key
            )
        )
    initial_state = tuple(initial_state)

    def groups_for_state(state):
        groups = copy.deepcopy(base_groups)
        for index, candidate_index in enumerate(state):
            groups[index]["canonical_action_semantics"] = copy.deepcopy(
                candidates[index][candidate_index]
            )
        return groups

    def evaluate(state):
        groups = groups_for_state(state)
        outputs, issues = _evaluate_action_group_canonicals(
            source_by_video, semantic_by_video, groups
        )
        return groups, outputs, issues

    initial_groups, initial_outputs, initial_issues = evaluate(initial_state)
    if not initial_issues:
        return (
            initial_groups,
            _canonical_map_from_output_groups(initial_groups),
            initial_outputs,
        )

    queue = []
    seen = {initial_state}
    serial = 0

    def enqueue(state, groups, outputs, issues):
        nonlocal serial
        changes = sum(
            value != initial_state[index]
            for index, value in enumerate(state)
        )
        heapq.heappush(
            queue,
            (
                len(issues),
                changes,
                state,
                serial,
                groups,
                outputs,
                issues,
            ),
        )
        serial += 1

    enqueue(
        initial_state,
        initial_groups,
        initial_outputs,
        initial_issues,
    )
    best_issues = initial_issues
    max_evaluations = max(2000, len(base_groups) * 250)
    evaluations = 1
    while queue and evaluations < max_evaluations:
        _, _, state, _, groups, outputs, issues = heapq.heappop(queue)
        if not issues:
            return groups, _canonical_map_from_output_groups(groups), outputs
        if len(issues) < len(best_issues):
            best_issues = issues
        implicated_ids = issues[0].get("group_ids", [])
        implicated_indexes = [
            group_index_by_id[group_id]
            for group_id in implicated_ids
            if group_id in group_index_by_id
            and len(candidates[group_index_by_id[group_id]]) > 1
        ]
        if not implicated_indexes:
            implicated_indexes = [
                index
                for index, group_candidates in enumerate(candidates)
                if len(group_candidates) > 1
            ]
        for group_index in implicated_indexes:
            for candidate_index in range(len(candidates[group_index])):
                if candidate_index == state[group_index]:
                    continue
                neighbor = list(state)
                neighbor[group_index] = candidate_index
                neighbor = tuple(neighbor)
                if neighbor in seen:
                    continue
                seen.add(neighbor)
                neighbor_groups, neighbor_outputs, neighbor_issues = evaluate(
                    neighbor
                )
                evaluations += 1
                enqueue(
                    neighbor,
                    neighbor_groups,
                    neighbor_outputs,
                    neighbor_issues,
                )
                if evaluations >= max_evaluations:
                    break
            if evaluations >= max_evaluations:
                break

    implicated_ids = sorted(
        {
            group_id
            for issue in best_issues
            for group_id in issue.get("group_ids", [])
        }
    )
    diagnostic_groups = []
    for group_id in implicated_ids:
        group_index = group_index_by_id.get(group_id)
        if group_index is None:
            continue
        diagnostic_groups.append(
            {
                "group_id": group_id,
                "candidate_action_semantics": candidates[group_index],
            }
        )
    raise ValueError(
        "Canonical-member conflict-directed search exhausted its deterministic "
        f"budget after {evaluations} selections; best remaining failures:\n- "
        + "\n- ".join(issue["message"] for issue in best_issues[:20])
        + "\nImplicated canonical groups:\n"
        + json.dumps(diagnostic_groups, indent=2)
    )


def _build_typed_action_catalog(groups):
    """Build one canonical semantic action with all observed execution forms."""
    catalog = []
    for group in groups:
        variants = {}
        for member in group["members"]:
            metadata = member["metadata"]
            variant = {"manuality": metadata.get("manuality")}
            if metadata.get("manuality") == "bimanual":
                variant["bimanual_type"] = metadata.get("bimanual_type")
            key = _stable_json_dumps(variant)
            variants.setdefault(key, variant)
        catalog.append(
            {
                **copy.deepcopy(group["canonical_action_semantics"]),
                "execution_variants": sorted(
                    variants.values(),
                    key=lambda variant: (
                        variant.get("manuality", ""),
                        variant.get("bimanual_type", ""),
                    ),
                ),
            }
        )
    return sorted(
        catalog,
        key=lambda action: (
            action.get("action_name", "").casefold(),
            _stable_json_dumps(action),
        ),
    )


def _build_action_semantics_catalog(groups):
    return sorted(
        [group["canonical_action_semantics"] for group in groups],
        key=lambda semantics: (
            semantics.get("action_name", "").casefold(),
            _stable_json_dumps(semantics),
        ),
    )


def _build_action_semantic_duplicate_audit(typed_catalog):
    normalized_name_groups = {}
    semantic_fingerprint_groups = {}
    for action_index, action in enumerate(typed_catalog):
        normalized_name = _normalize_action_name_surface(
            action.get("action_name", "")
        )
        normalized_name_groups.setdefault(normalized_name, []).append(
            action_index
        )
        semantic_fingerprint = _sha256_text(
            _stable_json_dumps(
                {field: action[field] for field in _ACTION_SEMANTIC_FIELDS}
            )
        )
        semantic_fingerprint_groups.setdefault(semantic_fingerprint, []).append(
            action_index
        )
    duplicate_name_groups = [
        {"normalized_action_name": name, "action_indices": indices}
        for name, indices in sorted(normalized_name_groups.items())
        if len(indices) > 1
    ]
    exact_semantic_duplicate_groups = [
        {
            "semantic_fingerprint": fingerprint,
            "action_indices": indices,
        }
        for fingerprint, indices in sorted(semantic_fingerprint_groups.items())
        if len(indices) > 1
    ]
    return {
        "version": _TYPED_ACTION_UNIFICATION_VERSION,
        "canonical_action_count": len(typed_catalog),
        "duplicate_name_groups": duplicate_name_groups,
        "exact_semantic_duplicate_groups": exact_semantic_duplicate_groups,
        "all_semantic_actions_unique": not duplicate_name_groups
        and not exact_semantic_duplicate_groups,
    }


def _build_action_unification_chainability_audit(
    semantic_by_video,
    action_unified_by_video,
):
    video_reports = {}
    for video_name in sorted(action_unified_by_video):
        video_reports[video_name] = validate_typed_action_definition_sequence(
            semantic_by_video[video_name],
            action_unified_by_video[video_name],
            validate_entries=False,
        )
    return {
        "version": _TYPED_ACTION_UNIFICATION_VERSION,
        "all_videos_chainable": True,
        "video_count": len(video_reports),
        "action_count": sum(
            report["action_count"] for report in video_reports.values()
        ),
        "videos": video_reports,
    }


def _validate_action_unification_artifacts(
    source_by_video,
    semantic_by_video,
    action_unified_by_video,
    unique_actions,
    occurrences,
    groups,
    map_artifact,
    semantic_catalog,
    typed_catalog,
    unified_action_predicates,
    chainability_audit,
    semantic_duplicate_audit,
):
    if not isinstance(map_artifact, dict) or set(map_artifact) != {
        "version",
        "source_fingerprint_to_group_id",
        "occurrence_to_group_id",
    }:
        raise ValueError("Invalid action_unification_map.json schema")
    source_to_group = map_artifact["source_fingerprint_to_group_id"]
    if set(source_to_group) != set(unique_actions):
        raise ValueError("Action map does not cover the exact source action space")
    grouped_fingerprints = []
    canonical_by_group = {}
    canonical_by_source = {}
    for group in groups:
        expected_fields = {
            "group_id",
            "canonical_action_semantics",
            "members",
        }
        if not isinstance(group, dict) or set(group) != expected_fields:
            raise ValueError("Invalid action group schema")
        canonical = group["canonical_action_semantics"]
        if set(canonical) != set(_ACTION_SEMANTIC_FIELDS):
            raise ValueError(
                "Canonical action semantics must contain exactly action_name, "
                "precondition, and effect"
            )
        members = group["members"]
        if not isinstance(members, list) or not members:
            raise ValueError("Action group members must be non-empty")
        for member in members:
            if not isinstance(member, dict) or set(member) != {
                "member_id",
                "fingerprint",
                "action_semantics",
                "metadata",
            }:
                raise ValueError("Invalid action group member schema")
        member_semantics = [
            member.get("action_semantics") for member in members
        ]
        if canonical not in member_semantics:
            raise ValueError(
                "Canonical action semantics must be one complete existing "
                "member triple"
            )
        canonical_by_group[group["group_id"]] = canonical
        for member in members:
            fingerprint = member.get("fingerprint")
            if fingerprint not in unique_actions:
                raise ValueError("Action group contains unknown fingerprint")
            source_action = unique_actions[fingerprint]
            if member.get("action_semantics") != _action_semantic_payload(
                source_action
            ):
                raise ValueError(
                    "Action group member semantic fields were modified"
                )
            if member.get("metadata") != _action_nonsemantic_metadata(
                source_action
            ):
                raise ValueError("Action group member metadata was modified")
            if source_to_group.get(fingerprint) != group["group_id"]:
                raise ValueError("Action map disagrees with group membership")
            grouped_fingerprints.append(fingerprint)
            canonical_by_source[fingerprint] = canonical
    if set(grouped_fingerprints) != set(unique_actions) or len(
        grouped_fingerprints
    ) != len(unique_actions):
        raise ValueError("Action groups do not partition the source action space")
    expected_occurrence_map = {
        occurrence["occurrence_id"]: source_to_group[
            occurrence["source_fingerprint"]
        ]
        for occurrence in occurrences
    }
    if map_artifact["occurrence_to_group_id"] != expected_occurrence_map:
        raise ValueError("Occurrence action map is incomplete or inconsistent")

    expected_semantic_catalog = _build_action_semantics_catalog(groups)
    if semantic_catalog != expected_semantic_catalog:
        raise ValueError(
            "unified_action_semantics.json does not match group canonicals"
        )
    expected_typed_catalog = _build_typed_action_catalog(groups)
    if typed_catalog != expected_typed_catalog:
        raise ValueError(
            "unified_actions.json does not match the one-entry-per-semantic-"
            "action catalog with execution variants"
        )
    for action in typed_catalog:
        if set(action) != set(_ACTION_SEMANTIC_FIELDS) | {
            "execution_variants"
        }:
            raise ValueError("Invalid unified_actions.json entry schema")
        if not action["execution_variants"]:
            raise ValueError("Canonical action must list an execution variant")
        if any("source_hand" in variant for variant in action["execution_variants"]):
            raise ValueError("Catalog execution variants must not contain source_hand")
    expected_semantic_duplicate_audit = (
        _build_action_semantic_duplicate_audit(typed_catalog)
    )
    if semantic_duplicate_audit != expected_semantic_duplicate_audit:
        raise ValueError(
            "action_unification_semantic_duplicate_audit.json is stale or invalid"
        )
    if not semantic_duplicate_audit["all_semantic_actions_unique"]:
        raise ValueError(
            "Final action catalog still contains semantic-name duplicates or "
            "an under-specified source action alongside a source-specific "
            "equivalent"
        )
    expected_predicates = sorted(
        {
            _affirmative_base_predicate(predicate)
            for action in semantic_catalog
            for field in ("precondition", "effect")
            for predicate in action[field]
        },
        key=str.casefold,
    )
    if unified_action_predicates != expected_predicates:
        raise ValueError(
            "unified_action_predicates.json does not match action catalog"
        )
    if set(action_unified_by_video) != set(source_by_video):
        raise ValueError("Per-video action-unified outputs are incomplete")
    if set(semantic_by_video) != set(source_by_video):
        raise ValueError("Semantic inputs do not cover the action-unified videos")
    for video_name, source_operators in source_by_video.items():
        outputs = action_unified_by_video[video_name]
        if len(outputs) != len(source_operators):
            raise ValueError(f"{video_name} action-unified count mismatch")
        for source, output in zip(source_operators, outputs):
            validate_typed_action_unification(
                source, output, canonical_by_source
            )
        validate_typed_action_definition_sequence(
            semantic_by_video[video_name],
            outputs,
            validate_entries=False,
        )
    expected_chainability_audit = (
        _build_action_unification_chainability_audit(
            semantic_by_video,
            action_unified_by_video,
        )
    )
    if chainability_audit != expected_chainability_audit:
        raise ValueError(
            "action_unification_chainability_audit.json is stale or invalid"
        )


def unify_all_actions(
    data_dir=None,
    segmentation_version_name="temporal_segmentation_gemini_2.5_fps_20_hierarchical_semantic",
    operator_version_name="operators_o3",
    writer_engine: str = "gpt-5.6-sol",
    reasoning_effort="medium",
    task_domain_ontology_path=None,
    domain_examples_path=None,
):
    """Canonicalize action semantics while preserving typed execution metadata."""
    if task_domain_ontology_path is not None:
        raise ValueError(
            "task_domain_ontology_path is no longer supported by the "
            "general-purpose action-unification path; use the explicit "
            "domain_examples_path only for illustrative user-provided examples"
        )
    inputs = _load_typed_normalized_domain_inputs(
        data_dir, segmentation_version_name, operator_version_name
    )
    operator_dir = os.path.join(data_dir, operator_version_name)
    predicate_map_path = os.path.join(
        operator_dir, "predicate_unification_map.json"
    )
    predicate_manifest_path = os.path.join(
        operator_dir, "predicate_unification_manifest.json"
    )
    if not os.path.exists(predicate_map_path) or not os.path.exists(
        predicate_manifest_path
    ):
        raise ValueError(
            "Typed predicate unification must complete before action unification"
        )
    with open(predicate_map_path) as file:
        predicate_map_artifact = json.load(file)
    source_to_canonical_predicate = predicate_map_artifact.get(
        "source_to_canonical", {}
    )
    predicate_unified_by_video = {}
    unified_input_paths = {}
    for video_name, record in inputs.items():
        unified_path = os.path.join(operator_dir, f"{video_name}_unified.json")
        if not os.path.exists(unified_path):
            raise ValueError(
                f"Missing predicate-unified operators for {video_name}: "
                f"{unified_path}"
            )
        with open(unified_path) as file:
            predicate_unified = json.load(file)
        if len(predicate_unified) != len(record["normalized"]):
            raise ValueError(f"{video_name} predicate-unified count mismatch")
        for source, output in zip(record["normalized"], predicate_unified):
            validate_typed_predicate_unification(
                source, output, source_to_canonical_predicate
            )
        predicate_unified_by_video[video_name] = predicate_unified
        unified_input_paths[video_name] = unified_path

    source_by_video = {
        video_name: copy.deepcopy(operators)
        for video_name, operators in sorted(
            predicate_unified_by_video.items()
        )
    }
    semantic_by_video = {
        video_name: record["semantic"]
        for video_name, record in sorted(inputs.items())
    }
    for video_name in source_by_video:
        validate_typed_action_definition_sequence(
            semantic_by_video[video_name],
            source_by_video[video_name],
            validate_entries=False,
        )

    _, domain_examples_str, domain_examples_sha256 = (
        _load_optional_domain_examples(domain_examples_path)
    )

    input_fingerprints = {
        "predicate_manifest": _sha256_file(predicate_manifest_path),
        "predicate_unified_files": {
            video_name: _sha256_file(path)
            for video_name, path in sorted(unified_input_paths.items())
        },
        "optional_domain_examples": domain_examples_sha256,
    }
    prompt_hash = _sha256_text(
        zhuoran_prompt_general_purpose_typed_action_equivalence_grouping
        + zhuoran_prompt_general_purpose_typed_action_cross_group_consolidation
        + zhuoran_prompt_general_purpose_typed_action_residual_duplicate_audit
        + zhuoran_prompt_general_purpose_typed_action_group_partition
        + zhuoran_prompt_general_purpose_typed_action_canonical_selection
        + domain_examples_str
    )
    manifest_path = os.path.join(
        operator_dir, "action_unification_manifest.json"
    )
    expected_manifest_identity = {
        "version": _TYPED_ACTION_UNIFICATION_VERSION,
        "input_fingerprints": input_fingerprints,
        "prompt_hash": prompt_hash,
        "writer_engine": writer_engine,
        "reasoning_effort": reasoning_effort,
        "domain_examples_mode": (
            "explicit_user_file" if domain_examples_path else "none"
        ),
        "domain_examples_path": (
            os.path.abspath(os.path.expanduser(domain_examples_path))
            if domain_examples_path
            else None
        ),
    }
    unique_actions, occurrences = _collect_typed_action_occurrences(
        source_by_video
    )
    serial_separation_constraints = (
        _serial_nested_action_separation_constraints(source_by_video)
    )

    if os.path.exists(manifest_path):
        try:
            with open(manifest_path) as file:
                manifest = json.load(file)
            for key, value in expected_manifest_identity.items():
                if manifest.get(key) != value:
                    raise ValueError(f"manifest {key} is stale")
            with open(os.path.join(operator_dir, "action_unification_groups.json")) as file:
                groups = json.load(file)
            with open(os.path.join(operator_dir, "action_unification_map.json")) as file:
                map_artifact = json.load(file)
            with open(os.path.join(operator_dir, "unified_actions.json")) as file:
                typed_catalog = json.load(file)
            with open(
                os.path.join(operator_dir, "unified_action_semantics.json")
            ) as file:
                semantic_catalog = json.load(file)
            with open(os.path.join(operator_dir, "unified_action_predicates.json")) as file:
                unified_action_predicates = json.load(file)
            with open(
                os.path.join(
                    operator_dir,
                    "action_unification_chainability_audit.json",
                )
            ) as file:
                chainability_audit = json.load(file)
            with open(
                os.path.join(
                    operator_dir,
                    "action_unification_semantic_duplicate_audit.json",
                )
            ) as file:
                semantic_duplicate_audit = json.load(file)
            action_unified_by_video = {}
            for video_name in source_by_video:
                with open(os.path.join(operator_dir, f"{video_name}_action_unified.json")) as file:
                    action_unified_by_video[video_name] = json.load(file)
            _validate_action_unification_artifacts(
                source_by_video,
                semantic_by_video,
                action_unified_by_video,
                unique_actions,
                occurrences,
                groups,
                map_artifact,
                semantic_catalog,
                typed_catalog,
                unified_action_predicates,
                chainability_audit,
                semantic_duplicate_audit,
            )
            expected_manifest = {
                **expected_manifest_identity,
                **_action_unification_manifest_statistics(
                    unique_actions,
                    occurrences,
                    groups,
                    semantic_catalog,
                    typed_catalog,
                ),
            }
            _validate_exact_unification_manifest(
                manifest,
                expected_manifest,
                "action unification",
            )
            print(
                "Typed action unification already complete and fully "
                "validated, skipping."
            )
            return
        except Exception as exc:
            print(f"Existing action unification will be regenerated: {exc}")

    groups, member_ids = _build_typed_action_groups(
        unique_actions,
        writer_engine,
        reasoning_effort,
        domain_examples_str,
    )
    groups = _refine_typed_action_group_partitions(
        groups,
        unique_actions,
        member_ids,
        writer_engine,
        reasoning_effort,
        domain_examples_str,
        serial_separation_constraints,
    )
    consolidated = _consolidate_typed_action_groups(
        groups,
        unique_actions,
        writer_engine,
        reasoning_effort,
        serial_separation_constraints,
    )
    if len(consolidated) < len(groups):
        groups = _refine_typed_action_group_partitions(
            consolidated,
            unique_actions,
            member_ids,
            writer_engine,
            reasoning_effort,
            domain_examples_str,
            serial_separation_constraints,
        )
    else:
        groups = consolidated
    # The final independent audit is intentionally one-way. Repeatedly
    # alternating two stochastic partitioners can oscillate even when both
    # outputs are individually schema-valid. This pass has the strictest
    # principal-action criteria, exact-ID validation, and causal separation
    # constraints; canonical substitution and every video chain are validated
    # below before any artifact is committed.
    groups = _consolidate_typed_action_groups(
        groups,
        unique_actions,
        writer_engine,
        reasoning_effort,
        serial_separation_constraints,
        prompt_template=(
            zhuoran_prompt_general_purpose_typed_action_residual_duplicate_audit
        ),
        audit_label="residual action duplicate audit",
    )
    output_groups, _, source_to_group = _finalize_action_groups(
        groups,
        unique_actions,
        member_ids,
        writer_engine,
        reasoning_effort,
    )
    (
        output_groups,
        canonical_by_source,
        action_unified_by_video,
    ) = _select_chain_safe_action_group_canonicals(
        source_by_video,
        semantic_by_video,
        output_groups,
    )

    occurrence_to_group = {
        occurrence["occurrence_id"]: source_to_group[
            occurrence["source_fingerprint"]
        ]
        for occurrence in occurrences
    }
    map_artifact = {
        "version": _TYPED_ACTION_UNIFICATION_VERSION,
        "source_fingerprint_to_group_id": dict(sorted(source_to_group.items())),
        "occurrence_to_group_id": dict(sorted(occurrence_to_group.items())),
    }
    semantic_catalog = _build_action_semantics_catalog(output_groups)
    typed_catalog = _build_typed_action_catalog(output_groups)
    unified_action_predicates = sorted(
        {
            _affirmative_base_predicate(predicate)
            for action in semantic_catalog
            for field in ("precondition", "effect")
            for predicate in action[field]
        },
        key=str.casefold,
    )
    chainability_audit = _build_action_unification_chainability_audit(
        semantic_by_video,
        action_unified_by_video,
    )
    semantic_duplicate_audit = _build_action_semantic_duplicate_audit(
        typed_catalog
    )
    _validate_action_unification_artifacts(
        source_by_video,
        semantic_by_video,
        action_unified_by_video,
        unique_actions,
        occurrences,
        output_groups,
        map_artifact,
        semantic_catalog,
        typed_catalog,
        unified_action_predicates,
        chainability_audit,
        semantic_duplicate_audit,
    )

    manifest = {
        **expected_manifest_identity,
        **_action_unification_manifest_statistics(
            unique_actions,
            occurrences,
            output_groups,
            semantic_catalog,
            typed_catalog,
        ),
    }
    output_items = [
        (
            os.path.join(
                operator_dir, f"{video_name}_action_unified.json"
            ),
            operators,
        )
        for video_name, operators in sorted(action_unified_by_video.items())
    ]
    output_items.extend(
        [
            (
                os.path.join(operator_dir, "unified_actions.json"),
                typed_catalog,
            ),
            (
                os.path.join(
                    operator_dir, "unified_action_semantics.json"
                ),
                semantic_catalog,
            ),
            (
                os.path.join(
                    operator_dir, "action_unification_groups.json"
                ),
                output_groups,
            ),
            (
                os.path.join(operator_dir, "action_unification_map.json"),
                map_artifact,
            ),
            (
                os.path.join(
                    operator_dir, "unified_action_predicates.json"
                ),
                unified_action_predicates,
            ),
            (
                os.path.join(
                    operator_dir,
                    "action_unification_chainability_audit.json",
                ),
                chainability_audit,
            ),
            (
                os.path.join(
                    operator_dir,
                    "action_unification_semantic_duplicate_audit.json",
                ),
                semantic_duplicate_audit,
            ),
            (manifest_path, manifest),
        ]
    )
    _write_json_bundle_atomically(output_items, manifest_path)
    print(
        "Saved typed action unification: "
        f"{len({_action_semantic_fingerprint(action) for action in unique_actions.values()})} "
        f"source semantic triples -> {len(semantic_catalog)} canonical triples; "
        f"{len(typed_catalog)} typed execution variants preserved"
    )


def remove_hand_from_action_definitions(data_dir=None, operator_version_name="operators_o3"):
    """
    Post-process unified operators to remove hand-related predicates from preconditions/effects.
    Reads {operator_version_name}/{video_base_name}_unified.json and writes
    {operator_version_name}/{video_base_name}_unified_wohand.json.
    """
    operator_dir = os.path.join(data_dir, operator_version_name)
    os.makedirs(operator_dir, exist_ok=True)

    video_filenames = [f for f in os.listdir(data_dir) if f.endswith("_processed")]

    # keywords = ["hand", "reachable", "surface", "position", "previous", "obstruct", "clear", "present", "stable", "enough", "free", "accessible", "unobstructed", "upright", "location", "hold", "space", "available", "installed", "user", "within", "view"]
    keywords = ["hand"]

    for video_filename in video_filenames:
        video_base_name = video_filename.split("_processed")[0]

        if TARGET_VIDEOS and video_base_name not in TARGET_VIDEOS:
            continue

        original_video_path = os.path.join(data_dir, f"{video_base_name}_fps_20.mp4")
        if not os.path.exists(original_video_path):
            print(f"Video {original_video_path} does not exist, skipping")
            continue

        unified_path = os.path.join(operator_dir, f"{video_base_name}.json")
        output_path = os.path.join(operator_dir, f"{video_base_name}.json")

        if not os.path.exists(unified_path):
            print(f"Unified operators not found for {video_base_name}: {unified_path}. Skipping.")
            raise ValueError(f"Unified operators not found for {video_base_name}: {unified_path}")

        print(f"Removing hand-related predicates for video: {video_base_name}")
        try:
            operators = json.load(open(unified_path))
        except Exception as e:
            print(f"Failed to read unified operators for {video_base_name}: {e}")
            continue

        processed_ops = []
        for op in operators:
            pre_list = op.get("precondition", [])
            eff_list = op.get("effect", [])

            filtered_pre = [p for p in pre_list if not any(k in p.lower() for k in keywords)]
            filtered_eff = [e for e in eff_list if not any(k in e.lower() for k in keywords)]

            processed_op = {
                **op,
                "precondition": filtered_pre,
                "effect": filtered_eff,
            }
            processed_ops.append(processed_op)

        try:
            with open(output_path, "w") as f:
                json.dump(processed_ops, f, indent=4)
            print(f"Saved hand-removed unified operators to {output_path}")
        except Exception as e:
            print(f"Failed to save hand-removed unified operators for {video_base_name}: {e}")

def fix_three_valued_predicates_in_action_definitions(data_dir=None, operator_version_name="operators_o3"):
    """
    Post-process unified operators to remove hand-related predicates from preconditions/effects.
    Reads {operator_version_name}/{video_base_name}_unified.json and writes
    {operator_version_name}/{video_base_name}_unified_wohand.json.
    """
    operator_dir = os.path.join(data_dir, operator_version_name)
    os.makedirs(operator_dir, exist_ok=True)

    video_filenames = [f for f in os.listdir(data_dir) if f.endswith("_processed")]

    for video_filename in video_filenames:
        video_base_name = video_filename.split("_processed")[0]

        if TARGET_VIDEOS and video_base_name not in TARGET_VIDEOS:
            continue

        original_video_path = os.path.join(data_dir, f"{video_base_name}_fps_20.mp4")
        if not os.path.exists(original_video_path):
            print(f"Video {original_video_path} does not exist, skipping")
            continue

        unified_path = os.path.join(operator_dir, f"{video_base_name}_unified.json")
        output_path = os.path.join(operator_dir, f"{video_base_name}_unified_fixed.json")

        if not os.path.exists(unified_path):
            print(f"Unified operators not found for {video_base_name}: {unified_path}. Skipping.")
            raise ValueError(f"Unified operators not found for {video_base_name}: {unified_path}")

        print(f"Fixing three-valued-predicates unified operators for video: {video_base_name}")

        operators = json.load(open(unified_path))
        processed_ops = []
        three_valued_prefix = "It is known whether"
        for oi, op in enumerate(operators):
            if any("whether" in s for s in op.get("effect", [])):
                refined_effect = list()
                for e in op.get("effect", []):
                    if e.strip().startswith(three_valued_prefix):
                        clause = e.strip()[len(three_valued_prefix):].strip()
                        if clause and clause[0].islower():
                            clause = clause[0].upper() + clause[1:]
                        refined_effect.append(e)
                        refined_effect.append(clause) if "not" not in op.get("action_name", "") else refined_effect.append(f"It is not that {e.strip()[len(three_valued_prefix):].strip()}")
                    else:
                        pass
                # for e in op.get("effect", []):
                #     if e.strip().startswith(three_valued_prefix):
                #         pass
                #     else:
                #         refined_effect.add(e)
                refined_operator = {
                    "action_name": op.get("action_name", ""),
                    "precondition": op.get("precondition", []),
                    "effect": list(dict.fromkeys(refined_effect))
                }
                processed_ops.append(refined_operator)
            else:
                processed_ops.append(op)
        with open(output_path, "w") as f:
            json.dump(processed_ops, f, indent=4)
        print(f"Saved fixed-three-valued-predicates unified operators to {output_path}")

    print("Finished fixing all unified operators, resolving incorrect three-valued predicates in effects.")

def visualize_operators(data_dir=None, segmentation_version_name="temporal_segmentation_gemini_2.5_fps_20_hierarchical_semantic", operator_version_name="operators_o3", new_fps=20):
    """
    Create annotated video segments showing action operators with preconditions and effects.

    Args:
        data_dir: Directory containing video files, segmentation results, and operators
        segmentation_version_name: Name of the segmentation results directory
        operator_version_name: Name of the operators directory
        new_fps: FPS for video processing and output

    Creates:
        Annotated video segments with overlaid text showing action names,
        preconditions, and effects for each temporal segment.
    """

    video_filenames = [f for f in os.listdir(data_dir) if f.endswith("_processed")]
    segmentation_dir = os.path.join(data_dir, segmentation_version_name)
    operator_dir = os.path.join(data_dir, operator_version_name)

    segmentation_version_name = os.path.basename(segmentation_dir)
    operator_version_name = os.path.basename(operator_dir)

    operator_visualization_dir = os.path.join(data_dir, f"visualization_{segmentation_version_name}_{operator_version_name}")
    if os.path.exists(operator_visualization_dir):
        shutil.rmtree(operator_visualization_dir)
    os.makedirs(operator_visualization_dir, exist_ok=True)

    for video_filename in video_filenames:
        video_base_name = video_filename.split("_processed")[0]

        if TARGET_VIDEOS and video_base_name not in TARGET_VIDEOS:
            continue

        print("processing video: ", video_base_name)
        original_video_path = os.path.join(data_dir, f"{video_base_name}_fps_{new_fps}.mp4")
        video_frame_dir = os.path.join(data_dir, f"{video_base_name}_processed")

        operator_path = os.path.join(operator_dir, f"{video_base_name}.json")

        temporal_segments = json.load(open(os.path.join(segmentation_dir, f"{video_base_name}.json")))
        operators = json.load(open(operator_path))
        assert len(operators) == len(temporal_segments)

        fps = get_video_fps(original_video_path)
        frames = load_frames_from_folder(video_frame_dir)

        video_operator_visualization_path = os.path.join(operator_visualization_dir, f"{video_base_name}")
        os.makedirs(video_operator_visualization_path, exist_ok=True)

        for si, segment in enumerate(temporal_segments):
            # arm = segment["arm"]
            start_time = segment["start_time"]
            end_time = segment["end_time"]
            # object = segment["object"]
            # summary = segment["summary"]
            # detailed_description = segment["detailed_analysis"]
            # action_what = detailed_description["description"]
            # action_why = detailed_description["signal"]
            # action_relation = detailed_description["context"]

            operator = operators[si]
            action_name = operator["action_name"]
            precondition = operator["precondition"]
            effect = operator["effect"]
            precondition_str = "; ".join(precondition)
            effect_str = "; ".join(effect)

            # parse time from mm:ss to seconds
            start_time = from_mmss_to_seconds(start_time)
            end_time = from_mmss_to_seconds(end_time)
            # get the start and end frame index
            start_frame_index, end_frame_index = get_frame_indices_from_start_and_end_seconds(start_time, end_time, int(fps))

            segment_frames = frames[start_frame_index:end_frame_index]

            annotated_frames = []
            for frame in segment_frames:
                annotated_frame = annotate_image(frame, {
                    # "arm": arm,
                    "action_name": action_name,
                    "precondition": precondition_str,
                    "effect": effect_str,
                    # "summary": summary,
                    # "action_what": action_what,
                    # "action_relation": action_relation,
                },  font_scale=0.3, line_spacing=2, color=(255, 255, 255))
                annotated_frames.append(annotated_frame)

            # save the segment frames to a video

            annotated_video_path = os.path.join(video_operator_visualization_path, f"{si}_annotated.mp4")
            if "primitive_type" not in segment:
                action_type = segment["action_type"]
                annotated_video_path = os.path.join(video_operator_visualization_path, f"{si}_{action_type}.mp4")
            compile_frames(annotated_frames, annotated_video_path, fps)


def extract_predicate_examples(data_dir=None, segmentation_version_name="temporal_segmentation_gemini_2.5_fps_20_hierarchical_semantic", operator_version_name="operators_o3", new_fps=20, num_margin_frames=5, offset=0.0):
    """
    Extract visual examples for predicate learning from manual contact annotation-based segmentation.

    IMPORTANT: This function is designed for the new manual contact annotation approach where
    each segment includes pre-contact, in-contact, and post-contact stages.

    Extraction logic (with temporal offsets for meaningful sampling):
    - Precondition examples: Extracted BEFORE start_time (preconditions hold before the action starts)
    - Effect positive examples: Extracted AFTER end_time (effects hold after the action completes)
    - Effect negative examples: Extracted BEFORE start_time (same timing as preconditions, effects don't hold yet)

    The offset parameter specifies how far before start_time and after end_time to extract examples,
    providing temporal separation from the action boundaries for cleaner samples.
    """

    num_margin_frames = num_margin_frames
    # Temporal offsets to sample before start and after end of action segments
    # offset controls the distance from segment boundaries:
    # - For preconditions and negative effects: sample 'offset' seconds BEFORE start_time
    # - For positive effects: sample 'offset' seconds AFTER end_time
    start_offset_seconds = offset  # Offset BEFORE start_time
    end_offset_seconds = offset    # Offset AFTER end_time

    video_filenames = [f for f in os.listdir(data_dir) if f.endswith("_processed")]

    segmentation_dir = os.path.join(data_dir, segmentation_version_name)
    operator_dir = os.path.join(data_dir, operator_version_name)
    segmentation_version_name = os.path.basename(segmentation_dir)
    operator_version_name = os.path.basename(operator_dir)

    predicate_base_dir = os.path.join(data_dir, f"predicates_manual_annotation_{segmentation_version_name}_{operator_version_name}")

    if os.path.exists(predicate_base_dir):
        shutil.rmtree(predicate_base_dir)
    os.makedirs(predicate_base_dir, exist_ok=True)

    for video_filename in video_filenames:
        video_base_name = video_filename.split("_processed")[0]

        if TARGET_VIDEOS and video_base_name not in TARGET_VIDEOS:
            continue

        original_video_path = os.path.join(data_dir, f"{video_base_name}_fps_20.mp4")
        if not os.path.exists(original_video_path):
            print(f"Video {original_video_path} does not exist, skipping")
            continue

        original_video_path = os.path.join(data_dir, f"{video_base_name}_fps_{new_fps}.mp4")
        video_frame_dir = os.path.join(data_dir, f"{video_base_name}_processed")

        print("processing video: ", video_base_name)

        # Prefer unified operators if available; otherwise fallback to original
        operator_path_unified = os.path.join(operator_dir, f"{video_base_name}_unified.json")
        operator_path_original = os.path.join(operator_dir, f"{video_base_name}.json")
        assert os.path.exists(operator_path_unified), f"Unified operators not found for {video_base_name}: {operator_path_unified}"
        operator_path = operator_path_unified
        print(f"Using unified operators: {operator_path}")
        # else:
        #     operator_path = operator_path_original
        #     print(f"Normalized operators not found. Using original: {operator_path}")

        temporal_segments = json.load(open(os.path.join(segmentation_dir, f"{video_base_name}.json")))
        operators = json.load(open(operator_path))
        assert len(operators) == len(temporal_segments)

        fps = get_video_fps(original_video_path)
        frames = load_frames_from_folder(video_frame_dir)
        frame_indices = list(range(len(frames)))

        for si, segment in enumerate(tqdm(temporal_segments, desc=f"Extracting examples for {video_base_name}, iterating over segments")):
            # arm = segment["arm"]
            start_time = segment["start_time"]
            end_time = segment["end_time"]
            action_type = segment["action_type"]
            # object = segment["object"]
            # summary = segment["summary"]
            # detailed_description = segment["detailed_description"]
            # action_what = detailed_description["action_what"]
            # action_why = detailed_description["action_why"]
            # action_relation = detailed_description["action_relation"]

            operator = operators[si]
            precondition = operator["precondition"]
            effect = operator["effect"]
            action_name = operator["action_name"]

            # parse time from mm:ss to seconds
            start_time = from_mmss_to_seconds(start_time)
            end_time = from_mmss_to_seconds(end_time)
            # get the start and end frame index
            start_frame_index, end_frame_index = get_frame_indices_from_start_and_end_seconds(start_time, end_time, int(fps))

            # first make sure it's within the range of the video
            start_frame_index = max(0, start_frame_index)
            end_frame_index = min(len(frames) - 1, end_frame_index)

            print("-" * 100)
            print("segment: ", si)
            print("start_time: ", start_time)
            print("end_time: ", end_time)
            print("start_frame_index: ", start_frame_index)
            print("end_frame_index: ", end_frame_index)
            print("precondition: ", precondition)
            print("effect: ", effect)

            # NEW LOGIC FOR MANUAL CONTACT ANNOTATION SEGMENTATION:
            # Extract examples based on when predicates actually hold:
            # - Preconditions hold BEFORE the action starts
            # - Effects hold AFTER the action completes

            start_offset_frames = int(start_offset_seconds * fps)
            end_offset_frames = int(end_offset_seconds * fps)
            segment_length = end_frame_index - start_frame_index

            # get positive examples for precondition (BEFORE start_time, where preconditions hold)
            pre_pos_end_frame_index = start_frame_index - start_offset_frames
            pre_pos_start_frame_index = pre_pos_end_frame_index - num_margin_frames
            # Boundary check: ensure we don't go before frame 0
            pre_pos_start_frame_index = max(0, pre_pos_start_frame_index)
            pre_pos_end_frame_index = max(0, pre_pos_end_frame_index)
            pre_pos_frames = frames[pre_pos_start_frame_index:pre_pos_end_frame_index + 1]
            pre_pos_frame_indices = frame_indices[pre_pos_start_frame_index:pre_pos_end_frame_index + 1]

            # get positive examples for effect (AFTER end_time, where effects hold)
            eff_pos_start_frame_index = end_frame_index + end_offset_frames
            eff_pos_end_frame_index = eff_pos_start_frame_index + num_margin_frames
            # Boundary check: ensure we don't exceed the last frame
            max_frame_index = len(frames) - 1
            eff_pos_start_frame_index = min(max_frame_index, eff_pos_start_frame_index)
            eff_pos_end_frame_index = min(max_frame_index, eff_pos_end_frame_index)
            eff_pos_frames = frames[eff_pos_start_frame_index:eff_pos_end_frame_index + 1]
            eff_pos_frame_indices = frame_indices[eff_pos_start_frame_index:eff_pos_end_frame_index + 1]

            # get negative examples for effect (BEFORE start_time, same timing as preconditions, where effects don't hold yet)
            eff_neg_end_frame_index = start_frame_index - start_offset_frames
            eff_neg_start_frame_index = eff_neg_end_frame_index - num_margin_frames
            # Boundary check: ensure we don't go before frame 0
            eff_neg_start_frame_index = max(0, eff_neg_start_frame_index)
            eff_neg_end_frame_index = max(0, eff_neg_end_frame_index)
            eff_neg_frames = frames[eff_neg_start_frame_index:eff_neg_end_frame_index + 1]
            eff_neg_frame_indices = frame_indices[eff_neg_start_frame_index:eff_neg_end_frame_index + 1]

            print(f"Segment frames: {start_frame_index}-{end_frame_index} (length: {segment_length})")
            print(f"Offset frames: start-{start_offset_frames}, end+{end_offset_frames}")
            print(f"Precondition sampling (before start): frames {pre_pos_frame_indices}")
            print(f"Effect positive sampling (after end): frames {eff_pos_frame_indices}")
            print(f"Effect negative sampling (before start): frames {eff_neg_frame_indices}")
            # import pdb; pdb.set_trace()

            # Helper function for folder creation (use global is_negative_sentence/extract_affirmative_clause)
            def ensure_dir(path: str):
                os.makedirs(path, exist_ok=True)

            # PRE_POS: affirmative → positive_examples; negative → use affirmative clause, negative_examples
            for predicate in precondition:
                # if action_type == "manipulation" and ("contain" in predicate.lower() or "is filled" in predicate.lower()):
                #     continue

                if action_type == "manipulation" and "turn on" in action_name.lower() and ("contain" in predicate.lower() or "empty" in predicate.lower()):
                    continue

                if is_negative_sentence(predicate):
                    folder_name = extract_affirmative_clause(predicate)
                    subfolder = "negative_examples"
                else:
                    folder_name = predicate
                    subfolder = "positive_examples"

                predicate_dir = os.path.join(predicate_base_dir, folder_name)
                target_dir = os.path.join(predicate_dir, subfolder)
                ensure_dir(target_dir)

                for frame, frame_index in zip(pre_pos_frames, pre_pos_frame_indices):
                    cv2.imwrite(os.path.join(target_dir, f"{video_base_name}_{frame_index}_{si}_pre_pos.jpg"), frame)

            # EFF_POS: affirmative → positive_examples; negative → use affirmative clause, negative_examples
            for predicate in effect:
                if is_negative_sentence(predicate):
                    folder_name = extract_affirmative_clause(predicate)
                    subfolder = "negative_examples"
                else:
                    folder_name = predicate
                    subfolder = "positive_examples"

                predicate_dir = os.path.join(predicate_base_dir, folder_name)
                target_dir = os.path.join(predicate_dir, subfolder)
                ensure_dir(target_dir)

                for frame, frame_index in zip(eff_pos_frames, eff_pos_frame_indices):
                    cv2.imwrite(os.path.join(target_dir, f"{video_base_name}_{frame_index}_{si}_eff_pos.jpg"), frame)

                # EFF_NEG guard for information_gathering remains
                # if action_type == "information_gathering" and not ("known" in predicate.lower() or "whether" in predicate.lower()):
                #     continue
                # if action_type == "manipulation" and "wait" in action_name.lower():
                #     continue
                if action_type == "information_gathering" and not ("known" in predicate.lower() or "whether" in predicate.lower()) and ("contain" in predicate.lower() or "empty" in predicate.lower()):
                    continue

                # EFF_NEG: affirmative → negative_examples; negative → use affirmative clause, positive_examples
                if is_negative_sentence(predicate):
                    eff_neg_folder_name = extract_affirmative_clause(predicate)
                    eff_neg_subfolder = "positive_examples"
                else:
                    eff_neg_folder_name = predicate
                    eff_neg_subfolder = "negative_examples"

                eff_neg_dir = os.path.join(predicate_base_dir, eff_neg_folder_name)
                eff_neg_target_dir = os.path.join(eff_neg_dir, eff_neg_subfolder)
                ensure_dir(eff_neg_target_dir)

                for frame, frame_index in zip(eff_neg_frames, eff_neg_frame_indices):
                    cv2.imwrite(os.path.join(eff_neg_target_dir, f"{video_base_name}_{frame_index}_{si}_eff_neg.jpg"), frame)


def is_negative_sentence(sentence: str) -> bool:
    """Return True if sentence starts with a supported negative prefix."""
    s = sentence.strip().lower()
    return s.startswith("it is not true that") or s.startswith("it is not that")


def extract_affirmative_clause(sentence: str) -> str:
    """Extract the affirmative clause after the negative prefix. Capitalize first char and ensure trailing period.

    If no negative prefix is found, return the sentence unchanged.
    """
    s = sentence.strip()
    lowered = s.lower()
    prefixes = ["it is not true that", "it is not that"]
    for pref in prefixes:
        if lowered.startswith(pref):
            clause = s[len(pref):].strip()
            if len(clause) > 0 and clause[-1] not in ['.', '!', '?']:
                clause = clause + "."
            if clause:
                clause = clause[0].upper() + clause[1:]
            return clause
    return s


def recompose_negative_sentence(original_sentence: str, affirmative_clause: str) -> str:
    """Rebuild the negative sentence using the original prefix variant and the provided affirmative clause."""
    s = original_sentence.strip()
    lowered = s.lower()
    prefixes = ["it is not true that", "it is not that"]
    for pref in prefixes:
        if lowered.startswith(pref):
            # Use the original casing for the prefix as it appears in the input
            original_prefix = s[:len(pref)]
            # After "that ", the following clause should start lowercased (unless proper noun),
            # so we decapitalize the first character if it's an uppercase letter.
            clause = affirmative_clause.strip()
            if clause and clause[0].isalpha() and clause[0].isupper():
                clause = clause[0].lower() + clause[1:]
            return f"{original_prefix} {clause}"
    # If no prefix, return clause as a fallback
    return affirmative_clause


_VISUALIZATION_ROWS = {
    "left_contact": 1,
    "right_contact": 2,
    "object_contact": 3,
    "left_primitive": 4,
    "right_primitive": 5,
    "left_semantic": 6,
    "right_semantic": 7,
    "bimanual_semantic": 8,
    "left_action": 9,
    "right_action": 10,
    "bimanual_action": 11,
}


def _load_validated_typed_action_visualization_artifacts(
    data_dir,
    segmentation_version_name,
    operator_version_name,
):
    """Load final action-unification artifacts after a complete read-only audit."""
    operator_dir = os.path.join(data_dir, operator_version_name)
    inputs = _load_typed_normalized_domain_inputs(
        data_dir, segmentation_version_name, operator_version_name
    )
    required_files = {
        "predicate_map": "predicate_unification_map.json",
        "predicate_manifest": "predicate_unification_manifest.json",
        "action_manifest": "action_unification_manifest.json",
        "action_groups": "action_unification_groups.json",
        "action_map": "action_unification_map.json",
        "typed_catalog": "unified_actions.json",
        "semantic_catalog": "unified_action_semantics.json",
        "predicate_catalog": "unified_action_predicates.json",
        "chainability_audit": (
            "action_unification_chainability_audit.json"
        ),
        "semantic_duplicate_audit": (
            "action_unification_semantic_duplicate_audit.json"
        ),
    }
    paths = {
        key: os.path.join(operator_dir, filename)
        for key, filename in required_files.items()
    }
    missing = [path for path in paths.values() if not os.path.exists(path)]
    if missing:
        raise ValueError(
            "Final typed action-unification artifacts are incomplete:\n- "
            + "\n- ".join(missing)
        )

    with open(paths["predicate_map"]) as file:
        predicate_map = json.load(file)
    source_to_canonical_predicate = predicate_map.get(
        "source_to_canonical", {}
    )
    predicate_unified_by_video = {}
    predicate_unified_paths = {}
    for video_name, record in sorted(inputs.items()):
        unified_path = os.path.join(
            operator_dir, f"{video_name}_unified.json"
        )
        if not os.path.exists(unified_path):
            raise ValueError(
                f"Missing predicate-unified operators for {video_name}: "
                f"{unified_path}"
            )
        with open(unified_path) as file:
            predicate_unified = json.load(file)
        if len(predicate_unified) != len(record["normalized"]):
            raise ValueError(
                f"{video_name} predicate-unified count mismatch"
            )
        for source, output in zip(record["normalized"], predicate_unified):
            validate_typed_predicate_unification(
                source, output, source_to_canonical_predicate
            )
        predicate_unified_by_video[video_name] = predicate_unified
        predicate_unified_paths[video_name] = unified_path

    source_by_video = {
        video_name: copy.deepcopy(operators)
        for video_name, operators in sorted(
            predicate_unified_by_video.items()
        )
    }
    semantic_by_video = {
        video_name: record["semantic"]
        for video_name, record in sorted(inputs.items())
    }
    with open(paths["action_manifest"]) as file:
        manifest = json.load(file)
    if manifest.get("version") != _TYPED_ACTION_UNIFICATION_VERSION:
        raise ValueError(
            "action_unification_manifest.json uses an unsupported version"
        )
    input_fingerprints = {
        "predicate_manifest": _sha256_file(paths["predicate_manifest"]),
        "predicate_unified_files": {
            video_name: _sha256_file(path)
            for video_name, path in sorted(predicate_unified_paths.items())
        },
        "optional_domain_examples": manifest.get("input_fingerprints", {}).get(
            "optional_domain_examples"
        ),
    }
    if manifest.get("input_fingerprints") != input_fingerprints:
        raise ValueError(
            "action_unification_manifest.json is stale for the current "
            "predicate-unified inputs"
        )
    if not isinstance(manifest.get("prompt_hash"), str) or not manifest[
        "prompt_hash"
    ]:
        raise ValueError(
            "action_unification_manifest.json has an invalid prompt_hash"
        )
    for field in ("writer_engine", "reasoning_effort"):
        if not isinstance(manifest.get(field), str) or not manifest[field]:
            raise ValueError(
                f"action_unification_manifest.json has invalid {field}"
            )

    with open(paths["action_groups"]) as file:
        groups = json.load(file)
    with open(paths["action_map"]) as file:
        map_artifact = json.load(file)
    with open(paths["typed_catalog"]) as file:
        typed_catalog = json.load(file)
    with open(paths["semantic_catalog"]) as file:
        semantic_catalog = json.load(file)
    with open(paths["predicate_catalog"]) as file:
        predicate_catalog = json.load(file)
    with open(paths["chainability_audit"]) as file:
        chainability_audit = json.load(file)
    with open(paths["semantic_duplicate_audit"]) as file:
        semantic_duplicate_audit = json.load(file)

    action_unified_by_video = {}
    for video_name in source_by_video:
        action_path = os.path.join(
            operator_dir, f"{video_name}_action_unified.json"
        )
        if not os.path.exists(action_path):
            raise ValueError(
                f"Missing final action-unified operators for {video_name}: "
                f"{action_path}"
            )
        with open(action_path) as file:
            action_unified_by_video[video_name] = json.load(file)

    unique_actions, occurrences = _collect_typed_action_occurrences(
        source_by_video
    )
    _validate_action_unification_artifacts(
        source_by_video,
        semantic_by_video,
        action_unified_by_video,
        unique_actions,
        occurrences,
        groups,
        map_artifact,
        semantic_catalog,
        typed_catalog,
        predicate_catalog,
        chainability_audit,
        semantic_duplicate_audit,
    )
    expected_manifest = {
        "version": _TYPED_ACTION_UNIFICATION_VERSION,
        "input_fingerprints": input_fingerprints,
        "prompt_hash": manifest["prompt_hash"],
        "writer_engine": manifest["writer_engine"],
        "reasoning_effort": manifest["reasoning_effort"],
        "domain_examples_mode": manifest.get("domain_examples_mode"),
        "domain_examples_path": manifest.get("domain_examples_path"),
        **_action_unification_manifest_statistics(
            unique_actions,
            occurrences,
            groups,
            semantic_catalog,
            typed_catalog,
        ),
    }
    _validate_exact_unification_manifest(
        manifest, expected_manifest, "action unification"
    )
    return {
        "manifest": manifest,
        "groups": groups,
        "map": map_artifact,
        "typed_catalog": typed_catalog,
        "semantic_catalog": semantic_catalog,
        "predicate_catalog": predicate_catalog,
        "chainability_audit": chainability_audit,
        "semantic_duplicate_audit": semantic_duplicate_audit,
        "actions_by_video": action_unified_by_video,
    }


def _visualization_interval(record, start_field, end_field, label):
    start_value = record.get(start_field)
    end_value = record.get(end_field)
    start_seconds = _parse_mmss(start_value, f"{label}.{start_field}")
    end_seconds = _parse_mmss(end_value, f"{label}.{end_field}")
    if end_seconds < start_seconds:
        raise ValueError(
            f"{label} ends before it starts: {start_value} -> {end_value}"
        )
    return start_value, end_value, start_seconds, end_seconds


def _typed_action_visualization_group_context(artifacts):
    if not artifacts:
        return {}
    group_by_id = {
        group["group_id"]: {
            "group_id": group["group_id"],
            "canonical_action_semantics": copy.deepcopy(
                group["canonical_action_semantics"]
            ),
            "occurrences": [],
        }
        for group in artifacts["groups"]
    }
    occurrence_map = artifacts["map"]["occurrence_to_group_id"]
    seen_occurrences = set()
    for video_name, operators in sorted(
        artifacts["actions_by_video"].items()
    ):
        for operator_index, operator in enumerate(operators):
            for definition_path, definition in _iter_action_definition_objects(
                operator
            ):
                occurrence_id = (
                    f"{video_name}[{operator_index}]::{definition_path}"
                )
                group_id = occurrence_map.get(occurrence_id)
                if group_id not in group_by_id:
                    raise ValueError(
                        f"Unknown canonical group for {occurrence_id}: "
                        f"{group_id!r}"
                    )
                seen_occurrences.add(occurrence_id)
                group_by_id[group_id]["occurrences"].append(
                    {
                        "occurrence_id": occurrence_id,
                        "video_name": video_name,
                        "operator_index": operator_index,
                        "definition_path": definition_path,
                        "action_name": definition.get("action_name", ""),
                        "manuality": definition.get("manuality", ""),
                        "bimanual_type": definition.get(
                            "bimanual_type", ""
                        ),
                        "source_hand": definition.get("source_hand", ""),
                    }
                )
    if seen_occurrences != set(occurrence_map):
        missing = sorted(set(occurrence_map) - seen_occurrences)
        extra = sorted(seen_occurrences - set(occurrence_map))
        raise ValueError(
            "Action occurrence map does not match final per-video outputs: "
            f"missing={missing[:5]}, extra={extra[:5]}"
        )
    return group_by_id


def _build_typed_visualization_entries(
    video_name,
    contact_annotation,
    contact_segmentation,
    semantic_segments,
    actions=None,
    occurrence_to_group=None,
):
    """Build one validated source of truth for all visualization traces."""
    entries = []

    def add_entry(
        layer,
        row_key,
        label,
        record,
        start_field,
        end_field,
        color_key,
        **metadata,
    ):
        entry_label = str(label or "").strip()
        if not entry_label:
            raise ValueError(
                f"{video_name} {layer} entry on {row_key} has an empty label"
            )
        entry_index = len(entries)
        interval_label = f"{video_name}.{layer}[{entry_index}]"
        start, end, start_seconds, end_seconds = _visualization_interval(
            record, start_field, end_field, interval_label
        )
        entry = {
            "entry_id": f"{video_name}::{layer}::{entry_index:04d}",
            "video_name": video_name,
            "layer": layer,
            "row": _VISUALIZATION_ROWS[row_key],
            "row_key": row_key,
            "label": entry_label,
            "start_time": start,
            "end_time": end,
            "start_seconds": start_seconds,
            "end_seconds": end_seconds,
            "color_key": color_key,
            "record": copy.deepcopy(record),
        }
        entry.update(metadata)
        entries.append(entry)
        return entry

    if not isinstance(contact_annotation, list):
        raise ValueError(f"{video_name} contact annotation must be a list")
    for index, contact in enumerate(contact_annotation):
        contact_type = contact.get("type")
        hand = contact.get("hand")
        if contact_type == "hand-object" and hand == "left":
            row_key, color_key = "left_contact", "left"
        elif contact_type == "hand-object" and hand == "right":
            row_key, color_key = "right_contact", "right"
        elif contact_type == "object-object":
            row_key, color_key = "object_contact", "object"
        else:
            raise ValueError(
                f"{video_name} contact[{index}] has unsupported type/hand: "
                f"{contact_type!r}/{hand!r}"
            )
        add_entry(
            "contact",
            row_key,
            ", ".join(contact.get("objects", [])),
            contact,
            "start",
            "end",
            color_key,
        )

    if not isinstance(contact_segmentation, dict):
        raise ValueError(f"{video_name} contact segmentation must be an object")
    for hand, row_key, color_key in (
        ("left_hand", "left_primitive", "left"),
        ("right_hand", "right_primitive", "right"),
    ):
        primitives = contact_segmentation.get(hand, [])
        if not isinstance(primitives, list):
            raise ValueError(f"{video_name}.{hand} primitives must be a list")
        for primitive in primitives:
            add_entry(
                "primitive",
                row_key,
                primitive.get("primitive_type", ""),
                primitive,
                "start_time",
                "end_time",
                color_key,
            )

    validate_high_level_semantic_segmentation(
        semantic_segments,
        low_level_segments=contact_segmentation,
        object_object_contacts=[
            contact
            for contact in contact_annotation
            if contact.get("type") == "object-object"
        ],
    )
    for segment_index, segment in enumerate(semantic_segments):
        hands = segment.get("hands")
        if hands in {"left", "right"}:
            add_entry(
                "semantic",
                f"{hands}_semantic",
                segment.get("summary"),
                segment,
                "start_time",
                "end_time",
                hands,
                semantic_index=segment_index,
                visual_level="standalone_unimanual",
            )
            continue

        if hands != "both":
            raise ValueError(
                f"{video_name} semantic[{segment_index}] has invalid hands"
            )
        nested_actions = segment.get("unimanual_actions")
        if not isinstance(nested_actions, dict):
            raise ValueError(
                f"{video_name} semantic[{segment_index}] lacks nested actions"
            )
        for hand in ("left", "right"):
            nested = nested_actions.get(f"{hand}_hand")
            if not isinstance(nested, dict):
                raise ValueError(
                    f"{video_name} semantic[{segment_index}] lacks {hand} "
                    "nested action"
                )
            add_entry(
                "semantic",
                f"{hand}_semantic",
                nested.get("summary"),
                nested,
                "start_time",
                "end_time",
                hand,
                semantic_index=segment_index,
                visual_level="nested_unimanual",
                parent_summary=segment.get("summary", ""),
                bimanual_type=segment.get("bimanual_type", ""),
            )
        add_entry(
            "semantic",
            "bimanual_semantic",
            f"[{segment.get('bimanual_type', '')}] "
            f"{segment.get('summary', '')}",
            segment,
            "start_time",
            "end_time",
            "bimanual",
            semantic_index=segment_index,
            visual_level="typed_bimanual",
            bimanual_type=segment.get("bimanual_type", ""),
        )

    if actions is None:
        return entries
    if not isinstance(actions, list) or len(actions) != len(semantic_segments):
        raise ValueError(
            f"{video_name} action-unified and semantic lists must have equal "
            "lengths"
        )
    if not isinstance(occurrence_to_group, dict):
        raise ValueError("Final action visualization requires an occurrence map")

    def action_group_id(operator_index, definition_path):
        occurrence_id = (
            f"{video_name}[{operator_index}]::{definition_path}"
        )
        group_id = occurrence_to_group.get(occurrence_id)
        if not isinstance(group_id, str) or not group_id:
            raise ValueError(
                f"Missing canonical action group for {occurrence_id}"
            )
        return occurrence_id, group_id

    for operator_index, (action, segment) in enumerate(
        zip(actions, semantic_segments)
    ):
        hands = segment.get("hands")
        if hands in {"left", "right"}:
            if set(action) != {
                "action_name",
                "manuality",
                "precondition",
                "effect",
            } or action.get("manuality") != "unimanual":
                raise ValueError(
                    f"{video_name} action[{operator_index}] must be a "
                    "standalone unimanual definition"
                )
            occurrence_id, group_id = action_group_id(
                operator_index, "output"
            )
            add_entry(
                "action",
                f"{hands}_action",
                action.get("action_name"),
                segment,
                "start_time",
                "end_time",
                hands,
                semantic_index=operator_index,
                definition=copy.deepcopy(action),
                occurrence_id=occurrence_id,
                group_id=group_id,
                visual_level="standalone_unimanual",
            )
            continue

        bimanual_type = segment.get("bimanual_type")
        if bimanual_type == "coordinated":
            if action.get("manuality") != "bimanual" or action.get(
                "bimanual_type"
            ) != "coordinated":
                raise ValueError(
                    f"{video_name} action[{operator_index}] must be a "
                    "coordinated bimanual parent"
                )
            if "sequential_unimanual_action_definitions" in action:
                raise ValueError(
                    f"{video_name} coordinated action[{operator_index}] "
                    "must not contain nested definitions"
                )
            occurrence_id, group_id = action_group_id(
                operator_index, "output"
            )
            add_entry(
                "action",
                "bimanual_action",
                f"[coordinated] {action.get('action_name', '')}",
                segment,
                "start_time",
                "end_time",
                "bimanual",
                semantic_index=operator_index,
                definition=copy.deepcopy(action),
                occurrence_id=occurrence_id,
                group_id=group_id,
                visual_level="typed_bimanual_parent",
                bimanual_type="coordinated",
            )
            continue

        if bimanual_type != "uncoordinated":
            raise ValueError(
                f"{video_name} semantic[{operator_index}] has invalid "
                "bimanual_type"
            )
        parent = action.get("bimanual_action_definition")
        nested_definitions = action.get(
            "sequential_unimanual_action_definitions"
        )
        if (
            not isinstance(parent, dict)
            or parent.get("manuality") != "bimanual"
            or parent.get("bimanual_type") != "uncoordinated"
            or not isinstance(nested_definitions, list)
            or len(nested_definitions) != 2
        ):
            raise ValueError(
                f"{video_name} action[{operator_index}] must be an "
                "uncoordinated wrapper with exactly two nested definitions"
            )
        source_hands = [item.get("source_hand") for item in nested_definitions]
        if set(source_hands) != {"left", "right"} or len(
            set(source_hands)
        ) != 2:
            raise ValueError(
                f"{video_name} action[{operator_index}] nested definitions "
                "must cover left and right source hands exactly once"
            )
        serial_plan = [
            {
                "step": index + 1,
                "source_hand": definition["source_hand"],
                "action_name": definition.get("action_name", ""),
            }
            for index, definition in enumerate(nested_definitions)
        ]
        parent_occurrence_id, parent_group_id = action_group_id(
            operator_index, "output.bimanual_action_definition"
        )
        add_entry(
            "action",
            "bimanual_action",
            f"[uncoordinated] {parent.get('action_name', '')}",
            segment,
            "start_time",
            "end_time",
            "bimanual",
            semantic_index=operator_index,
            definition=copy.deepcopy(parent),
            occurrence_id=parent_occurrence_id,
            group_id=parent_group_id,
            visual_level="typed_bimanual_parent",
            bimanual_type="uncoordinated",
            serial_plan=serial_plan,
        )
        semantic_nested = segment["unimanual_actions"]
        for serial_index, definition in enumerate(nested_definitions):
            hand = definition["source_hand"]
            nested_segment = semantic_nested.get(f"{hand}_hand")
            if not isinstance(nested_segment, dict):
                raise ValueError(
                    f"{video_name} semantic[{operator_index}] lacks the "
                    f"{hand} nested timing used by its action definition"
                )
            definition_path = (
                "output.sequential_unimanual_action_definitions"
                f"[{serial_index}]"
            )
            occurrence_id, group_id = action_group_id(
                operator_index, definition_path
            )
            add_entry(
                "action",
                f"{hand}_action",
                definition.get("action_name"),
                nested_segment,
                "start_time",
                "end_time",
                hand,
                semantic_index=operator_index,
                definition=copy.deepcopy(definition),
                occurrence_id=occurrence_id,
                group_id=group_id,
                visual_level="nested_unimanual",
                bimanual_type="uncoordinated",
                serial_step=serial_index + 1,
                serial_plan=serial_plan,
                parent_action_name=parent.get("action_name", ""),
            )
    return entries


def _resolve_visualization_video_path(
    data_dir,
    video_base_name,
    new_fps,
    downsample_video_fps,
    compress_video_crf,
):
    candidates = [
        os.path.join(
            data_dir,
            f"{video_base_name}_fps_{new_fps}_compressed_crf_"
            f"{compress_video_crf}.mp4",
        ),
        os.path.join(
            data_dir,
            f"{video_base_name}_fps_{new_fps}_downsp_"
            f"{downsample_video_fps}_compressed_crf_{compress_video_crf}.mp4",
        ),
        os.path.join(data_dir, f"{video_base_name}_fps_{new_fps}.mp4"),
    ]
    for candidate in candidates:
        if os.path.exists(candidate):
            return candidate
    raise ValueError(
        f"No visualization video found for {video_base_name}. Tried:\n- "
        + "\n- ".join(candidates)
    )


def _visualization_temporal_segmentation_legacy(
    data_dir=None,
    contact_annotation_version="manual_contact_annotation",
    contact_segmentation_version="temporal_segmentation_gemini_2.5_fps_20_hierarchical_contact",
    semantic_segmentation_version="temporal_segmentation_gemini_2.5_fps_20_hierarchical_semantic",
    action_version=None,
    output_html_path=None,
    new_fps=20,
    downsample_video_fps=3,
    compress_video_crf=30
):
    """
    Create an interactive, self-contained HTML visualization for temporal segmentation data.

    Args:
        data_dir: Directory containing video files and segmentation results
        contact_annotation_version: Name of the manual contact annotation folder
        contact_segmentation_version: Name of the contact segmentation results directory
        semantic_segmentation_version: Name of the semantic segmentation results directory
        action_version: Name of the action operators directory (optional, adds rows 9-11 if provided)
        output_html_path: Path to save the HTML file (defaults to data_dir/temporal_segmentation_visualization.html)
        new_fps: FPS for video files
        downsample_video_fps: Downsampled FPS for compressed videos
        compress_video_crf: Compression quality factor

    Creates:
        A self-contained interactive HTML file with:
        - Upper half: Video player that plays selected segments
        - Lower half: Timeline chart with 8 rows (or 11 if actions provided) showing
          contact annotations, contact primitives, left/right unimanual semantic
          segments, typed bimanual semantic segments, and optionally actions
        - Dropdown for video selection
        - Click interaction to play video segments
        - Hover interaction to show full annotation details

    Note:
        Actions have 1-to-1 correspondence with semantic segments (n-th action corresponds to n-th semantic segment).
    """
    import plotly.graph_objects as go
    import plotly.io as pio

    # Default output path
    if output_html_path is None:
        output_html_path = os.path.join(data_dir, "temporal_segmentation_visualization.html")

    # Get all video files
    video_filenames = [f for f in os.listdir(data_dir) if f.endswith("_processed")]
    if TARGET_VIDEOS:
        video_filenames = [f for f in video_filenames if f.split("_processed")[0] in TARGET_VIDEOS]

    # Load all data for all videos with input validation
    all_video_data = {}

    for video_filename in video_filenames:
        video_base_name = video_filename.split("_processed")[0]

        original_video_path = os.path.join(data_dir, f"{video_base_name}_fps_20.mp4")
        if not os.path.exists(original_video_path):
            print(f"Video {original_video_path} does not exist, skipping")
            continue

        # Video filename (relative path - videos are in same directory as HTML)
        # video_filename_full = f"{video_base_name}_fps_{new_fps}_downsp_{downsample_video_fps}_compressed_crf_{compress_video_crf}.mp4"
        video_filename_full = f"{video_base_name}_fps_{new_fps}_compressed_crf_{compress_video_crf}.mp4"
        video_path_absolute = os.path.join(data_dir, video_filename_full)

        if not os.path.exists(video_path_absolute):
            print(f"⚠️  Warning: Video not found: {video_path_absolute}")
            continue

        # Use relative path (just filename) since HTML and videos are in same directory
        video_path_relative = video_filename_full

        # Load contact annotation
        contact_annotation_path = os.path.join(data_dir, contact_annotation_version, f"{video_base_name}_contact_manual.json")
        contact_annotation = []
        if os.path.exists(contact_annotation_path):
            with open(contact_annotation_path, "r") as f:
                contact_annotation = json.load(f)
        else:
            print(f"⚠️  Warning: Contact annotation not found: {contact_annotation_path}")

        # Load contact segmentation
        contact_segmentation_path = os.path.join(data_dir, contact_segmentation_version, f"{video_base_name}.json")
        contact_segmentation = {"left_hand": [], "right_hand": []}
        if os.path.exists(contact_segmentation_path):
            with open(contact_segmentation_path, "r") as f:
                contact_segmentation = json.load(f)
        else:
            print(f"⚠️  Warning: Contact segmentation not found: {contact_segmentation_path}")

        # Load semantic segmentation
        semantic_segmentation_path = os.path.join(data_dir, semantic_segmentation_version, f"{video_base_name}.json")
        semantic_segmentation = []
        if os.path.exists(semantic_segmentation_path):
            with open(semantic_segmentation_path, "r") as f:
                semantic_segmentation = json.load(f)
        else:
            print(f"⚠️  Warning: Semantic segmentation not found: {semantic_segmentation_path}")

        # Load actions (if action_version provided)
        actions = []
        if action_version:
            # Try unified, then normalized, then original
            action_path_unified = os.path.join(data_dir, action_version, f"{video_base_name}_unified.json")
            action_path_normalized = os.path.join(data_dir, action_version, f"{video_base_name}_normalized.json")
            action_path_original = os.path.join(data_dir, action_version, f"{video_base_name}.json")

            if os.path.exists(action_path_unified):
                action_path = action_path_unified
            elif os.path.exists(action_path_normalized):
                action_path = action_path_normalized
            elif os.path.exists(action_path_original):
                action_path = action_path_original
            else:
                action_path = None
                print(f"⚠️  Warning: Actions not found for {video_base_name}")

            if action_path:
                with open(action_path, "r") as f:
                    actions = json.load(f)

        all_video_data[video_base_name] = {
            "video_path": video_path_relative,  # Use relative path for portability
            "contact_annotation": contact_annotation,
            "contact_segmentation": contact_segmentation,
            "semantic_segmentation": semantic_segmentation,
            "actions": actions
        }

    if not all_video_data:
        raise ValueError(f"No valid video data found in {data_dir}. Please check file paths and names.")

    # Define row layout and colors (light pastel tones)
    row_config = [
        {"name": "Left Hand-Object Contact", "color": "rgba(255, 182, 193, 0.7)", "row": 1},      # Light pink
        {"name": "Right Hand-Object Contact", "color": "rgba(173, 216, 230, 0.7)", "row": 2},    # Light blue
        {"name": "Object-Object Contact", "color": "rgba(221, 160, 221, 0.7)", "row": 3},        # Light plum
        {"name": "Left Hand Primitives", "color": "rgba(255, 218, 185, 0.7)", "row": 4},         # Peach
        {"name": "Right Hand Primitives", "color": "rgba(176, 224, 230, 0.7)", "row": 5},        # Powder blue
        {"name": "Left Hand Unimanual", "color": "rgba(255, 239, 213, 0.7)", "row": 6},          # Papaya whip
        {"name": "Right Hand Unimanual", "color": "rgba(230, 230, 250, 0.7)", "row": 7},         # Lavender
        {"name": "Typed Bimanual", "color": "rgba(240, 230, 140, 0.7)", "row": 8},              # Khaki
        {"name": "Left Hand Action", "color": "rgba(255, 192, 203, 0.7)", "row": 9},             # Pink
        {"name": "Right Hand Action", "color": "rgba(135, 206, 250, 0.7)", "row": 10},           # Sky blue
        {"name": "Top-Level Action", "color": "rgba(244, 164, 96, 0.7)", "row": 11}              # Sandy brown
    ]

    # Helper function to convert MM:SS to seconds
    def mmss_to_seconds(time_str):
        parts = time_str.split(":")
        return int(parts[0]) * 60 + int(parts[1])

    # Helper function to format seconds to MM:SS
    def seconds_to_mmss(seconds):
        return f"{int(seconds // 60):02d}:{int(seconds % 60):02d}"

    # Helper function to format hover text (cleaner HTML formatting, no truncation)
    def format_hover_text(data_dict):
        lines = []
        for key, value in data_dict.items():
            if isinstance(value, dict):
                lines.append(f"<b>{key}:</b>")
                for sub_key, sub_value in value.items():
                    # Show full text without truncation
                    text = str(sub_value)
                    if len(text) > 100:
                        text = text[:90] + "..."
                    lines.append(f"&nbsp;&nbsp;{sub_key}: {text}")
            elif isinstance(value, list):
                list_str = ', '.join(map(str, value))
                # Show full list without truncation
                lines.append(f"<b>{key}:</b> {list_str}")
            else:
                text = str(value)
                # Show full text without truncation
                lines.append(f"<b>{key}:</b> {text}")
        return "<br>".join(lines)

    # Special formatter for action hover text (vertical list formatting for preconditions/effects)
    def format_action_hover_text(action_dict):
        lines = []

        # Action name
        if "action_name" in action_dict:
            lines.append(f"<b>action_name:</b> {action_dict['action_name']}")
            lines.append("")  # Empty line for spacing

        # Preconditions - each on its own line
        if "precondition" in action_dict:
            lines.append("<b>precondition:</b>")
            preconditions = action_dict["precondition"]
            if isinstance(preconditions, list):
                for i, pre in enumerate(preconditions, 1):
                    lines.append(f"&nbsp;&nbsp;{i}. {pre}")
            else:
                lines.append(f"&nbsp;&nbsp;{preconditions}")
            lines.append("")  # Empty line for spacing

        # Effects - each on its own line
        if "effect" in action_dict:
            lines.append("<b>effect:</b>")
            effects = action_dict["effect"]
            if isinstance(effects, list):
                for i, eff in enumerate(effects, 1):
                    lines.append(f"&nbsp;&nbsp;{i}. {eff}")
            else:
                lines.append(f"&nbsp;&nbsp;{effects}")

        return "<br>".join(lines)

    def get_segment_label(segment):
        summary = segment.get("summary", "")
        if segment.get("visual_level") == "typed_bimanual":
            bimanual_type = segment.get("bimanual_type", "")
            if bimanual_type:
                return f"[{bimanual_type}] {summary}".strip()
        return summary

    def iter_semantic_visual_entries(semantic_segments):
        """
        Yield (segment, row_y, row_idx) entries for the updated semantic schema.

        Rows 6-7 show the complete left/right unimanual-level timelines. For a
        typed bimanual segment, these entries come from its nested
        unimanual_actions. Row 8 contains typed bimanual parents only, so each
        parent aligns with its overlapping nested left/right bars above.
        """
        for segment in semantic_segments:
            hands = segment.get("hands", "")
            unimanual_actions = segment.get("unimanual_actions", {})

            if hands == "both" and isinstance(unimanual_actions, dict):
                for hand_key, row_y, row_idx, hand_label in [
                    ("left_hand", 6, 5, "left"),
                    ("right_hand", 7, 6, "right"),
                ]:
                    hand_segment = unimanual_actions.get(hand_key)
                    if not isinstance(hand_segment, dict):
                        continue
                    if not hand_segment.get("start_time") or not hand_segment.get("end_time"):
                        continue

                    visual_segment = dict(hand_segment)
                    visual_segment.setdefault("hands", hand_label)
                    visual_segment["visual_level"] = "nested_unimanual"
                    visual_segment["parent_typed_bimanual_summary"] = segment.get("summary", "")
                    visual_segment["parent_bimanual_type"] = segment.get("bimanual_type", "")
                    yield visual_segment, row_y, row_idx
            elif hands == "left":
                visual_segment = dict(segment)
                visual_segment["visual_level"] = "standalone_unimanual"
                yield visual_segment, 6, 5
            elif hands == "right":
                visual_segment = dict(segment)
                visual_segment["visual_level"] = "standalone_unimanual"
                yield visual_segment, 7, 6

            if hands == "both":
                visual_segment = dict(segment)
                visual_segment["visual_level"] = "typed_bimanual"
                yield visual_segment, 8, 7

    def count_action_visual_entries(actions, semantic_segments):
        count = 0
        for _, segment in zip(actions, semantic_segments):
            hands = segment.get("hands", "")
            if hands in {"left", "right"}:
                count += 2  # hand-level row plus top-level row
            elif hands == "both":
                count += 1  # top-level typed bimanual row
        return count

    # Create figure traces for all videos (initially hidden, will be toggled by JS)
    fig = go.Figure()

    for video_idx, (video_name, video_data) in enumerate(all_video_data.items()):
        visible = (video_idx == 0)  # Only first video visible initially

        # Add invisible placeholder traces for all rows to ensure they always appear
        # This ensures empty rows still show their labels
        num_rows = 11 if action_version else 8
        for row_num in range(1, num_rows + 1):
            # Determine data source type based on row number
            if row_num <= 3:
                ds_type = 'contact'
            elif row_num <= 5:
                ds_type = 'primitive'
            elif row_num <= 8:
                ds_type = 'semantic'
            else:
                ds_type = 'action'

            fig.add_trace(go.Scatter(
                x=[0],
                y=[row_num],
                mode='markers',
                marker=dict(size=0.1, color='rgba(0,0,0,0)'),  # Invisible
                text='',
                hoverinfo='skip',
                name=f"{video_name}_{ds_type}_row{row_num}_placeholder",
                legendgroup=f"{video_name}",
                showlegend=False,
                visible=visible
            ))

        # Row 1: Left hand-object contact annotation
        left_hand_contacts = [c for c in video_data["contact_annotation"] if c.get("type") == "hand-object" and c.get("hand") == "left"]
        for contact in left_hand_contacts:
            start_sec = mmss_to_seconds(contact["start"])
            end_sec = mmss_to_seconds(contact["end"])
            objects_str = ", ".join(contact["objects"])

            if start_sec == end_sec:
                # Marker for instantaneous event
                fig.add_trace(go.Scatter(
                    x=[start_sec],
                    y=[1],
                    mode='markers',
                    marker=dict(size=10, color=row_config[0]["color"], line=dict(width=1, color='black')),
                    text=objects_str,
                    hovertext=format_hover_text(contact),
                    hoverinfo='text',
                    name=f"{video_name}_contact_row1",  # Include data source type
                    legendgroup=f"{video_name}",
                    showlegend=False,
                    visible=visible,
                    customdata=[[contact["start"], contact["end"], video_name]]
                ))
            else:
                # Bar for duration
                fig.add_trace(go.Bar(
                    x=[end_sec - start_sec],
                    y=[1],
                    base=start_sec,
                    orientation='h',
                    marker=dict(color=row_config[0]["color"], line=dict(width=1, color='rgba(0,0,0,0.2)')),
                    text=objects_str,
                    textposition='inside',
                    insidetextanchor='middle',  # Center text vertically and horizontally
                    textfont=dict(size=9),
                    hovertext=format_hover_text(contact),
                    hoverinfo='text',
                    name=f"{video_name}_contact_row1",  # Include data source type
                    legendgroup=f"{video_name}",
                    showlegend=False,
                    visible=visible,
                    customdata=[[contact["start"], contact["end"], video_name]]
                ))

        # Row 2: Right hand-object contact annotation
        right_hand_contacts = [c for c in video_data["contact_annotation"] if c.get("type") == "hand-object" and c.get("hand") == "right"]
        for contact in right_hand_contacts:
            start_sec = mmss_to_seconds(contact["start"])
            end_sec = mmss_to_seconds(contact["end"])
            objects_str = ", ".join(contact["objects"])

            if start_sec == end_sec:
                fig.add_trace(go.Scatter(
                    x=[start_sec],
                    y=[2],
                    mode='markers',
                    marker=dict(size=10, color=row_config[1]["color"], line=dict(width=1, color='black')),
                    text=objects_str,
                    hovertext=format_hover_text(contact),
                    hoverinfo='text',
                    name=f"{video_name}_contact_row2",
                    legendgroup=f"{video_name}",
                    showlegend=False,
                    visible=visible,
                    customdata=[[contact["start"], contact["end"], video_name]]
                ))
            else:
                fig.add_trace(go.Bar(
                    x=[end_sec - start_sec],
                    y=[2],
                    base=start_sec,
                    orientation='h',
                    marker=dict(color=row_config[1]["color"], line=dict(width=1, color='rgba(0,0,0,0.2)')),
                    text=objects_str,
                    textposition='inside',
                    insidetextanchor='middle',  # Center text vertically and horizontally
                    textfont=dict(size=9),
                    hovertext=format_hover_text(contact),
                    hoverinfo='text',
                    name=f"{video_name}_contact_row2",
                    legendgroup=f"{video_name}",
                    showlegend=False,
                    visible=visible,
                    customdata=[[contact["start"], contact["end"], video_name]]
                ))

        # Row 3: Object-object contact annotation
        object_object_contacts = [c for c in video_data["contact_annotation"] if c.get("type") == "object-object"]
        for contact in object_object_contacts:
            start_sec = mmss_to_seconds(contact["start"])
            end_sec = mmss_to_seconds(contact["end"])
            objects_str = ", ".join(contact["objects"])

            if start_sec == end_sec:
                fig.add_trace(go.Scatter(
                    x=[start_sec],
                    y=[3],
                    mode='markers',
                    marker=dict(size=10, color=row_config[2]["color"], line=dict(width=1, color='black')),
                    text=objects_str,
                    hovertext=format_hover_text(contact),
                    hoverinfo='text',
                    name=f"{video_name}_contact_row3",
                    legendgroup=f"{video_name}",
                    showlegend=False,
                    visible=visible,
                    customdata=[[contact["start"], contact["end"], video_name]]
                ))
            else:
                fig.add_trace(go.Bar(
                    x=[end_sec - start_sec],
                    y=[3],
                    base=start_sec,
                    orientation='h',
                    marker=dict(color=row_config[2]["color"], line=dict(width=1, color='rgba(0,0,0,0.2)')),
                    text=objects_str,
                    textposition='inside',
                    insidetextanchor='middle',  # Center text vertically and horizontally
                    textfont=dict(size=9),
                    hovertext=format_hover_text(contact),
                    hoverinfo='text',
                    name=f"{video_name}_contact_row3",
                    legendgroup=f"{video_name}",
                    showlegend=False,
                    visible=visible,
                    customdata=[[contact["start"], contact["end"], video_name]]
                ))

        # Row 4: Left hand contact primitives
        left_hand_primitives = video_data["contact_segmentation"].get("left_hand", [])
        for primitive in left_hand_primitives:
            start_sec = mmss_to_seconds(primitive["start_time"])
            end_sec = mmss_to_seconds(primitive["end_time"])
            primitive_type = primitive.get("primitive_type", "")

            if start_sec == end_sec:
                fig.add_trace(go.Scatter(
                    x=[start_sec],
                    y=[4],
                    mode='markers',
                    marker=dict(size=10, color=row_config[3]["color"], line=dict(width=1, color='black')),
                    text=primitive_type,
                    hovertext=format_hover_text(primitive),
                    hoverinfo='text',
                    name=f"{video_name}_primitive_row4",
                    legendgroup=f"{video_name}",
                    showlegend=False,
                    visible=visible,
                    customdata=[[primitive["start_time"], primitive["end_time"], video_name]]
                ))
            else:
                fig.add_trace(go.Bar(
                    x=[end_sec - start_sec],
                    y=[4],
                    base=start_sec,
                    orientation='h',
                    marker=dict(color=row_config[3]["color"], line=dict(width=1, color='rgba(0,0,0,0.2)')),
                    text=primitive_type,
                    textposition='inside',
                    insidetextanchor='middle',  # Center text vertically and horizontally
                    textfont=dict(size=8),
                    hovertext=format_hover_text(primitive),
                    hoverinfo='text',
                    name=f"{video_name}_primitive_row4",
                    legendgroup=f"{video_name}",
                    showlegend=False,
                    visible=visible,
                    customdata=[[primitive["start_time"], primitive["end_time"], video_name]]
                ))

        # Row 5: Right hand contact primitives
        right_hand_primitives = video_data["contact_segmentation"].get("right_hand", [])
        for primitive in right_hand_primitives:
            start_sec = mmss_to_seconds(primitive["start_time"])
            end_sec = mmss_to_seconds(primitive["end_time"])
            primitive_type = primitive.get("primitive_type", "")

            if start_sec == end_sec:
                fig.add_trace(go.Scatter(
                    x=[start_sec],
                    y=[5],
                    mode='markers',
                    marker=dict(size=10, color=row_config[4]["color"], line=dict(width=1, color='black')),
                    text=primitive_type,
                    hovertext=format_hover_text(primitive),
                    hoverinfo='text',
                    name=f"{video_name}_primitive_row5",
                    legendgroup=f"{video_name}",
                    showlegend=False,
                    visible=visible,
                    customdata=[[primitive["start_time"], primitive["end_time"], video_name]]
                ))
            else:
                fig.add_trace(go.Bar(
                    x=[end_sec - start_sec],
                    y=[5],
                    base=start_sec,
                    orientation='h',
                    marker=dict(color=row_config[4]["color"], line=dict(width=1, color='rgba(0,0,0,0.2)')),
                    text=primitive_type,
                    textposition='inside',
                    insidetextanchor='middle',  # Center text vertically and horizontally
                    textfont=dict(size=8),
                    hovertext=format_hover_text(primitive),
                    hoverinfo='text',
                    name=f"{video_name}_primitive_row5",
                    legendgroup=f"{video_name}",
                    showlegend=False,
                    visible=visible,
                    customdata=[[primitive["start_time"], primitive["end_time"], video_name]]
                ))

        # Rows 6-8: Semantic segments
        # Rows 6-7 show complete left/right unimanual timelines. Row 8 shows
        # typed bimanual parents only, aligned with their nested bars above.
        for segment, row_y, row_idx in iter_semantic_visual_entries(video_data["semantic_segmentation"]):
            start_sec = mmss_to_seconds(segment["start_time"])
            end_sec = mmss_to_seconds(segment["end_time"])
            summary = get_segment_label(segment)

            if start_sec == end_sec:
                fig.add_trace(go.Scatter(
                    x=[start_sec],
                    y=[row_y],
                    mode='markers',
                    marker=dict(size=10, color=row_config[row_idx]["color"], line=dict(width=1, color='black')),
                    text=summary,
                    hovertext=format_hover_text(segment),
                    hoverinfo='text',
                    name=f"{video_name}_semantic_row{row_y}",  # Include data source type
                    legendgroup=f"{video_name}",
                    showlegend=False,
                    visible=visible,
                    customdata=[[segment["start_time"], segment["end_time"], video_name]]
                ))
            else:
                fig.add_trace(go.Bar(
                    x=[end_sec - start_sec],
                    y=[row_y],
                    base=start_sec,
                    orientation='h',
                    marker=dict(color=row_config[row_idx]["color"], line=dict(width=1, color='rgba(0,0,0,0.2)')),
                    text=summary,
                    textposition='inside',
                    insidetextanchor='middle',  # Center text vertically and horizontally
                    textfont=dict(size=8),
                    hovertext=format_hover_text(segment),
                    hoverinfo='text',
                    name=f"{video_name}_semantic_row{row_y}",  # Include data source type
                    legendgroup=f"{video_name}",
                    showlegend=False,
                    visible=visible,
                    customdata=[[segment["start_time"], segment["end_time"], video_name]]
                ))

        # Rows 9-11: Actions (if action_version provided and 1-to-1 with top-level semantic segments)
        if action_version and video_data["actions"]:
            actions = video_data["actions"]
            semantic_segments = video_data["semantic_segmentation"]

            # Verify 1-to-1 correspondence
            if len(actions) != len(semantic_segments):
                print(f"⚠️  Warning: Actions count ({len(actions)}) != Semantic segments count ({len(semantic_segments)}) for {video_name}")

            # Map actions to semantic segments (1-to-1 correspondence)
            for action_idx, (action, segment) in enumerate(zip(actions, semantic_segments)):
                # Get timing and hand info from corresponding semantic segment
                start_sec = mmss_to_seconds(segment["start_time"])
                end_sec = mmss_to_seconds(segment["end_time"])
                action_name = action.get("action_name", "")
                hands = segment.get("hands", "")

                action_rows = []
                if hands == "left":
                    action_rows.append((9, 8))
                    action_rows.append((11, 10))
                elif hands == "right":
                    action_rows.append((10, 9))
                    action_rows.append((11, 10))
                elif hands == "both":
                    action_rows.append((11, 10))
                else:
                    continue

                for row_y, row_idx in action_rows:
                    if start_sec == end_sec:
                        fig.add_trace(go.Scatter(
                            x=[start_sec],
                            y=[row_y],
                            mode='markers',
                            marker=dict(size=10, color=row_config[row_idx]["color"], line=dict(width=1, color='black')),
                            text=action_name,
                            hovertext=format_action_hover_text(action),  # Use special action formatter
                            hoverinfo='text',
                            name=f"{video_name}_action_row{row_y}",  # Include data source type
                            legendgroup=f"{video_name}",
                            showlegend=False,
                            visible=visible,
                            customdata=[[segment["start_time"], segment["end_time"], video_name]]
                        ))
                    else:
                        fig.add_trace(go.Bar(
                            x=[end_sec - start_sec],
                            y=[row_y],
                            base=start_sec,
                            orientation='h',
                            marker=dict(color=row_config[row_idx]["color"], line=dict(width=1, color='rgba(0,0,0,0.2)')),
                            text=action_name,
                            textposition='inside',
                            insidetextanchor='middle',  # Center text vertically and horizontally
                            textfont=dict(size=8),
                            hovertext=format_action_hover_text(action),  # Use special action formatter
                            hoverinfo='text',
                            name=f"{video_name}_action_row{row_y}",  # Include data source type
                            legendgroup=f"{video_name}",
                            showlegend=False,
                            visible=visible,
                            customdata=[[segment["start_time"], segment["end_time"], video_name]]
                        ))

    # Calculate max time for x-axis formatting
    max_sec = 0
    for trace in fig.data:
        if isinstance(trace, go.Bar) and len(trace.x) > 0:
            trace_max = trace.base + trace.x[0] if hasattr(trace, 'base') and trace.base is not None else 0
            max_sec = max(max_sec, trace_max)
        elif isinstance(trace, go.Scatter) and len(trace.x) > 0:
            max_sec = max(max_sec, max(trace.x))

    # Create MM:SS formatted tick labels
    step = max(1, int(max_sec // 8))
    tick_vals = list(range(0, int(max_sec) + step, step))
    tick_text = [seconds_to_mmss(v) for v in tick_vals]

    # Update layout with critical fixes
    fig.update_layout(
        title=dict(
            text="Interactive Temporal Segmentation Visualization",
            font=dict(size=24, color='#333'),
            x=0.5,
            xanchor='center'
        ),
        xaxis=dict(
            title="Time (MM:SS)",
            side='top',
            showgrid=True,
            gridcolor='rgba(200,200,200,0.3)',
            zeroline=False,
            tickmode='array',
            tickvals=tick_vals,
            ticktext=tick_text
        ),
        yaxis=dict(
            autorange='reversed',  # CRITICAL FIX: Row 1 at top
            tickmode='array',
            tickvals=[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11] if action_version else [1, 2, 3, 4, 5, 6, 7, 8],
            ticktext=[
                "Left Hand-Object Contact",
                "Right Hand-Object Contact",
                "Object-Object Contact",
                "Left Hand Primitives",
                "Right Hand Primitives",
                "Left Hand Unimanual",
                "Right Hand Unimanual",
                "Typed Bimanual",
                "Left Hand Action",
                "Right Hand Action",
                "Top-Level Action"
            ] if action_version else [
                "Left Hand-Object Contact",
                "Right Hand-Object Contact",
                "Object-Object Contact",
                "Left Hand Primitives",
                "Right Hand Primitives",
                "Left Hand Unimanual",
                "Right Hand Unimanual",
                "Typed Bimanual"
            ],
            showgrid=True,
            gridcolor='rgba(200,200,200,0.3)',
            zeroline=False,
            range=[0.5, 11.5] if action_version else [0.5, 8.5]
        ),
        barmode='overlay',
        bargap=0.2,
        height=800 if action_version else 600,  # Taller if showing actions
        plot_bgcolor='rgba(250,250,250,1)',
        paper_bgcolor='white',
        hovermode='closest',
        margin=dict(l=220, r=50, t=120, b=80),
        modebar_remove=['lasso2d', 'select2d']  # Simplify toolbar
    )

    # Create dropdown menu for video selection
    video_names = list(all_video_data.keys())

    # Build visibility list for each video
    trace_count_per_video = {}
    current_trace_idx = 0
    for video_name in video_names:
        video_trace_count = 0

        # Count traces for this video
        contact_ann = all_video_data[video_name]["contact_annotation"]
        left_hand_contacts = len([c for c in contact_ann if c.get("type") == "hand-object" and c.get("hand") == "left"])
        right_hand_contacts = len([c for c in contact_ann if c.get("type") == "hand-object" and c.get("hand") == "right"])
        object_object_contacts = len([c for c in contact_ann if c.get("type") == "object-object"])

        contact_seg = all_video_data[video_name]["contact_segmentation"]
        left_primitives = len(contact_seg.get("left_hand", []))
        right_primitives = len(contact_seg.get("right_hand", []))

        semantic_seg = all_video_data[video_name]["semantic_segmentation"]
        semantic_count = len(list(iter_semantic_visual_entries(semantic_seg)))

        # Count action traces (if action_version provided)
        action_count = count_action_visual_entries(all_video_data[video_name]["actions"], semantic_seg) if action_version else 0

        # Count placeholder traces (one per row)
        num_rows = 11 if action_version else 8
        placeholder_count = num_rows

        total_traces = placeholder_count + left_hand_contacts + right_hand_contacts + object_object_contacts + left_primitives + right_primitives + semantic_count + action_count

        trace_count_per_video[video_name] = {
            "start": current_trace_idx,
            "count": total_traces
        }
        current_trace_idx += total_traces

    # Create buttons for dropdown (visibility will be managed by JS based on checkboxes)
    buttons = []
    num = 0
    for video_name in video_names:
        num += 1
        buttons.append(dict(
            label=f"video {num}: {video_name}",
            method="skip",  # Don't update directly, let JS handle it
            args=[]  # No args needed
        ))

    fig.update_layout(
        updatemenus=[
            dict(
                buttons=buttons,
                direction="down",
                pad={"r": 10, "t": 10},
                showactive=True,
                x=-0.3,  # Slightly inside the plot area
                xanchor="left",
                y=1.15,  # At the top edge of the plot area
                yanchor="top",
                bgcolor='rgba(255,255,255,0.95)',
                bordercolor='rgba(0,0,0,0.3)',
                borderwidth=1,
                font=dict(size=11)
            )
        ]
    )

    # Generate JavaScript for video playback on click (with robust fixes)
    video_paths_js = {name: data["video_path"] for name, data in all_video_data.items()}

    post_script = f"""
    <script>
    // Video data mapping (relative paths - videos in same directory as HTML)
    const videoPathsMap = {json.dumps(video_paths_js)};
    let currentVideo = "{video_names[0]}";
    let endTimer = null;

    // Helper function to convert MM:SS to seconds
    function mmssToSeconds(timeStr) {{
        const parts = timeStr.split(':');
        return parseInt(parts[0]) * 60 + parseInt(parts[1]);
    }}

    // Update video source (using relative path)
    function updateVideoSource(videoName) {{
        const videoPlayer = document.getElementById('videoPlayer');
        const videoPath = videoPathsMap[videoName];  // Already a relative path
        if (videoPath && !videoPlayer.src.endsWith(videoPath)) {{
            videoPlayer.src = videoPath;
            videoPlayer.load();
            currentVideo = videoName;
        }}
    }}

    // Robust play video segment (handles metadata loading)
    function playVideoSegment(startTime, endTime) {{
        const v = document.getElementById('videoPlayer');
        const s = mmssToSeconds(startTime);
        const e = mmssToSeconds(endTime);

        // Clear any existing timer
        if (endTimer) {{
            clearInterval(endTimer);
            endTimer = null;
        }}

        const go = () => {{
            v.currentTime = s;
            v.play().catch(err => console.warn('Play failed:', err));

            // Pause at end time
            endTimer = setInterval(() => {{
                if (!isNaN(v.currentTime) && v.currentTime >= (e - 0.05)) {{
                    v.pause();
                    clearInterval(endTimer);
                    endTimer = null;
                }}
            }}, 100);
        }};

        // Wait for metadata if needed
        if (v.readyState < 2) {{
            v.onloadedmetadata = () => {{
                go();
                v.onloadedmetadata = null;
            }};
        }} else {{
            go();
        }}
    }}

    // Listen for Plotly click events
    const plotElement = document.getElementById('timeline-plot');

    plotElement.on('plotly_click', function(ev) {{
        const pt = ev.points && ev.points[0];
        if (!pt || !pt.customdata) return;

        const startTime = pt.customdata[0];
        const endTime = pt.customdata[1];
        const vname = pt.customdata[2];

        if (vname !== currentVideo) {{
            updateVideoSource(vname);
            setTimeout(() => playVideoSegment(startTime, endTime), 300);
        }} else {{
            playVideoSegment(startTime, endTime);
        }}
    }});

    // Helper function to detect and update active video from visible traces
    function detectAndUpdateActiveVideo() {{
        const d = plotElement.data;
        for (let i = 0; i < d.length; i++) {{
            const vis = (d[i].visible === true || d[i].visible === undefined);
            if (vis && d[i].name && d[i].name.includes('_row')) {{
                // Extract video name (before first underscore in data source type)
                const nameParts = d[i].name.split('_');
                // Video name could be multi-part (e.g., P01_01_13_to_P01_01_28)
                // Data source type is one of: contact, primitive, semantic, action
                // Find the data source type keyword
                let videoName = '';
                for (let j = 0; j < nameParts.length; j++) {{
                    if (['contact', 'primitive', 'semantic', 'action'].includes(nameParts[j])) {{
                        videoName = nameParts.slice(0, j).join('_');
                        break;
                    }}
                }}
                if (videoName && videoName !== currentVideo) {{
                    currentVideo = videoName;
                    updateVideoSource(videoName);
                }}
                break;
            }}
        }}
    }}

    // Data source filter state (global, persists across video changes)
    const dataSourceState = {{
        contact: true,
        primitive: true,
        semantic: true,
        action: {str(action_version is not None).lower()}
    }};

    // Update trace visibility based on checkboxes and current video
    function updateTraceVisibility() {{
        const d = plotElement.data;
        const updates = {{'visible': []}};

        for (let i = 0; i < d.length; i++) {{
            const traceName = d[i].name || '';

            // Check if trace belongs to current video
            const belongsToCurrentVideo = traceName.startsWith(currentVideo + '_');

            // Check data source type (including placeholders)
            let dataSourceVisible = false;
            if (traceName.includes('_contact_row') || traceName.includes('_contact_')) {{
                dataSourceVisible = dataSourceState.contact;
            }} else if (traceName.includes('_primitive_row') || traceName.includes('_primitive_')) {{
                dataSourceVisible = dataSourceState.primitive;
            }} else if (traceName.includes('_semantic_row') || traceName.includes('_semantic_')) {{
                dataSourceVisible = dataSourceState.semantic;
            }} else if (traceName.includes('_action_row') || traceName.includes('_action_')) {{
                dataSourceVisible = dataSourceState.action;
            }}

            // Trace is visible if: belongs to current video AND data source is checked
            // Placeholders are always included to maintain row structure
            updates.visible[i] = belongsToCurrentVideo && dataSourceVisible;
        }}

        Plotly.restyle(plotElement, updates);
    }}

    // Checkbox event listeners
    document.getElementById('checkbox_contact').addEventListener('change', (e) => {{
        dataSourceState.contact = e.target.checked;
        updateTraceVisibility();
    }});

    document.getElementById('checkbox_primitive').addEventListener('change', (e) => {{
        dataSourceState.primitive = e.target.checked;
        updateTraceVisibility();
    }});

    document.getElementById('checkbox_semantic').addEventListener('change', (e) => {{
        dataSourceState.semantic = e.target.checked;
        updateTraceVisibility();
    }});

    {('document.getElementById("checkbox_action").addEventListener("change", (e) => { dataSourceState.action = e.target.checked; updateTraceVisibility(); });' if action_version else '')}

    // Handle dropdown button clicks manually
    plotElement.on('plotly_buttonclicked', function(event) {{
        if (event.menu && event.button) {{
            const buttonLabel = event.button.label;
            // Extract video name from label (format: "video N: video_name")
            const match = buttonLabel.match(/video \\d+: (.+)/);
            if (match) {{
                currentVideo = match[1];
                updateVideoSource(currentVideo);
                updateTraceVisibility();
            }}
        }}
    }});

    // Listen for dropdown changes using multiple event types for robustness
    plotElement.on('plotly_restyle', detectAndUpdateActiveVideo);
    plotElement.on('plotly_update', detectAndUpdateActiveVideo);
    plotElement.on('plotly_relayout', detectAndUpdateActiveVideo);

    // Initialize video player and visibility
    updateVideoSource(currentVideo);
    updateTraceVisibility();
    </script>
    """

    # Improved HTML structure with CSS grid for 1:1 layout
    html_template = f"""
    <!DOCTYPE html>
    <html>
    <head>
        <meta charset="utf-8">
        <title>Temporal Segmentation Visualization</title>
        <style>
            body {{
                font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
                margin: 0;
                padding: 20px;
                background-color: #f5f5f5;
                min-height: 100vh;
                box-sizing: border-box;
            }}
            .container {{
                max-width: 1800px;
                margin: 0 auto;
                background-color: white;
                border-radius: 10px;
                box-shadow: 0 4px 6px rgba(0,0,0,0.1);
                padding: 20px;
                display: grid;
                grid-template-rows: auto 280px {'850px' if action_version else '650px'};
                gap: 12px;
            }}
            .instructions {{
                background-color: #f0f8ff;
                border-left: 4px solid #4a90e2;
                padding: 10px 15px;
                border-radius: 4px;
            }}
            .instructions h3 {{
                margin: 0 0 6px 0;
                color: #333;
                font-size: 14px;
            }}
            .instructions ul {{
                margin: 0;
                padding-left: 25px;
            }}
            .instructions li {{
                margin: 2px 0;
                color: #555;
                font-size: 12px;
            }}
            .filter-controls {{
                margin-top: 10px;
                padding-top: 8px;
                border-top: 1px solid rgba(74, 144, 226, 0.3);
                display: flex;
                gap: 20px;
                align-items: center;
            }}
            .filter-controls label {{
                display: inline-flex;
                align-items: center;
                gap: 5px;
                cursor: pointer;
                font-size: 12px;
                color: #555;
            }}
            .filter-controls input[type="checkbox"] {{
                cursor: pointer;
                width: 14px;
                height: 14px;
            }}
            .filter-label {{
                font-weight: 600;
                color: #4a90e2;
                font-size: 12px;
            }}
            .video-section {{
                text-align: center;
                display: flex;
                flex-direction: column;
                justify-content: center;
                height: 280px;
            }}
            .video-section h2 {{
                color: #333;
                margin: 0 0 8px 0;
                font-size: 16px;
            }}
            video {{
                width: 100%;
                max-width: 1100px;
                max-height: 240px;
                height: auto;
                border-radius: 8px;
                box-shadow: 0 2px 8px rgba(0,0,0,0.15);
                margin: 0 auto;
                object-fit: contain;
            }}
            .timeline-section {{
                height: {'850px' if action_version else '650px'};
                display: flex;
                flex-direction: column;
            }}
            #timeline-plot {{
                flex: 1;
                height: 100%;
            }}
        </style>
    </head>
    <body>
        <div class="container">
            <div class="instructions">
                <h3>📖 Instructions</h3>
                <ul>
                    <li><strong>Select Video:</strong> Use dropdown above timeline | <strong>Click Segments:</strong> Play that video segment | <strong>Hover:</strong> See full details</li>
                    <li><strong>Timeline Rows:</strong> 1-3: Contact annotations | 4-5: Contact primitives | 6: Left-hand unimanual | 7: Right-hand unimanual | 8: Typed bimanual{' | 9-10: Hand-level actions | 11: Top-level actions' if action_version else ''}</li>
                </ul>
                <div class="filter-controls">
                    <span class="filter-label">Filter Data Sources:</span>
                    <label>
                        <input type="checkbox" id="checkbox_contact" checked>
                        Contact Annotations
                    </label>
                    <label>
                        <input type="checkbox" id="checkbox_primitive" checked>
                        Contact Primitives
                    </label>
                    <label>
                        <input type="checkbox" id="checkbox_semantic" checked>
                        Semantic Segments
                    </label>
                    {('<label><input type="checkbox" id="checkbox_action" checked>Actions</label>' if action_version else '')}
                </div>
            </div>

            <div class="video-section">
                <h2>🎥 Video Player</h2>
                <video id="videoPlayer" controls>
                    <source src="" type="video/mp4">
                    Your browser does not support the video tag.
                </video>
            </div>

            <div class="timeline-section">
                <div id="timeline-plot"></div>
            </div>
        </div>

        {post_script}
    </body>
    </html>
    """

    # Export as self-contained HTML using Plotly's built-in method with inline JS
    # First create the plotly div
    plotly_div = pio.to_html(
        fig,
        include_plotlyjs='inline',  # CRITICAL: Inline Plotly.js for offline use
        full_html=False,
        div_id='timeline-plot',
        config={'responsive': True}
    )

    # Combine with custom HTML template
    final_html = html_template.replace('<div id="timeline-plot"></div>', plotly_div)

    # Write the complete self-contained HTML
    with open(output_html_path, 'w', encoding='utf-8') as f:
        f.write(final_html)

    print(f"✅ Interactive visualization saved to: {output_html_path}")
    print(f"📊 Visualized {len(all_video_data)} videos")
    if action_version:
        print(f"📋 Showing 11 rows: Contact Annotations (1-3), Contact Primitives (4-5), Left/Right Unimanual (6-7), Typed Bimanual (8), Hand-Level Actions (9-10), Top-Level Actions (11)")
    else:
        print(f"📋 Showing 8 rows: Contact Annotations (1-3), Contact Primitives (4-5), Left/Right Unimanual (6-7), Typed Bimanual (8)")
    print(f"🌐 Open the HTML file in a browser to interact with the visualization")


def visualization_temporal_segmentation(
    data_dir=None,
    contact_annotation_version="manual_contact_annotation",
    contact_segmentation_version="temporal_segmentation_gemini_2.5_fps_20_hierarchical_contact",
    semantic_segmentation_version="temporal_segmentation_gemini_2.5_fps_20_hierarchical_semantic",
    action_version=None,
    output_html_path=None,
    new_fps=20,
    downsample_video_fps=3,
    compress_video_crf=30,
):
    """Create a validated interactive typed-bimanual domain visualization."""
    import plotly.graph_objects as go
    import plotly.io as pio

    if not data_dir or not os.path.isdir(data_dir):
        raise ValueError(f"Invalid data_dir: {data_dir!r}")
    if output_html_path is None:
        output_html_path = os.path.join(
            data_dir, "temporal_segmentation_visualization.html"
        )
    output_html_path = os.path.abspath(output_html_path)
    output_dir = os.path.dirname(output_html_path)

    action_artifacts = None
    group_context = {}
    occurrence_to_group = None
    if action_version:
        action_artifacts = (
            _load_validated_typed_action_visualization_artifacts(
                data_dir,
                semantic_segmentation_version,
                action_version,
            )
        )
        group_context = _typed_action_visualization_group_context(
            action_artifacts
        )
        occurrence_to_group = action_artifacts["map"][
            "occurrence_to_group_id"
        ]

    processed_directories = sorted(
        filename
        for filename in os.listdir(data_dir)
        if filename.endswith("_processed")
        and os.path.isdir(os.path.join(data_dir, filename))
    )
    video_names = [
        filename[: -len("_processed")]
        for filename in processed_directories
    ]
    if TARGET_VIDEOS:
        video_names = [
            video_name
            for video_name in video_names
            if video_name in TARGET_VIDEOS
        ]
    if not video_names:
        raise ValueError(f"No processed videos found in {data_dir}")

    all_video_data = {}
    all_entries = []
    for video_name in video_names:
        annotation_path = os.path.join(
            data_dir,
            contact_annotation_version,
            f"{video_name}_contact_manual.json",
        )
        contact_path = os.path.join(
            data_dir,
            contact_segmentation_version,
            f"{video_name}.json",
        )
        semantic_path = os.path.join(
            data_dir,
            semantic_segmentation_version,
            f"{video_name}.json",
        )
        missing = [
            path
            for path in (annotation_path, contact_path, semantic_path)
            if not os.path.exists(path)
        ]
        if missing:
            raise ValueError(
                f"Visualization inputs are incomplete for {video_name}:\n- "
                + "\n- ".join(missing)
            )
        with open(annotation_path) as file:
            contact_annotation = json.load(file)
        with open(contact_path) as file:
            contact_segmentation = json.load(file)
        with open(semantic_path) as file:
            semantic_segments = json.load(file)

        actions = None
        if action_artifacts:
            actions = action_artifacts["actions_by_video"].get(video_name)
            if actions is None:
                raise ValueError(
                    f"Final action-unified output is missing for {video_name}"
                )
        entries = _build_typed_visualization_entries(
            video_name,
            contact_annotation,
            contact_segmentation,
            semantic_segments,
            actions=actions,
            occurrence_to_group=occurrence_to_group,
        )
        video_path = _resolve_visualization_video_path(
            data_dir,
            video_name,
            new_fps,
            downsample_video_fps,
            compress_video_crf,
        )
        video_relative_path = os.path.relpath(video_path, output_dir).replace(
            os.sep, "/"
        )
        all_video_data[video_name] = {
            "video_path": video_relative_path,
            "entries": entries,
        }
        all_entries.extend(entries)

    rendered_occurrences = {
        entry.get("occurrence_id")
        for entry in all_entries
        if entry.get("occurrence_id")
    }
    for group in group_context.values():
        for occurrence in group["occurrences"]:
            occurrence["rendered"] = (
                occurrence["occurrence_id"] in rendered_occurrences
            )

    colors = {
        "left": "#D96B62",
        "right": "#3E83C5",
        "bimanual": "#3D9578",
        "object": "#8A6BB8",
    }
    row_labels = [
        "Left Hand-Object Contact",
        "Right Hand-Object Contact",
        "Object-Object Contact",
        "Left Hand Contact Primitives",
        "Right Hand Contact Primitives",
        "Left Unimanual Semantic Actions",
        "Right Unimanual Semantic Actions",
        "Typed Bimanual Semantic Parents",
        "Left Unimanual Action Definitions",
        "Right Unimanual Action Definitions",
        "Typed Bimanual Parent Definitions",
    ]
    num_rows = 11 if action_version else 8
    fig = go.Figure()
    first_video = video_names[0]

    def concise_hover(entry):
        lines = [
            f"<b>{html.escape(entry['label'])}</b>",
            f"Observed: {html.escape(entry['start_time'])} - "
            f"{html.escape(entry['end_time'])}",
        ]
        if entry.get("bimanual_type"):
            lines.append(
                "Bimanual type: "
                + html.escape(entry["bimanual_type"])
            )
        if entry.get("serial_step"):
            lines.append(
                f"Equivalent serial-plan step: {entry['serial_step']} of 2"
            )
        if entry.get("group_id"):
            lines.append(
                "Canonical semantic group: "
                + html.escape(entry["group_id"])
            )
        lines.append("Click for complete details")
        return "<br>".join(lines)

    for entry in all_entries:
        visible = entry["video_name"] == first_video
        duration = entry["end_seconds"] - entry["start_seconds"]
        pattern_shape = ""
        if entry.get("bimanual_type") == "coordinated":
            pattern_shape = "/"
        elif entry.get("bimanual_type") == "uncoordinated":
            pattern_shape = "."
        line_width = 2 if entry.get("bimanual_type") else 1
        marker = {
            "color": colors[entry["color_key"]],
            "line": {"color": "#263238", "width": line_width},
        }
        if pattern_shape:
            marker["pattern"] = {
                "shape": pattern_shape,
                "fgcolor": "rgba(255,255,255,0.75)",
                "solidity": 0.22,
            }
        customdata = [[
            entry["entry_id"],
            entry["video_name"],
            entry["start_time"],
            entry["end_time"],
        ]]
        trace_meta = {
            "entry_id": entry["entry_id"],
            "video": entry["video_name"],
            "layer": entry["layer"],
        }
        if duration == 0:
            fig.add_trace(
                go.Scatter(
                    x=[entry["start_seconds"]],
                    y=[entry["row"]],
                    mode="markers",
                    marker={
                        "size": 10,
                        "color": colors[entry["color_key"]],
                        "line": {"color": "#263238", "width": line_width},
                    },
                    hovertext=concise_hover(entry),
                    hovertemplate="%{hovertext}<extra></extra>",
                    customdata=customdata,
                    meta=trace_meta,
                    name=entry["entry_id"],
                    showlegend=False,
                    visible=visible,
                )
            )
        else:
            fig.add_trace(
                go.Bar(
                    x=[duration],
                    y=[entry["row"]],
                    base=entry["start_seconds"],
                    orientation="h",
                    marker=marker,
                    text=[entry["label"]],
                    textposition="inside",
                    insidetextanchor="middle",
                    textfont={"size": 10, "color": "#142029"},
                    hovertext=concise_hover(entry),
                    hovertemplate="%{hovertext}<extra></extra>",
                    customdata=customdata,
                    meta=trace_meta,
                    name=entry["entry_id"],
                    showlegend=False,
                    visible=visible,
                    cliponaxis=True,
                )
            )

    max_seconds = max(
        (entry["end_seconds"] for entry in all_entries), default=0
    )
    tick_step = max(1, int(max_seconds // 10) or 1)
    tick_values = list(
        range(0, int(max_seconds) + tick_step + 1, tick_step)
    )
    fig.update_layout(
        title={
            "text": "Hierarchical Typed-Bimanual Task-Domain Timeline",
            "font": {"size": 22, "color": "#17242D"},
            "x": 0.5,
            "xanchor": "center",
        },
        xaxis={
            "title": "Observed video time (MM:SS)",
            "side": "top",
            "showgrid": True,
            "gridcolor": "rgba(69,86,96,0.14)",
            "zeroline": False,
            "tickmode": "array",
            "tickvals": tick_values,
            "ticktext": [_seconds_to_mmss(value) for value in tick_values],
            "range": [0, max_seconds * 1.01 if max_seconds else 1],
        },
        yaxis={
            "tickmode": "array",
            "tickvals": list(range(1, num_rows + 1)),
            "ticktext": row_labels[:num_rows],
            "range": [num_rows + 0.5, 0.5],
            "showgrid": True,
            "gridcolor": "rgba(69,86,96,0.12)",
            "zeroline": False,
            "fixedrange": True,
        },
        barmode="overlay",
        bargap=0.23,
        height=880 if action_version else 690,
        plot_bgcolor="#FAFBFC",
        paper_bgcolor="#FFFFFF",
        hovermode="closest",
        margin={"l": 270, "r": 28, "t": 120, "b": 55},
        modebar_remove=["lasso2d", "select2d"],
        uniformtext={"minsize": 8, "mode": "hide"},
        font={"family": "Arial, sans-serif", "color": "#17242D"},
    )

    plotly_div = pio.to_html(
        fig,
        include_plotlyjs="inline",
        full_html=False,
        div_id="timeline-plot",
        config={
            "responsive": True,
            "displaylogo": False,
            "scrollZoom": True,
        },
    )
    payload = {
        "video_names": video_names,
        "video_paths": {
            name: data["video_path"]
            for name, data in all_video_data.items()
        },
        "entries": all_entries,
        "groups": group_context,
        "action_enabled": bool(action_version),
    }
    payload_json = json.dumps(payload, ensure_ascii=True).replace(
        "</", "<\\/"
    )
    video_options = "".join(
        f'<option value="{html.escape(name, quote=True)}">'
        f"{html.escape(name)}</option>"
        for name in video_names
    )
    action_filter = (
        '<label><input type="checkbox" data-layer="action" checked> '
        "Action definitions</label>"
        if action_version
        else ""
    )
    html_template = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Hierarchical Typed-Bimanual Task-Domain Visualization</title>
  <style>
    :root {
      color-scheme: light;
      --ink: #17242d;
      --muted: #5c6b73;
      --line: #d9e0e4;
      --surface: #ffffff;
      --canvas: #eef2f4;
      --accent: #2d6f87;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      min-width: 320px;
      background: var(--canvas);
      color: var(--ink);
      font-family: Arial, sans-serif;
    }
    .app { max-width: 1880px; margin: 0 auto; background: var(--surface); }
    .toolbar {
      min-height: 56px;
      display: flex;
      align-items: center;
      gap: 20px;
      padding: 10px 18px;
      border-bottom: 1px solid var(--line);
      flex-wrap: wrap;
    }
    .control { display: flex; align-items: center; gap: 8px; }
    .control-title { font-size: 12px; font-weight: 700; color: var(--muted); }
    select {
      min-width: 220px;
      max-width: 420px;
      height: 34px;
      border: 1px solid #afbcc3;
      background: white;
      color: var(--ink);
      padding: 0 32px 0 10px;
    }
    .filters { display: flex; gap: 14px; flex-wrap: wrap; }
    .filters label { font-size: 12px; color: #34464f; cursor: pointer; }
    .filters input { vertical-align: -2px; }
    .video-band {
      padding: 12px 18px;
      border-bottom: 1px solid var(--line);
      background: #f7f9fa;
    }
    video {
      display: block;
      width: min(100%, 1180px);
      height: 260px;
      margin: 0 auto;
      object-fit: contain;
      background: #11191d;
    }
    .workspace {
      display: grid;
      grid-template-columns: minmax(0, 1fr) 390px;
      min-height: 760px;
    }
    .timeline {
      min-width: 0;
      overflow-x: hidden;
      border-right: 1px solid var(--line);
    }
    #timeline-plot { width: 100%; min-height: 690px; }
    .inspector {
      min-width: 0;
      padding: 18px;
      overflow: auto;
      max-height: 900px;
      background: #fbfcfd;
    }
    .inspector h2 {
      margin: 0 0 8px;
      font-size: 18px;
      line-height: 1.3;
      overflow-wrap: anywhere;
    }
    .empty { color: var(--muted); font-size: 13px; line-height: 1.5; }
    .badges { display: flex; flex-wrap: wrap; gap: 6px; margin-bottom: 14px; }
    .badge {
      border: 1px solid #b8c5cb;
      background: white;
      color: #34464f;
      padding: 3px 6px;
      font-size: 11px;
    }
    .section { border-top: 1px solid var(--line); padding-top: 12px; margin-top: 12px; }
    .section h3 {
      margin: 0 0 8px;
      color: var(--accent);
      font-size: 12px;
      text-transform: uppercase;
      letter-spacing: 0;
    }
    .section p, .section li { font-size: 12px; line-height: 1.5; }
    .section ol, .section ul { margin: 0; padding-left: 20px; }
    .predicate-list li { margin-bottom: 5px; }
    pre {
      margin: 0;
      padding: 10px;
      overflow: auto;
      background: #f0f4f6;
      border: 1px solid var(--line);
      font-size: 11px;
      line-height: 1.45;
      white-space: pre-wrap;
      overflow-wrap: anywhere;
    }
    .occurrence-list { display: grid; gap: 6px; }
    .occurrence {
      width: 100%;
      border: 1px solid #b7c4ca;
      background: white;
      color: var(--ink);
      padding: 8px;
      text-align: left;
      font-size: 11px;
      line-height: 1.35;
      cursor: pointer;
    }
    .occurrence:hover { border-color: var(--accent); background: #eef6f8; }
    .occurrence:disabled { cursor: default; opacity: 0.55; }
    @media (max-width: 980px) {
      .workspace { grid-template-columns: 1fr; }
      .timeline {
        overflow-x: auto;
        border-right: 0;
        border-bottom: 1px solid var(--line);
      }
      #timeline-plot { min-width: 1120px; }
      .inspector { max-height: none; }
      video { height: 220px; }
    }
    @media (max-width: 560px) {
      .toolbar { gap: 10px; padding: 10px; }
      .control { width: 100%; align-items: flex-start; flex-direction: column; }
      select { width: 100%; min-width: 0; }
      .filters {
        display: grid;
        grid-template-columns: minmax(0, 1fr) minmax(0, 1fr);
        width: 100%;
        gap: 8px 12px;
      }
      .video-band { padding: 8px; }
      video { height: 190px; }
      .inspector { padding: 14px; }
    }
  </style>
</head>
<body>
  <main class="app">
    <div class="toolbar">
      <div class="control">
        <label class="control-title" for="video-select">Video</label>
        <select id="video-select">__VIDEO_OPTIONS__</select>
      </div>
      <div class="control">
        <span class="control-title">Layers</span>
        <div class="filters">
          <label><input type="checkbox" data-layer="contact" checked> Contact annotations</label>
          <label><input type="checkbox" data-layer="primitive" checked> Contact primitives</label>
          <label><input type="checkbox" data-layer="semantic" checked> Semantic actions</label>
          __ACTION_FILTER__
        </div>
      </div>
    </div>
    <section class="video-band">
      <video id="video-player" controls preload="metadata"></video>
    </section>
    <div class="workspace">
      <section class="timeline">__PLOTLY_DIV__</section>
      <aside class="inspector" id="inspector">
        <div class="empty">Select a timeline segment to inspect its complete hierarchical representation.</div>
      </aside>
    </div>
  </main>
  <script id="visualization-data" type="application/json">__PAYLOAD__</script>
  <script>
    (() => {
      const data = JSON.parse(document.getElementById('visualization-data').textContent);
      const plot = document.getElementById('timeline-plot');
      const video = document.getElementById('video-player');
      const videoSelect = document.getElementById('video-select');
      const inspector = document.getElementById('inspector');
      const entries = new Map(data.entries.map(entry => [entry.entry_id, entry]));
      const occurrenceEntries = new Map(
        data.entries.filter(entry => entry.occurrence_id).map(entry => [entry.occurrence_id, entry])
      );
      const layerState = {contact: true, primitive: true, semantic: true, action: data.action_enabled};
      let currentVideo = data.video_names[0];
      let endTimer = null;

      const node = (tag, className, text) => {
        const element = document.createElement(tag);
        if (className) element.className = className;
        if (text !== undefined) element.textContent = text;
        return element;
      };

      const parseTime = value => {
        const [minutes, seconds] = value.split(':');
        return Number(minutes) * 60 + Number(seconds);
      };

      const videoMaxSeconds = new Map(data.video_names.map(videoName => {
        const maximum = data.entries
          .filter(entry => entry.video_name === videoName)
          .reduce((current, entry) => Math.max(current, parseTime(entry.end_time)), 0);
        return [videoName, maximum];
      }));

      const updateVideoSource = () => {
        const relativePath = data.video_paths[currentVideo];
        const resolved = new URL(relativePath, document.baseURI).href;
        if (video.src !== resolved) {
          video.src = relativePath;
          video.load();
        }
      };

      const playInterval = (startTime, endTime) => {
        const start = parseTime(startTime);
        const end = parseTime(endTime);
        if (endTimer) clearInterval(endTimer);
        const play = () => {
          video.currentTime = start;
          video.play().catch(() => {});
          endTimer = setInterval(() => {
            if (!Number.isNaN(video.currentTime) && video.currentTime >= end - 0.04) {
              video.pause();
              clearInterval(endTimer);
              endTimer = null;
            }
          }, 80);
        };
        if (video.readyState < 1) {
          video.addEventListener('loadedmetadata', play, {once: true});
        } else {
          play();
        }
      };

      const updateVisibility = () => {
        const visible = plot.data.map(trace => {
          const meta = trace.meta || {};
          return meta.video === currentVideo && Boolean(layerState[meta.layer]);
        });
        Plotly.restyle(plot, {visible});
      };

      const updateXAxis = () => {
        const maximum = videoMaxSeconds.get(currentVideo) || 1;
        const targetStep = maximum / 6;
        const availableSteps = [1, 2, 5, 10, 15, 20, 30, 45, 60, 90, 120];
        const step = availableSteps.find(candidate => candidate >= targetStep) || 180;
        const tickvals = [];
        for (let value = 0; value <= maximum + 0.001; value += step) {
          tickvals.push(value);
        }
        if (tickvals[tickvals.length - 1] < maximum) tickvals.push(maximum);
        const ticktext = tickvals.map(value => {
          const minutes = Math.floor(value / 60);
          const seconds = Math.round(value % 60);
          return `${String(minutes).padStart(2, '0')}:${String(seconds).padStart(2, '0')}`;
        });
        Plotly.relayout(plot, {
          'xaxis.range': [0, maximum * 1.025],
          'xaxis.tickvals': tickvals,
          'xaxis.ticktext': ticktext,
        });
      };

      const updateSelectedVideo = () => {
        updateVideoSource();
        updateVisibility();
        updateXAxis();
      };

      const addBadges = (entry, container) => {
        const values = [entry.layer, entry.visual_level, entry.bimanual_type];
        const definition = entry.definition || {};
        values.push(definition.manuality, definition.source_hand);
        values.filter(Boolean).forEach(value => container.appendChild(node('span', 'badge', value)));
      };

      const addSection = (title, body) => {
        const section = node('section', 'section');
        section.appendChild(node('h3', '', title));
        section.appendChild(body);
        inspector.appendChild(section);
      };

      const predicateList = predicates => {
        const list = node('ol', 'predicate-list');
        (predicates || []).forEach(predicate => list.appendChild(node('li', '', predicate)));
        return list;
      };

      const renderGroup = entry => {
        if (!entry.group_id || !data.groups[entry.group_id]) return;
        const group = data.groups[entry.group_id];
        const canonical = group.canonical_action_semantics;
        const canonicalBox = node('div');
        canonicalBox.appendChild(node('p', '', `${entry.group_id}: ${canonical.action_name}`));
        const preTitle = node('strong', '', 'Preconditions');
        canonicalBox.appendChild(preTitle);
        canonicalBox.appendChild(predicateList(canonical.precondition));
        canonicalBox.appendChild(node('strong', '', 'Effects'));
        canonicalBox.appendChild(predicateList(canonical.effect));
        addSection('Canonical action semantics', canonicalBox);

        const list = node('div', 'occurrence-list');
        group.occurrences.forEach(occurrence => {
          const metadata = [occurrence.manuality, occurrence.bimanual_type, occurrence.source_hand]
            .filter(Boolean).join(' | ');
          const button = node(
            'button',
            'occurrence',
            `${occurrence.video_name} [${occurrence.operator_index}]\n${occurrence.action_name}${metadata ? `\n${metadata}` : ''}`
          );
          button.type = 'button';
          button.disabled = !occurrence.rendered;
          if (occurrence.rendered) {
            button.addEventListener('click', () => navigateToOccurrence(occurrence.occurrence_id));
          }
          list.appendChild(button);
        });
        addSection('Cross-video group occurrences', list);
      };

      const inspectEntry = entry => {
        inspector.replaceChildren();
        inspector.appendChild(node('h2', '', entry.label));
        const badges = node('div', 'badges');
        addBadges(entry, badges);
        inspector.appendChild(badges);
        inspector.appendChild(
          node('p', 'empty', `Observed interval: ${entry.start_time} - ${entry.end_time}`)
        );

        if (entry.definition) {
          addSection('Preconditions', predicateList(entry.definition.precondition));
          addSection('Effects', predicateList(entry.definition.effect));
          if (entry.serial_plan) {
            const plan = node('ol', 'predicate-list');
            entry.serial_plan.forEach(step => {
              plan.appendChild(node('li', '', `${step.action_name} (source: ${step.source_hand})`));
            });
            addSection('Equivalent serial plan', plan);
          }
          renderGroup(entry);
        } else {
          const details = node('pre', '', JSON.stringify(entry.record, null, 2));
          addSection('Complete source record', details);
        }
      };

      const focusEntry = entry => {
        inspectEntry(entry);
        const traceIndex = plot.data.findIndex(trace => (trace.meta || {}).entry_id === entry.entry_id);
        if (traceIndex >= 0) {
          Plotly.Fx.hover(plot, [{curveNumber: traceIndex, pointNumber: 0}]);
        }
      };

      const navigateToOccurrence = occurrenceId => {
        const entry = occurrenceEntries.get(occurrenceId);
        if (!entry) return;
        currentVideo = entry.video_name;
        videoSelect.value = currentVideo;
        updateSelectedVideo();
        requestAnimationFrame(() => focusEntry(entry));
      };

      plot.on('plotly_click', event => {
        const point = event.points && event.points[0];
        if (!point || !point.customdata) return;
        const [entryId, videoName, startTime, endTime] = point.customdata;
        const entry = entries.get(entryId);
        if (!entry) return;
        if (videoName !== currentVideo) {
          currentVideo = videoName;
          videoSelect.value = videoName;
          updateSelectedVideo();
        }
        inspectEntry(entry);
        playInterval(startTime, endTime);
      });

      videoSelect.addEventListener('change', event => {
        currentVideo = event.target.value;
        updateSelectedVideo();
      });
      document.querySelectorAll('[data-layer]').forEach(checkbox => {
        checkbox.addEventListener('change', event => {
          layerState[event.target.dataset.layer] = event.target.checked;
          updateVisibility();
        });
      });

      updateSelectedVideo();
    })();
  </script>
</body>
</html>
"""
    final_html = (
        html_template.replace("__VIDEO_OPTIONS__", video_options)
        .replace("__ACTION_FILTER__", action_filter)
        .replace("__PLOTLY_DIV__", plotly_div)
        .replace("__PAYLOAD__", payload_json)
    )
    os.makedirs(output_dir, exist_ok=True)
    temporary_path = output_html_path + ".tmp"
    with open(temporary_path, "w", encoding="utf-8") as file:
        file.write(final_html)
    os.replace(temporary_path, output_html_path)

    print(f"Interactive visualization saved to: {output_html_path}")
    print(f"Visualized {len(video_names)} videos and {len(all_entries)} entries")
    print(
        "Rows: contact annotations (1-3), contact primitives (4-5), "
        "unimanual semantic actions (6-7), typed bimanual semantic parents "
        "(8)"
        + (
            ", unimanual action definitions (9-10), typed bimanual parent "
            "definitions (11)"
            if action_version
            else ""
        )
    )
    return output_html_path







_HDR_TRANSFER_CHARACTERISTICS = {"arib-std-b67", "smpte2084"}
_SUPPORTED_TONEMAP_OPERATORS = {
    "linear",
    "gamma",
    "clip",
    "reinhard",
    "hable",
    "mobius",
}


def _probe_video_color_metadata(video_path):
    """Return the first video stream's color metadata from ffprobe."""
    command = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        (
            "stream=codec_name,profile,pix_fmt,color_range,color_space,"
            "color_transfer,color_primaries,bits_per_raw_sample:stream_side_data"
        ),
        "-of",
        "json",
        video_path,
    ]
    try:
        result = subprocess.run(
            command,
            check=True,
            capture_output=True,
            text=True,
        )
    except FileNotFoundError as exc:
        raise RuntimeError(
            "ffprobe is required for color-managed frame extraction but was not found"
        ) from exc
    except subprocess.CalledProcessError as exc:
        error = (exc.stderr or exc.stdout or "unknown ffprobe error").strip()
        raise RuntimeError(f"Cannot probe source video {video_path}: {error}") from exc

    try:
        streams = json.loads(result.stdout).get("streams", [])
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"ffprobe returned invalid JSON for {video_path}") from exc
    if not streams:
        raise RuntimeError(f"No video stream found in source video: {video_path}")

    stream = streams[0]
    side_data_types = [
        side_data.get("side_data_type", "")
        for side_data in stream.get("side_data_list", [])
    ]
    return {
        "codec_name": stream.get("codec_name"),
        "profile": stream.get("profile"),
        "pixel_format": stream.get("pix_fmt"),
        "color_range": stream.get("color_range"),
        "color_space": stream.get("color_space"),
        "color_transfer": stream.get("color_transfer"),
        "color_primaries": stream.get("color_primaries"),
        "bits_per_raw_sample": stream.get("bits_per_raw_sample"),
        "side_data_types": side_data_types,
    }


def _video_is_hdr(color_metadata):
    transfer = (color_metadata.get("color_transfer") or "").lower()
    has_dolby_vision = any(
        "dovi" in side_data_type.lower()
        or "dolby vision" in side_data_type.lower()
        for side_data_type in color_metadata.get("side_data_types", [])
    )
    return transfer in _HDR_TRANSFER_CHARACTERISTICS or has_dolby_vision


def _zscale_input_options(color_metadata):
    """Build explicit zscale input options from ffprobe's stream metadata."""
    option_names = {
        "color_range": "rin",
        "color_primaries": "pin",
        "color_transfer": "tin",
        "color_space": "min",
    }
    options = []
    for metadata_name, zscale_name in option_names.items():
        value = color_metadata.get(metadata_name)
        if value and value != "unknown":
            options.append(f"{zscale_name}={value}")
    return options


def _hdr_to_sdr_filter(
    color_metadata,
    tone_map,
    sdr_peak_nits,
    portrait=False,
):
    input_options = _zscale_input_options(color_metadata)
    input_options.extend(["t=linear", f"npl={sdr_peak_nits:g}"])
    filters = [
        f"zscale={':'.join(input_options)}",
        "format=gbrpf32le",
        "zscale=p=bt709",
        f"tonemap=tonemap={tone_map}:desat=0",
        "zscale=t=iec61966-2-1:m=bt709:r=full",
    ]
    if portrait:
        filters.append("transpose=clock")
    filters.append("format=yuvj420p")
    return ",".join(filters)


def _sdr_to_srgb_filter(color_metadata, portrait=False):
    input_options = _zscale_input_options(color_metadata)
    input_options.append("t=linear")
    filters = [
        f"zscale={':'.join(input_options)}",
        "format=gbrpf32le",
        "zscale=p=bt709",
        "zscale=t=iec61966-2-1:m=bt709:r=full",
    ]
    if portrait:
        filters.append("transpose=clock")
    filters.append("format=yuvj420p")
    return ",".join(filters)


def _jpeg_quality_to_ffmpeg_qscale(jpeg_quality):
    # FFmpeg's MJPEG quality scale runs in the opposite direction: 2 is best,
    # while 31 is worst. This maps the familiar 1-100 JPEG scale monotonically.
    return max(2, min(31, round(2 + (100 - jpeg_quality) * 29 / 99)))


def _extract_frames_with_ffmpeg(
    video_path,
    output_dir,
    expected_frame_count,
    filter_chain,
    jpeg_quality,
    max_frames=None,
):
    output_pattern = os.path.join(output_dir, "frame_%06d.jpg")
    command = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-nostats",
        "-progress",
        "pipe:1",
        "-i",
        video_path,
        "-map",
        "0:v:0",
        "-vf",
        filter_chain,
        "-fps_mode",
        "passthrough",
        "-q:v",
        str(_jpeg_quality_to_ffmpeg_qscale(jpeg_quality)),
        "-start_number",
        "0",
    ]
    if max_frames is not None:
        command.extend(["-frames:v", str(max_frames)])
    command.extend(["-y", output_pattern])

    try:
        process = subprocess.Popen(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
    except FileNotFoundError as exc:
        raise RuntimeError(
            "ffmpeg is required for color-managed frame extraction but was not found"
        ) from exc

    progress_total = max_frames or expected_frame_count
    progress = tqdm(
        total=progress_total,
        desc=f"Color-converting {os.path.basename(video_path)}",
        leave=False,
    )
    reported_frames = 0
    diagnostics = []
    progress_keys = {
        "frame",
        "fps",
        "stream_0_0_q",
        "bitrate",
        "total_size",
        "out_time_us",
        "out_time_ms",
        "out_time",
        "dup_frames",
        "drop_frames",
        "speed",
        "progress",
    }
    try:
        for line in process.stdout:
            line = line.strip()
            if line.startswith("frame="):
                try:
                    frame_count = int(line.split("=", 1)[1])
                except ValueError:
                    continue
                progress.update(max(0, frame_count - reported_frames))
                reported_frames = frame_count
            elif line and line.split("=", 1)[0] not in progress_keys:
                diagnostics.append(line)
        return_code = process.wait()
    except BaseException:
        process.terminate()
        process.wait()
        raise
    finally:
        progress.close()

    if return_code != 0:
        detail = "\n".join(diagnostics[-20:]) or "unknown ffmpeg error"
        raise RuntimeError(
            f"Color-managed frame extraction failed for {video_path}: {detail}"
        )
    return filter_chain


def _extract_frames_with_opencv(
    video_path,
    output_dir,
    expected_frame_count,
    jpeg_quality,
    portrait=False,
):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open source video: {video_path}")
    extracted_count = 0
    progress = tqdm(
        total=expected_frame_count,
        desc=f"Extracting {os.path.basename(video_path)}",
        leave=False,
    )
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if portrait:
                frame = np.rot90(frame, k=-1)
            frame_path = os.path.join(
                output_dir, f"frame_{extracted_count:06d}.jpg"
            )
            if not cv2.imwrite(
                frame_path,
                frame,
                [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality],
            ):
                raise RuntimeError(f"Failed to write extracted frame: {frame_path}")
            extracted_count += 1
            progress.update(1)
    finally:
        progress.close()
        cap.release()
    return extracted_count


def batch_extract_video_frames(
    data_dir=None,
    video_extensions=(".MOV", ".mov"),
    overwrite=False,
    portrait=False,
    color_mode="auto",
    tone_map="hable",
    sdr_peak_nits=100,
    jpeg_quality=95,
):
    """
    Extract frames for all raw videos in a directory into sibling *_processed folders.

    Example:
        IMG_3795.MOV -> IMG_3795_processed/frame_000000.jpg

    Args:
        data_dir: Directory containing raw video files.
        video_extensions: Video extensions to process.
        overwrite: If False, skip output folders that already contain JPG frames.
        portrait: Rotate extracted frames by 90 degrees for portrait videos.
        color_mode: ``auto`` tone-maps HDR sources to SDR sRGB, ``sdr``
            requires the same color-managed SDR output, and ``legacy_opencv``
            preserves the former direct OpenCV extraction behavior.
        tone_map: FFmpeg tone-mapping operator used for HDR sources.
        sdr_peak_nits: Nominal SDR peak luminance used during HLG/PQ conversion.
        jpeg_quality: JPEG quality from 1 to 100.
    """

    if data_dir is None:
        raise ValueError("data_dir must be provided")
    if color_mode not in {"auto", "sdr", "legacy_opencv"}:
        raise ValueError(
            "color_mode must be one of: auto, sdr, legacy_opencv"
        )
    if tone_map not in _SUPPORTED_TONEMAP_OPERATORS:
        raise ValueError(
            f"Unsupported tone_map {tone_map!r}; expected one of "
            f"{sorted(_SUPPORTED_TONEMAP_OPERATORS)}"
        )
    if sdr_peak_nits <= 0:
        raise ValueError("sdr_peak_nits must be positive")
    if not 1 <= jpeg_quality <= 100:
        raise ValueError("jpeg_quality must be between 1 and 100")

    video_filenames = [
        f for f in os.listdir(data_dir)
        if os.path.isfile(os.path.join(data_dir, f)) and f.endswith(video_extensions)
    ]
    video_filenames = sorted(video_filenames)

    for video_filename in tqdm(video_filenames, desc="Extracting video frames"):
        video_base_name = os.path.splitext(video_filename)[0]
        if TARGET_VIDEOS and video_base_name not in TARGET_VIDEOS:
            continue

        video_path = os.path.join(data_dir, video_filename)
        output_dir = os.path.join(data_dir, f"{video_base_name}_processed")

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open source video: {video_path}")
        expected_frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        if expected_frame_count <= 0:
            raise RuntimeError(f"Source video has no readable frames: {video_path}")

        existing_frames = []
        if os.path.isdir(output_dir):
            existing_frames = sorted(
                filename
                for filename in os.listdir(output_dir)
                if re.fullmatch(r"frame_\d{6}\.jpg", filename)
            )
        expected_last_name = f"frame_{expected_frame_count - 1:06d}.jpg"
        existing_is_complete = (
            len(existing_frames) == expected_frame_count
            and existing_frames[0] == "frame_000000.jpg"
            and existing_frames[-1] == expected_last_name
        )
        if existing_is_complete and not overwrite:
            print(
                f"Validated {expected_frame_count} extracted frames for "
                f"{video_base_name}, skipping"
            )
            continue
        if existing_frames and not overwrite:
            raise RuntimeError(
                f"Incomplete extracted-frame directory for {video_base_name}: "
                f"found {len(existing_frames)}, expected {expected_frame_count}. "
                "Re-run with overwrite=True after reviewing the partial output."
            )

        color_metadata = {}
        is_hdr = None
        use_color_managed_path = False
        if color_mode != "legacy_opencv":
            color_metadata = _probe_video_color_metadata(video_path)
            is_hdr = _video_is_hdr(color_metadata)
            use_color_managed_path = is_hdr or color_mode == "sdr"
            if color_mode == "sdr" and not is_hdr:
                print(
                    f"{video_base_name} is already SDR; converting it to sRGB"
                )

        temporary_dir = output_dir + ".tmp"
        if os.path.exists(temporary_dir):
            shutil.rmtree(temporary_dir)
        os.makedirs(temporary_dir, exist_ok=True)

        filter_chain = None
        if use_color_managed_path:
            if is_hdr:
                print(
                    f"Detected HDR source {video_base_name}: "
                    f"{color_metadata.get('color_primaries')}/"
                    f"{color_metadata.get('color_transfer')}; "
                    "tone-mapping to SDR sRGB"
                )
                filter_chain = _hdr_to_sdr_filter(
                    color_metadata=color_metadata,
                    tone_map=tone_map,
                    sdr_peak_nits=sdr_peak_nits,
                    portrait=portrait,
                )
                extraction_backend = "ffmpeg_hdr_to_sdr"
            else:
                filter_chain = _sdr_to_srgb_filter(
                    color_metadata=color_metadata,
                    portrait=portrait,
                )
                extraction_backend = "ffmpeg_sdr_to_srgb"
            _extract_frames_with_ffmpeg(
                video_path=video_path,
                output_dir=temporary_dir,
                expected_frame_count=expected_frame_count,
                filter_chain=filter_chain,
                jpeg_quality=jpeg_quality,
            )
            extracted_count = len(
                [
                    filename
                    for filename in os.listdir(temporary_dir)
                    if re.fullmatch(r"frame_\d{6}\.jpg", filename)
                ]
            )
        else:
            extracted_count = _extract_frames_with_opencv(
                video_path=video_path,
                output_dir=temporary_dir,
                expected_frame_count=expected_frame_count,
                jpeg_quality=jpeg_quality,
                portrait=portrait,
            )
            extraction_backend = "opencv"

        if extracted_count != expected_frame_count:
            raise RuntimeError(
                f"Frame extraction count mismatch for {video_base_name}: "
                f"extracted {extracted_count}, expected {expected_frame_count}"
            )
        extracted_frames = sorted(
            filename
            for filename in os.listdir(temporary_dir)
            if re.fullmatch(r"frame_\d{6}\.jpg", filename)
        )
        if (
            not extracted_frames
            or extracted_frames[0] != "frame_000000.jpg"
            or extracted_frames[-1] != expected_last_name
        ):
            raise RuntimeError(
                f"Extracted frame sequence is not contiguous for {video_base_name}"
            )

        extraction_metadata = {
            "source_video": video_filename,
            "source_color": color_metadata,
            "source_is_hdr": is_hdr,
            "output_dynamic_range": (
                "sdr" if color_mode != "legacy_opencv" else "unmanaged"
            ),
            "output_color_space": (
                "srgb" if color_mode != "legacy_opencv" else "unmanaged"
            ),
            "extraction_backend": extraction_backend,
            "color_mode": color_mode,
            "tone_map": tone_map if is_hdr else None,
            "sdr_peak_nits": (
                sdr_peak_nits if is_hdr else None
            ),
            "jpeg_quality": jpeg_quality,
            "portrait_rotation_clockwise_90": portrait,
            "frame_count": extracted_count,
            "ffmpeg_filter": filter_chain,
        }
        with open(
            os.path.join(temporary_dir, "extraction_metadata.json"),
            "w",
        ) as metadata_file:
            json.dump(extraction_metadata, metadata_file, indent=2)

        if os.path.exists(output_dir):
            shutil.rmtree(output_dir)
        os.replace(temporary_dir, output_dir)
        print(f"Saved {extracted_count} frames to {output_dir}")


def _video_file_is_readable(video_path, require_sdr_bt709=False):
    if not os.path.isfile(video_path) or os.path.getsize(video_path) <= 0:
        return False
    cap = cv2.VideoCapture(video_path)
    try:
        readable = (
            cap.isOpened()
            and cap.get(cv2.CAP_PROP_FRAME_COUNT) > 0
            and cap.get(cv2.CAP_PROP_FPS) > 0
        )
    finally:
        cap.release()
    if not readable or not require_sdr_bt709:
        return readable
    try:
        metadata = _probe_video_color_metadata(video_path)
    except RuntimeError:
        return False
    return (
        metadata.get("color_primaries") == "bt709"
        and metadata.get("color_space") == "bt709"
        and metadata.get("color_transfer") in {"bt709", "iec61966-2-1"}
        and metadata.get("color_range") in {"tv", "limited"}
    )


def _run_ffmpeg_video_command(command, context):
    try:
        subprocess.run(command, check=True, capture_output=True, text=True)
    except FileNotFoundError as exc:
        raise RuntimeError("ffmpeg is required for video generation") from exc
    except subprocess.CalledProcessError as exc:
        detail = (exc.stderr or exc.stdout or "unknown ffmpeg error").strip()
        raise RuntimeError(f"{context}: {detail}") from exc


def _encode_sdr_frame_sequence(
    frame_pattern,
    output_path,
    fps,
    frame_count,
    start_number=0,
    crf=12,
):
    """Encode sRGB JPEG frames as an explicitly tagged BT.709 SDR video."""
    command = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-framerate",
        str(fps),
        "-start_number",
        str(start_number),
        "-i",
        frame_pattern,
        "-frames:v",
        str(frame_count),
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        "medium",
        "-crf",
        str(crf),
        "-pix_fmt",
        "yuv420p",
        "-colorspace",
        "bt709",
        "-color_primaries",
        "bt709",
        "-color_trc",
        "bt709",
        "-color_range",
        "tv",
        "-movflags",
        "+faststart",
        "-y",
        output_path,
    ]
    _run_ffmpeg_video_command(command, "Frame-sequence video generation failed")


def _transcode_sdr_bt709_video(input_path, output_path, crf, fps=None):
    """Transcode an SDR video while retaining explicit BT.709 state metadata."""
    command = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        input_path,
        "-map",
        "0:v:0",
        "-an",
    ]
    if fps is not None:
        command.extend(["-vf", f"fps={fps}"])
    command.extend(
        [
            "-c:v",
            "libx264",
            "-preset",
            "medium",
            "-crf",
            str(crf),
            "-pix_fmt",
            "yuv420p",
            "-colorspace",
            "bt709",
            "-color_primaries",
            "bt709",
            "-color_trc",
            "bt709",
            "-color_range",
            "tv",
            "-movflags",
            "+faststart",
            "-y",
            output_path,
        ]
    )
    _run_ffmpeg_video_command(command, "SDR BT.709 video transcode failed")


def compress_videos(data_dir=None, new_fps=20, crf=23):
    """
    Compress videos using FFmpeg with specified quality settings.

    Args:
        data_dir: Directory containing videos to compress
        new_fps: FPS filter to identify target videos
        crf: Constant Rate Factor for compression quality (lower = higher quality)
    """

    video_filenames = [f for f in os.listdir(data_dir) if f.endswith(f"_fps_{new_fps}.mp4")]
    for video_filename in tqdm(video_filenames, desc="Compressing videos"):
        video_base_name = video_filename.split(f"_fps_{new_fps}.mp4")[0]
        if TARGET_VIDEOS and video_base_name not in TARGET_VIDEOS:
            continue
        video_path = os.path.join(data_dir, video_filename)
        new_video_path = os.path.join(data_dir, video_filename.replace(f"_fps_{new_fps}.mp4", f"_fps_{new_fps}_compressed_crf_{crf}.mp4"))
        if _video_file_is_readable(new_video_path, require_sdr_bt709=True):
            print(f"Validated compressed video {new_video_path}, skipping")
            continue
        temporary_path = new_video_path + ".tmp.mp4"
        if os.path.exists(temporary_path):
            os.remove(temporary_path)
        _transcode_sdr_bt709_video(video_path, temporary_path, crf=crf)
        if not _video_file_is_readable(
            temporary_path, require_sdr_bt709=True
        ):
            raise RuntimeError(f"Compressed video is unreadable: {temporary_path}")
        os.replace(temporary_path, new_video_path)


def compress_and_downsample_videos(data_dir=None, new_fps=20, downsample_fps=3, crf=23):
    """
    Compress and downsample videos using FFmpeg for reduced file size.

    Args:
        data_dir: Directory containing videos to process
        new_fps: FPS filter to identify target videos
        downsample_fps: Target FPS for downsampling
        crf: Constant Rate Factor for compression quality
    """

    video_filenames = [f for f in os.listdir(data_dir) if f.endswith(f"_fps_{new_fps}.mp4")]
    for video_filename in tqdm(video_filenames, desc="Compressing videos"):
        video_base_name = video_filename.split(f"_fps_{new_fps}.mp4")[0]
        if TARGET_VIDEOS and video_base_name not in TARGET_VIDEOS:
            continue
        video_path = os.path.join(data_dir, video_filename)
        new_video_path = os.path.join(data_dir, video_filename.replace(f"_fps_{new_fps}.mp4", f"_fps_{new_fps}_downsp_{downsample_fps}_compressed_crf_{crf}.mp4"))
        if _video_file_is_readable(new_video_path, require_sdr_bt709=True):
            print(f"Validated downsampled video {new_video_path}, skipping")
            continue
        temporary_path = new_video_path + ".tmp.mp4"
        if os.path.exists(temporary_path):
            os.remove(temporary_path)
        _transcode_sdr_bt709_video(
            video_path, temporary_path, crf=crf, fps=downsample_fps
        )
        if not _video_file_is_readable(
            temporary_path, require_sdr_bt709=True
        ):
            raise RuntimeError(f"Downsampled video is unreadable: {temporary_path}")
        os.replace(temporary_path, new_video_path)


def generate_video_from_frames(data_dir=None, new_fps=None, required_file_prefix=""):
    """
    Generate video files from frame sequences using specified FPS.

    Args:
        data_dir: Directory containing processed frame folders
        new_fps: Target FPS for output videos (defaults to 60 if None)
    """

    video_filenames = sorted(
        f for f in os.listdir(data_dir) if f.endswith("_processed")
    )

    for video_filename in tqdm(video_filenames, desc="Generating videos from frames"):
        video_base_name = video_filename.split("_processed")[0]
        if TARGET_VIDEOS and video_base_name not in TARGET_VIDEOS:
            continue
        frames_dir = os.path.join(data_dir, f"{video_base_name}_processed")
        if new_fps is None:
            output_video_path = os.path.join(data_dir, f"{video_base_name}.mp4")
            fps = 60
        else:
            output_video_path = os.path.join(data_dir, f"{video_base_name}_fps_{new_fps}.mp4")
            fps = new_fps
        if _video_file_is_readable(
            output_video_path, require_sdr_bt709=True
        ):
            print(f"Validated generated video {output_video_path}, skipping")
            continue

        frame_files = [
            filename
            for filename in os.listdir(frames_dir)
            if filename.endswith(".jpg")
            and (not required_file_prefix or filename.startswith(required_file_prefix))
        ]
        frame_files.sort(key=lambda filename: int(re.search(r"\d+", filename).group()))
        if not frame_files:
            raise RuntimeError(f"No frames found in {frames_dir}")

        frame_indices = [
            int(re.search(r"\d+", filename).group()) for filename in frame_files
        ]
        expected_indices = list(
            range(frame_indices[0], frame_indices[0] + len(frame_indices))
        )
        if frame_indices != expected_indices:
            raise RuntimeError(
                f"Frame sequence is not contiguous in {frames_dir}"
            )

        first_frame = cv2.imread(os.path.join(frames_dir, frame_files[0]))
        if first_frame is None:
            raise RuntimeError(
                f"Cannot read first frame for {video_base_name}: {frame_files[0]}"
            )
        height, width = first_frame.shape[:2]
        temporary_path = output_video_path + ".tmp.mp4"
        if os.path.exists(temporary_path):
            os.remove(temporary_path)
        last_frame = cv2.imread(os.path.join(frames_dir, frame_files[-1]))
        if last_frame is None or last_frame.shape[:2] != (height, width):
            raise RuntimeError(
                f"Cannot validate final frame for {video_base_name}: "
                f"{frame_files[-1]}"
            )
        frame_pattern = os.path.join(frames_dir, "frame_%06d.jpg")
        _encode_sdr_frame_sequence(
            frame_pattern=frame_pattern,
            output_path=temporary_path,
            fps=fps,
            frame_count=len(frame_files),
            start_number=frame_indices[0],
        )

        if not _video_file_is_readable(
            temporary_path, require_sdr_bt709=True
        ):
            raise RuntimeError(f"Generated video is unreadable: {temporary_path}")
        cap = cv2.VideoCapture(temporary_path)
        try:
            generated_frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        finally:
            cap.release()
        if generated_frame_count != len(frame_files):
            raise RuntimeError(
                f"Generated video frame-count mismatch for {video_base_name}: "
                f"got {generated_frame_count}, expected {len(frame_files)}"
            )
        os.replace(temporary_path, output_video_path)
        print(
            f"Video saved to {output_video_path} with "
            f"{generated_frame_count} frames at {fps} FPS"
        )


def manual_contact_annotation(data_dir, output_name="manual_contact_annotation", new_fps=20, downsample_video_fps=3, compress_video_crf=30):
    """
    Manual annotation function for hand-object and object-object contact segmentation with full video playback controls.

    Args:
        data_dir: Path to the directory containing video files (_processed folders)
        output_name: Name of the manual contact annotation folder
        new_fps: FPS for the processed video files
        downsample_video_fps: Downsampled FPS for compressed videos
        compress_video_crf: Compression quality factor

    The function processes each video and allows users to:
    Contact annotation:
    - Press 's' to mark the start of a contact
    - Press 'e' to mark the end of a contact (pauses video and asks for contact information)
    - Contact information input (multi-step):
      Step 1: Enter contact type ('ho' for hand-object, 'oo' for object-object)
      Step 2: Enter object name(s) in format "{object_1}, {object_2}, ..., {object_n}"
      Step 3: If hand-object contact, enter hand label ('l' for left, 'r' for right)
    - During contact information input: Press ESCAPE to cancel, ENTER to confirm, BACKSPACE/DELETE to delete chars

    Video playback controls:
    - Press SPACE to pause/resume video
    - Press '1' for normal speed (100%)
    - Press '2' for slow speed (50%)
    - Press '3' for fast speed (150%)
    - Press LEFT arrow to rewind 2 seconds
    - Press RIGHT arrow to fast forward 2 seconds
    - Press DELETE to:
      * Abort "waiting_for_e" state if in that state, OR
      * Remove contact annotation (asks for index; ENTER without index removes most recent)
    - Press 'p' to print all current contact annotations (sorted by start time)
    - Press 'q' to quit current video, save annotations, and proceed to next video
    - When video reaches natural end: automatically pauses (press 'q' to save and proceed)

    Each contact is saved as a dictionary with "start", "end", "type", "objects", and optionally "hand" keys.
    Contact list is automatically sorted by start time after each addition.
    Video display is resized to 1280px width for better visibility.
    All features work together (can pause, seek, change speed simultaneously).
    """
    import cv2
    import os
    import json

    # Ensure output directory exists
    output_dir = os.path.join(data_dir, output_name)
    os.makedirs(output_dir, exist_ok=True)

    # Get all video files
    video_files = [f for f in os.listdir(data_dir) if f.endswith("_processed")]

    if not video_files:
        print("No video files found in the data directory.")
        return

    print(f"Manual Contact Annotation Interface: Found {len(video_files)} video files to process.")

    for video_file in video_files:
        video_base_name = video_file.split('_processed')[0]
        video_path = os.path.join(data_dir, f"{video_base_name}_fps_{new_fps}_downsp_{downsample_video_fps}_compressed_crf_{compress_video_crf}.mp4")

        if TARGET_VIDEOS and video_base_name not in TARGET_VIDEOS:
            continue

        # Initialize video capture
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print(f"Error: Cannot open video {video_path}")
            continue

        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        duration_seconds = total_frames / fps

        contact_list = []
        current_state = "waiting_for_s"  # "waiting_for_s" or "waiting_for_e"
        start_time = None

        # Video playback control variables
        is_paused = False
        speed_multiplier = 1.0  # 1.0 = normal speed, 0.5 = 50%, 1.5 = 150%

        print(f"\nProcessing video: {video_path}")
        print(f"Video duration: {int(duration_seconds // 60):02d}:{int(duration_seconds % 60):02d}")
        print("Manual Contact Annotation Interface Controls:")
        print("- Press 's' to mark start of contact")
        print("- Press 'e' to mark end of contact")
        print("- Press 'q' to quit current video, save annotations, and proceed to next")
        print("- Press SPACE to pause/resume video")
        print("- Press '1' for normal speed (100%)")
        print("- Press '2' for slow speed (50%)")
        print("- Press '3' for fast speed (150%)")
        print("- Press LEFT arrow to rewind 2 seconds")
        print("- Press RIGHT arrow to fast forward 2 seconds")
        print("- Press DELETE to:")
        print("  * Abort 'waiting_for_e' state if in that state")
        print("  * Remove contact annotation (prompts for index; ENTER without index removes most recent)")
        print("- Press 'p' to print all current contact annotations (chronologically sorted)")
        print("- Video will pause after pressing 'e' for contact information input (3 steps):")
        print("  Step 1: Contact type ('ho' for hand-object, 'oo' for object-object)")
        print("  Step 2: Object name(s) separated by comma")
        print("  Step 3: Hand label ('l' for left, 'r' for right) if hand-object contact")
        print("- During contact information input: ESCAPE to cancel, ENTER to confirm, BACKSPACE/DELETE to delete chars")
        print("- When video reaches end: automatically pauses (navigate with arrows, press 'q' to finish)")

        while True:
            # Only read next frame if not paused
            if not is_paused:
                ret, frame = cap.read()
                if not ret:
                    # Video reached natural end - pause instead of quitting
                    print("Video reached end - PAUSED (press 'q' to quit and save)")
                    is_paused = True
                    # Seek back to last frame so we can display it
                    cap.set(cv2.CAP_PROP_POS_FRAMES, total_frames - 1)
                    ret, frame = cap.read()
                    if not ret:
                        # If we still can't read, break (video file issue)
                        print("Error: Cannot read video frame")
                        break
            else:
                # When paused, get current frame without advancing
                current_frame_pos = cap.get(cv2.CAP_PROP_POS_FRAMES)
                cap.set(cv2.CAP_PROP_POS_FRAMES, current_frame_pos - 1)
                ret, frame = cap.read()
                if not ret:
                    # If paused and can't read, try to go to last valid frame
                    cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, current_frame_pos - 2))
                    ret, frame = cap.read()
                    if not ret:
                        print("Error: Cannot read video frame")
                        break

            # Get current time in MM:SS format
            current_frame = cap.get(cv2.CAP_PROP_POS_FRAMES)
            current_time_seconds = current_frame / fps
            current_time_mmss = f"{int(current_time_seconds // 60):02d}:{int(current_time_seconds % 60):02d}"

            # Resize frame for better visibility (target width: 1280 pixels)
            display_frame = frame.copy()
            height, width = display_frame.shape[:2]
            target_width = 1280
            scale_factor = target_width / width
            new_height = int(height * scale_factor)
            display_frame = cv2.resize(display_frame, (target_width, new_height))

            # Display frame with time overlay and playback info (adjusted font sizes for larger window)
            cv2.putText(display_frame, f"Time: {current_time_mmss}", (15, 40),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.putText(display_frame, f"State: {current_state}", (15, 75),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.putText(display_frame, f"Contacts: {len(contact_list)}", (15, 110),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

            # Display playback status
            pause_text = "PAUSED" if is_paused else "PLAYING"
            speed_text = f"Speed: {int(speed_multiplier * 100)}%"
            cv2.putText(display_frame, f"{pause_text} | {speed_text}", (15, 145),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

            # Display end-of-video indicator if at last frame
            if current_frame >= total_frames - 1:
                cv2.putText(display_frame, "VIDEO END - Press 'q' to save and proceed", (15, 180),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 100, 100), 2)

            cv2.imshow(f'Video: {video_path}', display_frame)

            # Handle keyboard input (wait time adjusted for speed)
            wait_time = int(1000 / (fps * speed_multiplier)) if not is_paused else 30
            key = cv2.waitKey(wait_time) & 0xFF

            # Debug: print key code if it's not a common key (for arrow key debugging)
            if key != 255 and key not in [ord('q'), ord('s'), ord('e'), ord('p'), 32, ord('1'), ord('2'), ord('3'), 81, 83, 2, 3, 127]:
                print(f"Key pressed: {key}")

            if key == ord('q'):
                print("Quitting current video...")
                break
            elif key == ord('s'):
                if current_state != "waiting_for_s":
                    print("Warning: 's' pressed but expecting 'e'. Please press 'e' to end the current contact first.")
                else:
                    start_time = current_time_mmss
                    current_state = "waiting_for_e"
                    print(f"Contact starts at {start_time}")
            elif key == ord('e'):
                if current_state != "waiting_for_e":
                    print("Warning: 'e' pressed but expecting 's'. Please press 's' to start a new contact first.")
                else:
                    end_time = current_time_mmss
                    print(f"Contact ends at {end_time}")

                    # Multi-step contact information input
                    contact_type = ""
                    object_names = ""
                    hand_label = ""
                    input_step = 1  # 1: contact type, 2: object names, 3: hand label (if needed)
                    cancelled = False

                    while input_step <= 3 and not cancelled:
                        # Resize frame for better visibility
                        input_display_frame = frame.copy()
                        height, width = input_display_frame.shape[:2]
                        target_width = 1280
                        scale_factor = target_width / width
                        new_height = int(height * scale_factor)
                        input_display_frame = cv2.resize(input_display_frame, (target_width, new_height))

                        # Display current frame with input prompt (adjusted font sizes)
                        cv2.putText(input_display_frame, f"Time: {current_time_mmss}", (15, 40),
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                        cv2.putText(input_display_frame, f"Contact: {start_time} - {end_time}", (15, 75),
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

                        if input_step == 1:
                            # Step 1: Contact type input
                            cv2.putText(input_display_frame, f"Step 1: Contact type: {contact_type}", (15, 110),
                                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
                            cv2.putText(input_display_frame, "Enter 'ho' for hand-object or 'oo' for object-object", (15, 145),
                                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
                        elif input_step == 2:
                            # Step 2: Object names input
                            cv2.putText(input_display_frame, f"Step 2: Object name(s): {object_names}", (15, 110),
                                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
                            cv2.putText(input_display_frame, "Enter object name(s) separated by comma", (15, 145),
                                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
                        elif input_step == 3:
                            # Step 3: Hand label input (only for hand-object contact)
                            cv2.putText(input_display_frame, f"Step 3: Hand label: {hand_label}", (15, 110),
                                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
                            cv2.putText(input_display_frame, "Enter 'l' for left hand or 'r' for right hand", (15, 145),
                                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)

                        cv2.putText(input_display_frame, "ENTER: confirm, ESC: cancel, BACKSPACE/DELETE: delete chars", (15, 180),
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
                        cv2.imshow(f'Video: {video_path}', input_display_frame)

                        input_key = cv2.waitKey(0) & 0xFF

                        if input_key == 13:  # Enter key
                            if input_step == 1:
                                if contact_type.lower().strip() in ['ho', 'oo']:
                                    input_step = 2
                                else:
                                    print("Contact type must be 'ho' or 'oo'. Please try again.")
                            elif input_step == 2:
                                if object_names.strip():
                                    if contact_type.lower().strip() == 'ho':
                                        input_step = 3
                                    else:
                                        # Skip step 3 for object-object contact
                                        input_step = 4  # Exit loop
                                else:
                                    print("Object name(s) cannot be empty. Please type name(s) or press ESC to cancel.")
                            elif input_step == 3:
                                if hand_label.lower().strip() in ['l', 'r']:
                                    input_step = 4  # Exit loop
                                else:
                                    print("Hand label must be 'l' or 'r'. Please try again.")
                        elif input_key == 27:  # Escape key
                            cancelled = True
                            print("Contact information input cancelled")
                        elif input_key == 8 or input_key == 127:  # Backspace or Delete
                            if input_step == 1 and contact_type:
                                contact_type = contact_type[:-1]
                            elif input_step == 2 and object_names:
                                object_names = object_names[:-1]
                            elif input_step == 3 and hand_label:
                                hand_label = hand_label[:-1]
                        elif input_key >= 32 and input_key <= 126:  # Printable ASCII characters
                            if input_step == 1:
                                contact_type += chr(input_key)
                            elif input_step == 2:
                                object_names += chr(input_key)
                            elif input_step == 3:
                                hand_label += chr(input_key)

                    if not cancelled:
                        # Parse object names (split by comma)
                        objects_list = [obj.strip() for obj in object_names.split(',') if obj.strip()]

                        # Save contact info
                        contact_dict = {
                            "start": start_time,
                            "end": end_time,
                            "type": "hand-object" if contact_type.lower().strip() == 'ho' else "object-object",
                            "objects": objects_list
                        }

                        # Add hand label for hand-object contact
                        if contact_type.lower().strip() == 'ho':
                            contact_dict["hand"] = "left" if hand_label.lower().strip() == 'l' else "right"

                        contact_list.append(contact_dict)

                        # Sort contact list by start time
                        contact_list.sort(key=lambda x: from_mmss_to_seconds(x["start"]))

                        # Print confirmation
                        if contact_dict["type"] == "hand-object":
                            print(f"Contact recorded: {start_time} - {end_time} ({contact_dict['type']}, objects: {objects_list}, hand: {contact_dict['hand']})")
                        else:
                            print(f"Contact recorded: {start_time} - {end_time} ({contact_dict['type']}, objects: {objects_list})")
                    else:
                        print(f"Contact annotation cancelled: {start_time} - {end_time}")

                    current_state = "waiting_for_s"

            # Video playback controls
            elif key == 32:  # Spacebar
                is_paused = not is_paused
                print(f"Video {'paused' if is_paused else 'resumed'}")
            elif key == ord('1'):
                speed_multiplier = 1.0
                print(f"Speed set to 100%")
            elif key == ord('2'):
                speed_multiplier = 0.5
                print(f"Speed set to 50%")
            elif key == ord('3'):
                speed_multiplier = 1.5
                print(f"Speed set to 150%")
            elif key == 81 or key == 2:  # Left arrow key (different systems)
                # Rewind 5 seconds
                current_frame_pos = cap.get(cv2.CAP_PROP_POS_FRAMES)
                rewind_frames = int(2 * fps)
                new_frame_pos = max(0, current_frame_pos - rewind_frames)
                cap.set(cv2.CAP_PROP_POS_FRAMES, new_frame_pos)
                new_time = new_frame_pos / fps
                print(f"Rewound 2 seconds to {int(new_time // 60):02d}:{int(new_time % 60):02d}")
            elif key == 83 or key == 3:  # Right arrow key (different systems)
                # Fast forward 5 seconds
                current_frame_pos = cap.get(cv2.CAP_PROP_POS_FRAMES)
                forward_frames = int(2 * fps)
                new_frame_pos = min(total_frames - 1, current_frame_pos + forward_frames)
                cap.set(cv2.CAP_PROP_POS_FRAMES, new_frame_pos)
                new_time = new_frame_pos / fps
                print(f"Fast forwarded 2 seconds to {int(new_time // 60):02d}:{int(new_time % 60):02d}")
            elif key == 127:  # Delete key
                # Delete the most recent contact annotation OR abort "waiting_for_e" state
                if current_state == "waiting_for_e":
                    # Abort the current "waiting_for_e" state
                    print(f"Aborting 'waiting_for_e' state. Contact start at {start_time} discarded.")
                    current_state = "waiting_for_s"
                    start_time = None
                elif contact_list:
                    # Ask user which annotation to remove
                    index_input = ""
                    input_mode = True
                    cancelled_delete = False

                    # Print current annotations for reference
                    print(f"\nCurrent contact annotations ({len(contact_list)} total):")
                    for i, contact in enumerate(contact_list, 1):
                        contact_info = f"{contact['type']}, objects: {contact['objects']}"
                        if contact['type'] == "hand-object":
                            contact_info += f", hand: {contact['hand']}"
                        print(f"{i}. {contact['start']} - {contact['end']} ({contact_info})")
                    print()

                    while input_mode:
                        # Resize frame for better visibility
                        delete_display_frame = frame.copy()
                        height, width = delete_display_frame.shape[:2]
                        target_width = 1280
                        scale_factor = target_width / width
                        new_height = int(height * scale_factor)
                        delete_display_frame = cv2.resize(delete_display_frame, (target_width, new_height))

                        # Display current frame with input prompt (adjusted font sizes)
                        cv2.putText(delete_display_frame, f"Time: {current_time_mmss}", (15, 40),
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                        cv2.putText(delete_display_frame, f"Delete annotation - Enter index (1-{len(contact_list)}): {index_input}", (15, 75),
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
                        cv2.putText(delete_display_frame, "ENTER without number: remove most recent", (15, 110),
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
                        cv2.putText(delete_display_frame, "ENTER with number: remove specific annotation", (15, 145),
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
                        cv2.putText(delete_display_frame, "ESC: cancel deletion", (15, 180),
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
                        cv2.imshow(f'Video: {video_path}', delete_display_frame)

                        delete_key = cv2.waitKey(0) & 0xFF

                        if delete_key == 13:  # Enter key
                            input_mode = False
                            if index_input.strip():
                                # User entered an index number
                                try:
                                    idx = int(index_input.strip())
                                    if 1 <= idx <= len(contact_list):
                                        removed_contact = contact_list.pop(idx - 1)  # Convert to 0-based index
                                        contact_info = f"{removed_contact['type']}, objects: {removed_contact['objects']}"
                                        if removed_contact['type'] == "hand-object":
                                            contact_info += f", hand: {removed_contact['hand']}"
                                        print(f"Contact {idx} removed: {removed_contact['start']} - {removed_contact['end']} ({contact_info})")
                                    else:
                                        print(f"Invalid index {idx}. Must be between 1 and {len(contact_list)}.")
                                except ValueError:
                                    print(f"Invalid input '{index_input}'. Must be a number.")
                            else:
                                # User pressed ENTER without entering number - remove most recent
                                removed_contact = contact_list.pop()
                                contact_info = f"{removed_contact['type']}, objects: {removed_contact['objects']}"
                                if removed_contact['type'] == "hand-object":
                                    contact_info += f", hand: {removed_contact['hand']}"
                                print(f"Most recent contact removed: {removed_contact['start']} - {removed_contact['end']} ({contact_info})")
                        elif delete_key == 27:  # Escape key
                            cancelled_delete = True
                            input_mode = False
                            print("Deletion cancelled")
                        elif delete_key == 8 or delete_key == 127:  # Backspace or Delete
                            if index_input:
                                index_input = index_input[:-1]
                        elif delete_key >= ord('0') and delete_key <= ord('9'):  # Only accept digits
                            index_input += chr(delete_key)
                else:
                    print("No manual annotation of contact existing, the contact list is empty")
            elif key == ord('p'):  # Print all contacts
                # Print all current contact annotations
                if contact_list:
                    print(f"\nCurrent contact annotations ({len(contact_list)} total):")
                    for i, contact in enumerate(contact_list, 1):
                        contact_info = f"{contact['type']}, objects: {contact['objects']}"
                        if contact['type'] == "hand-object":
                            contact_info += f", hand: {contact['hand']}"
                        print(f"{i}. {contact['start']} - {contact['end']} ({contact_info})")
                    print()
                else:
                    print("No contact annotations recorded yet.")

        cap.release()
        cv2.destroyAllWindows()

        # Check if we're in a valid state (should be waiting_for_s when video ends)
        if current_state == "waiting_for_e":
            print("Warning: Video ended while waiting for 'e' key. Last contact start will be discarded.")

        # Save contacts to JSON
        output_file = os.path.join(output_dir, f"{video_base_name}_contact_manual.json")

        # Check if file already exists and ask for user confirmation
        should_save = True
        if os.path.exists(output_file):
            print(f"\nWarning: File '{output_file}' already exists!")
            while True:
                overwrite = input("Do you want to overwrite the existing file? (y/n): ").lower().strip()
                if overwrite in ['y', 'yes']:
                    print("Overwriting existing file...")
                    should_save = True
                    break
                elif overwrite in ['n', 'no']:
                    print("Keeping existing file. Current annotations will be discarded.")
                    print(f"Skipping save for {video_base_name}")
                    should_save = False
                    break
                else:
                    print("Please enter 'y' for yes or 'n' for no.")

        if should_save:
            with open(output_file, 'w') as f:
                json.dump(contact_list, f, indent=4)
            print(f"Saved {len(contact_list)} contacts to {output_file}")
        else:
            print(f"Annotations for {video_base_name} were not saved (existing file preserved)")

        print(f"Finished processing {video_path}")

    print(f"\nCompleted processing all videos. Annotations saved to {output_dir}")


def contact_annotation_conversion(
    data_dir,
    video_fps,
    raw_dir="contact_annotation_raw",
    output_dir_name="manual_contact_annotation",
    strict=True,
    frame_range_repairs=None,
    excluded_labels=None,
    object_name_aliases=None,
    object_repairs=None,
    contact_metadata_repairs=None,
    added_annotations=None,
):
    """
    Convert external contact annotations (frame-based) into the manual contact
    annotation format (MM:SS, lower-cased, split object names).

    Args:
        data_dir: Root directory containing raw annotations and where outputs are saved.
        video_fps: FPS of the video used to convert frames to MM:SS.
        raw_dir: Subdirectory under data_dir with external annotations (JSON files).
        output_dir_name: Subdirectory under data_dir to save converted annotations.
    """
    def _frame_to_mmss(frame_idx, fps):
        return _seconds_to_mmss(frame_idx / fps)

    def _coerce_frame_index(value):
        if isinstance(value, bool):
            return None
        if isinstance(value, int):
            return value
        if isinstance(value, float) and value.is_integer():
            return int(value)
        if isinstance(value, str) and re.fullmatch(r"\d+", value.strip()):
            return int(value.strip())
        return None

    def _contains_chinese(text: str) -> bool:
        _CHINESE_RELATED = re.compile(r"[\u4e00-\u9fff\u3000-\u303f\uff00-\uffef]")
        return bool(_CHINESE_RELATED.search(text))

    def clean_objects_str(text: str) -> str:
        if not text:
            return text
        text = text.replace("-", " ")
        text = re.sub(r"[（(][^）)]*[）)]", "", text)
        text = re.sub(r"_\d+", "", text)
        text = re.sub(r"\s*,\s*", ", ", text)
        text = text.strip(" ,")
        return text

    def _translate_objects(text: str) -> str:
        """
        Translate object names (single or comma-separated) to English while preserving
        separators/order. Falls back to original text on failure.
        """
        # prompt = (
        #     "Translate the following object name string to English. The string may be a "
        #     "single name or a comma-separated list. Preserve commas and order exactly. "
        #     "Respond ONLY with a fenced JSON code block of the form:\n"
        #     "```json\n"
        #     "{{ \"translated\": \"...\" }}\n"
        #     "```\n"
        #     f"Text: {text}"
        # )
        prompt = """
        You are a precise translator for short object names.
        Translate the input object name string to most natural English. The string may be a
        single name or a comma-separated list. Preserve commas and order exactly.
        Respond ONLY with a fenced JSON code block of the form:
        ```json
        {{
            "translated": "..."
        }}
        ```

        Example 1:
        * Object name string for translation: "土豆片, cutting board"
        * Translated:
        ```json
        {{
            "translated": "potato slice, cutting board"
        }}
        ```

        Example 2:
        * Object name string for translation: "猕猴桃, 白花碗"
        * Translated:
        ```json
        {{
            "translated": "kiwi, patterned white bowl"
        }}
        ```

        Example 3:
        * Object name string for translation: "玻璃杯, 杯子, mug"
        * Translated:
        ```json
        {{
            "translated": "glass cup, cup, mug"
        }}
        ```

        # Input
        Object name string for translation: {text}
        """
        retry_times = 10
        for attempt in range(retry_times):
            try:
                responses = get_chat_completions(
                    [
                        {"role": "system", "content": "You are a precise translator for short object names."},
                        {"role": "user", "content": prompt.format(text=text)},
                    ],
                    # temperature=0.0,
                )
                if responses and isinstance(responses, list):
                    response_text = responses[0]
                    try:
                        parsed = parse_json(response_text)
                        translated = parsed.get("translated", text)
                    except Exception:
                        translated = response_text.strip()
                    # Remove wrapping quotes if present
                    if isinstance(translated, str) and translated.startswith(("\"", "'")) and translated.endswith(("\"", "'")):
                        translated = translated[1:-1]
                    # If still Chinese, try again
                    if _contains_chinese(translated):
                        print(f"⚠️  Translation attempt {attempt + 1} still contains Chinese, retrying...")
                        continue
                    print(f"traslated from {text} to {translated}")
                    print("-" * 20)
                    return translated
            except Exception as e:
                print(f"⚠️  Translation attempt {attempt + 1} failed for text '{text}': {e}")
                continue
        # After retries, give up explicitly if still unresolved
        raise RuntimeError(f"Translation failed after {retry_times} attempts; text may still contain Chinese: {text}")

    raw_dir_path = os.path.join(data_dir, raw_dir)
    output_dir = os.path.join(data_dir, output_dir_name)
    os.makedirs(output_dir, exist_ok=True)

    if not os.path.isdir(raw_dir_path):
        print(f"Raw annotation directory does not exist: {raw_dir_path}")
        return

    raw_files = sorted(f for f in os.listdir(raw_dir_path) if f.endswith(".json"))
    if not raw_files:
        print(f"No raw annotation JSON files found in {raw_dir_path}")
        return

    print(f"\nStarting contact annotation conversion from {raw_dir_path}")
    print(f"Found {len(raw_files)} raw annotation files")

    frame_range_repairs = frame_range_repairs or {}
    excluded_labels = excluded_labels or {}
    object_name_aliases = {
        str(source).strip().lower(): str(target).strip().lower()
        for source, target in (object_name_aliases or {}).items()
    }
    object_repairs = object_repairs or {}
    contact_metadata_repairs = contact_metadata_repairs or {}
    added_annotations = added_annotations or []
    pending_outputs = []
    applied_repairs = []
    applied_exclusions = []
    applied_object_repairs = []
    applied_contact_metadata_repairs = []
    applied_added_annotations = []
    total_converted_contacts = 0

    for raw_file in raw_files:
        raw_path = os.path.join(raw_dir_path, raw_file)
        try:
            with open(raw_path, "r") as f:
                raw_data = json.load(f)
        except Exception as e:
            if strict:
                raise RuntimeError(f"Failed to read {raw_path}: {e}") from e
            print(f"⚠️  Failed to read {raw_path}: {e}")
            continue

        labels = raw_data.get("labels", [])
        converted_contacts = []
        skipped_records = []

        def _record_skip(label_idx, reason, data_block, extra=None):
            attributes = data_block.get("attributes", {})
            record = {
                "label_idx": label_idx,
                "reason": reason,
                "frameRange": data_block.get("frameRange", []),
                "contact_label": attributes.get("contact", attributes.get("label", "")),
                "textNode": data_block.get("textNode", []),
            }
            if extra:
                record.update(extra)
            skipped_records.append(record)

        all_objects_list = []

        for label_idx, label_entry in enumerate(labels):
            data_block = label_entry.get("data", {})
            exclusion_key = (raw_file, label_idx)
            if exclusion_key in excluded_labels:
                applied_exclusions.append(
                    {
                        "raw_file": raw_file,
                        "label_index": label_idx,
                        "reason": str(excluded_labels[exclusion_key]),
                        "contact_label": data_block.get("attributes", {}).get(
                            "contact", ""
                        ),
                        "frame_range": data_block.get("frameRange", []),
                        "text_node": data_block.get("textNode", []),
                    }
                )
                continue
            # label_str = str(data_block.get("attributes", {}).get("label", "")).lower()
            label_str = str(data_block.get("attributes", {}).get("contact", "")).lower()
            frame_range = data_block.get("frameRange", [])
            text_nodes = data_block.get("textNode", [])

            if len(frame_range) < 2:
                _record_skip(label_idx, "missing_or_incomplete_frame_range", data_block)
                continue

            # Build objects string/list (needed even when label is missing for heuristic)
            objects_str = ",".join([t for t in text_nodes if t]).strip()
            objects_str = clean_objects_str(objects_str)
            if objects_str and _contains_chinese(objects_str):
                objects_str = _translate_objects(objects_str)
            objects_list = [obj.strip().lower() for obj in objects_str.split(",") if obj.strip()]
            objects_list = [
                object_name_aliases.get(object_name, object_name)
                for object_name in objects_list
            ]
            object_repair_key = (raw_file, label_idx)
            if object_repair_key in object_repairs:
                repaired_objects = object_repairs[object_repair_key]
                if not isinstance(repaired_objects, (list, tuple)) or not all(
                    isinstance(obj, str) and obj.strip() for obj in repaired_objects
                ):
                    raise ValueError(
                        f"Invalid configured object repair for {object_repair_key}: "
                        f"{repaired_objects!r}"
                    )
                applied_object_repairs.append(
                    {
                        "raw_file": raw_file,
                        "label_index": label_idx,
                        "original_objects": objects_list,
                        "repaired_objects": [
                            str(obj).strip().lower() for obj in repaired_objects
                        ],
                    }
                )
                objects_list = [
                    str(obj).strip().lower() for obj in repaired_objects
                ]
            if not objects_list:
                _record_skip(
                    label_idx,
                    "no_valid_objects_after_cleaning",
                    data_block,
                    {"cleaned_objects_str": objects_str},
                )
                continue

            contact_type = None
            hand = None
            if label_str:
                if "object-object" in label_str:
                    contact_type = "object-object"
                elif "hand-object" in label_str or "hand object" in label_str:
                    contact_type = "hand-object"
                    if "left" in label_str:
                        hand = "left"
                    elif "right" in label_str:
                        hand = "right"
                    else:
                        _record_skip(
                            label_idx,
                            "hand_object_contact_missing_left_or_right_hand",
                            data_block,
                            {"objects": objects_list},
                        )
                        continue
            # Heuristic: missing label but multiple objects → object-object
            if contact_type is None and len(objects_list) >= 2:
                contact_type = "object-object"

            if contact_type is None:
                _record_skip(
                    label_idx,
                    "unable_to_infer_contact_type",
                    data_block,
                    {"objects": objects_list},
                )
                continue

            metadata_repair_key = (raw_file, label_idx)
            if metadata_repair_key in contact_metadata_repairs:
                repaired_metadata = contact_metadata_repairs[metadata_repair_key]
                if not isinstance(repaired_metadata, dict):
                    raise ValueError(
                        f"Invalid configured contact-metadata repair for "
                        f"{metadata_repair_key}: {repaired_metadata!r}"
                    )
                repaired_type = repaired_metadata.get("type", contact_type)
                repaired_hand = repaired_metadata.get("hand", hand)
                if repaired_type not in {"hand-object", "object-object"}:
                    raise ValueError(
                        f"Invalid repaired contact type for {metadata_repair_key}: "
                        f"{repaired_type!r}"
                    )
                if repaired_type == "hand-object":
                    if repaired_hand not in {"left", "right"}:
                        raise ValueError(
                            f"Hand-object metadata repair {metadata_repair_key} "
                            "must specify hand='left' or hand='right'"
                        )
                else:
                    repaired_hand = None
                applied_contact_metadata_repairs.append(
                    {
                        "raw_file": raw_file,
                        "label_index": label_idx,
                        "original_type": contact_type,
                        "original_hand": hand,
                        "repaired_type": repaired_type,
                        "repaired_hand": repaired_hand,
                        "reason": str(repaired_metadata.get("reason", "")).strip(),
                    }
                )
                contact_type = repaired_type
                hand = repaired_hand

            original_frame_range = list(frame_range[:2])
            start_frame = _coerce_frame_index(frame_range[0])
            end_frame = _coerce_frame_index(frame_range[1])
            repair_key = (raw_file, label_idx)
            if repair_key in frame_range_repairs:
                repaired_range = frame_range_repairs[repair_key]
                if (
                    not isinstance(repaired_range, (list, tuple))
                    or len(repaired_range) != 2
                ):
                    raise ValueError(
                        f"Invalid configured frame-range repair for {repair_key}: "
                        f"{repaired_range!r}"
                    )
                start_frame = _coerce_frame_index(repaired_range[0])
                end_frame = _coerce_frame_index(repaired_range[1])
                applied_repairs.append(
                    {
                        "raw_file": raw_file,
                        "label_index": label_idx,
                        "contact_label": label_str,
                        "objects": objects_list,
                        "original_frame_range": original_frame_range,
                        "repaired_frame_range": [start_frame, end_frame],
                    }
                )
            if (
                start_frame is None
                or end_frame is None
                or start_frame < 0
                or end_frame <= start_frame
            ):
                _record_skip(
                    label_idx,
                    "invalid_frame_range",
                    data_block,
                    {"objects": objects_list},
                )
                continue
            start_mmss = _frame_to_mmss(start_frame, video_fps)
            end_mmss = _frame_to_mmss(end_frame, video_fps)

            # # normalize action names
            # all_objects_list.extend(objects_list)
            # objects_list_normalized = []
            # for object in objects_list:
            #     if "boil" not in data_dir:
            #         objects_list_normalized.append(object)
            #         continue
            #     else:
            #         if "mat" in object:
            #             objects_list_normalized.append("countertop")

            #         # normalize for lid
            #         elif "lid" in object:
            #             if any("kettle" in obj.lower() for obj in all_objects_list):
            #                 objects_list_normalized.append("kettle lid")
            #             elif any("pot" in obj.lower() for obj in all_objects_list) or any("pan" in obj.lower() for obj in all_objects_list) or any("skillet" in obj.lower() for obj in all_objects_list):
            #                 objects_list_normalized.append("pot lid")
            #             else:
            #                 objects_list_normalized.append("lid")
            #         elif "cap" in object and any("bottle" in obj.lower() for obj in all_objects_list):
            #             objects_list_normalized.append("water bottle cap")

            #         # normalize for water bottle
            #         elif "bottle" in object:
            #             objects_list_normalized.append("water bottle")

            #         # normalize for faucet
            #         elif "water" in object and "switch" in object:
            #             objects_list_normalized.append("faucet handle")
            #         elif "tap" in object:
            #             objects_list_normalized.append("faucet handle")

            #         # normalize for pot (e.g., pan, skillet)
            #         elif "pan" in object and "handle" in object:
            #             objects_list_normalized.append("pot handle")
            #         elif "pan" in object and "handle" not in object:
            #             objects_list_normalized.append("pot")
            #         elif "skillet" in object and "handle" in object:
            #             objects_list_normalized.append("pot handle")
            #         elif "skillet" in object and "handle" not in object:
            #             objects_list_normalized.append("pot")
            #         elif "pot" in object and "handle" in object:
            #             objects_list_normalized.append("pot handle")
            #         elif "pot" in object and "handle" not in object:
            #             objects_list_normalized.append("pot")

            #         # normalize for mug (e.g., cup)
            #         elif "cup" in object and "handle" in object:
            #             objects_list_normalized.append("mug handle")
            #         elif "cup" in object and "handle" not in object:
            #             objects_list_normalized.append("mug")
            #         elif "mug" in object and "handle" in object:
            #             objects_list_normalized.append("mug handle")
            #         elif "mug" in object and "handle" not in object:
            #             objects_list_normalized.append("mug")

            #         # normalize for mug drying rack

            #         # normalize for microwave
            #         elif "microwave" in object and "switch" in object:
            #             objects_list_normalized.append("microwave door open button")
            #         elif "microwave" in object and "key" in object:
            #             objects_list_normalized.append("microwave control panel")
            #         elif "microwave" in object and "start" in object:
            #             objects_list_normalized.append("microwave control panel")

            #         # normalize for other objects
            #         elif "induction" in object:
            #             objects_list_normalized.append("induction cooker")
            #         elif "bowl" in object or "box" in object:
            #             objects_list_normalized.append("bowl")
            #         elif "top" in object or "desk" in object or "table" in object or "counter" in object:
            #             objects_list_normalized.append("countertop")
            #         elif "stove" in object:
            #             assert "induction" not in object and "cooker" not in object, "induction cooker should be normalized in advance"
            #             objects_list_normalized.append("countertop")
            #         elif "kettle" in object:
            #             if "base" in object or "charg" in object or "socket" in object or "plug" in object:
            #                 objects_list_normalized.append("kettle base")
            #             elif "body" in object:
            #                 objects_list_normalized.append("kettle")
            #             elif "handle" in object or "spout" in object:
            #                 objects_list_normalized.append("kettle handle")
            #             elif "switch" in object:
            #                 objects_list_normalized.append("kettle power switch")
            #             else:
            #                 objects_list_normalized.append("kettle")
            #         elif "charg" in object and any("kettle" in obj.lower() for obj in all_objects_list):
            #             objects_list_normalized.append("kettle base")
            #         elif "socket" in object:
            #             assert "kettle" not in object, "kettle socket should be normalized in advance"
            #             objects_list_normalized.append("wall outlet")
            #         else:
            #             objects_list_normalized.append(object)
            #             print(f"warning: {object} not normalized")
            # if contact_type == "object-object":
            #     assert len(objects_list_normalized) == 2, f"{raw_path}:object-object contact should have exactly two objects, original {objects_list} -> normalized {objects_list_normalized}"
            #     if objects_list_normalized[0] == objects_list_normalized[1]:
            #         continue
            contact = {
                "start": start_mmss,
                "end": end_mmss,
                "type": contact_type,
                "objects": objects_list
            }
            if contact_type == "hand-object":
                contact["hand"] = hand

            converted_contacts.append((start_frame / video_fps, contact))

        for addition_index, addition in enumerate(added_annotations):
            if not isinstance(addition, dict):
                raise ValueError(
                    f"Added annotation {addition_index} must be a dictionary"
                )
            if addition.get("raw_file") != raw_file:
                continue
            contact_type = addition.get("type")
            hand = addition.get("hand")
            objects_list = addition.get("objects")
            frame_range = addition.get("frame_range")
            reason = str(addition.get("reason", "")).strip()
            if contact_type not in {"hand-object", "object-object"}:
                raise ValueError(
                    f"Added annotation {addition_index} has invalid type: "
                    f"{contact_type!r}"
                )
            if contact_type == "hand-object" and hand not in {"left", "right"}:
                raise ValueError(
                    f"Added hand-object annotation {addition_index} must specify "
                    "hand='left' or hand='right'"
                )
            if contact_type == "object-object":
                hand = None
            if (
                not isinstance(objects_list, (list, tuple))
                or not all(isinstance(obj, str) and obj.strip() for obj in objects_list)
            ):
                raise ValueError(
                    f"Added annotation {addition_index} has invalid objects: "
                    f"{objects_list!r}"
                )
            objects_list = [
                object_name_aliases.get(obj.strip().lower(), obj.strip().lower())
                for obj in objects_list
            ]
            if contact_type == "hand-object" and len(objects_list) != 1:
                raise ValueError(
                    f"Added hand-object annotation {addition_index} must contain "
                    "exactly one object"
                )
            if (
                contact_type == "object-object"
                and (len(objects_list) != 2 or objects_list[0] == objects_list[1])
            ):
                raise ValueError(
                    f"Added object-object annotation {addition_index} must contain "
                    "exactly two distinct objects"
                )
            if not isinstance(frame_range, (list, tuple)) or len(frame_range) != 2:
                raise ValueError(
                    f"Added annotation {addition_index} has invalid frame_range: "
                    f"{frame_range!r}"
                )
            start_frame = _coerce_frame_index(frame_range[0])
            end_frame = _coerce_frame_index(frame_range[1])
            if (
                start_frame is None
                or end_frame is None
                or start_frame < 0
                or end_frame <= start_frame
            ):
                raise ValueError(
                    f"Added annotation {addition_index} has invalid frame_range: "
                    f"{frame_range!r}"
                )
            if not reason:
                raise ValueError(
                    f"Added annotation {addition_index} must include an audit reason"
                )
            contact = {
                "start": _frame_to_mmss(start_frame, video_fps),
                "end": _frame_to_mmss(end_frame, video_fps),
                "type": contact_type,
                "objects": objects_list,
            }
            if contact_type == "hand-object":
                contact["hand"] = hand
            converted_contacts.append((start_frame / video_fps, contact))
            applied_added_annotations.append(
                {
                    "addition_index": addition_index,
                    "raw_file": raw_file,
                    "type": contact_type,
                    "hand": hand,
                    "objects": objects_list,
                    "frame_range": [start_frame, end_frame],
                    "reason": reason,
                }
            )

        # Sort by start time
        converted_contacts.sort(key=lambda x: x[0])
        converted_contacts = [c[1] for c in converted_contacts]

        # Derive output filename
        if "_fps_" in raw_file:
            base_name = raw_file.split("_fps_")[0]
        else:
            base_name = raw_file.rsplit(".json", 1)[0]
        skipped = len(skipped_records)
        if skipped_records:
            print(f"\n⚠️  Skipped {skipped} labels in {raw_file}:")
            reason_counts = {}
            for record in skipped_records:
                reason_counts[record["reason"]] = reason_counts.get(record["reason"], 0) + 1
            for reason, count in reason_counts.items():
                print(f"  - {reason}: {count}")
            print("  Details:")
            for record in skipped_records:
                frame_range = record["frameRange"]
                if len(frame_range) >= 2:
                    report_start = _coerce_frame_index(frame_range[0])
                    report_end = _coerce_frame_index(frame_range[1])
                    if report_start is not None and report_end is not None:
                        location = (
                            f"frames {frame_range[0]}-{frame_range[1]} "
                            f"({_frame_to_mmss(report_start, video_fps)}-"
                            f"{_frame_to_mmss(report_end, video_fps)})"
                        )
                    else:
                        location = f"frameRange={frame_range!r}"
                else:
                    location = f"frameRange={frame_range}"
                print(
                    f"    label_idx={record['label_idx']} | {location} | "
                    f"reason={record['reason']} | contact_label={record['contact_label']!r} | "
                    f"textNode={record['textNode']!r}"
                )
                if "cleaned_objects_str" in record:
                    print(f"      cleaned_objects_str={record['cleaned_objects_str']!r}")
                if "objects" in record:
                    print(f"      objects={record['objects']!r}")

        if strict and skipped_records:
            raise RuntimeError(
                f"Strict contact annotation conversion rejected {raw_file}: "
                f"{len(skipped_records)} label(s) could not be converted"
            )

        output_path = os.path.join(output_dir, f"{base_name}_contact_manual.json")
        pending_outputs.append((output_path, converted_contacts))
        total_converted_contacts += len(converted_contacts)

        print(f"✅ Converted {raw_file} -> {output_path} | saved {len(converted_contacts)} contacts, skipped {skipped}")

    unused_repairs = sorted(
        set(frame_range_repairs)
        - {(repair["raw_file"], repair["label_index"]) for repair in applied_repairs}
    )
    if strict and unused_repairs:
        raise RuntimeError(
            f"Configured frame-range repairs were not applied: {unused_repairs}"
        )
    unused_exclusions = sorted(
        set(excluded_labels)
        - {
            (exclusion["raw_file"], exclusion["label_index"])
            for exclusion in applied_exclusions
        }
    )
    if strict and unused_exclusions:
        raise RuntimeError(
            f"Configured annotation exclusions were not applied: {unused_exclusions}"
        )
    unused_object_repairs = sorted(
        set(object_repairs)
        - {
            (repair["raw_file"], repair["label_index"])
            for repair in applied_object_repairs
        }
    )
    if strict and unused_object_repairs:
        raise RuntimeError(
            f"Configured object repairs were not applied: {unused_object_repairs}"
        )
    unused_contact_metadata_repairs = sorted(
        set(contact_metadata_repairs)
        - {
            (repair["raw_file"], repair["label_index"])
            for repair in applied_contact_metadata_repairs
        }
    )
    if strict and unused_contact_metadata_repairs:
        raise RuntimeError(
            "Configured contact-metadata repairs were not applied: "
            f"{unused_contact_metadata_repairs}"
        )
    unused_added_annotations = sorted(
        set(range(len(added_annotations)))
        - {
            addition["addition_index"]
            for addition in applied_added_annotations
        }
    )
    if strict and unused_added_annotations:
        raise RuntimeError(
            "Configured added annotations were not applied: "
            f"{unused_added_annotations}"
        )

    manifest_path = os.path.join(
        output_dir, "contact_annotation_conversion_manifest.json"
    )
    manifest = {
        "schema_version": 2,
        "source_directory": raw_dir,
        "video_fps": video_fps,
        "raw_file_count": len(raw_files),
        "converted_contact_count": total_converted_contacts,
        "strict": strict,
        "object_name_aliases": object_name_aliases,
        "applied_frame_range_repairs": applied_repairs,
        "applied_label_exclusions": applied_exclusions,
        "applied_object_repairs": applied_object_repairs,
        "applied_contact_metadata_repairs": applied_contact_metadata_repairs,
        "applied_added_annotations": applied_added_annotations,
    }
    _write_json_bundle_atomically(
        pending_outputs + [(manifest_path, manifest)],
        manifest_path,
    )
    print(
        f"Contact annotation conversion committed {len(pending_outputs)} files "
        f"with {len(applied_repairs)} audited repairs and "
        f"{len(applied_exclusions)} audited exclusions and "
        f"{len(applied_object_repairs)} audited object repairs and "
        f"{len(applied_contact_metadata_repairs)} audited metadata repairs and "
        f"{len(applied_added_annotations)} audited additions"
    )


def audit_preprocessed_domain(
    data_dir,
    new_fps=20,
    downsample_fps=3,
    crf=20,
    raw_annotation_dir="contact_annotation_raw",
    manual_annotation_dir="manual_contact_annotation",
    expected_video_count=None,
):
    """Fail closed unless every source video has complete, aligned preprocessing outputs."""

    source_stems = sorted(
        os.path.splitext(filename)[0]
        for filename in os.listdir(data_dir)
        if filename.endswith((".MOV", ".mov"))
    )
    if expected_video_count is not None and len(source_stems) != expected_video_count:
        raise RuntimeError(
            f"Expected {expected_video_count} source videos, found {len(source_stems)}"
        )

    raw_dir_path = os.path.join(data_dir, raw_annotation_dir)
    manual_dir_path = os.path.join(data_dir, manual_annotation_dir)
    conversion_manifest_path = os.path.join(
        manual_dir_path, "contact_annotation_conversion_manifest.json"
    )
    try:
        with open(conversion_manifest_path) as file:
            conversion_manifest = json.load(file)
    except Exception as exc:
        raise RuntimeError(
            f"Contact annotation conversion manifest is missing or invalid: {exc}"
        ) from exc
    manifest_repairs = {
        (repair["raw_file"], repair["label_index"]): tuple(
            repair["repaired_frame_range"]
        )
        for repair in conversion_manifest.get("applied_frame_range_repairs", [])
    }
    manifest_exclusions = {
        (exclusion["raw_file"], exclusion["label_index"])
        for exclusion in conversion_manifest.get("applied_label_exclusions", [])
    }
    manifest_metadata_repairs = {
        (repair["raw_file"], repair["label_index"]): repair
        for repair in conversion_manifest.get(
            "applied_contact_metadata_repairs", []
        )
    }
    manifest_additions_by_raw_file = {}
    for addition in conversion_manifest.get("applied_added_annotations", []):
        manifest_additions_by_raw_file.setdefault(
            addition["raw_file"], []
        ).append(addition)
    if conversion_manifest.get("video_fps") != new_fps:
        raise RuntimeError("Contact annotation conversion manifest FPS is stale")
    raw_stems = sorted(
        os.path.splitext(filename)[0]
        for filename in os.listdir(raw_dir_path)
        if filename.endswith(".json")
    )
    manual_suffix = "_contact_manual.json"
    manual_stems = sorted(
        filename[: -len(manual_suffix)]
        for filename in os.listdir(manual_dir_path)
        if filename.endswith(manual_suffix)
    )
    errors = []
    if raw_stems != source_stems:
        errors.append("Raw annotation stems do not exactly match source-video stems")
    if manual_stems != source_stems:
        errors.append("Converted annotation stems do not exactly match source-video stems")

    total_source_frames = 0
    total_annotations = 0
    hdr_source_count = 0
    color_managed_frame_sets = 0
    for stem in source_stems:
        source_candidates = [
            os.path.join(data_dir, f"{stem}.MOV"),
            os.path.join(data_dir, f"{stem}.mov"),
        ]
        source_path = next(
            (path for path in source_candidates if os.path.exists(path)), None
        )
        cap = cv2.VideoCapture(source_path or "")
        try:
            if not cap.isOpened():
                errors.append(f"[{stem}] source video is unreadable")
                continue
            source_frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            source_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            source_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        finally:
            cap.release()
        if source_frame_count <= 0:
            errors.append(f"[{stem}] source video contains no frames")
            continue
        total_source_frames += source_frame_count
        try:
            source_color_metadata = _probe_video_color_metadata(source_path)
        except RuntimeError as exc:
            errors.append(f"[{stem}] source color metadata probe failed: {exc}")
            source_color_metadata = {}
        source_is_hdr = _video_is_hdr(source_color_metadata)
        if source_is_hdr:
            hdr_source_count += 1

        processed_dir = os.path.join(data_dir, f"{stem}_processed")
        frame_files = []
        if os.path.isdir(processed_dir):
            frame_files = sorted(
                filename
                for filename in os.listdir(processed_dir)
                if re.fullmatch(r"frame_\d{6}\.jpg", filename)
            )
        if (
            len(frame_files) != source_frame_count
            or not frame_files
            or frame_files[0] != "frame_000000.jpg"
            or frame_files[-1] != f"frame_{source_frame_count - 1:06d}.jpg"
        ):
            errors.append(
                f"[{stem}] extracted frames are incomplete: "
                f"found {len(frame_files)}, expected {source_frame_count}"
            )
        extraction_metadata_path = os.path.join(
            processed_dir, "extraction_metadata.json"
        )
        try:
            with open(extraction_metadata_path) as file:
                extraction_metadata = json.load(file)
        except Exception as exc:
            errors.append(
                f"[{stem}] extraction metadata is missing or invalid: {exc}"
            )
            extraction_metadata = {}
        expected_backend = "ffmpeg_hdr_to_sdr" if source_is_hdr else "opencv"
        if extraction_metadata:
            metadata_checks = {
                "source_video": os.path.basename(source_path),
                "source_color": source_color_metadata,
                "source_is_hdr": source_is_hdr,
                "output_dynamic_range": "sdr",
                "output_color_space": "srgb",
                "extraction_backend": expected_backend,
                "color_mode": "auto",
                "frame_count": source_frame_count,
            }
            stale_fields = [
                field
                for field, expected_value in metadata_checks.items()
                if extraction_metadata.get(field) != expected_value
            ]
            if stale_fields:
                errors.append(
                    f"[{stem}] extraction metadata is stale for fields: "
                    f"{stale_fields}"
                )
            elif source_is_hdr and not extraction_metadata.get("ffmpeg_filter"):
                errors.append(f"[{stem}] HDR extraction has no recorded tone-map filter")
            else:
                color_managed_frame_sets += 1

        reference_first_frame = None
        if frame_files:
            reference_first_frame = cv2.imread(
                os.path.join(processed_dir, frame_files[0])
            )
            if reference_first_frame is None:
                errors.append(f"[{stem}] first extracted frame is unreadable")

        expected_duration = source_frame_count / new_fps
        video_specs = (
            (
                "generated",
                os.path.join(data_dir, f"{stem}_fps_{new_fps}.mp4"),
                float(new_fps),
                True,
            ),
            (
                "compressed",
                os.path.join(
                    data_dir, f"{stem}_fps_{new_fps}_compressed_crf_{crf}.mp4"
                ),
                float(new_fps),
                True,
            ),
            (
                "downsampled",
                os.path.join(
                    data_dir,
                    f"{stem}_fps_{new_fps}_downsp_{downsample_fps}_compressed_crf_{crf}.mp4",
                ),
                float(downsample_fps),
                False,
            ),
        )
        for label, video_path, expected_fps_value, preserve_frames in video_specs:
            cap = cv2.VideoCapture(video_path)
            try:
                if not cap.isOpened():
                    errors.append(f"[{stem}] {label} video is missing or unreadable")
                    continue
                actual_fps = float(cap.get(cv2.CAP_PROP_FPS))
                actual_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                actual_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                actual_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                first_frame_ok, decoded_first_frame = cap.read()
            finally:
                cap.release()
            try:
                video_color_metadata = _probe_video_color_metadata(video_path)
            except RuntimeError as exc:
                errors.append(f"[{stem}] {label} color metadata probe failed: {exc}")
                video_color_metadata = {}
            expected_video_color = {
                "color_primaries": "bt709",
                "color_space": "bt709",
                "color_transfer": "bt709",
                "color_range": "tv",
            }
            color_mismatches = [
                field
                for field, expected_value in expected_video_color.items()
                if video_color_metadata.get(field) != expected_value
            ]
            if color_mismatches:
                errors.append(
                    f"[{stem}] {label} video lacks explicit SDR BT.709 metadata: "
                    f"{color_mismatches}"
                )
            if abs(actual_fps - expected_fps_value) > 0.05:
                errors.append(
                    f"[{stem}] {label} FPS is {actual_fps}, expected {expected_fps_value}"
                )
            if (actual_width, actual_height) != (source_width, source_height):
                errors.append(f"[{stem}] {label} video dimensions changed")
            if preserve_frames and actual_frames != source_frame_count:
                errors.append(
                    f"[{stem}] {label} frame count is {actual_frames}, "
                    f"expected {source_frame_count}"
                )
            if preserve_frames and reference_first_frame is not None:
                if (
                    not first_frame_ok
                    or decoded_first_frame is None
                    or decoded_first_frame.shape != reference_first_frame.shape
                ):
                    errors.append(
                        f"[{stem}] {label} first frame cannot be compared with extraction"
                    )
                else:
                    first_frame_mae = float(
                        np.abs(
                            decoded_first_frame.astype(np.float32)
                            - reference_first_frame.astype(np.float32)
                        ).mean()
                    )
                    if first_frame_mae > 12.0:
                        errors.append(
                            f"[{stem}] {label} first-frame color/pixel drift is too large: "
                            f"MAE={first_frame_mae:.3f}"
                        )
            actual_duration = actual_frames / actual_fps if actual_fps else 0
            if abs(actual_duration - expected_duration) > max(0.4, 1 / expected_fps_value):
                errors.append(
                    f"[{stem}] {label} duration is {actual_duration:.3f}s, "
                    f"expected {expected_duration:.3f}s"
                )

        raw_path = os.path.join(raw_dir_path, f"{stem}.json")
        manual_path = os.path.join(manual_dir_path, f"{stem}{manual_suffix}")
        try:
            with open(raw_path) as file:
                raw_annotations = json.load(file).get("labels", [])
            with open(manual_path) as file:
                manual_annotations = json.load(file)
        except Exception as exc:
            errors.append(f"[{stem}] annotation read failure: {exc}")
            continue
        total_annotations += len(manual_annotations)
        expected_converted_count = len(raw_annotations) - sum(
            (f"{stem}.json", raw_index) in manifest_exclusions
            for raw_index in range(len(raw_annotations))
        ) + len(manifest_additions_by_raw_file.get(f"{stem}.json", []))
        if len(manual_annotations) != expected_converted_count:
            errors.append(
                f"[{stem}] converted {len(manual_annotations)} of "
                f"{expected_converted_count} non-excluded raw annotations"
            )

        expected_temporal_records = []
        for raw_index, raw_label in enumerate(raw_annotations):
            if (f"{stem}.json", raw_index) in manifest_exclusions:
                continue
            data = raw_label.get("data", {})
            frame_range = data.get("frameRange", [])
            contact_label = str(
                data.get("attributes", {}).get("contact", "")
            ).lower()
            if len(frame_range) < 2:
                continue
            def _audit_frame_index(value):
                if isinstance(value, bool):
                    return None
                if isinstance(value, int):
                    return value
                if isinstance(value, float) and value.is_integer():
                    return int(value)
                if isinstance(value, str) and re.fullmatch(r"\d+", value.strip()):
                    return int(value.strip())
                return None

            raw_start = _audit_frame_index(frame_range[0])
            raw_end = _audit_frame_index(frame_range[1])
            repair_key = (f"{stem}.json", raw_index)
            repaired_range = manifest_repairs.get(repair_key)
            if repaired_range is not None:
                raw_start, raw_end = repaired_range
            elif (
                raw_start is None
                or raw_end is None
                or raw_start < 0
                or raw_end <= raw_start
            ):
                errors.append(
                    f"[{stem}] raw annotation {raw_index} is invalid and has no audited repair"
                )
                continue
            expected_type = (
                "object-object" if "object-object" in contact_label else "hand-object"
            )
            expected_hand = (
                "left"
                if "left" in contact_label
                else "right"
                if "right" in contact_label
                else None
            )
            metadata_repair = manifest_metadata_repairs.get(repair_key)
            if metadata_repair is not None:
                expected_type = metadata_repair["repaired_type"]
                expected_hand = metadata_repair.get("repaired_hand")
            expected_temporal_records.append(
                (
                    _seconds_to_mmss(raw_start / new_fps),
                    _seconds_to_mmss(raw_end / new_fps),
                    expected_type,
                    expected_hand,
                )
            )
        for addition in manifest_additions_by_raw_file.get(f"{stem}.json", []):
            start_frame, end_frame = addition["frame_range"]
            expected_temporal_records.append(
                (
                    _seconds_to_mmss(start_frame / new_fps),
                    _seconds_to_mmss(end_frame / new_fps),
                    addition["type"],
                    addition.get("hand"),
                )
            )
        expected_temporal_records.sort(key=lambda record: _parse_mmss(record[0], "start"))
        actual_temporal_records = []
        previous_start = None
        for index, annotation in enumerate(manual_annotations):
            try:
                start = _parse_mmss(annotation.get("start"), f"{stem}[{index}].start")
                end = _parse_mmss(annotation.get("end"), f"{stem}[{index}].end")
            except ValueError as exc:
                errors.append(str(exc))
                continue
            if end <= start:
                errors.append(f"[{stem}] annotation {index} has non-positive duration")
            if previous_start is not None and start < previous_start:
                errors.append(f"[{stem}] converted annotations are not time-sorted")
            previous_start = start
            contact_type = annotation.get("type")
            objects = annotation.get("objects")
            hand = annotation.get("hand")
            if contact_type not in {"hand-object", "object-object"}:
                errors.append(f"[{stem}] annotation {index} has invalid type")
            if not isinstance(objects, list) or not objects or not all(
                isinstance(obj, str) and obj.strip() for obj in objects
            ):
                errors.append(f"[{stem}] annotation {index} has invalid objects")
            if contact_type == "hand-object" and hand not in {"left", "right"}:
                errors.append(f"[{stem}] annotation {index} has invalid hand")
            if contact_type == "object-object" and "hand" in annotation:
                errors.append(f"[{stem}] object-object annotation {index} has a hand")
            actual_temporal_records.append(
                (annotation.get("start"), annotation.get("end"), contact_type, hand)
            )
        if actual_temporal_records != expected_temporal_records:
            errors.append(f"[{stem}] converted annotation timing/type/hand differs from raw data")
        if manual_annotations:
            annotation_end = max(
                _parse_mmss(annotation["end"], "annotation.end")
                for annotation in manual_annotations
            )
            if annotation_end > expected_duration + 0.001:
                errors.append(f"[{stem}] annotation extends beyond generated video")

    if errors:
        raise RuntimeError(
            "Preprocessed-domain audit failed:\n- " + "\n- ".join(errors[:100])
        )
    report = {
        "videos": len(source_stems),
        "source_frames": total_source_frames,
        "manual_annotations": total_annotations,
        "hdr_sources": hdr_source_count,
        "color_managed_frame_sets": color_managed_frame_sets,
        "new_fps": new_fps,
        "downsample_fps": downsample_fps,
        "crf": crf,
    }
    print(f"Preprocessed-domain audit passed: {json.dumps(report, sort_keys=True)}")
    return report


def run_general_purpose_typed_bimanual_pipeline(
    *,
    data_dir,
    pipeline_stage="all",
    manual_contact_version_name="manual_contact_annotation",
    raw_contact_version_name=None,
    segmentation_output_name="temporal_segmentation_general_purpose_typed_bimanual_v1",
    operator_version_name="operators_general_purpose_typed_bimanual_v1",
    domain_examples_path=None,
    writer_engine="gpt-5.6-sol",
    reasoning_effort="medium",
    max_concurrency=4,
    new_fps=20,
    downsample_video_fps=3,
    compress_video_crf=20,
):
    """Run the fully automatic typed-bimanual domain-generation pipeline.

    Required domain inputs are videos and converted manual contact annotations.
    The temporal stage derives its object vocabulary from those annotations.
    ``domain_examples_path`` is optional, explicit, fingerprinted guidance for
    temporal segmentation and action-definition generation only. No file is
    discovered by convention and no downstream stage receives hidden domain
    schemas, canonical actions, or occurrence overrides.
    """
    valid_stages = {
        "preprocess",
        "segmentation",
        "action_generation",
        "normalization",
        "predicate_unification",
        "action_unification",
        "visualization",
        "all",
    }
    if pipeline_stage not in valid_stages:
        raise ValueError(
            f"Unknown pipeline_stage={pipeline_stage!r}; expected one of "
            f"{sorted(valid_stages)}"
        )
    data_dir = os.path.abspath(os.path.expanduser(data_dir))
    if not os.path.isdir(data_dir):
        raise ValueError(f"Data directory does not exist: {data_dir}")
    if domain_examples_path is not None:
        _load_optional_domain_examples(domain_examples_path)

    contact_segmentation_version_name = segmentation_output_name + "_contact"
    segmentation_version_name = segmentation_output_name + "_semantic"

    if pipeline_stage in {"preprocess", "all"}:
        batch_extract_video_frames(data_dir=data_dir)
        generate_video_from_frames(data_dir=data_dir, new_fps=new_fps)
        compress_videos(
            data_dir=data_dir,
            new_fps=new_fps,
            crf=compress_video_crf,
        )
        compress_and_downsample_videos(
            data_dir=data_dir,
            new_fps=new_fps,
            downsample_fps=downsample_video_fps,
            crf=compress_video_crf,
        )
        if raw_contact_version_name is not None:
            contact_annotation_conversion(
                data_dir=data_dir,
                video_fps=new_fps,
                raw_dir=raw_contact_version_name,
                output_dir_name=manual_contact_version_name,
                strict=True,
            )

    if pipeline_stage in {"segmentation", "all"}:
        segment_video_hierarchically_async(
            data_dir=data_dir,
            output_name=segmentation_output_name,
            manual_contact_version_name=manual_contact_version_name,
            new_fps=new_fps,
            compress_video=True,
            compress_video_crf=compress_video_crf,
            downsample_video=True,
            downsample_video_fps=downsample_video_fps,
            max_concurrency=max_concurrency,
            domain_examples_path=domain_examples_path,
        )

    if pipeline_stage in {"action_generation", "all"}:
        generate_action_description_async(
            data_dir=data_dir,
            segmentation_version_name=segmentation_version_name,
            operator_version_name=operator_version_name,
            writer_engine=writer_engine,
            reasoning_effort=reasoning_effort,
            max_concurrency=max_concurrency,
            domain_examples_path=domain_examples_path,
            manual_contact_version_name=manual_contact_version_name,
        )

    if pipeline_stage in {"normalization", "all"}:
        normalize_action_descriptions_async(
            data_dir=data_dir,
            segmentation_version_name=segmentation_version_name,
            operator_version_name=operator_version_name,
            writer_engine=writer_engine,
            reasoning_effort=reasoning_effort,
            max_concurrency=max_concurrency,
        )

    if pipeline_stage in {"predicate_unification", "all"}:
        unify_action_descriptions(
            data_dir=data_dir,
            segmentation_version_name=segmentation_version_name,
            operator_version_name=operator_version_name,
            writer_engine=writer_engine,
            reasoning_effort=reasoning_effort,
        )

    if pipeline_stage in {"action_unification", "all"}:
        unify_all_actions(
            data_dir=data_dir,
            segmentation_version_name=segmentation_version_name,
            operator_version_name=operator_version_name,
            writer_engine=writer_engine,
            reasoning_effort=reasoning_effort,
        )

    if pipeline_stage in {"visualization", "all"}:
        visualization_temporal_segmentation(
            data_dir=data_dir,
            contact_annotation_version=manual_contact_version_name,
            contact_segmentation_version=contact_segmentation_version_name,
            semantic_segmentation_version=segmentation_version_name,
            action_version=operator_version_name,
            output_html_path=os.path.join(
                data_dir, "typed_bimanual_domain_visualization.html"
            ),
            new_fps=new_fps,
            downsample_video_fps=downsample_video_fps,
            compress_video_crf=compress_video_crf,
        )


if __name__ == "__main__":
    configured_data_dir = os.environ.get("PAW_DATA_DIR")
    if not configured_data_dir:
        raise SystemExit(
            "Set PAW_DATA_DIR to a task-domain data directory containing videos "
            "and converted manual contact annotations."
        )
    run_general_purpose_typed_bimanual_pipeline(
        data_dir=configured_data_dir,
        pipeline_stage=os.environ.get("PAW_PIPELINE_STAGE", "all"),
        manual_contact_version_name=os.environ.get(
            "PAW_MANUAL_CONTACT_VERSION", "manual_contact_annotation"
        ),
        raw_contact_version_name=os.environ.get("PAW_RAW_CONTACT_VERSION"),
        segmentation_output_name=os.environ.get(
            "PAW_SEGMENTATION_OUTPUT_NAME",
            "temporal_segmentation_general_purpose_typed_bimanual_v1",
        ),
        operator_version_name=os.environ.get(
            "PAW_OPERATOR_VERSION_NAME",
            "operators_general_purpose_typed_bimanual_v1",
        ),
        domain_examples_path=os.environ.get("PAW_DOMAIN_EXAMPLES_PATH"),
        writer_engine=os.environ.get("PAW_WRITER_ENGINE", "gpt-5.6-sol"),
        reasoning_effort=os.environ.get("PAW_REASONING_EFFORT", "medium"),
        max_concurrency=int(os.environ.get("PAW_MAX_CONCURRENCY", "4")),
    )


# ==============================================================================
# VISUALIZATION USAGE GUIDE
# ==============================================================================
"""
The new `visualization_temporal_segmentation` function creates a beautiful,
interactive HTML visualization that comprehensively displays all temporal
segmentation data for your videos.

### Features:
1. **Video Player (Upper Half)**:
   - Plays selected video segments interactively
   - Automatically pauses at segment end
   - Updates when switching videos

2. **Timeline Chart (Lower Half)**:
   - 8 segmentation rows, or 11 rows when final actions are provided:
     Row 1-3: Contact annotations (left hand, right hand, object-object)
     Row 4-5: Contact primitives (left hand, right hand)
     Row 6-7: Left/right unimanual semantic actions
     Row 8: Typed bimanual semantic parents
     Row 9-10: Left/right unimanual action definitions
     Row 11: Typed bimanual parent action definitions
   - Top x-axis uses MM:SS or MM:SS.sss observed video time

3. **Interactivity**:
   - **Dropdown**: Select different videos
   - **Click**: Click any bar/marker to play that video segment
   - **Inspector**: See complete records, definitions, serial plans, canonical
     semantic groups, and cross-video occurrences

### Example Usage:

```python
visualization_temporal_segmentation(
    data_dir="/path/to/your/data",
    contact_annotation_version="manual_contact_annotation",
    contact_segmentation_version="temporal_segmentation_gemini_2.5_fps_20_hierarchical_contact",
    semantic_segmentation_version="temporal_segmentation_gemini_2.5_fps_20_hierarchical_semantic",
    action_version="operators_typed",  # Optional; must contain final action-unified artifacts
    output_html_path="/path/to/output/visualization.html",  # Optional, defaults to data_dir
    new_fps=20,
    downsample_video_fps=3,
    compress_video_crf=30
)
```

### Requirements:
- Contact annotation JSON files in `{data_dir}/{contact_annotation_version}/`
- Contact segmentation JSON files in `{data_dir}/{contact_segmentation_version}/`
- Semantic segmentation JSON files in `{data_dir}/{semantic_segmentation_version}/`
- Final `{video}_action_unified.json`, action-unification manifest, map, groups,
  semantic catalog, and typed catalog in `{data_dir}/{action_version}/` (optional)
- Video playback prefers `{video_name}_fps_{new_fps}_compressed_crf_{compress_video_crf}.mp4`,
  then falls back to the downsampled compressed video and finally the original
  `{video_name}_fps_{new_fps}.mp4`.

### Action Data Structure:
The final per-video list must preserve standalone unimanual definitions,
coordinated bimanual parents, and uncoordinated wrappers with two ordered nested
unimanual definitions. The n-th top-level entry corresponds to the n-th semantic
segment. Nested bars use observed hand-specific timing while list order denotes
the equivalent serial plan.

### Output:
A self-contained HTML file that can be opened in any modern web browser.
No additional dependencies needed - everything is embedded in the HTML.
"""
