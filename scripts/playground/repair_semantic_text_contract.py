"""Repair audited semantic prose without changing temporal segmentation evidence.

This migration is intentionally narrow. It uses validator-complete per-video
action definitions to restore explicit transfer sources in semantic summaries,
applies the task-domain object vocabulary to semantic prose, and proves that no
timestamps, contact primitives, hand/type metadata, or JSON structure changed.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import re
from pathlib import Path

from scripts.playground import segment


SEMANTIC_TEXT_FIELDS = {
    "summary",
    "primary_object",
    "bimanual_type_rationale",
    "description",
    "signal",
    "context",
}

THIRD_PERSON_VERBS = {
    "add": "adds",
    "clean": "cleans",
    "close": "closes",
    "discard": "discards",
    "dispose": "disposes",
    "dump": "dumps",
    "empty": "empties",
    "insert": "inserts",
    "load": "loads",
    "move": "moves",
    "open": "opens",
    "place": "places",
    "pour": "pours",
    "put": "puts",
    "store": "stores",
    "switch": "switches",
    "take": "takes",
    "throw": "throws",
    "turn": "turns",
    "wash": "washes",
    "wipe": "wipes",
}


def _sha256_json(value) -> str:
    payload = json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _semantic_summary_from_action_name(action_name: str) -> str:
    words = str(action_name).strip().split()
    if not words:
        raise ValueError("Cannot build a semantic summary from an empty action name")
    for index, word in enumerate(words):
        normalized = word.casefold().strip(",")
        clause_start = index == 0 or words[index - 1].casefold().strip(",") in {
            "and",
            "then",
        }
        if clause_start and normalized in THIRD_PERSON_VERBS:
            suffix = "," if word.endswith(",") else ""
            words[index] = THIRD_PERSON_VERBS[normalized] + suffix
    return " ".join(words)


def _transfer_source_missing(summary: str) -> bool:
    match = segment._SEMANTIC_TRANSFER_CLAUSE_RE.search(str(summary))
    if match is None:
        return False
    return " from " not in f" {str(summary)[match.start():].casefold()} "


def _mask_semantic_text(value):
    """Mask only mutable semantic prose so structural equality can be proved."""
    if isinstance(value, list):
        return [_mask_semantic_text(item) for item in value]
    if not isinstance(value, dict):
        return value
    masked = {}
    for key, item in value.items():
        if key in SEMANTIC_TEXT_FIELDS and isinstance(item, str):
            masked[key] = "<SEMANTIC_TEXT>"
        else:
            masked[key] = _mask_semantic_text(item)
    return masked


def _collect_text_changes(before, after, path=""):
    changes = []
    if isinstance(before, dict) and isinstance(after, dict):
        for key in before:
            child_path = f"{path}.{key}" if path else key
            changes.extend(
                _collect_text_changes(before[key], after[key], child_path)
            )
        return changes
    if isinstance(before, list) and isinstance(after, list):
        for index, (old_item, new_item) in enumerate(zip(before, after)):
            changes.extend(
                _collect_text_changes(
                    old_item,
                    new_item,
                    f"{path}[{index}]",
                )
            )
        return changes
    if before != after:
        changes.append({"path": path, "before": before, "after": after})
    return changes


def _canonical_object_mentions(text, canonical_objects):
    pattern = re.compile(
        r"(?<![a-z0-9])(?:"
        + "|".join(
            re.escape(value)
            for value in sorted(
                canonical_objects,
                key=lambda value: (-len(value), value.casefold()),
            )
        )
        + r")(?![a-z0-9])"
    )
    mentions = []
    for match in pattern.finditer(str(text)):
        if match.group(0) not in mentions:
            mentions.append(match.group(0))
    return mentions


def _format_object_inventory(object_names):
    if not object_names:
        raise ValueError("Cannot format an empty primary-object inventory")
    if len(object_names) == 1:
        return object_names[0]
    if len(object_names) == 2:
        return f"{object_names[0]} and {object_names[1]}"
    return ", ".join(object_names[:-1]) + f", and {object_names[-1]}"


def _repair_primary_object_inventories(semantic_segments, ontology):
    repaired = copy.deepcopy(semantic_segments)
    canonical_objects = ontology.get("canonical_objects", [])
    if not canonical_objects:
        return repaired

    def _repair_action(action):
        if not isinstance(action, dict):
            return
        summary_mentions = _canonical_object_mentions(
            action.get("summary", ""), canonical_objects
        )
        existing_mentions = _canonical_object_mentions(
            action.get("primary_object", ""), canonical_objects
        )
        inventory = summary_mentions + [
            value for value in existing_mentions if value not in summary_mentions
        ]
        action["primary_object"] = _format_object_inventory(inventory)

    for action in repaired:
        _repair_action(action)
        if not isinstance(action, dict) or action.get("hands") != "both":
            continue
        nested_actions = action.get("unimanual_actions")
        if isinstance(nested_actions, dict):
            for hand_key in ("left_hand", "right_hand"):
                _repair_action(nested_actions.get(hand_key))
    return repaired


def _mask_low_level_text(value):
    if isinstance(value, list):
        return [_mask_low_level_text(item) for item in value]
    if not isinstance(value, dict):
        return value
    masked = {}
    for key, item in value.items():
        if key == "summary" and isinstance(item, str):
            masked[key] = "<LOW_LEVEL_TEXT>"
        elif key == "detailed_description" and isinstance(item, dict):
            masked[key] = {
                field: "<LOW_LEVEL_TEXT>" if isinstance(text, str) else text
                for field, text in item.items()
            }
        else:
            masked[key] = _mask_low_level_text(item)
    return masked


def _repair_source_complete_summaries(semantic_segments, operators):
    repaired = copy.deepcopy(semantic_segments)
    if len(repaired) != len(operators):
        raise ValueError("Semantic/action-definition top-level count mismatch")
    for index, (semantic_action, operator) in enumerate(zip(repaired, operators)):
        if "bimanual_action_definition" in operator:
            top_definition = operator["bimanual_action_definition"]
        else:
            top_definition = operator
        align_top_summary = (
            semantic_action.get("hands") in {"left", "right"}
            or semantic_action.get("bimanual_type") == "uncoordinated"
        )
        if align_top_summary:
            if (
                _transfer_source_missing(semantic_action.get("summary", ""))
                and " from " not in f" {top_definition['action_name'].casefold()} "
            ):
                raise ValueError(
                    f"semantic[{index}] needs a source-complete summary but its "
                    "validated top-level action definition has no source"
                )
            semantic_action["summary"] = _semantic_summary_from_action_name(
                top_definition["action_name"]
            )

        if semantic_action.get("bimanual_type") != "uncoordinated":
            continue
        nested_definitions = operator.get(
            "sequential_unimanual_action_definitions"
        )
        if not isinstance(nested_definitions, list):
            raise ValueError(
                f"semantic[{index}] uncoordinated action lacks nested definitions"
            )
        definitions_by_hand = {
            definition["source_hand"]: definition
            for definition in nested_definitions
        }
        if set(definitions_by_hand) != {"left", "right"}:
            raise ValueError(
                f"semantic[{index}] nested definitions do not cover both hands"
            )
        for hand in ("left", "right"):
            nested = semantic_action["unimanual_actions"][f"{hand}_hand"]
            action_name = definitions_by_hand[hand]["action_name"]
            if (
                _transfer_source_missing(nested.get("summary", ""))
                and " from " not in f" {action_name.casefold()} "
            ):
                raise ValueError(
                    f"semantic[{index}].{hand}_hand needs a source-complete "
                    "summary but its validated nested definition has no source"
                )
            nested["summary"] = _semantic_summary_from_action_name(action_name)
    return repaired


def repair_domain(
    data_dir: str,
    segmentation_version: str,
    operator_version: str,
    contact_annotation_version: str,
    audit_version: str,
    apply: bool,
):
    root = Path(data_dir)
    semantic_dir = root / f"{segmentation_version}_semantic"
    contact_dir = root / f"{segmentation_version}_contact"
    operator_dir = root / operator_version
    manual_dir = root / contact_annotation_version
    audit_dir = root / audit_version
    original_dir = audit_dir / "original"
    repaired_dir = audit_dir / "repaired"
    original_contact_dir = audit_dir / "original_contact"
    repaired_contact_dir = audit_dir / "repaired_contact"
    ontology, ontology_path = segment._load_task_domain_ontology(data_dir)
    if ontology_path is None:
        raise ValueError("A task-domain ontology is required for this repair")

    semantic_paths = sorted(semantic_dir.glob("*.json"))
    if not semantic_paths:
        raise ValueError(f"No semantic files found in {semantic_dir}")

    records = []
    pending_writes = []
    for semantic_path in semantic_paths:
        stem = semantic_path.stem
        with semantic_path.open() as file:
            original = json.load(file)
        with (operator_dir / f"{stem}_action_unified.json").open() as file:
            operators = json.load(file)
        with (contact_dir / f"{stem}.json").open() as file:
            contact_segments = json.load(file)
        with (manual_dir / f"{stem}_contact_manual.json").open() as file:
            manual_contacts = json.load(file)
        object_object_contacts = [
            contact
            for contact in manual_contacts
            if contact.get("type") == "object-object"
        ]

        repaired_contact_segments = segment.canonicalize_low_level_contact_text(
            contact_segments,
            ontology,
        )
        if _mask_low_level_text(contact_segments) != _mask_low_level_text(
            repaired_contact_segments
        ):
            raise ValueError(
                f"{stem}: low-level prose repair changed contact evidence or schema"
            )

        canonical_source = segment.canonicalize_high_level_semantic_text(
            original,
            ontology,
        )
        repaired = _repair_source_complete_summaries(canonical_source, operators)
        repaired = _repair_primary_object_inventories(repaired, ontology)
        if _mask_semantic_text(original) != _mask_semantic_text(repaired):
            raise ValueError(
                f"{stem}: repair changed temporal evidence, typed metadata, or schema"
            )
        try:
            segment.validate_high_level_semantic_segmentation(
                repaired,
                repaired_contact_segments,
                object_object_contacts,
                ontology,
            )
            hand_object_contacts = [
                contact
                for contact in manual_contacts
                if contact.get("type") == "hand-object"
            ]
            segment.validate_low_level_contact_segmentation(
                repaired_contact_segments,
                hand_object_contacts,
                object_object_contacts,
                ontology,
            )
            segment.validate_typed_action_definition_sequence(
                repaired,
                operators,
                validate_entries=False,
            )
        except Exception as exc:
            raise ValueError(f"{stem}: repaired output is invalid: {exc}") from exc
        changes = _collect_text_changes(original, repaired)
        contact_changes = _collect_text_changes(
            contact_segments,
            repaired_contact_segments,
        )
        records.append(
            {
                "video": stem,
                "original_sha256": _sha256_json(original),
                "repaired_sha256": _sha256_json(repaired),
                "change_count": len(changes),
                "changes": changes,
                "original_contact_sha256": _sha256_json(contact_segments),
                "repaired_contact_sha256": _sha256_json(
                    repaired_contact_segments
                ),
                "contact_change_count": len(contact_changes),
                "contact_changes": contact_changes,
            }
        )
        if changes:
            pending_writes.extend(
                [
                    (original_dir / f"{stem}.json", original),
                    (repaired_dir / f"{stem}.json", repaired),
                    (semantic_path, repaired),
                ]
            )
        if contact_changes:
            pending_writes.extend(
                [
                    (original_contact_dir / f"{stem}.json", contact_segments),
                    (
                        repaired_contact_dir / f"{stem}.json",
                        repaired_contact_segments,
                    ),
                    (contact_dir / f"{stem}.json", repaired_contact_segments),
                ]
            )

    manifest = {
        "version": "typed-semantic-text-contract-repair-v1",
        "segmentation_version": segmentation_version,
        "operator_version": operator_version,
        "contact_annotation_version": contact_annotation_version,
        "ontology_path": str(ontology_path),
        "video_count": len(records),
        "changed_video_count": sum(record["change_count"] > 0 for record in records),
        "changed_field_count": sum(record["change_count"] for record in records),
        "changed_contact_video_count": sum(
            record["contact_change_count"] > 0 for record in records
        ),
        "changed_contact_field_count": sum(
            record["contact_change_count"] for record in records
        ),
        "text_only_structure_proof": True,
        "records": records,
    }
    if apply:
        for path, value in pending_writes:
            segment._write_json_atomically(str(path), value)
        segment._write_json_atomically(str(audit_dir / "manifest.json"), manifest)
    return manifest


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--segmentation-version", required=True)
    parser.add_argument("--operator-version", required=True)
    parser.add_argument(
        "--contact-annotation-version",
        default="manual_contact_annotation",
    )
    parser.add_argument(
        "--audit-version",
        default="semantic_text_contract_repair_audit_v1",
    )
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    manifest = repair_domain(
        data_dir=args.data_dir,
        segmentation_version=args.segmentation_version,
        operator_version=args.operator_version,
        contact_annotation_version=args.contact_annotation_version,
        audit_version=args.audit_version,
        apply=args.apply,
    )
    print(json.dumps({
        "video_count": manifest["video_count"],
        "changed_video_count": manifest["changed_video_count"],
        "changed_field_count": manifest["changed_field_count"],
        "changed_contact_video_count": manifest[
            "changed_contact_video_count"
        ],
        "changed_contact_field_count": manifest[
            "changed_contact_field_count"
        ],
        "applied": args.apply,
    }, indent=2))


if __name__ == "__main__":
    main()
