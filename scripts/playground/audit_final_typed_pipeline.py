"""Final evidence-bound audit for the general-purpose typed-bimanual pipeline.

This auditor is deliberately read-only except for its single output report. It
does not load a task-domain ontology, action schema catalog, occurrence
override, or deterministic domain-canonical stage. The only domain inputs it
accepts are converted manual contact annotations and explicitly fingerprinted
optional example/review files already named in production manifests.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import inspect
import json
from datetime import datetime, timezone
from pathlib import Path

from scripts.playground import segment


def _load(path: Path):
    if not path.is_file():
        raise ValueError(f"Required audit input is missing: {path}")
    with path.open() as file:
        return json.load(file)


def _file_record(path: Path):
    if not path.is_file():
        raise ValueError(f"Required audit input is missing: {path}")
    return {
        "path": str(path.resolve()),
        "sha256": segment._sha256_file(str(path)),
        "bytes": path.stat().st_size,
    }


def _stable_hash(value):
    payload = json.dumps(
        value, ensure_ascii=True, sort_keys=True, separators=(",", ":")
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _definition_count(operators):
    return sum(
        1
        for operator in operators
        for _ in segment._iter_action_definition_objects(operator)
    )


def _semantic_counts(actions):
    counts = {
        "top_level": len(actions),
        "standalone_left": 0,
        "standalone_right": 0,
        "typed_uncoordinated": 0,
        "typed_coordinated": 0,
        "nested_unimanual": 0,
        "manipulation": 0,
        "information_gathering": 0,
    }
    for action in actions:
        action_type = action.get("action_type")
        if action_type not in {"manipulation", "information_gathering"}:
            raise ValueError(f"Unknown semantic action_type: {action_type!r}")
        counts[action_type] += 1
        if action.get("hands") in {"left", "right"}:
            counts[f"standalone_{action['hands']}"] += 1
        elif action.get("hands") == "both":
            counts[f"typed_{action['bimanual_type']}"] += 1
            counts["nested_unimanual"] += 2
        else:
            raise ValueError(f"Unknown semantic hands field: {action.get('hands')!r}")
    return counts


def _explicit_examples_from_manifest(manifest, *, fingerprint_field):
    mode = manifest.get("domain_examples_mode")
    path = manifest.get("domain_examples_path")
    if mode == "none":
        if path is not None:
            raise ValueError("domain_examples_mode=none requires a null path")
        examples, text, fingerprint = segment._load_optional_domain_examples()
    elif mode == "explicit_user_file":
        if not isinstance(path, str) or not path:
            raise ValueError("Explicit domain examples require a path")
        examples, text, fingerprint = segment._load_optional_domain_examples(path)
    else:
        raise ValueError(f"Unsupported domain_examples_mode: {mode!r}")
    if manifest.get(fingerprint_field) != fingerprint:
        raise ValueError(
            f"Manifest {fingerprint_field} is stale for its explicit examples"
        )
    return examples, text, fingerprint, path


def _audit_general_purpose_code_boundary():
    runner_source = inspect.getsource(
        segment.run_general_purpose_typed_bimanual_pipeline
    )
    predicate_source = inspect.getsource(segment.unify_action_descriptions)
    action_source = inspect.getsource(segment.unify_all_actions)
    canonicalizer_source = inspect.getsource(segment._canonicalize_action_name)
    forbidden_runner_symbols = {
        "_load_task_domain_ontology",
        "_canonicalize_video_operators_for_domain",
        "_validate_domain_canonicalized_operators",
        "_domain_canonical.json",
    }
    for label, source in (
        ("production runner", runner_source),
        ("predicate unification", predicate_source),
        ("action unification", action_source),
    ):
        present = sorted(
            symbol for symbol in forbidden_runner_symbols if symbol in source
        )
        if present:
            raise ValueError(
                f"{label} retains forbidden domain coupling: "
                + ", ".join(present)
            )
    if "task_domain_ontology_path is no longer supported" not in action_source:
        raise ValueError(
            "Action unification does not explicitly reject legacy ontology input"
        )
    if "_empty_task_domain_ontology" not in canonicalizer_source:
        raise ValueError(
            "Action-name canonicalizer is not anchored to an empty generic context"
        )
    if segment._TEMPORAL_SEGMENTATION_MODEL != "gemini-3.5-flash":
        raise ValueError("Temporal segmentation model contract has changed")
    return {
        "status": "PASS",
        "production_runner_uses_task_domain_ontology": False,
        "production_runner_uses_domain_canonical_stage": False,
        "downstream_unification_uses_hidden_domain_examples": False,
        "action_unification_rejects_legacy_ontology_argument": True,
        "temporal_segmentation_model": segment._TEMPORAL_SEGMENTATION_MODEL,
    }


def _audit_direct_semantic_review(
    audit_path: Path,
    video_names,
    semantic_dir: Path,
    review_feedback_fingerprint: str,
):
    audit = _load(audit_path)
    if audit.get("video_count") != len(video_names):
        raise ValueError("Direct semantic audit video_count is incomplete")
    if audit.get("all_action_counts_match") is not True:
        raise ValueError("Direct semantic audit found an action-count mismatch")
    if audit.get("all_hand_and_bimanual_type_sequences_match") is not True:
        raise ValueError("Direct semantic audit found a typed-sequence mismatch")
    if Path(audit.get("current_semantic_directory", "")).resolve() != (
        semantic_dir.resolve()
    ):
        raise ValueError("Direct semantic audit points to another current output")
    if audit.get("review_feedback_sha256") != review_feedback_fingerprint:
        raise ValueError("Direct semantic audit review feedback is stale")
    archived_dir = Path(audit.get("archived_reference_directory", ""))
    if not archived_dir.is_dir() or "archive" not in archived_dir.parts:
        raise ValueError(
            "Direct semantic audit does not identify an archived sanity reference"
        )
    records = audit.get("videos")
    if not isinstance(records, list):
        raise ValueError("Direct semantic audit videos must be a list")
    record_by_video = {
        record.get("video"): record for record in records if isinstance(record, dict)
    }
    if set(record_by_video) != set(video_names):
        raise ValueError("Direct semantic audit does not cover every video exactly")

    action_count = 0
    corrected_count = 0
    allowed_statuses = {
        "accepted_after_direct_current_reference_review",
        "corrected_after_video_annotation_review",
    }
    for video_name in video_names:
        current_path = semantic_dir / f"{video_name}.json"
        archived_path = archived_dir / f"{video_name}.json"
        current = _load(current_path)
        archived = _load(archived_path)
        record = record_by_video[video_name]
        if record.get("current_sha256") != segment._sha256_file(str(current_path)):
            raise ValueError(f"{video_name} direct audit is stale for current output")
        if record.get("archived_reference_sha256") != segment._sha256_file(
            str(archived_path)
        ):
            raise ValueError(f"{video_name} direct audit is stale for reference")
        comparisons = record.get("actions")
        if (
            not isinstance(comparisons, list)
            or record.get("action_count") != len(current)
            or len(current) != len(archived)
            or len(comparisons) != len(current)
        ):
            raise ValueError(f"{video_name} direct action alignment is incomplete")
        if [item.get("segment_index") for item in comparisons] != list(
            range(len(current))
        ):
            raise ValueError(f"{video_name} comparisons are not in action order")
        frame_sheet = Path(record.get("frame_sheet", ""))
        if not frame_sheet.is_file():
            raise ValueError(f"{video_name} frame-review sheet is missing")

        for index, (comparison, current_action, reference_action) in enumerate(
            zip(comparisons, current, archived)
        ):
            if comparison.get("review_status") not in allowed_statuses:
                raise ValueError(
                    f"{video_name}[{index}] lacks an accepted review status"
                )
            if comparison.get("structure_match") is not True:
                raise ValueError(
                    f"{video_name}[{index}] current/reference structure differs"
                )
            expected_current = {
                "hands": current_action.get("hands"),
                "bimanual_type": current_action.get("bimanual_type"),
                "start_time": current_action.get("start_time"),
                "end_time": current_action.get("end_time"),
                "summary": current_action.get("summary"),
            }
            expected_reference = {
                "hands": reference_action.get("hands"),
                "bimanual_type": reference_action.get("bimanual_type"),
                "start_time": reference_action.get("start_time"),
                "end_time": reference_action.get("end_time"),
                "summary": reference_action.get("summary"),
            }
            if comparison.get("current") != expected_current:
                raise ValueError(f"{video_name}[{index}] current comparison is stale")
            if comparison.get("archived_reference") != expected_reference:
                raise ValueError(
                    f"{video_name}[{index}] reference comparison is stale"
                )
            for action, field in (
                (current_action, "current_nested_actions"),
                (reference_action, "archived_reference_nested_actions"),
            ):
                expected_nested = {}
                if action.get("hands") == "both":
                    for hand_key in ("left_hand", "right_hand"):
                        nested = action["unimanual_actions"][hand_key]
                        expected_nested[hand_key] = {
                            "start_time": nested.get("start_time"),
                            "end_time": nested.get("end_time"),
                            "summary": nested.get("summary"),
                        }
                if comparison.get(field) != expected_nested:
                    raise ValueError(
                        f"{video_name}[{index}] {field} is stale"
                    )
            if comparison["review_status"] == (
                "corrected_after_video_annotation_review"
            ):
                corrected_count += 1
        action_count += len(comparisons)

    if audit.get("top_level_action_count") != action_count:
        raise ValueError("Direct semantic audit top-level count is stale")
    if audit.get("accepted_segment_count") != action_count:
        raise ValueError("Not every semantic action was accepted")
    if audit.get("corrected_segment_count") != corrected_count:
        raise ValueError("Direct semantic audit corrected count is stale")
    return {
        "status": "PASS",
        "artifact": _file_record(audit_path),
        "method": audit.get("method"),
        "authority": audit.get("authority"),
        "archived_reference_directory": str(archived_dir.resolve()),
        "video_count": len(video_names),
        "action_count": action_count,
        "directly_accepted_action_count": action_count - corrected_count,
        "frame_contact_corrected_action_count": corrected_count,
    }


def _audit_independent_action_catalog(operator_dir: Path, groups, semantic_catalog):
    typed_path = operator_dir / "unified_actions.json"
    semantic_path = operator_dir / "unified_action_semantics.json"
    catalog_path = operator_dir / "action_unification_independent_semantic_audit.json"
    catalog_audit = _load(catalog_path)
    action_ids = [f"A{index:02d}" for index in range(len(semantic_catalog))]
    pair_count = len(action_ids) * (len(action_ids) - 1) // 2
    if (
        catalog_audit.get("catalog_sha256")
        != segment._sha256_file(str(typed_path))
        or catalog_audit.get("semantic_catalog_sha256")
        != segment._sha256_file(str(semantic_path))
        or catalog_audit.get("audited_action_ids") != action_ids
        or catalog_audit.get("audited_pair_count") != pair_count
        or catalog_audit.get("equivalent_pairs") != []
        or catalog_audit.get("under_specified_cases") != []
        or catalog_audit.get("catalog_complete_and_nonredundant") is not True
    ):
        raise ValueError("Independent action-catalog audit is stale or failed")

    group_path = (
        operator_dir / "action_unification_independent_group_integrity_audit.json"
    )
    group_audit = _load(group_path)
    if (
        group_audit.get("action_unification_groups_sha256")
        != segment._sha256_file(str(operator_dir / "action_unification_groups.json"))
        or group_audit.get("group_count") != len(groups)
        or group_audit.get("all_groups_internally_equivalent") is not True
    ):
        raise ValueError("Independent action-group audit is stale or failed")
    reports = group_audit.get("groups")
    if not isinstance(reports, list) or len(reports) != len(groups):
        raise ValueError("Independent action-group audit coverage is incomplete")
    report_by_id = {report.get("group_id"): report for report in reports}
    source_member_count = 0
    within_pair_count = 0
    for group in groups:
        records = sorted(
            (
                {
                    "member_id": member["member_id"],
                    "action_semantics": member["action_semantics"],
                }
                for member in group["members"]
            ),
            key=lambda record: record["member_id"],
        )
        member_ids = [record["member_id"] for record in records]
        expected_pairs = len(records) * (len(records) - 1) // 2
        report = report_by_id.get(group["group_id"])
        if (
            not isinstance(report, dict)
            or report.get("group_payload_sha256") != _stable_hash(records)
            or report.get("audited_member_ids") != member_ids
            or report.get("audited_pair_count") != expected_pairs
            or report.get("non_equivalent_pairs") != []
            or report.get("group_internally_equivalent") is not True
        ):
            raise ValueError(
                f"Independent integrity audit failed for {group['group_id']}"
            )
        source_member_count += len(records)
        within_pair_count += expected_pairs
    if (
        group_audit.get("source_member_count") != source_member_count
        or group_audit.get("audited_within_group_pair_count") != within_pair_count
    ):
        raise ValueError("Independent action-group audit totals are stale")
    return {
        "catalog_audit": _file_record(catalog_path),
        "catalog_pair_count": pair_count,
        "group_integrity_audit": _file_record(group_path),
        "within_group_pair_count": within_pair_count,
    }


def _audit_visualization(
    html_path: Path,
    qa_path: Path,
    video_count: int,
    action_definition_count: int,
    canonical_group_count: int,
):
    qa = _load(qa_path)
    if qa.get("status") != "PASS" or qa.get("schema_version") != 1:
        raise ValueError("Typed visualization browser QA did not pass")
    if qa.get("html_sha256") != segment._sha256_file(str(html_path)):
        raise ValueError("Typed visualization browser QA is stale")
    payload = qa.get("payload", {})
    expected = {
        "video_count": video_count,
        "action_definition_entry_count": action_definition_count,
        "canonical_group_count": canonical_group_count,
        "row_count": 11,
    }
    for field, value in expected.items():
        if payload.get(field) != value:
            raise ValueError(
                f"Visualization payload {field}={payload.get(field)!r}, expected {value}"
            )
    if qa.get("browser_console_warning_or_error_count") != 0:
        raise ValueError("Visualization emitted browser warnings/errors")
    for viewport in ("desktop", "mobile"):
        record = qa.get("screenshots", {}).get(viewport)
        if not isinstance(record, dict):
            raise ValueError(f"Visualization lacks {viewport} screenshot evidence")
        path = Path(record.get("path", ""))
        if (
            not path.is_file()
            or record.get("sha256") != segment._sha256_file(str(path))
            or record.get("bytes") != path.stat().st_size
        ):
            raise ValueError(f"Visualization {viewport} screenshot is stale")
    return {
        "status": "PASS",
        "html": _file_record(html_path),
        "browser_qa": _file_record(qa_path),
        "payload": payload,
        "screenshots": copy.deepcopy(qa["screenshots"]),
    }


def _audit_reference_alignment(
    audit_path: Path,
    reference_catalog_path: Path,
    operator_dir: Path,
    current_action_count: int,
):
    audit = _load(audit_path)
    current_catalog_path = operator_dir / "unified_action_semantics.json"
    if audit.get("schema_version") != 1:
        raise ValueError("Reference-alignment audit schema is unsupported")
    if audit.get("current_catalog_sha256") != segment._sha256_file(
        str(current_catalog_path)
    ):
        raise ValueError("Reference-alignment audit is stale for current catalog")
    if audit.get("reference_catalog_sha256") != segment._sha256_file(
        str(reference_catalog_path)
    ):
        raise ValueError("Reference-alignment audit is stale for reference catalog")
    current_ids = [f"C{index:02d}" for index in range(current_action_count)]
    reference_actions = _load(reference_catalog_path)
    reference_ids = [f"R{index:02d}" for index in range(len(reference_actions))]
    if audit.get("audited_current_action_ids") != current_ids:
        raise ValueError("Reference alignment does not cover current actions")
    if audit.get("audited_reference_action_ids") != reference_ids:
        raise ValueError("Reference alignment does not cover reference actions")
    mappings = audit.get("semantic_alignment")
    if not isinstance(mappings, list):
        raise ValueError("Reference semantic_alignment must be a list")
    mapped_current = [mapping.get("current_action_id") for mapping in mappings]
    mapped_reference = [mapping.get("reference_action_id") for mapping in mappings]
    if (
        audit.get("bijective_semantic_alignment") is not True
        or audit.get("unmatched_current_action_ids") != []
        or audit.get("unmatched_reference_action_ids") != []
        or len(mappings) != len(current_ids)
        or len(reference_ids) != len(current_ids)
        or sorted(mapped_current) != sorted(current_ids)
        or sorted(mapped_reference) != sorted(reference_ids)
    ):
        raise ValueError("Current and reference catalogs are not in a full bijection")
    return {
        "status": "PASS",
        "audit": _file_record(audit_path),
        "reference_catalog": _file_record(reference_catalog_path),
        "mapping_count": len(mappings),
    }


def audit_pipeline(
    *,
    data_dir: Path,
    manual_contact_version: str,
    segmentation_output_name: str,
    operator_version: str,
    semantic_review_audit_path: Path,
    visualization_html_path: Path,
    visualization_qa_path: Path,
    reference_catalog_path: Path,
    reference_alignment_audit_path: Path,
    output_path: Path,
    expected_video_count: int | None = None,
):
    data_dir = data_dir.resolve()
    manual_dir = data_dir / manual_contact_version
    contact_dir = data_dir / f"{segmentation_output_name}_contact"
    semantic_dir = data_dir / f"{segmentation_output_name}_semantic"
    segmentation_manifest_path = data_dir / f"{segmentation_output_name}_manifest.json"
    operator_dir = data_dir / operator_version
    for path in (manual_dir, contact_dir, semantic_dir, operator_dir):
        if not path.is_dir():
            raise ValueError(f"Required pipeline directory is missing: {path}")

    code_boundary = _audit_general_purpose_code_boundary()
    video_names = sorted(
        path.name[: -len("_processed")]
        for path in data_dir.glob("*_processed")
        if path.is_dir()
    )
    if not video_names:
        raise ValueError("No processed videos found")
    if expected_video_count is not None and len(video_names) != expected_video_count:
        raise ValueError(
            f"Expected {expected_video_count} videos, found {len(video_names)}"
        )

    segmentation_manifest = _load(segmentation_manifest_path)
    if segmentation_manifest.get("version") != (
        "general-purpose-typed-bimanual-segmentation-v1"
    ):
        raise ValueError("Unsupported segmentation manifest version")
    if segmentation_manifest.get("model") != "gemini-3.5-flash":
        raise ValueError("Segmentation manifest was not produced by Gemini 3.5 Flash")
    segment_examples, segment_examples_text, _, _ = (
        _explicit_examples_from_manifest(
            segmentation_manifest,
            fingerprint_field="domain_examples_fingerprint",
        )
    )
    object_vocabulary = segment.build_temporal_segmentation_object_vocabulary(
        str(data_dir), manual_contact_version
    )
    object_vocabulary = segment._extend_object_vocabulary_with_explicit_examples(
        object_vocabulary, segment_examples
    )
    validation_context = segment._closed_object_vocabulary_validation_context(
        object_vocabulary, segment_examples
    )
    expected_segmentation_identity = {
        "low_level_prompt_hash": segment._sha256_text(
            segment.low_level_contact_segmentation_general_purpose
            + segment_examples_text
        ),
        "high_level_prompt_hash": segment._sha256_text(
            segment.high_level_semantic_action_segmentation_bimanual_general_purpose
            + segment_examples_text
        ),
        "object_vocabulary_sha256": segment._sha256_text(
            segment._stable_json_dumps(object_vocabulary)
        ),
    }
    for field, value in expected_segmentation_identity.items():
        if segmentation_manifest.get(field) != value:
            raise ValueError(f"Segmentation manifest {field} is stale")
    review_mode = segmentation_manifest.get("semantic_review_feedback_mode")
    review_path = segmentation_manifest.get("semantic_review_feedback_path")
    if review_mode == "none":
        _, review_fingerprint, _ = segment._load_optional_semantic_review_feedback()
    elif review_mode == "explicit_review_file":
        _, review_fingerprint, resolved_review_path = (
            segment._load_optional_semantic_review_feedback(review_path)
        )
        if resolved_review_path != review_path:
            raise ValueError("Semantic review feedback path is not canonical")
    else:
        raise ValueError(f"Unsupported semantic review feedback mode: {review_mode!r}")
    if segmentation_manifest.get("semantic_review_feedback_fingerprint") != (
        review_fingerprint
    ):
        raise ValueError("Segmentation review feedback fingerprint is stale")
    manifest_videos = segmentation_manifest.get("videos")
    if (
        segmentation_manifest.get("video_count") != len(video_names)
        or not isinstance(manifest_videos, dict)
        or set(manifest_videos) != set(video_names)
    ):
        raise ValueError("Segmentation manifest does not cover the exact video set")

    direct_review = _audit_direct_semantic_review(
        semantic_review_audit_path,
        video_names,
        semantic_dir,
        review_fingerprint,
    )
    inputs = segment._load_typed_normalized_domain_inputs(
        str(data_dir), f"{segmentation_output_name}_semantic", operator_version
    )
    if set(inputs) != set(video_names):
        raise ValueError("Action generation/normalization inputs are incomplete")

    generation_manifest_path = operator_dir / "action_definition_generation_manifest.json"
    generation_manifest = _load(generation_manifest_path)
    _, generation_examples_text, _, _ = _explicit_examples_from_manifest(
        generation_manifest,
        fingerprint_field="domain_examples_fingerprint",
    )
    expected_generation_identity = {
        "version": "general-purpose-typed-action-generation-v1",
        "prompt_hash": segment._sha256_text(
            segment.zhuoran_prompt_general_purpose_typed_bimanual_operator_generation
            + generation_examples_text
        ),
        "writer_engine": "gpt-5.6-sol",
        "reasoning_effort": "medium",
        "segmentation_manifest_sha256": segment._sha256_file(
            str(segmentation_manifest_path)
        ),
    }
    for field, value in expected_generation_identity.items():
        if generation_manifest.get(field) != value:
            raise ValueError(f"Action-generation manifest {field} is stale")

    normalization_manifest_path = operator_dir / "predicate_normalization_manifest.json"
    normalization_manifest = _load(normalization_manifest_path)
    expected_normalization_identity = {
        "version": "general-purpose-typed-predicate-normalization-v1",
        "generation_manifest_sha256": segment._sha256_file(
            str(generation_manifest_path)
        ),
        "semantic_sequence_audit_sha256": segment._sha256_file(
            str(operator_dir / "action_definition_semantic_sequence_audit.json")
        ),
        "prompt_hash": segment._sha256_text(
            segment.zhuoran_prompt_general_purpose_typed_predicate_normalization
        ),
        "writer_engine": "gpt-5.6-sol",
        "reasoning_effort": "medium",
    }
    for field, value in expected_normalization_identity.items():
        if normalization_manifest.get(field) != value:
            raise ValueError(f"Normalization manifest {field} is stale")

    predicate_groups = _load(operator_dir / "predicate_unification_groups.json")
    predicate_map = _load(operator_dir / "predicate_unification_map.json")
    unified_predicates = _load(operator_dir / "unified_predicates.json")
    predicate_unified_by_video = {
        video_name: _load(operator_dir / f"{video_name}_unified.json")
        for video_name in video_names
    }
    segment._validate_predicate_unification_artifacts(
        inputs,
        predicate_unified_by_video,
        predicate_groups,
        predicate_map,
        unified_predicates,
    )
    predicate_manifest_path = operator_dir / "predicate_unification_manifest.json"
    predicate_manifest = _load(predicate_manifest_path)
    _, predicate_examples_text, predicate_examples_fingerprint, _ = (
        _explicit_examples_from_manifest(
            {
                "domain_examples_mode": predicate_manifest.get(
                    "domain_examples_mode"
                ),
                "domain_examples_path": predicate_manifest.get(
                    "domain_examples_path"
                ),
                "examples_fingerprint": predicate_manifest.get(
                    "input_fingerprints", {}
                ).get("optional_domain_examples"),
            },
            fingerprint_field="examples_fingerprint",
        )
    )
    predicate_input_fingerprints = segment._typed_domain_input_fingerprints(inputs)
    predicate_input_fingerprints["optional_domain_examples"] = (
        predicate_examples_fingerprint
    )
    expected_predicate_manifest = {
        "version": segment._TYPED_PREDICATE_UNIFICATION_VERSION,
        "input_fingerprints": predicate_input_fingerprints,
        "prompt_hash": segment._sha256_text(
            segment.zhuoran_prompt_general_purpose_typed_predicate_equivalence_grouping
            + segment.zhuoran_prompt_general_purpose_typed_predicate_canonical_selection
            + predicate_examples_text
        ),
        "writer_engine": "gpt-5.6-sol",
        "reasoning_effort": "medium",
        "domain_examples_mode": predicate_manifest.get("domain_examples_mode"),
        "domain_examples_path": predicate_manifest.get("domain_examples_path"),
        **segment._predicate_unification_manifest_statistics(
            inputs,
            predicate_groups,
            predicate_map["source_to_canonical"],
            unified_predicates,
        ),
    }
    segment._validate_exact_unification_manifest(
        predicate_manifest,
        expected_predicate_manifest,
        "predicate unification",
    )

    action_artifacts = segment._load_validated_typed_action_visualization_artifacts(
        str(data_dir), f"{segmentation_output_name}_semantic", operator_version
    )
    action_manifest = action_artifacts["manifest"]
    _, action_examples_text, action_examples_fingerprint, _ = (
        _explicit_examples_from_manifest(
            {
                "domain_examples_mode": action_manifest.get("domain_examples_mode"),
                "domain_examples_path": action_manifest.get("domain_examples_path"),
                "examples_fingerprint": action_manifest.get(
                    "input_fingerprints", {}
                ).get("optional_domain_examples"),
            },
            fingerprint_field="examples_fingerprint",
        )
    )
    if action_manifest.get("prompt_hash") != segment._sha256_text(
        segment.zhuoran_prompt_general_purpose_typed_action_equivalence_grouping
        + segment.zhuoran_prompt_general_purpose_typed_action_cross_group_consolidation
        + segment.zhuoran_prompt_general_purpose_typed_action_residual_duplicate_audit
        + segment.zhuoran_prompt_general_purpose_typed_action_group_partition
        + segment.zhuoran_prompt_general_purpose_typed_action_canonical_selection
        + action_examples_text
    ):
        raise ValueError("Action-unification prompt hash is stale")
    if action_manifest.get("input_fingerprints", {}).get(
        "optional_domain_examples"
    ) != action_examples_fingerprint:
        raise ValueError("Action-unification examples fingerprint is stale")
    if (
        action_manifest.get("writer_engine") != "gpt-5.6-sol"
        or action_manifest.get("reasoning_effort") != "medium"
    ):
        raise ValueError("Action unification used an unsupported model configuration")

    per_video = {}
    totals = {
        "video_count": len(video_names),
        "manual_contact_records": 0,
        "low_level_contact_primitives": 0,
        "top_level_semantic_actions": 0,
        "raw_action_definitions": 0,
        "normalized_action_definitions": 0,
        "predicate_unified_action_definitions": 0,
        "action_unified_action_definitions": 0,
        "standalone_left": 0,
        "standalone_right": 0,
        "typed_uncoordinated": 0,
        "typed_coordinated": 0,
        "nested_unimanual": 0,
        "manipulation": 0,
        "information_gathering": 0,
    }
    computed_raw_chain_reports = {}
    for video_name in video_names:
        paths = {
            "manual_contact": manual_dir / f"{video_name}_contact_manual.json",
            "contact_segmentation": contact_dir / f"{video_name}.json",
            "semantic_segmentation": semantic_dir / f"{video_name}.json",
            "raw_action_definitions": operator_dir / f"{video_name}.json",
            "normalized_action_definitions": operator_dir
            / f"{video_name}_normalized.json",
            "predicate_unified_action_definitions": operator_dir
            / f"{video_name}_unified.json",
            "action_unified_action_definitions": operator_dir
            / f"{video_name}_action_unified.json",
        }
        manual = _load(paths["manual_contact"])
        contact = _load(paths["contact_segmentation"])
        semantic = inputs[video_name]["semantic"]
        raw = inputs[video_name]["raw"]
        normalized = inputs[video_name]["normalized"]
        predicate_unified = predicate_unified_by_video[video_name]
        action_unified = action_artifacts["actions_by_video"][video_name]
        manifest_record = manifest_videos[video_name]
        if (
            manifest_record.get("manual_contact_sha256")
            != segment._sha256_file(str(paths["manual_contact"]))
            or manifest_record.get("contact_sha256")
            != segment._sha256_file(str(paths["contact_segmentation"]))
            or manifest_record.get("semantic_sha256")
            != segment._sha256_file(str(paths["semantic_segmentation"]))
        ):
            raise ValueError(f"{video_name} segmentation manifest is stale")
        hand_contacts = [
            item for item in manual if item.get("type") == "hand-object"
        ]
        object_contacts = [
            item for item in manual if item.get("type") == "object-object"
        ]
        segment.validate_low_level_contact_segmentation(
            contact, hand_contacts, object_contacts, validation_context
        )
        segment.validate_high_level_semantic_segmentation(
            semantic, contact, object_contacts, validation_context
        )
        if not (
            len(semantic)
            == len(raw)
            == len(normalized)
            == len(predicate_unified)
            == len(action_unified)
        ):
            raise ValueError(f"{video_name} top-level stage counts differ")
        raw_chain = segment.validate_typed_action_definition_sequence(semantic, raw)
        normalized_chain = segment.validate_typed_action_definition_sequence(
            semantic, normalized, validate_entries=False
        )
        predicate_chain = segment.validate_typed_action_definition_sequence(
            semantic, predicate_unified, validate_entries=False
        )
        final_chain = segment.validate_typed_action_definition_sequence(
            semantic, action_unified, validate_entries=False
        )
        computed_raw_chain_reports[video_name] = raw_chain
        semantic_counts = _semantic_counts(semantic)
        definition_counts = {
            "raw": _definition_count(raw),
            "normalized": _definition_count(normalized),
            "predicate_unified": _definition_count(predicate_unified),
            "action_unified": _definition_count(action_unified),
        }
        if len(set(definition_counts.values())) != 1:
            raise ValueError(f"{video_name} definition count changed across stages")
        primitive_count = sum(
            len(contact.get(hand, [])) for hand in ("left_hand", "right_hand")
        )
        per_video[video_name] = {
            "status": "PASS",
            "files": {name: _file_record(path) for name, path in paths.items()},
            "semantic_counts": semantic_counts,
            "action_definition_counts": definition_counts,
            "chainability": {
                "raw": raw_chain["chainable"],
                "normalized": normalized_chain["chainable"],
                "predicate_unified": predicate_chain["chainable"],
                "action_unified": final_chain["chainable"],
            },
        }
        totals["manual_contact_records"] += len(manual)
        totals["low_level_contact_primitives"] += primitive_count
        totals["top_level_semantic_actions"] += semantic_counts["top_level"]
        for stage in (
            "raw",
            "normalized",
            "predicate_unified",
            "action_unified",
        ):
            totals[f"{stage}_action_definitions"] += definition_counts[stage]
        for field in (
            "standalone_left",
            "standalone_right",
            "typed_uncoordinated",
            "typed_coordinated",
            "nested_unimanual",
            "manipulation",
            "information_gathering",
        ):
            totals[field] += semantic_counts[field]

    persisted_raw_chain = _load(
        operator_dir / "action_definition_chainability_audit.json"
    )
    if (
        persisted_raw_chain.get("schema_version") != 1
        or persisted_raw_chain.get("all_videos_chainable") is not True
        or persisted_raw_chain.get("video_count") != len(video_names)
        or persisted_raw_chain.get("videos") != computed_raw_chain_reports
    ):
        raise ValueError("Raw action-definition chainability audit is stale")

    independent_action_audits = _audit_independent_action_catalog(
        operator_dir,
        action_artifacts["groups"],
        action_artifacts["semantic_catalog"],
    )
    reference_alignment = _audit_reference_alignment(
        reference_alignment_audit_path,
        reference_catalog_path,
        operator_dir,
        len(action_artifacts["semantic_catalog"]),
    )
    visualization = _audit_visualization(
        visualization_html_path,
        visualization_qa_path,
        len(video_names),
        totals["action_unified_action_definitions"],
        len(action_artifacts["groups"]),
    )
    mapping_path = data_dir / "gemini_video_id_mapping_zhuoran_api.json"
    if mapping_path.is_file() and _load(mapping_path) != {}:
        raise ValueError("Gemini remote-file mapping is not empty after segmentation")
    if list(operator_dir.glob("*_domain_canonical.json")):
        raise ValueError("Current operator directory contains a forbidden domain stage")

    report = {
        "schema_version": 2,
        "status": "PASS",
        "audited_at_utc": datetime.now(timezone.utc).isoformat(),
        "data_dir": str(data_dir),
        "configuration": {
            "manual_contact_version": manual_contact_version,
            "segmentation_output_name": segmentation_output_name,
            "operator_version": operator_version,
            "optional_examples_policy": (
                "explicit fingerprinted user file or none; never discovered"
            ),
        },
        "general_purpose_code_boundary": code_boundary,
        "preprocessing_and_contact_inputs": {
            "status": "PASS",
            "object_vocabulary_source": object_vocabulary["source"],
            "object_vocabulary_size": len(
                object_vocabulary["canonical_object_names"]
            ),
            "annotation_file_count": object_vocabulary["annotation_file_count"],
            "gemini_remote_file_mapping_empty": True,
        },
        "temporal_segmentation": {
            "status": "PASS",
            "model": segmentation_manifest["model"],
            "manifest": _file_record(segmentation_manifest_path),
            "direct_current_vs_archived_review": direct_review,
        },
        "action_definition_generation": {
            "status": "PASS",
            "manifest": _file_record(generation_manifest_path),
            "semantic_sequence_audit": _file_record(
                operator_dir / "action_definition_semantic_sequence_audit.json"
            ),
            "deterministic_chainability_audit": _file_record(
                operator_dir / "action_definition_chainability_audit.json"
            ),
        },
        "predicate_normalization": {
            "status": "PASS",
            "manifest": _file_record(normalization_manifest_path),
        },
        "predicate_unification": {
            "status": "PASS",
            "manifest": _file_record(predicate_manifest_path),
            "source_predicate_count": predicate_manifest[
                "source_predicate_count"
            ],
            "canonical_predicate_count": len(unified_predicates),
            "group_count": len(predicate_groups),
        },
        "action_unification": {
            "status": "PASS",
            "manifest": _file_record(
                operator_dir / "action_unification_manifest.json"
            ),
            "source_action_semantics_count": action_manifest[
                "source_action_semantics_count"
            ],
            "canonical_action_semantics_count": len(
                action_artifacts["semantic_catalog"]
            ),
            "group_count": len(action_artifacts["groups"]),
            "occurrence_count": action_manifest["action_occurrence_count"],
            "catalog": _file_record(operator_dir / "unified_actions.json"),
            "archived_reference_alignment": reference_alignment,
            **independent_action_audits,
        },
        "visualization": visualization,
        "totals": totals,
        "per_video": per_video,
    }
    segment._write_json_atomically(str(output_path), report)
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--manual-contact-version", required=True)
    parser.add_argument("--segmentation-output-name", required=True)
    parser.add_argument("--operator-version", required=True)
    parser.add_argument("--semantic-review-audit", type=Path, required=True)
    parser.add_argument("--visualization-html", type=Path, required=True)
    parser.add_argument("--visualization-qa", type=Path, required=True)
    parser.add_argument("--reference-catalog", type=Path, required=True)
    parser.add_argument("--reference-alignment-audit", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--expected-video-count", type=int)
    args = parser.parse_args()
    report = audit_pipeline(
        data_dir=args.data_dir,
        manual_contact_version=args.manual_contact_version,
        segmentation_output_name=args.segmentation_output_name,
        operator_version=args.operator_version,
        semantic_review_audit_path=args.semantic_review_audit,
        visualization_html_path=args.visualization_html,
        visualization_qa_path=args.visualization_qa,
        reference_catalog_path=args.reference_catalog,
        reference_alignment_audit_path=args.reference_alignment_audit,
        output_path=args.output,
        expected_video_count=args.expected_video_count,
    )
    print(
        "General-purpose typed-bimanual pipeline audit PASS: "
        f"{report['totals']['video_count']} videos, "
        f"{report['totals']['top_level_semantic_actions']} semantic actions, "
        f"{report['action_unification']['canonical_action_semantics_count']} "
        "canonical actions"
    )
    print(args.output.resolve())


if __name__ == "__main__":
    main()
