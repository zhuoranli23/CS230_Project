"""Independent audit for typed-bimanual planner fine-tuning artifacts."""

import argparse
import json
from collections import Counter
from pathlib import Path

from scripts.playground.planner_world import typed_bimanual_state_action_sequences as typed


def _load(path):
    with open(path) as file:
        return json.load(file)


def _dump(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with open(temporary, "w") as file:
        json.dump(value, file, indent=2)
        file.write("\n")
    temporary.replace(path)


def _sha256(path):
    return typed._sha256_file(path)


def _truth_changes(state_before, state_after, action):
    before, before_duplicates = typed._state_assignment_map(state_before)
    after, after_duplicates = typed._state_assignment_map(state_after)
    effect_bases = {typed._literal_base(item) for item in action["effect"]}
    changes = []
    for base in sorted(before, key=str.casefold):
        if before[base] != after[base]:
            changes.append(
                {
                    "fluent": base,
                    "before": before[base],
                    "after": after[base],
                    "declared_by_action_effect": base in effect_bases,
                }
            )
    errors = []
    if before_duplicates or after_duplicates:
        errors.append("state contains duplicate fluent assignments")
    unexpected = [item["fluent"] for item in changes if not item["declared_by_action_effect"]]
    if unexpected:
        errors.append(f"state changes outside action effects: {unexpected}")
    return changes, errors


def _attempt_count(audit):
    value = audit.get("attempt_count") if isinstance(audit, dict) else None
    return value if isinstance(value, int) and value > 0 else 1


def _load_manual_reviews(path, reports):
    if path is None:
        return {}, []
    path = Path(path)
    if not path.is_file():
        return {}, [f"manual review file does not exist: {path}"]
    try:
        payload = _load(path)
    except (OSError, json.JSONDecodeError) as error:
        return {}, [f"manual review file is unreadable: {error}"]
    required = {
        "schema_version",
        "reviewer",
        "reviewed_at",
        "review_scope",
        "videos",
        "system_changes_made",
    }
    errors = []
    if not isinstance(payload, dict) or set(payload) != required:
        return {}, ["manual review file has invalid top-level schema"]
    if payload["schema_version"] != 1:
        errors.append("manual review schema_version must be 1")
    for field in ("reviewer", "reviewed_at", "review_scope"):
        if not isinstance(payload[field], str) or not payload[field].strip():
            errors.append(f"manual review {field} must be a non-empty string")
    if not isinstance(payload["system_changes_made"], list) or any(
        not isinstance(item, dict)
        or set(item) != {"change", "necessity", "evidence"}
        or any(not isinstance(item[key], str) or not item[key].strip() for key in item)
        for item in payload["system_changes_made"]
    ):
        errors.append("manual review system_changes_made has invalid schema")
    if not isinstance(payload["videos"], list):
        return {}, errors + ["manual review videos must be a list"]
    reviews = {}
    for index, review in enumerate(payload["videos"]):
        if not isinstance(review, dict) or set(review) != {
            "video_name",
            "status",
            "notes",
        }:
            errors.append(f"manual review videos[{index}] has invalid schema")
            continue
        name = review["video_name"]
        if not isinstance(name, str) or not name:
            errors.append(f"manual review videos[{index}] has invalid video_name")
            continue
        if name in reviews:
            errors.append(f"manual review has duplicate video {name}")
        if review["status"] not in {"passed", "failed"}:
            errors.append(f"manual review for {name} has invalid status")
        if not isinstance(review["notes"], str) or not review["notes"].strip():
            errors.append(f"manual review for {name} has empty notes")
        reviews[name] = review
    expected_names = {report["video_name"] for report in reports}
    if set(reviews) != expected_names:
        missing = sorted(expected_names - set(reviews))
        extra = sorted(set(reviews) - expected_names)
        errors.append(
            f"manual review video set mismatch; missing={missing}, extra={extra}"
        )
    return reviews, errors


def _representative_examples(video_name, trajectory, sub_video_dir):
    action_count = len(trajectory["actions"])
    names = {
        f"plan_step_{0:03d}_to_plan_step_{action_count:03d}__both_hands",
        f"plan_step_{action_count:03d}_to_plan_step_{action_count:03d}__both_hands",
    }
    for index, source in enumerate(trajectory["typed_action_sources"]):
        if typed._is_uncoordinated_wrapper(source):
            names.add(f"plan_step_{index:03d}_to_plan_step_{index + 1:03d}__both_hands")
            names.add(f"plan_step_{index:03d}_to_plan_step_{index + 1:03d}__one_hand")
        elif source.get("manuality") == "bimanual":
            names.add(f"plan_step_{index:03d}_to_plan_step_{index + 1:03d}__both_hands")
    return [
        {
            "example": name,
            "path": str(sub_video_dir / name),
            "exists": (sub_video_dir / name).is_dir(),
        }
        for name in sorted(names)
    ]


def audit_video(
    video_name,
    record,
    trajectory,
    sub_video_dir,
    expected_example_names,
    action_catalog,
    predicate_catalog,
):
    errors = typed.validate_complete_trajectory(
        trajectory,
        record["operators"],
        record["semantics"],
        predicate_catalog,
    )
    expected_universe = typed._trajectory_fluent_universe(
        record["operators"], predicate_catalog
    )
    if trajectory["state_fluent_universe"] != expected_universe:
        errors.append("trajectory fluent universe differs from the typed GT action sequence")
    unrelated = sorted(
        {
            typed._literal_base(literal)
            for state in trajectory["states"]
            for literal in state
        }
        - set(expected_universe)
    )
    if unrelated:
        errors.append(f"states contain unrelated fluents: {unrelated}")

    transitions = []
    reconstruction_retry_records = []
    for index, action in enumerate(trajectory["reconstruction_actions"]):
        changes, transition_errors = _truth_changes(
            trajectory["states"][index], trajectory["states"][index + 1], action
        )
        errors.extend(f"action {index}: {error}" for error in transition_errors)
        forward_attempts = _attempt_count(trajectory["forward_audits"][index + 1])
        backward_attempts = _attempt_count(trajectory["backward_audits"][index])
        if forward_attempts > 1:
            reconstruction_retry_records.append(
                {"phase": "forward", "action_index": index, "attempts": forward_attempts}
            )
        if backward_attempts > 1:
            reconstruction_retry_records.append(
                {"phase": "backward", "action_index": index, "attempts": backward_attempts}
            )
        source = trajectory["typed_action_sources"][index]
        top = typed._top_level_definition(source)
        transitions.append(
            {
                "action_index": index,
                "action_name": top["action_name"],
                "manuality": top["manuality"],
                "bimanual_type": top.get("bimanual_type"),
                "precondition": top["precondition"],
                "effect": top["effect"],
                "truth_changes": changes,
                "forward_attempts": forward_attempts,
                "backward_attempts": backward_attempts,
                "automatic_transition_audit": "passed" if not transition_errors else "failed",
            }
        )

    midpoint_path = sub_video_dir / "synthetic_midpoints.json"
    midpoints = _load(midpoint_path) if midpoint_path.exists() else {}
    expected_midpoint_indices = {
        str(index)
        for index, source in enumerate(trajectory["typed_action_sources"])
        if typed._is_uncoordinated_wrapper(source)
    }
    if set(midpoints) != expected_midpoint_indices:
        errors.append("synthetic midpoint indices do not match uncoordinated parents")
    midpoint_audits = []
    midpoint_retry_records = []
    for index_text, midpoint in sorted(midpoints.items(), key=lambda item: int(item[0])):
        index = int(index_text)
        source = trajectory["typed_action_sources"][index]
        nested = source["sequential_unimanual_action_definitions"]
        state = midpoint["state"]
        midpoint_errors = typed._validate_total_state(
            state, trajectory["state_fluent_universe"], f"midpoint {index}"
        )
        if not set(nested[0]["precondition"]).issubset(trajectory["states"][index]):
            midpoint_errors.append("first nested preconditions absent from parent pre-state")
        if not set(nested[0]["effect"]).issubset(state):
            midpoint_errors.append("first nested effects absent from midpoint")
        if not set(nested[1]["precondition"]).issubset(state):
            midpoint_errors.append("second nested preconditions absent from midpoint")
        if not set(nested[1]["effect"]).issubset(trajectory["states"][index + 1]):
            midpoint_errors.append("second nested effects absent from parent post-state")
        errors.extend(f"midpoint {index}: {error}" for error in midpoint_errors)
        forward_attempts = _attempt_count(midpoint["forward_audit"])
        backward_attempts = _attempt_count(midpoint["backward_audit"])
        for phase, attempts in (("forward", forward_attempts), ("backward", backward_attempts)):
            if attempts > 1:
                midpoint_retry_records.append(
                    {"phase": phase, "action_index": index, "attempts": attempts}
                )
        midpoint_audits.append(
            {
                "action_index": index,
                "parent_action": source["bimanual_action_definition"]["action_name"],
                "semantic_serial_order": [item["action_name"] for item in nested],
                "source_hands": [item["source_hand"] for item in nested],
                "state_size": len(state),
                "forward_attempts": forward_attempts,
                "backward_attempts": backward_attempts,
                "status": "passed" if not midpoint_errors else "failed",
            }
        )

    actual_names = sorted(path.name for path in sub_video_dir.iterdir() if path.is_dir())
    if actual_names != sorted(expected_example_names):
        errors.append("training-example directory set differs from manifest")
    example_counts = Counter()
    paired_goals = {}
    example_retry_errors = []
    expected_specs = typed._slice_specs(len(trajectory["actions"]))
    expected_spec_by_id = {item["slice_id"]: item for item in expected_specs}
    for name in actual_names:
        example_dir = sub_video_dir / name
        variant = _load(example_dir / "trajectory_variant.json")
        sequence = _load(example_dir / "state_action_sequence.json")
        catalog = _load(example_dir / "action_catalog.json")
        goal = _load(example_dir / "goal_from_action_sequence.json")["language_goal"]
        start = variant["slice_start"]
        end = variant["slice_end"]
        mode = variant["ability_mode"]
        example_counts[mode] += 1
        if variant["expansions"]:
            example_counts["expanded_one_hand"] += mode == "one_hand"
        source_slice = trajectory["typed_action_sources"][start:end]
        example_errors = typed.validate_training_example(
            sequence,
            mode,
            source_slice,
            catalog,
            predicate_catalog,
            trajectory["state_fluent_universe"],
            variant["base_goal"],
            goal,
        )
        expected_catalog = (
            typed._build_both_hands_catalog(action_catalog, source_slice)
            if mode == "both_hands"
            else typed._build_one_hand_catalog(action_catalog)
        )
        if catalog != expected_catalog:
            example_errors.append("action catalog differs from capability-conditioned catalog")
        expected_capability = (
            "You can use both hands."
            if mode == "both_hands"
            else "You can only use one hand."
        )
        expected_target_representation = (
            "real_top_level"
            if mode == "both_hands"
            else "all_uncoordinated_parents_expanded"
        )
        expected_variant_values = {
            "video_name": video_name,
            "slice_id": f"S{start:03d}_{end:03d}",
            "slice_start": start,
            "slice_end": end,
            "ability_mode": mode,
            "capability_sentence": expected_capability,
            "real_top_level_action_count": end - start,
            "target_action_count": len(sequence) - 1,
            "source_representation": "real_top_level",
            "target_representation": expected_target_representation,
        }
        for field, expected_value in expected_variant_values.items():
            if variant.get(field) != expected_value:
                example_errors.append(
                    f"trajectory variant {field} differs from source provenance"
                )
        if _load(example_dir / "belief_state.json") != trajectory["states"][start]:
            example_errors.append("belief state differs from source complete trajectory")
        if _load(example_dir / "action_history.json") != trajectory["actions"][:start]:
            example_errors.append("action history differs from source complete trajectory")
        expansions = variant.get("expansions")
        if not isinstance(expansions, list):
            example_errors.append("trajectory variant expansions must be a list")
            expansions = []
        expected_expansion_sources = [
            (start + offset, source)
            for offset, source in enumerate(source_slice)
            if typed._is_uncoordinated_wrapper(source)
        ] if mode == "one_hand" else []
        if len(expansions) != len(expected_expansion_sources):
            example_errors.append("expansion count differs from source typed actions")
        for expansion, (action_index, source) in zip(
            expansions, expected_expansion_sources
        ):
            nested = source["sequential_unimanual_action_definitions"]
            expected_expansion_values = {
                "top_level_action_index": action_index,
                "parent_action": source["bimanual_action_definition"],
                "sequential_action_names": [
                    item["action_name"] for item in nested
                ],
                "source_hands": [item["source_hand"] for item in nested],
                "synthetic_midpoint_state": midpoints[str(action_index)]["state"],
            }
            if not isinstance(expansion, dict) or set(expansion) != set(
                expected_expansion_values
            ):
                example_errors.append(
                    f"expansion metadata for action {action_index} has invalid schema"
                )
                continue
            for field, expected_value in expected_expansion_values.items():
                if expansion[field] != expected_value:
                    example_errors.append(
                        f"expansion metadata for action {action_index} has invalid {field}"
                    )
        spec = expected_spec_by_id.get(variant["slice_id"])
        if spec is None or spec["start"] != start or spec["end"] != end:
            example_errors.append("slice metadata differs from expected contiguous slice")
        source_image = (
            sub_video_dir.parent.parent
            / "complete"
            / video_name
            / f"plan_step_{start:03d}"
            / "img_current_observation.png"
        )
        if _sha256(source_image) != _sha256(example_dir / "img_current_observation.png"):
            example_errors.append("observation frame differs from source complete-state frame")
        pair_key = (start, end)
        previous_goal = paired_goals.setdefault(pair_key, variant["base_goal"])
        if previous_goal != variant["base_goal"]:
            example_errors.append("paired variants do not share the same base goal")
        if example_errors:
            example_retry_errors.append({"example": name, "errors": example_errors})
    errors.extend(
        f"example {item['example']}: {'; '.join(item['errors'])}"
        for item in example_retry_errors
    )

    action_count = len(trajectory["actions"])
    expected_nonempty = action_count * (action_count + 1) // 2
    expected_both = expected_nonempty + 1
    expected_one = sum(
        not typed._contains_coordinated(
            trajectory["typed_action_sources"][spec["start"]:spec["end"]]
        )
        for spec in expected_specs
    )
    expected_expanded = sum(
        not typed._contains_coordinated(
            trajectory["typed_action_sources"][spec["start"]:spec["end"]]
        )
        and any(
            typed._is_uncoordinated_wrapper(source)
            for source in trajectory["typed_action_sources"][spec["start"]:spec["end"]]
        )
        for spec in expected_specs
    )
    if example_counts["both_hands"] != expected_both:
        errors.append("both-hands example count is inconsistent with slice formula")
    if example_counts["one_hand"] != expected_one:
        errors.append("one-hand example count is inconsistent with coordinated exclusions")
    if example_counts["expanded_one_hand"] != expected_expanded:
        errors.append("expanded one-hand example count is inconsistent")

    return {
        "video_name": video_name,
        "status": "passed" if not errors else "failed",
        "errors": errors,
        "action_count": action_count,
        "state_count": len(trajectory["states"]),
        "fluent_universe_size": len(expected_universe),
        "state_sizes": [len(state) for state in trajectory["states"]],
        "uncoordinated_parent_count": len(expected_midpoint_indices),
        "coordinated_parent_count": sum(
            not typed._is_uncoordinated_wrapper(source)
            and source.get("manuality") == "bimanual"
            for source in trajectory["typed_action_sources"]
        ),
        "nonempty_slice_count": expected_nonempty,
        "terminal_zero_action_slice_count": 1,
        "both_hands_example_count": example_counts["both_hands"],
        "one_hand_example_count": example_counts["one_hand"],
        "expanded_one_hand_example_count": example_counts["expanded_one_hand"],
        "coordinated_excluded_one_hand_slice_count": len(expected_specs) - expected_one,
        "total_example_count": len(actual_names),
        "reconstruction_retries": reconstruction_retry_records,
        "midpoint_retries": midpoint_retry_records,
        "truth_transition_table": transitions,
        "synthetic_midpoint_audits": midpoint_audits,
        "representative_examples": _representative_examples(
            video_name, trajectory, sub_video_dir
        ),
        "manual_semantic_review": "pending",
    }


def run_audit(
    data_dir,
    segmentation_version_name,
    operator_version_name,
    output_dir,
    manual_review_file=None,
):
    data_dir = Path(data_dir)
    output_dir = Path(output_dir)
    complete_dir = output_dir / "complete"
    sub_dir = output_dir / "sub_sequences"
    artifacts, records = typed._load_validated_inputs(
        str(data_dir), segmentation_version_name, operator_version_name, None
    )
    complete_manifest = _load(complete_dir / "manifest.json")
    complete_expected = typed._expected_complete_manifest(
        str(data_dir),
        segmentation_version_name,
        operator_version_name,
        records,
        complete_manifest["fps"],
        complete_manifest["writer_engine"],
        complete_manifest["reasoning_effort"],
        complete_manifest["max_attempts"],
        typed._input_fingerprints(
            str(data_dir), segmentation_version_name, operator_version_name, records
        ),
    )
    complete_errors = typed._validate_complete_output(
        complete_dir, complete_expected, records, artifacts["predicate_catalog"]
    )
    sub_manifest = _load(sub_dir / "manifest.json")
    sub_expected = typed._expected_subsequence_manifest(
        complete_dir,
        str(data_dir),
        segmentation_version_name,
        operator_version_name,
        records,
        sub_manifest["task_goal"],
        sub_manifest["writer_engine"],
        sub_manifest["reasoning_effort"],
        sub_manifest["max_attempts"],
        _sha256(complete_dir / "manifest.json"),
    )
    sub_errors = typed._validate_subsequence_output(
        sub_dir,
        sub_expected,
        complete_dir,
        artifacts["typed_catalog"],
        artifacts["predicate_catalog"],
    )

    reports = []
    for video_name, record in sorted(records.items()):
        trajectory = _load(complete_dir / video_name / "trajectory.json")
        reports.append(
            audit_video(
                video_name,
                record,
                trajectory,
                sub_dir / video_name,
                sub_manifest["expected_example_directories"][video_name],
                artifacts["typed_catalog"],
                artifacts["predicate_catalog"],
            )
        )

    audit_dir = output_dir / "audit"
    manual_reviews, manual_review_errors = _load_manual_reviews(
        manual_review_file, reports
    )
    if manual_review_file is not None:
        for report in reports:
            report["manual_semantic_review"] = manual_reviews.get(
                report["video_name"], "missing"
            )
    for report in reports:
        _dump(audit_dir / "videos" / f"{report['video_name']}.json", report)
    total_retries = sum(
        item["attempts"] - 1
        for report in reports
        for key in ("reconstruction_retries", "midpoint_retries")
        for item in report[key]
    )
    totals = {
        "video_count": len(reports),
        "action_count": sum(item["action_count"] for item in reports),
        "state_count": sum(item["state_count"] for item in reports),
        "fluent_universe_sizes": {
            item["video_name"]: item["fluent_universe_size"] for item in reports
        },
        "nonempty_slice_count": sum(item["nonempty_slice_count"] for item in reports),
        "terminal_zero_action_slice_count": sum(
            item["terminal_zero_action_slice_count"] for item in reports
        ),
        "both_hands_example_count": sum(
            item["both_hands_example_count"] for item in reports
        ),
        "one_hand_example_count": sum(
            item["one_hand_example_count"] for item in reports
        ),
        "expanded_one_hand_example_count": sum(
            item["expanded_one_hand_example_count"] for item in reports
        ),
        "coordinated_excluded_one_hand_slice_count": sum(
            item["coordinated_excluded_one_hand_slice_count"] for item in reports
        ),
        "total_example_count": sum(item["total_example_count"] for item in reports),
        "uncoordinated_parent_count": sum(
            item["uncoordinated_parent_count"] for item in reports
        ),
        "coordinated_parent_count": sum(
            item["coordinated_parent_count"] for item in reports
        ),
        "persisted_model_retry_count": total_retries,
        "final_failure_count": sum(bool(item["errors"]) for item in reports),
    }
    overall_errors = complete_errors + sub_errors
    overall_errors.extend(
        f"{report['video_name']}: {error}"
        for report in reports
        for error in report["errors"]
    )
    overall = {
        "status": "automatic_audit_passed" if not overall_errors else "failed",
        "manual_semantic_review": "pending",
        "errors": overall_errors,
        "data_dir": str(data_dir.resolve()),
        "output_dir": str(output_dir.resolve()),
        "segmentation_version_name": segmentation_version_name,
        "operator_version_name": operator_version_name,
        "predicate_catalog_size": len(artifacts["predicate_catalog"]),
        "action_catalog_size": len(artifacts["typed_catalog"]),
        "complete_manifest_fingerprint": _sha256(complete_dir / "manifest.json"),
        "subsequence_manifest_fingerprint": _sha256(sub_dir / "manifest.json"),
        "totals": totals,
        "video_reports": [
            {
                "video_name": item["video_name"],
                "status": item["status"],
                "report": f"videos/{item['video_name']}.json",
            }
            for item in reports
        ],
    }
    _dump(audit_dir / "overall_automatic_audit.json", overall)
    if overall_errors:
        print(json.dumps(overall, indent=2))
        raise SystemExit(1)
    if manual_review_file is None:
        print(json.dumps(overall, indent=2))
        return overall

    failed_reviews = sorted(
        name
        for name, review in manual_reviews.items()
        if review.get("status") != "passed"
    )
    final_errors = list(manual_review_errors)
    if failed_reviews:
        final_errors.append(f"manual semantic review failed: {failed_reviews}")
    manual_payload = _load(manual_review_file) if not manual_review_errors else None
    final = {
        **overall,
        "status": "passed" if not final_errors else "failed",
        "manual_semantic_review": "passed" if not final_errors else "failed",
        "errors": final_errors,
        "manual_review_file": str(Path(manual_review_file).resolve()),
        "manual_review_fingerprint": (
            _sha256(manual_review_file) if not manual_review_errors else None
        ),
        "reviewer": manual_payload.get("reviewer") if manual_payload else None,
        "reviewed_at": manual_payload.get("reviewed_at") if manual_payload else None,
        "review_scope": manual_payload.get("review_scope") if manual_payload else None,
        "system_changes_made": (
            manual_payload.get("system_changes_made", []) if manual_payload else []
        ),
    }
    _dump(audit_dir / "overall_audit.json", final)
    print(json.dumps(final, indent=2))
    if final_errors:
        raise SystemExit(1)
    return final


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--segmentation-version-name", required=True)
    parser.add_argument("--operator-version-name", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--manual-review-file")
    args = parser.parse_args()
    run_audit(
        args.data_dir,
        args.segmentation_version_name,
        args.operator_version_name,
        args.output_dir,
        args.manual_review_file,
    )


if __name__ == "__main__":
    main()
