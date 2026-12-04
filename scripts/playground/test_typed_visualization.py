import copy
import json
import os
import tempfile
import unittest
from unittest import mock

from scripts.playground import segment


def _write_general_purpose_upstream_manifests(
    semantic_dir, operator_dir, video_names
):
    generation_manifest_path = os.path.join(
        operator_dir, "action_definition_generation_manifest.json"
    )
    generation_manifest = {
        "version": "general-purpose-typed-action-generation-v1",
        "video_count": len(video_names),
        "videos": {
            video_name: {
                "semantic_sha256": segment._sha256_file(
                    os.path.join(semantic_dir, f"{video_name}.json")
                ),
                "output_sha256": segment._sha256_file(
                    os.path.join(operator_dir, f"{video_name}.json")
                ),
            }
            for video_name in video_names
        },
    }
    with open(generation_manifest_path, "w") as file:
        json.dump(generation_manifest, file)
    semantic_audit_path = os.path.join(
        operator_dir, "action_definition_semantic_sequence_audit.json"
    )
    semantic_audit_manifest = {
        "version": segment._ACTION_SEQUENCE_SEMANTIC_AUDIT_VERSION,
        "all_videos_pass": True,
        "video_count": len(video_names),
        "videos": {
            video_name: {
                "overall_verdict": "pass",
                "semantic_sha256": segment._sha256_file(
                    os.path.join(semantic_dir, f"{video_name}.json")
                ),
                "operator_sha256": segment._sha256_file(
                    os.path.join(operator_dir, f"{video_name}.json")
                ),
            }
            for video_name in video_names
        },
    }
    with open(semantic_audit_path, "w") as file:
        json.dump(semantic_audit_manifest, file)
    normalization_manifest = {
        "version": "general-purpose-typed-predicate-normalization-v1",
        "generation_manifest_sha256": segment._sha256_file(
            generation_manifest_path
        ),
        "semantic_sequence_audit_sha256": segment._sha256_file(
            semantic_audit_path
        ),
        "video_count": len(video_names),
        "videos": {
            video_name: {
                "raw_sha256": segment._sha256_file(
                    os.path.join(operator_dir, f"{video_name}.json")
                ),
                "normalized_sha256": segment._sha256_file(
                    os.path.join(
                        operator_dir, f"{video_name}_normalized.json"
                    )
                ),
            }
            for video_name in video_names
        },
    }
    with open(
        os.path.join(operator_dir, "predicate_normalization_manifest.json"),
        "w",
    ) as file:
        json.dump(normalization_manifest, file)


def _unimanual_segment(hand, start, end, summary, primary_object="object"):
    return {
        "hands": hand,
        "start_time": start,
        "end_time": end,
        "action_type": "manipulation",
        "summary": summary,
        "primary_object": primary_object,
        "contact_primitives": {f"{hand}_hand": []},
        "detailed_analysis": {
            "description": summary,
            "signal": f"{start} to {end}",
            "context": "test",
        },
    }


def _nested_segment(hand, start, end, summary, primary_object):
    return {
        "hand": hand,
        "start_time": start,
        "end_time": end,
        "action_type": "manipulation",
        "summary": summary,
        "primary_object": primary_object,
        "contact_primitives": [],
        "detailed_analysis": {
            "description": summary,
            "signal": f"{start} to {end}",
            "context": "test",
        },
    }


def _bimanual_segment(
    bimanual_type,
    start,
    end,
    summary,
    left_segment,
    right_segment,
):
    return {
        "hands": "both",
        "bimanual_type": bimanual_type,
        "start_time": start,
        "end_time": end,
        "action_type": "manipulation",
        "summary": summary,
        "primary_object": "objects",
        "contact_primitives": {"left_hand": [], "right_hand": []},
        "unimanual_actions": {
            "left_hand": left_segment,
            "right_hand": right_segment,
        },
        "detailed_analysis": {
            "description": summary,
            "signal": f"{start} to {end}",
            "context": "test",
        },
        "bimanual_type_rationale": "test rationale",
    }


def _definition(
    action_name,
    manuality="unimanual",
    bimanual_type=None,
    source_hand=None,
):
    output = {
        "action_name": action_name,
        "manuality": manuality,
        "precondition": ["The object is on the table."],
        "effect": ["The object is on the shelf."],
    }
    if bimanual_type:
        output["bimanual_type"] = bimanual_type
    if source_hand:
        output["source_hand"] = source_hand
    return output


def _typed_fixture():
    standalone = _unimanual_segment(
        "left", "00:00", "00:01", "close container", "container"
    )
    uncoordinated = _bimanual_segment(
        "uncoordinated",
        "00:01",
        "00:05",
        "open refrigerator and move container",
        _nested_segment(
            "left",
            "00:01",
            "00:04.500",
            "move container into refrigerator",
            "container",
        ),
        _nested_segment(
            "right",
            "00:02",
            "00:05",
            "open refrigerator",
            "refrigerator door",
        ),
    )
    coordinated = _bimanual_segment(
        "coordinated",
        "00:05",
        "00:09",
        "hold and wash plate",
        _nested_segment("left", "00:05", "00:09", "hold plate", "plate"),
        _nested_segment(
            "right", "00:06", "00:08.500", "wash plate", "plate"
        ),
    )
    actions = [
        _definition("close container"),
        {
            "bimanual_action_definition": _definition(
                "open refrigerator and move container",
                manuality="bimanual",
                bimanual_type="uncoordinated",
            ),
            "sequential_unimanual_action_definitions": [
                _definition("open refrigerator", source_hand="right"),
                _definition(
                    "move container into refrigerator", source_hand="left"
                ),
            ],
        },
        _definition(
            "hold and wash plate",
            manuality="bimanual",
            bimanual_type="coordinated",
        ),
    ]
    occurrence_map = {
        "VIDEO_A[0]::output": "ag0",
        "VIDEO_A[1]::output.bimanual_action_definition": "ag1",
        "VIDEO_A[1]::output.sequential_unimanual_action_definitions[0]": "ag2",
        "VIDEO_A[1]::output.sequential_unimanual_action_definitions[1]": "ag3",
        "VIDEO_A[2]::output": "ag4",
    }
    return [standalone, uncoordinated, coordinated], actions, occurrence_map


class TypedVisualizationTest(unittest.TestCase):
    def test_fractional_time_parser_and_invalid_interval(self):
        self.assertEqual(segment._parse_mmss("00:07.500", "time"), 7.5)
        with self.assertRaisesRegex(ValueError, "ends before"):
            segment._visualization_interval(
                {"start_time": "00:08", "end_time": "00:07.500"},
                "start_time",
                "end_time",
                "invalid",
            )

    def test_typed_rows_use_observed_times_and_serial_plan_order(self):
        semantics, actions, occurrence_map = _typed_fixture()
        with mock.patch.object(
            segment, "validate_high_level_semantic_segmentation"
        ):
            entries = segment._build_typed_visualization_entries(
                "VIDEO_A",
                [],
                {"left_hand": [], "right_hand": []},
                semantics,
                actions=actions,
                occurrence_to_group=occurrence_map,
            )

        action_entries = [entry for entry in entries if entry["layer"] == "action"]
        self.assertEqual(len(action_entries), 5)
        standalone = next(
            entry
            for entry in action_entries
            if entry["label"] == "close container"
        )
        self.assertEqual(standalone["row"], 9)
        self.assertFalse(
            any(
                entry["row"] == 11 and entry["label"] == "close container"
                for entry in action_entries
            )
        )

        open_fridge = next(
            entry
            for entry in action_entries
            if entry["label"] == "open refrigerator"
        )
        move_container = next(
            entry
            for entry in action_entries
            if entry["label"] == "move container into refrigerator"
        )
        self.assertEqual(open_fridge["row"], 10)
        self.assertEqual(open_fridge["serial_step"], 1)
        self.assertEqual(open_fridge["start_time"], "00:02")
        self.assertEqual(move_container["row"], 9)
        self.assertEqual(move_container["serial_step"], 2)
        self.assertEqual(move_container["start_time"], "00:01")
        self.assertEqual(move_container["end_seconds"], 4.5)

        parent_rows = [entry for entry in action_entries if entry["row"] == 11]
        self.assertEqual(len(parent_rows), 2)
        self.assertEqual(
            {entry["bimanual_type"] for entry in parent_rows},
            {"uncoordinated", "coordinated"},
        )
        coordinated_children = [
            entry
            for entry in action_entries
            if entry.get("bimanual_type") == "coordinated"
            and entry["row"] in {9, 10}
        ]
        self.assertEqual(coordinated_children, [])

    def test_missing_nested_source_hand_is_rejected(self):
        semantics, actions, occurrence_map = _typed_fixture()
        broken = copy.deepcopy(actions)
        broken[1]["sequential_unimanual_action_definitions"][1][
            "source_hand"
        ] = "right"
        with mock.patch.object(
            segment, "validate_high_level_semantic_segmentation"
        ), self.assertRaisesRegex(ValueError, "cover left and right"):
            segment._build_typed_visualization_entries(
                "VIDEO_A",
                [],
                {"left_hand": [], "right_hand": []},
                semantics,
                actions=broken,
                occurrence_to_group=occurrence_map,
            )

    def test_group_context_preserves_cross_manuality_occurrences(self):
        unimanual = _definition("turn on faucet")
        coordinated = _definition(
            "turn on faucet",
            manuality="bimanual",
            bimanual_type="coordinated",
        )
        artifacts = {
            "groups": [
                {
                    "group_id": "ag0",
                    "canonical_action_semantics": {
                        "action_name": "turn on faucet",
                        "precondition": ["It is not that the faucet is on."],
                        "effect": ["The faucet is on."],
                    },
                    "members": [],
                }
            ],
            "map": {
                "occurrence_to_group_id": {
                    "VIDEO_A[0]::output": "ag0",
                    "VIDEO_B[0]::output": "ag0",
                }
            },
            "actions_by_video": {
                "VIDEO_A": [unimanual],
                "VIDEO_B": [coordinated],
            },
        }
        context = segment._typed_action_visualization_group_context(artifacts)
        occurrences = context["ag0"]["occurrences"]
        self.assertEqual(len(occurrences), 2)
        self.assertEqual(
            {occurrence["manuality"] for occurrence in occurrences},
            {"unimanual", "bimanual"},
        )

    def test_strict_loader_accepts_valid_manifest_and_rejects_stale(self):
        with tempfile.TemporaryDirectory() as data_dir:
            os.mkdir(os.path.join(data_dir, "semantic"))
            os.mkdir(os.path.join(data_dir, "operators"))
            semantic = {
                "hands": "right",
                "action_type": "manipulation",
                "summary": "move block from table to shelf",
                "primary_object": "block",
            }
            operator = {
                "action_name": "move block from table to shelf",
                "manuality": "unimanual",
                "precondition": ["The block is on the table."],
                "effect": [
                    "The block is on the shelf.",
                    "The block is not on the table.",
                ],
            }
            with open(
                os.path.join(data_dir, "semantic", "VIDEO_A.json"), "w"
            ) as file:
                json.dump([semantic], file)
            with open(
                os.path.join(data_dir, "operators", "VIDEO_A.json"), "w"
            ) as file:
                json.dump([operator], file)
            normalized_operator = copy.deepcopy(operator)
            normalized_operator["effect"][1] = (
                "It is not that the block is on the table."
            )
            with open(
                os.path.join(
                    data_dir, "operators", "VIDEO_A_normalized.json"
                ),
                "w",
            ) as file:
                json.dump([normalized_operator], file)
            _write_general_purpose_upstream_manifests(
                os.path.join(data_dir, "semantic"),
                os.path.join(data_dir, "operators"),
                ["VIDEO_A"],
            )

            def fake_chat(messages, **kwargs):
                prompt = messages[0]["content"]
                if "Group normalized planning predicates" in prompt:
                    payload = {
                        "matching_group_ids": [],
                        "equivalence_summary": "different locations",
                    }
                else:
                    raise AssertionError(f"Unexpected prompt: {prompt[:80]}")
                return ["```json\n" + json.dumps(payload) + "\n```"]

            with mock.patch.object(
                segment, "get_chat_completions", side_effect=fake_chat
            ):
                segment.unify_action_descriptions(
                    data_dir=data_dir,
                    segmentation_version_name="semantic",
                    operator_version_name="operators",
                    writer_engine="mock",
                )
                segment.unify_all_actions(
                    data_dir=data_dir,
                    segmentation_version_name="semantic",
                    operator_version_name="operators",
                    writer_engine="mock",
                )
            artifacts = (
                segment._load_validated_typed_action_visualization_artifacts(
                    data_dir, "semantic", "operators"
                )
            )
            self.assertEqual(set(artifacts["actions_by_video"]), {"VIDEO_A"})

            manifest_path = os.path.join(
                data_dir, "operators", "action_unification_manifest.json"
            )
            with open(manifest_path) as file:
                manifest = json.load(file)
            manifest["canonical_action_definition_count"] += 1
            with open(manifest_path, "w") as file:
                json.dump(manifest, file)
            with self.assertRaisesRegex(ValueError, "manifest values"):
                segment._load_validated_typed_action_visualization_artifacts(
                    data_dir, "semantic", "operators"
                )

    def test_action_enabled_html_contains_inspector_payload(self):
        semantics, actions, occurrence_map = _typed_fixture()
        group_ids = sorted(set(occurrence_map.values()))
        groups = []
        for group_id in group_ids:
            groups.append(
                {
                    "group_id": group_id,
                    "canonical_action_semantics": {
                        "action_name": f"canonical {group_id}",
                        "precondition": ["The object is on the table."],
                        "effect": ["The object is on the shelf."],
                    },
                    "members": [],
                }
            )
        artifacts = {
            "groups": groups,
            "map": {"occurrence_to_group_id": occurrence_map},
            "actions_by_video": {"VIDEO_A": actions},
        }
        with tempfile.TemporaryDirectory() as data_dir:
            os.mkdir(os.path.join(data_dir, "VIDEO_A_processed"))
            for directory in ("manual", "contact", "semantic"):
                os.mkdir(os.path.join(data_dir, directory))
            with open(
                os.path.join(data_dir, "manual", "VIDEO_A_contact_manual.json"),
                "w",
            ) as file:
                json.dump([], file)
            with open(
                os.path.join(data_dir, "contact", "VIDEO_A.json"), "w"
            ) as file:
                json.dump({"left_hand": [], "right_hand": []}, file)
            with open(
                os.path.join(data_dir, "semantic", "VIDEO_A.json"), "w"
            ) as file:
                json.dump(semantics, file)
            video_path = os.path.join(
                data_dir,
                "VIDEO_A_fps_20_downsp_3_compressed_crf_20.mp4",
            )
            with open(video_path, "wb") as file:
                file.write(b"")
            full_fps_video_path = os.path.join(
                data_dir,
                "VIDEO_A_fps_20_compressed_crf_20.mp4",
            )
            with open(full_fps_video_path, "wb") as file:
                file.write(b"")
            output_path = os.path.join(data_dir, "visualization.html")
            with mock.patch.object(
                segment,
                "_load_validated_typed_action_visualization_artifacts",
                return_value=artifacts,
            ), mock.patch.object(
                segment, "validate_high_level_semantic_segmentation"
            ):
                segment.visualization_temporal_segmentation(
                    data_dir=data_dir,
                    contact_annotation_version="manual",
                    contact_segmentation_version="contact",
                    semantic_segmentation_version="semantic",
                    action_version="operators",
                    output_html_path=output_path,
                    new_fps=20,
                    downsample_video_fps=3,
                    compress_video_crf=20,
                )
            with open(output_path) as file:
                output = file.read()
            self.assertIn("Typed Bimanual Parent Definitions", output)
            self.assertIn("Equivalent serial plan", output)
            self.assertIn("Cross-video group occurrences", output)
            self.assertIn("00:04.500", output)
            self.assertIn(
                "VIDEO_A_fps_20_compressed_crf_20.mp4", output
            )
            self.assertNotIn(
                '"VIDEO_A": "VIDEO_A_fps_20_downsp_3_compressed_crf_20.mp4"',
                output,
            )
            self.assertIn("const updateXAxis = () =>", output)
            self.assertIn("'xaxis.range': [0, maximum * 1.025]", output)
            self.assertNotIn('"label": ""', output)


if __name__ == "__main__":
    unittest.main()
