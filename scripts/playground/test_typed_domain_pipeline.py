import contextlib
import copy
import inspect
import io
import json
import os
import re
import tempfile
import unittest
from unittest import mock

from scripts.playground import segment
from src.paw.foundation_model.prompts.operator_generation import (
    zhuoran_prompt_typed_action_canonical_selection,
    zhuoran_prompt_typed_action_equivalence_grouping,
    zhuoran_prompt_typed_bimanual_operator_generation,
    zhuoran_prompt_typed_bimanual_operator_language_normalization,
    zhuoran_prompt_typed_predicate_canonical_selection,
    zhuoran_prompt_typed_predicate_equivalence_grouping,
)
from src.paw.foundation_model.prompts.temporal_segmentation import (
    high_level_semantic_action_segmentation_bimanual,
    low_level_contact_segmentation,
)


def _write_general_purpose_segmentation_manifest(
    data_dir, output_name, video_names
):
    semantic_dir = os.path.join(data_dir, f"{output_name}_semantic")
    manifest = {
        "version": "general-purpose-typed-bimanual-segmentation-v1",
        "video_count": len(video_names),
        "videos": {
            video_name: {
                "semantic_sha256": segment._sha256_file(
                    os.path.join(semantic_dir, f"{video_name}.json")
                )
            }
            for video_name in video_names
        },
    }
    with open(os.path.join(data_dir, f"{output_name}_manifest.json"), "w") as file:
        json.dump(manifest, file)


class TypedDomainPipelineContractTests(unittest.TestCase):
    def test_temporal_segmentation_model_is_locked_to_gemini_3_5_flash(self):
        self.assertEqual(
            segment._TEMPORAL_SEGMENTATION_MODEL,
            "gemini-3.5-flash",
        )
        async_source = inspect.getsource(segment.segment_video_hierarchically_async)
        sync_source = inspect.getsource(segment.segment_video_hierarchically)
        self.assertNotIn("PAW_GEMINI_SEGMENTATION_MODEL", async_source)
        self.assertNotIn("gemini-3-pro", async_source + sync_source)

    def test_contact_annotation_conversion_preserves_left_hand_and_fractional_time(self):
        with tempfile.TemporaryDirectory() as data_dir:
            raw_dir = os.path.join(data_dir, "contact_annotation_raw")
            os.mkdir(raw_dir)
            raw = {
                "labels": [
                    {
                        "data": {
                            "attributes": {
                                "contact": "Left Hand-Object Contact"
                            },
                            "frameRange": [61, 208],
                            "textNode": ["food container lid"],
                        }
                    },
                    {
                        "data": {
                            "attributes": {"contact": "Object-Object Contact"},
                            "frameRange": [135, "191"],
                            "textNode": ["food, paper plate"],
                        }
                    },
                    {
                        "data": {
                            "attributes": {"contact": "Object-Object Contact"},
                            "frameRange": [220, 0],
                            "textNode": ["plate, sink"],
                        }
                    },
                ]
            }
            with open(os.path.join(raw_dir, "V1.json"), "w") as file:
                json.dump(raw, file)

            segment.contact_annotation_conversion(
                data_dir=data_dir,
                video_fps=20,
                frame_range_repairs={("V1.json", 2): (220, 300)},
            )

            with open(
                os.path.join(
                    data_dir,
                    "manual_contact_annotation",
                    "V1_contact_manual.json",
                )
            ) as file:
                converted = json.load(file)
            self.assertEqual(converted[0]["hand"], "left")
            self.assertEqual(converted[0]["start"], "00:03.05")
            self.assertEqual(converted[0]["end"], "00:10.4")
            self.assertEqual(converted[1]["objects"], ["food", "paper plate"])
            self.assertEqual(converted[2]["end"], "00:15")
            with open(
                os.path.join(
                    data_dir,
                    "manual_contact_annotation",
                    "contact_annotation_conversion_manifest.json",
                )
            ) as file:
                manifest = json.load(file)
            self.assertEqual(len(manifest["applied_frame_range_repairs"]), 1)

    def test_contact_annotation_conversion_audits_metadata_repairs_and_additions(self):
        with tempfile.TemporaryDirectory() as data_dir:
            raw_dir = os.path.join(data_dir, "contact_annotation_raw")
            os.mkdir(raw_dir)
            raw = {
                "labels": [
                    {
                        "data": {
                            "attributes": {
                                "contact": "Right Hand-Object Contact"
                            },
                            "frameRange": [1, 80],
                            "textNode": ["ceramic plate, countertop"],
                        }
                    }
                ]
            }
            with open(os.path.join(raw_dir, "V1.json"), "w") as file:
                json.dump(raw, file)

            segment.contact_annotation_conversion(
                data_dir=data_dir,
                video_fps=20,
                contact_metadata_repairs={
                    ("V1.json", 0): {
                        "type": "object-object",
                        "hand": None,
                        "reason": "the plate rests on the countertop",
                    }
                },
                added_annotations=[
                    {
                        "raw_file": "V1.json",
                        "type": "hand-object",
                        "hand": "left",
                        "objects": ["food container lid"],
                        "frame_range": [100, 160],
                        "reason": "missing visible lid contact",
                    }
                ],
            )

            output_dir = os.path.join(data_dir, "manual_contact_annotation")
            with open(os.path.join(output_dir, "V1_contact_manual.json")) as file:
                converted = json.load(file)
            self.assertEqual(converted[0]["type"], "object-object")
            self.assertNotIn("hand", converted[0])
            self.assertEqual(converted[1]["hand"], "left")
            self.assertEqual(converted[1]["start"], "00:05")
            with open(
                os.path.join(
                    output_dir,
                    "contact_annotation_conversion_manifest.json",
                )
            ) as file:
                manifest = json.load(file)
            self.assertEqual(manifest["schema_version"], 2)
            self.assertEqual(len(manifest["applied_contact_metadata_repairs"]), 1)
            self.assertEqual(len(manifest["applied_added_annotations"]), 1)

    def test_all_typed_prompts_render_and_fenced_json_is_valid(self):
        object_vocabulary = json.dumps(
            {
                "canonical_object_names": ["fridge", "fridge door"],
                "annotation_observed_object_names": ["fridge door"],
            }
        )
        prompts = [
            low_level_contact_segmentation.format(
                hand_object_contact_annotation="[]",
                object_object_contact_annotation="[]",
                object_vocabulary=object_vocabulary,
            ),
            high_level_semantic_action_segmentation_bimanual.format(
                contact_primitives="{}",
                hand_object_contact_annotation="[]",
                object_object_contact_annotation="[]",
                unimanual_contact_episodes=json.dumps(
                    {"left_hand": [], "right_hand": []}
                ),
                object_vocabulary=object_vocabulary,
            ),
            zhuoran_prompt_typed_bimanual_operator_generation.format(input="{}"),
            zhuoran_prompt_typed_bimanual_operator_language_normalization.format(
                input="{}"
            ),
            zhuoran_prompt_typed_predicate_equivalence_grouping.format(
                target_predicate="The faucet is on.",
                candidate_groups_json="[]",
            ),
            zhuoran_prompt_typed_predicate_canonical_selection.format(
                group_members_json="[]"
            ),
            zhuoran_prompt_typed_action_equivalence_grouping.format(
                target_action_json="{}",
                candidate_groups_json="[]",
            ),
            zhuoran_prompt_typed_action_canonical_selection.format(
                group_members_json="[]"
            ),
        ]
        for prompt in prompts:
            blocks = re.findall(r"```json\s*(.*?)\s*```", prompt, re.DOTALL)
            self.assertTrue(blocks)
            for block in blocks:
                json.loads(block)

        low_level_prompt = prompts[0]
        semantic_prompt = prompts[1]
        self.assertIn("Closed Task-Domain Object Vocabulary", low_level_prompt)
        self.assertIn("annotation_observed_object_names", low_level_prompt)
        self.assertIn("Closed task-domain object vocabulary", semantic_prompt)
        self.assertIn("Step 10.", semantic_prompt)
        self.assertIn("self-correction", semantic_prompt.casefold())
        self.assertIn("end_time == next.start_time", semantic_prompt)
        self.assertIn("one-hand fallback", semantic_prompt.casefold())
        self.assertIn("Continuous Shared-Tissue Cleaning", semantic_prompt)
        self.assertIn(
            "takes tissue from tissue box with both hands and cleans "
            "countertop with tissue",
            semantic_prompt,
        )
        self.assertIn(
            "take tissue from tissue box and clean countertop with tissue",
            prompts[2],
        )
        self.assertNotIn("clean_up_kitchen", semantic_prompt)
        self.assertNotIn("IMG_4936", semantic_prompt)

    def test_touching_intervals_are_not_overlap(self):
        self.assertFalse(segment._intervals_overlap(30.0, 90.0, 90.0, 120.0))
        self.assertTrue(segment._intervals_overlap(30.0, 90.001, 90.0, 120.0))

    def test_validation_feedback_carries_previous_json_for_targeted_repair(self):
        rendered = segment._with_validation_feedback(
            "BASE PROMPT",
            "semantic[4] repeats an open transition",
            [{"summary": "opens refrigerator door"}],
        )
        self.assertIn("Previous Attempt JSON To Repair", rendered)
        self.assertIn('"summary": "opens refrigerator door"', rendered)
        self.assertIn("semantic[4] repeats an open transition", rendered)
        self.assertIn("Preserve every field and value", rendered)

    def test_monthly_spending_cap_is_nonretryable(self):
        self.assertTrue(
            segment._is_nonretryable_api_error(
                RuntimeError("429: project exceeded its monthly spending cap")
            )
        )
        self.assertFalse(
            segment._is_nonretryable_api_error(
                RuntimeError("429: temporary per-minute rate limit")
            )
        )

    def test_openable_state_sequence_rejects_repeated_open_without_close(self):
        errors = []
        segment._validate_openable_state_transition_sequence(
            [
                {"summary": "opens refrigerator door and stores food container"},
                {"summary": "moves ketchup bottle into refrigerator"},
                {"summary": "opens and holds refrigerator door open"},
            ],
            errors,
        )
        self.assertEqual(len(errors), 1)
        self.assertIn("already establishes it as open", errors[0])

    def test_openable_state_sequence_ignores_closed_object_modifier(self):
        errors = []
        segment._validate_openable_state_transition_sequence(
            [
                {
                    "summary": (
                        "opens refrigerator door and moves closed plastic "
                        "container into refrigerator"
                    )
                },
                {"summary": "opens and holds refrigerator door open"},
            ],
            errors,
        )
        self.assertEqual(len(errors), 1)

    def test_openable_state_sequence_accepts_open_then_close_then_reopen(self):
        errors = []
        segment._validate_openable_state_transition_sequence(
            [
                {"summary": "opens cabinet door"},
                {"summary": "closes cabinet door"},
                {"summary": "opens cabinet door"},
            ],
            errors,
        )
        self.assertEqual(errors, [])

    def test_relation_transitions_are_attributed_to_the_operating_hand(self):
        low_level = {
            "left_hand": [
                {
                    "start_time": "00:00",
                    "end_time": "00:03",
                    "primitive_type": "move_free(left)",
                },
                {
                    "start_time": "00:03",
                    "end_time": "00:09",
                    "primitive_type": "move_object(left, food container lid)",
                    "object": "food container lid",
                },
                {
                    "start_time": "00:09",
                    "end_time": "00:15",
                    "primitive_type": "move_free(left)",
                },
            ],
            "right_hand": [
                {
                    "start_time": "00:00",
                    "end_time": "00:03.5",
                    "primitive_type": "move_free(right)",
                },
                {
                    "start_time": "00:03.5",
                    "end_time": "00:12",
                    "primitive_type": "move_object(right, paper plate)",
                    "object": "paper plate",
                },
                {
                    "start_time": "00:12",
                    "end_time": "00:15",
                    "primitive_type": "move_free(right)",
                },
            ],
        }
        relations = [
            {"start": "00:00", "end": "00:05", "objects": ["food container lid", "food container"]},
            {"start": "00:06.5", "end": "00:15", "objects": ["food container lid", "dining table"]},
            {"start": "00:00", "end": "00:06", "objects": ["paper plate", "dining table"]},
            {"start": "00:00", "end": "00:10", "objects": ["food", "paper plate"]},
            {"start": "00:07", "end": "00:15", "objects": ["food", "food container"]},
        ]

        episodes = segment.build_unimanual_contact_episodes(low_level, relations)
        left_transitions = episodes["left_hand"][0][
            "relation_transition_candidates"
        ]
        right_transitions = episodes["right_hand"][0][
            "relation_transition_candidates"
        ]

        self.assertTrue(left_transitions)
        self.assertTrue(
            all(
                transition["transferred_object_directly_contacted"]
                or transition["source_object_directly_contacted"]
                for transition in left_transitions + right_transitions
            )
        )
        self.assertTrue(
            any(
                transition["transferred_object"] == "food"
                and transition["source_object"] == "paper plate"
                and transition["destination_object"] == "food container"
                for transition in right_transitions
            )
        )

    def test_tool_contact_transition_is_only_exposed_as_video_check_candidate(self):
        low_level = {
            "left_hand": [
                {
                    "start_time": "00:00",
                    "end_time": "00:03",
                    "primitive_type": "move_free(left)",
                },
                {
                    "start_time": "00:03",
                    "end_time": "00:09",
                    "primitive_type": "move_object(left, ceramic plate)",
                    "object": "ceramic plate",
                },
                {
                    "start_time": "00:09",
                    "end_time": "00:12",
                    "primitive_type": "move_free(left)",
                },
            ],
            "right_hand": [
                {
                    "start_time": "00:00",
                    "end_time": "00:12",
                    "primitive_type": "move_free(right)",
                }
            ],
        }
        relations = [
            {
                "start": "00:03",
                "end": "00:07",
                "objects": ["sponge", "ceramic plate"],
            },
            {
                "start": "00:08",
                "end": "00:12",
                "objects": ["sink", "ceramic plate"],
            },
        ]

        episodes = segment.build_unimanual_contact_episodes(low_level, relations)

        candidates = episodes["left_hand"][0][
            "relation_transition_candidates"
        ]
        self.assertIsInstance(candidates, list)
        self.assertTrue(
            all("confirmed" not in candidate for candidate in candidates)
        )

    def test_access_component_transition_is_only_exposed_as_video_check_candidate(self):
        low_level = {
            "left_hand": [
                {
                    "start_time": "00:00",
                    "end_time": "00:02",
                    "primitive_type": "move_free(left)",
                },
                {
                    "start_time": "00:02",
                    "end_time": "00:08",
                    "primitive_type": "move_object(left, food container)",
                    "object": "food container",
                },
                {
                    "start_time": "00:08",
                    "end_time": "00:10",
                    "primitive_type": "move_free(left)",
                },
            ],
            "right_hand": [
                {
                    "start_time": "00:00",
                    "end_time": "00:10",
                    "primitive_type": "move_free(right)",
                }
            ],
        }
        relations = [
            {
                "start": "00:00",
                "end": "00:04",
                "objects": ["food container", "food container lid"],
            },
            {
                "start": "00:06",
                "end": "00:10",
                "objects": ["food container", "fridge"],
            },
        ]

        episodes = segment.build_unimanual_contact_episodes(low_level, relations)

        candidates = episodes["left_hand"][0][
            "relation_transition_candidates"
        ]
        self.assertIsInstance(candidates, list)
        self.assertTrue(
            all("confirmed" not in candidate for candidate in candidates)
        )

    def test_high_level_primitives_copy_unique_low_level_episode(self):
        low_level = {
            "left_hand": [
                {"start_time": "00:00", "end_time": "00:01", "primitive_type": "move_free(left)"},
                {"start_time": "00:01", "end_time": "00:01", "primitive_type": "make_contact(left, plate)"},
                {"start_time": "00:01", "end_time": "00:05", "primitive_type": "move_object(left, plate)"},
                {"start_time": "00:05", "end_time": "00:05", "primitive_type": "break_contact(left, plate)"},
                {"start_time": "00:05", "end_time": "00:10", "primitive_type": "move_free(left)"},
            ],
            "right_hand": [
                {"start_time": "00:00", "end_time": "00:02", "primitive_type": "move_free(right)"},
                {"start_time": "00:02", "end_time": "00:02", "primitive_type": "make_contact(right, sponge)"},
                {"start_time": "00:02", "end_time": "00:06", "primitive_type": "move_object(right, sponge)"},
                {"start_time": "00:06", "end_time": "00:06", "primitive_type": "break_contact(right, sponge)"},
                {"start_time": "00:06", "end_time": "00:10", "primitive_type": "move_free(right)"},
            ],
        }
        semantic = [
            {
                "hands": "both",
                "contact_primitives": {
                    "left_hand": ["wrong(left)"],
                    "right_hand": ["wrong(right)"],
                },
                "unimanual_actions": {
                    "left_hand": {
                        "start_time": "00:00.5",
                        "end_time": "00:05.5",
                        "contact_primitives": ["move_object(left, tissue)"],
                    },
                    "right_hand": {
                        "start_time": "00:01",
                        "end_time": "00:07",
                        "contact_primitives": ["move_object(right, tissue)"],
                    },
                },
            }
        ]

        result = segment.canonicalize_high_level_contact_primitives(
            semantic,
            low_level,
        )

        expected_left = [
            "move_free(left)",
            "make_contact(left, plate)",
            "move_object(left, plate)",
            "break_contact(left, plate)",
            "move_free(left)",
        ]
        expected_right = [
            "move_free(right)",
            "make_contact(right, sponge)",
            "move_object(right, sponge)",
            "break_contact(right, sponge)",
            "move_free(right)",
        ]
        self.assertEqual(
            result[0]["unimanual_actions"]["left_hand"]["contact_primitives"],
            expected_left,
        )
        self.assertEqual(
            result[0]["unimanual_actions"]["right_hand"]["contact_primitives"],
            expected_right,
        )
        self.assertEqual(result[0]["contact_primitives"]["left_hand"], expected_left)
        self.assertEqual(result[0]["contact_primitives"]["right_hand"], expected_right)
        self.assertEqual(semantic[0]["contact_primitives"]["left_hand"], ["wrong(left)"])

        standalone = [
            {
                "hands": "left",
                "start_time": "00:00.5",
                "end_time": "00:05.5",
                "contact_primitives": {"left_hand": ["wrong(left)"]},
            }
        ]
        standalone_result = segment.canonicalize_high_level_contact_primitives(
            standalone,
            low_level,
        )
        self.assertEqual(
            standalone_result[0]["contact_primitives"],
            {"left_hand": expected_left},
        )

    def test_high_level_semantic_text_canonicalization_preserves_evidence(self):
        source = [
            {
                "hands": "left",
                "start_time": "00:01.5",
                "end_time": "00:04.5",
                "summary": "moves leftovers from ledge into refrigerator",
                "primary_object": "leftovers and refrigerator",
                "contact_primitives": {
                    "left_hand": [
                        "move_free(left)",
                        "move_object(left, leftovers)",
                        "move_free(left)",
                    ]
                },
                "detailed_analysis": {
                    "description": "The leftovers move from the ledge.",
                    "signal": "The refrigerator becomes visible.",
                    "context": "The leftovers are stored in the refrigerator.",
                },
            }
        ]
        ontology = segment._empty_task_domain_ontology()
        ontology["aliases"] = {
            "leftovers": "food",
            "ledge": "countertop",
            "refrigerator": "fridge",
        }

        result = segment.canonicalize_high_level_semantic_text(source, ontology)

        self.assertEqual(
            result[0]["summary"],
            "moves food from countertop into fridge",
        )
        self.assertEqual(result[0]["start_time"], source[0]["start_time"])
        self.assertEqual(result[0]["end_time"], source[0]["end_time"])
        self.assertEqual(
            result[0]["contact_primitives"],
            source[0]["contact_primitives"],
        )
        self.assertEqual(
            source[0]["summary"],
            "moves leftovers from ledge into refrigerator",
        )

    def test_countertop_location_aliases_canonicalize_to_countertop(self):
        ontology = segment._empty_task_domain_ontology()
        ontology["aliases"] = {
            "window countertop": "countertop",
            "windowsill": "countertop",
        }
        source = [
            {
                "hands": "right",
                "summary": "moves tissue from window countertop to trash can",
                "primary_object": "tissue, window countertop, and trash can",
                "detailed_analysis": {
                    "description": "The tissue begins on the windowsill.",
                    "signal": "The hand leaves the window countertop.",
                    "context": "The tissue is removed from the windowsill.",
                },
            }
        ]

        result = segment.canonicalize_high_level_semantic_text(source, ontology)

        self.assertEqual(
            result[0]["summary"],
            "moves tissue from countertop to trash can",
        )
        self.assertEqual(
            result[0]["primary_object"],
            "tissue, countertop, and trash can",
        )
        self.assertNotIn(
            "windowsill",
            json.dumps(result, sort_keys=True).casefold(),
        )
        self.assertNotIn(
            "window countertop",
            json.dumps(result, sort_keys=True).casefold(),
        )

    def test_temporal_object_vocabulary_is_compiled_across_annotations(self):
        with tempfile.TemporaryDirectory() as data_dir:
            annotation_dir = os.path.join(data_dir, "manual_contact_annotation")
            os.mkdir(annotation_dir)
            with open(
                os.path.join(annotation_dir, "V1_contact_manual.json"), "w"
            ) as file:
                json.dump(
                    [
                        {
                            "type": "hand-object",
                            "hand": "left",
                            "objects": ["fridge door"],
                        }
                    ],
                    file,
                )
            with open(
                os.path.join(annotation_dir, "V2_contact_manual.json"), "w"
            ) as file:
                json.dump(
                    [{"type": "object-object", "objects": ["food", "fridge"]}],
                    file,
                )

            vocabulary = segment.build_temporal_segmentation_object_vocabulary(
                data_dir,
                "manual_contact_annotation",
            )

            self.assertEqual(
                vocabulary["annotation_observed_object_names"],
                ["food", "fridge", "fridge door"],
            )
            self.assertEqual(
                vocabulary["canonical_object_names"],
                ["food", "fridge", "fridge door"],
            )
            self.assertEqual(
                vocabulary["source"], "converted_manual_contact_annotations"
            )

    def test_low_level_semantic_prose_uses_domain_canonical_names(self):
        source = {
            "left_hand": [
                {
                    "summary": "Moves toward the refrigerator door.",
                    "detailed_description": {
                        "action_what": "The hand opens the refrigerator door."
                    },
                }
            ],
            "right_hand": [],
        }
        ontology = segment._empty_task_domain_ontology()
        ontology["aliases"] = {"refrigerator door": "fridge door"}

        result = segment.canonicalize_low_level_contact_text(source, ontology)

        self.assertEqual(
            result["left_hand"][0]["summary"],
            "Moves toward the fridge door.",
        )
        self.assertEqual(
            result["left_hand"][0]["detailed_description"]["action_what"],
            "The hand opens the fridge door.",
        )
        self.assertEqual(
            source["left_hand"][0]["summary"],
            "Moves toward the refrigerator door.",
        )

    def test_high_level_semantic_text_contract_rejects_missing_source_and_alias(self):
        ontology = segment._empty_task_domain_ontology()
        ontology["forbidden_phrases"] = ["refrigerator", "drying rack"]
        ontology["canonical_objects"] = ["ceramic plate", "dish rack"]
        action = {
            "summary": "places ceramic plate in drying rack",
            "primary_object": "ceramic plate and drying rack",
            "detailed_analysis": {
                "description": "The plate is moved toward the drying rack.",
                "signal": "Contact ends after placement.",
                "context": "The plate is stored.",
            },
        }
        errors = []
        segment._validate_semantic_text_contract(
            action,
            "semantic[0]",
            ontology,
            errors,
        )
        self.assertTrue(any("explicit source" in error for error in errors))
        self.assertTrue(any("non-canonical" in error for error in errors))
        self.assertTrue(any("primary_object" in error for error in errors))

        missing_inventory_errors = []
        segment._validate_semantic_text_contract(
            {
                "summary": "moves ceramic plate from countertop into dish rack",
                "primary_object": "ceramic plate and dish rack",
                "detailed_analysis": {},
            },
            "semantic[3]",
            {
                **segment._empty_task_domain_ontology(),
                "canonical_objects": [
                    "ceramic plate",
                    "countertop",
                    "dish rack",
                ],
            },
            missing_inventory_errors,
        )
        self.assertEqual(missing_inventory_errors, [])

        mutable_errors = []
        segment._validate_semantic_text_contract(
            {
                "summary": "moves dirty ceramic plate from countertop into sink",
                "primary_object": "ceramic plate",
                "detailed_analysis": {},
            },
            "semantic[2]",
            ontology,
            mutable_errors,
        )
        self.assertTrue(
            any("mutable state" in error for error in mutable_errors)
        )

        close_action = {
            "summary": "closes food container by putting lid back on",
            "primary_object": "food container lid",
            "detailed_analysis": {},
        }
        close_errors = []
        segment._validate_semantic_text_contract(
            close_action,
            "semantic[1]",
            segment._empty_task_domain_ontology(),
            close_errors,
        )
        self.assertEqual(close_errors, [])

    def test_low_level_trailing_free_tail_uses_annotation_horizon(self):
        low_level = {
            "left_hand": [
                {
                    "hand": "left",
                    "start_time": "00:00",
                    "end_time": "00:04",
                    "primitive_type": "move_free(left)",
                    "object": "",
                }
            ],
            "right_hand": [
                {
                    "hand": "right",
                    "start_time": "00:00",
                    "end_time": "00:03",
                    "primitive_type": "move_object(right, plate)",
                    "object": "plate",
                }
            ],
        }
        object_contacts = [
            {
                "start": "00:00",
                "end": "00:05.5",
                "objects": ["plate", "countertop"],
            }
        ]

        completed = segment.complete_low_level_trailing_move_free(
            low_level,
            [],
            object_contacts,
        )

        self.assertEqual(completed["left_hand"][-1]["end_time"], "00:05.5")
        self.assertEqual(
            completed["right_hand"][-1]["primitive_type"],
            "move_free(right)",
        )
        self.assertEqual(completed["right_hand"][-1]["start_time"], "00:03")
        self.assertEqual(completed["right_hand"][-1]["end_time"], "00:05.5")

    def test_low_level_contact_boundaries_are_completed_only_for_tiled_interiors(self):
        low_level = {
            "left_hand": [
                {
                    "hand": "left",
                    "start_time": "00:02",
                    "end_time": "00:05",
                    "primitive_type": "move_object(left, plate)",
                    "object": "plate",
                }
            ],
            "right_hand": [
                {
                    "hand": "right",
                    "start_time": "00:02",
                    "end_time": "00:04",
                    "primitive_type": "move_object(right, bowl)",
                    "object": "bowl",
                }
            ],
        }
        annotations = [
            {
                "hand": "left",
                "start": "00:02",
                "end": "00:05",
                "objects": ["plate"],
            },
            {
                "hand": "right",
                "start": "00:02",
                "end": "00:05",
                "objects": ["bowl"],
            },
        ]

        completed = segment.complete_low_level_contact_boundary_events(
            low_level,
            annotations,
        )

        self.assertEqual(
            [item["primitive_type"] for item in completed["left_hand"]],
            [
                "make_contact(left, plate)",
                "move_object(left, plate)",
                "break_contact(left, plate)",
            ],
        )
        self.assertEqual(len(completed["right_hand"]), 1)

    def test_low_level_exact_coincident_manual_contact_is_completed(self):
        low_level = {
            "left_hand": [
                {
                    "hand": "left",
                    "start_time": "00:02",
                    "end_time": "00:07",
                    "primitive_type": "move_object(left, food container)",
                    "object": "food container",
                }
            ],
            "right_hand": [],
        }
        annotations = [
            {
                "hand": "left",
                "start": "00:02",
                "end": "00:07",
                "objects": ["food container"],
            },
            {
                "hand": "left",
                "start": "00:02",
                "end": "00:07",
                "objects": ["food container lid"],
            },
        ]

        original_low_level = copy.deepcopy(low_level)
        completed = segment.complete_low_level_coincident_manual_contacts(
            low_level,
            annotations,
        )
        self.assertTrue(
            any(
                item["primitive_type"]
                == "move_object(left, food container lid)"
                for item in completed["left_hand"]
            )
        )

        noncoincident = original_low_level
        noncoincident_annotations = copy.deepcopy(annotations)
        noncoincident_annotations[1]["start"] = "00:03"
        unchanged = segment.complete_low_level_coincident_manual_contacts(
            noncoincident,
            noncoincident_annotations,
        )
        self.assertFalse(
            any(
                item.get("object") == "food container lid"
                for item in unchanged["left_hand"]
            )
        )

    def test_semantic_detailed_analysis_schema_is_strict(self):
        errors = []
        segment._validate_semantic_detailed_analysis(
            {"description": "motion", "signal": "boundary evidence"},
            "semantic[0].detailed_analysis",
            errors,
        )
        self.assertTrue(any("context" in error for error in errors))

        errors = []
        segment._validate_semantic_detailed_analysis(
            {
                "description": "motion",
                "signal": "boundary evidence",
                "context": "task purpose",
            },
            "semantic[0].detailed_analysis",
            errors,
        )
        self.assertEqual(errors, [])

    def test_information_gathering_contract_for_all_typed_variants(self):
        standalone_target = {
            "hands": "right",
            "action_type": "information_gathering",
            "summary": "inspect cabinet to determine whether it contains a bowl",
            "primary_object": "cabinet",
        }
        standalone = {
            "action_name": "inspect cabinet and determine whether it contains a bowl",
            "manuality": "unimanual",
            "precondition": ["Whether the cabinet contains a bowl is unknown"],
            "effect": [
                "Whether the cabinet contains a bowl is known",
                "The cabinet contains a bowl",
            ],
        }
        segment.validate_typed_action_definition_generation(
            standalone_target, standalone
        )

        missing_observation = copy.deepcopy(standalone)
        missing_observation["effect"].pop()
        with self.assertRaisesRegex(ValueError, "observed value"):
            segment.validate_typed_action_definition_generation(
                standalone_target, missing_observation
            )

        coordinated_target = {
            "hands": "both",
            "bimanual_type": "coordinated",
            "action_type": "information_gathering",
            "summary": "inspect sealed container with both hands",
            "primary_object": "sealed container",
        }
        coordinated = {
            "action_name": "inspect sealed container and determine whether it leaks",
            "manuality": "bimanual",
            "bimanual_type": "coordinated",
            "precondition": ["Whether the sealed container leaks is unknown"],
            "effect": [
                "Whether the sealed container leaks is known",
                "The sealed container does not leak",
            ],
        }
        segment.validate_typed_action_definition_generation(
            coordinated_target, coordinated
        )

        uncoordinated_target = {
            "hands": "both",
            "bimanual_type": "uncoordinated",
            "action_type": "information_gathering",
            "summary": "inspect cabinet and drawer contents",
            "primary_object": "cabinet and drawer",
            "unimanual_actions": {
                "left_hand": {
                    "action_type": "information_gathering",
                    "primary_object": "cabinet",
                },
                "right_hand": {
                    "action_type": "information_gathering",
                    "primary_object": "drawer",
                },
            },
        }
        uncoordinated = {
            "bimanual_action_definition": {
                "action_name": "inspect cabinet and drawer contents",
                "manuality": "bimanual",
                "bimanual_type": "uncoordinated",
                "precondition": [
                    "Whether the cabinet contains a bowl is unknown",
                    "Whether the drawer contains a knife is unknown",
                ],
                "effect": [
                    "Whether the cabinet contains a bowl is known",
                    "The cabinet contains a bowl",
                    "Whether the drawer contains a knife is known",
                    "The drawer contains a knife",
                ],
            },
            "sequential_unimanual_action_definitions": [
                {
                    "source_hand": "left",
                    "action_name": "inspect cabinet and determine whether it contains a bowl",
                    "manuality": "unimanual",
                    "precondition": [
                        "Whether the cabinet contains a bowl is unknown"
                    ],
                    "effect": [
                        "Whether the cabinet contains a bowl is known",
                        "The cabinet contains a bowl",
                    ],
                },
                {
                    "source_hand": "right",
                    "action_name": "inspect drawer and determine whether it contains a knife",
                    "manuality": "unimanual",
                    "precondition": [
                        "Whether the drawer contains a knife is unknown"
                    ],
                    "effect": [
                        "Whether the drawer contains a knife is known",
                        "The drawer contains a knife",
                    ],
                },
            ],
        }
        segment.validate_typed_action_definition_generation(
            uncoordinated_target, uncoordinated
        )

    def test_action_definition_rejects_unchanged_persistence_effect(self):
        target = {
            "hands": "right",
            "action_type": "manipulation",
            "summary": "pours food from paper plate into food container",
            "primary_object": "food paper plate and food container",
        }
        definition = {
            "action_name": "pour food from paper plate into food container",
            "manuality": "unimanual",
            "precondition": [
                "The food container lid is open",
                "The food is on the paper plate",
                "The paper plate is on the countertop",
            ],
            "effect": [
                "The food is in the food container",
                "The food is not on the paper plate",
                "The paper plate is on the countertop",
            ],
        }
        with self.assertRaisesRegex(ValueError, "unchanged precondition"):
            segment.validate_typed_action_definition_generation(
                target, definition
            )

    def test_generation_validator_does_not_consume_hidden_exact_schemas(self):
        target = {
            "hands": "right",
            "action_type": "manipulation",
            "summary": "adds soap suds to ceramic plate",
            "primary_object": "ceramic plate and dish soap bottle",
        }
        ontology = segment._empty_task_domain_ontology()
        ontology["action_definition_schemas"] = {
            "add soap suds to ceramic plate": {
                "precondition": [
                    "The ceramic plate is not clean",
                    "The ceramic plate is in the sink",
                    "The ceramic plate does not have soap suds",
                    "The dish soap bottle is available",
                ],
                "effect": ["The ceramic plate has soap suds"],
            }
        }
        valid = {
            "action_name": "apply dish soap to ceramic plate",
            "manuality": "unimanual",
            "precondition": list(
                ontology["action_definition_schemas"]
                ["add soap suds to ceramic plate"]["precondition"]
            ),
            "effect": ["The ceramic plate has soap suds"],
        }
        valid["precondition"].pop()
        segment.validate_typed_action_definition_generation(
            target, valid, task_domain_ontology=ontology
        )

    def test_continuous_shared_tissue_cleaning_is_one_coordinated_action(self):
        def nested(hand, start_time, end_time):
            return {
                "hand": hand,
                "start_time": start_time,
                "end_time": end_time,
                "action_type": "manipulation",
                "summary": (
                    f"takes and tensions {hand} side of tissue from tissue box "
                    "while jointly cleaning countertop with tissue"
                ),
                "primary_object": "tissue tissue box countertop and stain",
                "contact_primitives": [
                    f"move_free({hand})",
                    f"make_contact({hand}, tissue)",
                    f"move_object({hand}, tissue)",
                    f"make_contact_tool({hand}, tissue, countertop stain)",
                    f"move_object_tool({hand}, tissue, countertop stain)",
                    f"break_contact_tool({hand}, tissue, countertop stain)",
                    f"move_object({hand}, tissue)",
                    f"break_contact({hand}, tissue)",
                    f"move_free({hand})",
                ],
                "detailed_analysis": {
                    "description": (
                        f"The {hand} hand acquires one side of the tissue and "
                        "maintains contact while both hands clean the countertop."
                    ),
                    "signal": (
                        f"The {hand} hand begins approaching before tissue contact "
                        "and ends after releasing the tissue on the countertop."
                    ),
                    "context": (
                        "The hand contributes continuous two-sided tissue control "
                        "from acquisition through cleaning."
                    ),
                },
            }

        left = nested("left", "00:01", "00:10")
        right = nested("right", "00:01.5", "00:09.5")
        target = {
            "hands": "both",
            "bimanual_type": "coordinated",
            "start_time": "00:01",
            "end_time": "00:10",
            "action_type": "manipulation",
            "summary": (
                "takes tissue from tissue box with both hands and cleans "
                "countertop with tissue"
            ),
            "primary_object": "tissue tissue box countertop and stain",
            "contact_primitives": {
                "left_hand": left["contact_primitives"],
                "right_hand": right["contact_primitives"],
            },
            "unimanual_actions": {
                "left_hand": left,
                "right_hand": right,
            },
            "detailed_analysis": {
                "description": (
                    "Both hands acquire opposite sides of one tissue and keep "
                    "two-sided control while cleaning the countertop."
                ),
                "signal": (
                    "The action starts with the first approach to the tissue box "
                    "and ends after both hands release the tissue."
                ),
                "context": (
                    "The complete compound action removes tissue from its box and "
                    "uses it to clean the countertop."
                ),
            },
            "bimanual_type_rationale": (
                "Both hands simultaneously tension and control opposite sides of "
                "the same flexible tissue; sequential execution cannot reproduce "
                "the required two-sided control."
            ),
        }
        segment.validate_high_level_semantic_segmentation([target])

        wrong_type = copy.deepcopy(target)
        wrong_type["bimanual_type"] = "uncoordinated"
        with self.assertRaisesRegex(ValueError, "contradicts.*uncoordinated"):
            segment.validate_high_level_semantic_segmentation([wrong_type])

        definition = {
            "action_name": (
                "take tissue from tissue box and clean countertop with tissue"
            ),
            "manuality": "bimanual",
            "bimanual_type": "coordinated",
            "precondition": [
                "The tissue is in the tissue box",
                "The countertop is not clean",
            ],
            "effect": [
                "The tissue is not in the tissue box",
                "The countertop is clean",
                "The tissue is not clean",
                "The tissue is on the countertop",
            ],
        }
        segment.validate_typed_action_definition_generation(target, definition)


    def test_hand_predicates_are_removed_before_storage_contract(self):
        target = {
            "hands": "right",
            "action_type": "manipulation",
            "summary": "throw tissue from countertop into trash can",
            "primary_object": "tissue",
        }
        generated = {
            "action_name": "throw tissue from countertop into trash can",
            "manuality": "unimanual",
            "precondition": [
                "The right hand is free",
                "The tissue is on the countertop",
            ],
            "effect": [
                "The tissue is in the trash can",
                "The tissue is not on the countertop",
            ],
        }
        segment.validate_typed_action_definition_generation(target, generated)
        cleaned, removals = (
            segment.remove_hand_related_predicates_from_typed_action_definition(
                generated
            )
        )
        self.assertEqual(len(removals), 1)
        self.assertEqual(cleaned["precondition"], ["The tissue is on the countertop"])
        segment.validate_typed_action_definition_generation(target, cleaned)

    def test_generation_preserves_persistent_identity_from_target_summary(self):
        target = {
            "hands": "left",
            "action_type": "manipulation",
            "summary": "move calibration block from tray to fixture",
            "primary_object": "calibration block",
        }
        wrong = {
            "action_name": "move storage box from tray to fixture",
            "manuality": "unimanual",
            "precondition": ["The storage box is on the tray"],
            "effect": [
                "The storage box is in the fixture",
                "The storage box is not on the tray",
            ],
        }
        with self.assertRaisesRegex(ValueError, "stable primary object identity"):
            segment.validate_typed_action_definition_generation(target, wrong)

        correct = {
            "action_name": "move calibration block from tray to fixture",
            "manuality": "unimanual",
            "precondition": ["The calibration block is on the tray"],
            "effect": [
                "The calibration block is in the fixture",
                "The calibration block is not on the tray",
            ],
        }
        segment.validate_typed_action_definition_generation(target, correct)

    def test_preflight_and_domain_loader_fail_closed(self):
        with tempfile.TemporaryDirectory() as data_dir:
            os.mkdir(os.path.join(data_dir, "T1_processed"))
            with self.assertRaisesRegex(RuntimeError, "preflight failed"):
                segment.segment_video_hierarchically_async(
                    data_dir=data_dir,
                    output_name="segments",
                    manual_contact_version_name="manual",
                    max_concurrency=1,
                )

        with tempfile.TemporaryDirectory() as data_dir:
            os.mkdir(os.path.join(data_dir, "T1_processed"))
            os.mkdir(os.path.join(data_dir, "semantic"))
            os.mkdir(os.path.join(data_dir, "operators"))
            with self.assertRaisesRegex(ValueError, "generation manifest is required"):
                segment.normalize_action_descriptions_async(
                    data_dir=data_dir,
                    segmentation_version_name="semantic",
                    operator_version_name="operators",
                    max_concurrency=1,
                )

        with tempfile.TemporaryDirectory() as data_dir:
            os.mkdir(os.path.join(data_dir, "T1_processed"))
            os.mkdir(os.path.join(data_dir, "semantic"))
            os.mkdir(os.path.join(data_dir, "operators"))
            with self.assertRaisesRegex(ValueError, "Missing action-definition generation manifest"):
                segment._load_typed_normalized_domain_inputs(
                    data_dir, "semantic", "operators"
                )

    def test_generation_retry_exhaustion_raises_stage_failure(self):
        target = {
            "hands": "right",
            "action_type": "manipulation",
            "summary": "throw tissue from countertop into trash can",
            "primary_object": "tissue",
        }
        with tempfile.TemporaryDirectory() as data_dir:
            os.mkdir(os.path.join(data_dir, "T1_processed"))
            os.mkdir(os.path.join(data_dir, "test_semantic"))
            with open(os.path.join(data_dir, "test_semantic", "T1.json"), "w") as file:
                json.dump([target], file)
            _write_general_purpose_segmentation_manifest(
                data_dir, "test", ["T1"]
            )

            with mock.patch.object(
                segment,
                "get_chat_completions",
                side_effect=RuntimeError("synthetic API failure"),
            ) as api_call, contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaisesRegex(
                    RuntimeError, "generation failed for 1 video"
                ):
                    segment.generate_action_description_async(
                        data_dir=data_dir,
                        segmentation_version_name="test_semantic",
                        operator_version_name="operators",
                        writer_engine="gpt-5.6-sol",
                        max_concurrency=1,
                    )
            self.assertEqual(api_call.call_count, 20)
            self.assertTrue(
                os.path.exists(
                    os.path.join(
                        data_dir, "generate_action_description_error_logs.txt"
                    )
                )
            )

    def test_generation_retry_repairs_previous_json_in_place(self):
        target = {
            "hands": "right",
            "action_type": "manipulation",
            "summary": "throw tissue from countertop into trash can",
            "primary_object": "tissue",
        }
        invalid = {
            "action_name": "throw dirty tissue from countertop into trash can",
            "manuality": "unimanual",
            "precondition": ["The tissue is on the countertop"],
            "effect": [
                "The tissue is in the trash can",
                "The tissue is not on the countertop",
            ],
        }
        valid = copy.deepcopy(invalid)
        valid["action_name"] = "throw tissue from countertop into trash can"

        with tempfile.TemporaryDirectory() as data_dir:
            os.mkdir(os.path.join(data_dir, "T1_processed"))
            os.mkdir(os.path.join(data_dir, "test_semantic"))
            with open(os.path.join(data_dir, "test_semantic", "T1.json"), "w") as file:
                json.dump([target], file)
            _write_general_purpose_segmentation_manifest(
                data_dir, "test", ["T1"]
            )

            with mock.patch.object(
                segment,
                "get_chat_completions",
                side_effect=[
                    [f"```json\n{json.dumps(invalid)}\n```"],
                    [f"```json\n{json.dumps(valid)}\n```"],
                ],
            ) as api_call, mock.patch.object(
                segment,
                "audit_and_repair_typed_action_definition_sequences",
                return_value={"all_videos_pass": True},
            ), contextlib.redirect_stdout(io.StringIO()):
                segment.generate_action_description_async(
                    data_dir=data_dir,
                    segmentation_version_name="test_semantic",
                    operator_version_name="operators",
                    writer_engine="gpt-5.6-sol",
                    max_concurrency=1,
                )

            self.assertEqual(api_call.call_count, 2)
            repair_prompt = api_call.call_args_list[1].args[0][0]["content"]
            self.assertIn("Previous Attempt JSON To Repair", repair_prompt)
            self.assertIn("throw dirty tissue", repair_prompt)
            self.assertIn("embeds mutable state", repair_prompt)

    def test_action_definition_sequence_chainability(self):
        semantic_segments = [
            {
                "hands": "right",
                "action_type": "manipulation",
                "summary": "open cabinet door",
                "primary_object": "cabinet door",
            },
            {
                "hands": "right",
                "action_type": "manipulation",
                "summary": "close cabinet door",
                "primary_object": "cabinet door",
            },
        ]
        operators = [
            {
                "action_name": "open cabinet door",
                "manuality": "unimanual",
                "precondition": ["The cabinet door is closed"],
                "effect": ["The cabinet door is open"],
            },
            {
                "action_name": "close cabinet door",
                "manuality": "unimanual",
                "precondition": ["The cabinet door is open"],
                "effect": ["The cabinet door is closed"],
            },
        ]
        report = segment.validate_typed_action_definition_sequence(
            semantic_segments, operators
        )
        self.assertTrue(report["chainable"])
        self.assertEqual(
            report["transitions"][1]["preconditions"][0]["satisfied_by"],
            "operator[0].effect[0]",
        )

        broken = copy.deepcopy(operators)
        broken[1]["precondition"] = ["The cabinet door is closed"]
        with self.assertRaisesRegex(ValueError, "not chainable"):
            segment.validate_typed_action_definition_sequence(
                semantic_segments, broken
            )

    def test_action_chain_allows_untouched_initial_state_facts(self):
        semantic_segments = [
            {
                "hands": "right",
                "action_type": "manipulation",
                "summary": "open cabinet door",
                "primary_object": "cabinet door",
            },
            {
                "hands": "right",
                "action_type": "manipulation",
                "summary": "throw tissue from countertop into trash can",
                "primary_object": "tissue",
            },
        ]
        operators = [
            {
                "action_name": "open cabinet door",
                "manuality": "unimanual",
                "precondition": ["The cabinet door is closed"],
                "effect": ["The cabinet door is open"],
            },
            {
                "action_name": "throw tissue from countertop into trash can",
                "manuality": "unimanual",
                "precondition": ["The tissue is on the countertop"],
                "effect": [
                    "The tissue is in the trash can",
                    "The tissue is not on the countertop",
                ],
            },
        ]
        report = segment.validate_typed_action_definition_sequence(
            semantic_segments, operators
        )
        self.assertEqual(
            report["transitions"][1]["preconditions"][0]["satisfied_by"],
            "initial_state",
        )

    def test_async_segmentation_has_no_scenario_name_heuristics(self):
        source = inspect.getsource(segment.segment_video_hierarchically_async)
        self.assertNotIn('"boil" in data_dir', source)
        self.assertNotIn('"instant" in data_dir', source)
        self.assertIn("validate_high_level_semantic_segmentation", source)
        self.assertIn("_write_json_atomically", source)

    def test_atomic_bundle_serializes_all_files_and_commits_manifest_last(self):
        with tempfile.TemporaryDirectory() as data_dir:
            first_path = os.path.join(data_dir, "first.json")
            second_path = os.path.join(data_dir, "second.json")
            manifest_path = os.path.join(data_dir, "manifest.json")
            items = [
                (first_path, {"first": 1}),
                (second_path, {"second": 2}),
                (manifest_path, {"complete": True}),
            ]
            real_replace = os.replace
            replaced_destinations = []

            def recording_replace(source, destination):
                replaced_destinations.append(destination)
                real_replace(source, destination)

            with mock.patch.object(
                segment.os, "replace", side_effect=recording_replace
            ):
                segment._write_json_bundle_atomically(items, manifest_path)
            self.assertEqual(replaced_destinations[-1], manifest_path)
            self.assertTrue(all(os.path.exists(path) for path, _ in items))

        with tempfile.TemporaryDirectory() as data_dir:
            first_path = os.path.join(data_dir, "first.json")
            manifest_path = os.path.join(data_dir, "manifest.json")
            with mock.patch.object(
                segment.json,
                "dump",
                side_effect=[None, RuntimeError("synthetic serialization failure")],
            ):
                with self.assertRaisesRegex(RuntimeError, "serialization failure"):
                    segment._write_json_bundle_atomically(
                        [
                            (first_path, {"first": 1}),
                            (manifest_path, {"complete": True}),
                        ],
                        manifest_path,
                    )
            self.assertFalse(os.path.exists(first_path))
            self.assertFalse(os.path.exists(manifest_path))
            self.assertFalse(os.path.exists(f"{first_path}.tmp"))
            self.assertFalse(os.path.exists(f"{manifest_path}.tmp"))


if __name__ == "__main__":
    unittest.main()
