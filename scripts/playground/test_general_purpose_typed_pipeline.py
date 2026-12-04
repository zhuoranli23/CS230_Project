import ast
import inspect
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from scripts.playground import segment
from scripts.playground import audit_semantic_video
from paw.foundation_model.prompts import operator_generation
from paw.foundation_model.prompts import temporal_segmentation


class GeneralPurposeTypedPipelineTests(unittest.TestCase):
    def test_openable_transition_parser_is_domain_agnostic(self):
        self.assertEqual(
            ("inspection hatch", "open"),
            segment._openable_state_transition(
                "open the inspection hatch and insert the calibration sample"
            ),
        )
        self.assertEqual(
            ("inspection hatch", "closed"),
            segment._openable_state_transition("close inspection hatch"),
        )
        self.assertIsNone(
            segment._openable_state_transition(
                "move the closed inspection hatch to the workbench"
            )
        )

    def test_active_pipeline_functions_have_no_task_domain_literals(self):
        active_functions = (
            segment.run_general_purpose_typed_bimanual_pipeline,
            segment.segment_video_hierarchically_async,
            segment.generate_action_description_async,
            segment.normalize_action_descriptions_async,
            segment.unify_action_descriptions,
            segment.unify_all_actions,
            segment._openable_state_transition,
        )
        source = "\n".join(inspect.getsource(function) for function in active_functions)
        forbidden = {
            "ceramic plate",
            "food container",
            "fridge",
            "countertop",
            "dish rack",
            "soap suds",
            "tissue box",
            "trash can",
        }
        self.assertEqual(
            [], sorted(term for term in forbidden if term in source.casefold())
        )

    def test_current_prompts_format_without_domain_examples(self):
        temporal_segmentation.low_level_contact_segmentation_general_purpose.format(
            object_vocabulary="{}",
            domain_examples="{}",
            hand_object_contact_annotation="[]",
            object_object_contact_annotation="[]",
        )
        temporal_segmentation.high_level_semantic_action_segmentation_bimanual_general_purpose.format(
            object_vocabulary="{}",
            domain_examples="{}",
            hand_object_contact_annotation="[]",
            object_object_contact_annotation="[]",
            unimanual_contact_episodes="{}",
            contact_primitives="{}",
        )
        operator_generation.zhuoran_prompt_general_purpose_typed_bimanual_operator_generation.format(
            domain_examples="{}", input="{}"
        )
        operator_generation.zhuoran_prompt_general_purpose_typed_predicate_normalization.format(
            input="{}"
        )
        operator_generation.zhuoran_prompt_general_purpose_typed_predicate_equivalence_grouping.format(
            domain_examples="{}",
            target_predicate="The component is aligned.",
            candidate_groups_json="[]",
        )
        operator_generation.zhuoran_prompt_general_purpose_typed_action_equivalence_grouping.format(
            domain_examples="{}",
            target_action_json="{}",
            candidate_groups_json="[]",
        )
        operator_generation.zhuoran_prompt_general_purpose_typed_action_cross_group_consolidation.format(
            group_records_json="[]",
            serial_separation_constraints_json="[]",
        )
        operator_generation.zhuoran_prompt_general_purpose_typed_action_residual_duplicate_audit.format(
            group_records_json="[]",
            serial_separation_constraints_json="[]",
        )
        operator_generation.zhuoran_prompt_general_purpose_typed_action_group_partition.format(
            domain_examples="{}",
            group_members_json="[]",
            serial_separation_constraints_json="[]",
        )

    def test_current_prompts_have_no_kitchen_specific_examples(self):
        prompts = "\n".join(
            [
                temporal_segmentation.low_level_contact_segmentation_general_purpose,
                temporal_segmentation.high_level_semantic_action_segmentation_bimanual_general_purpose,
                operator_generation.zhuoran_prompt_general_purpose_typed_bimanual_operator_generation,
                operator_generation.zhuoran_prompt_general_purpose_typed_action_sequence_audit,
                operator_generation.zhuoran_prompt_general_purpose_typed_predicate_normalization,
                operator_generation.zhuoran_prompt_general_purpose_typed_predicate_equivalence_grouping,
                operator_generation.zhuoran_prompt_general_purpose_typed_predicate_canonical_selection,
                operator_generation.zhuoran_prompt_general_purpose_typed_action_equivalence_grouping,
                operator_generation.zhuoran_prompt_general_purpose_typed_action_cross_group_consolidation,
                operator_generation.zhuoran_prompt_general_purpose_typed_action_residual_duplicate_audit,
                operator_generation.zhuoran_prompt_general_purpose_typed_action_group_partition,
                operator_generation.zhuoran_prompt_general_purpose_typed_action_canonical_selection,
            ]
        ).casefold()
        forbidden = {
            "ceramic plate",
            "food container",
            "fridge",
            "countertop",
            "dish rack",
            "soap suds",
            "tissue box",
            "trash can",
        }
        self.assertEqual([], sorted(term for term in forbidden if term in prompts))

    def test_action_generation_and_audit_bound_principal_subgoals_to_summary(self):
        generation_prompt = (
            operator_generation.zhuoran_prompt_general_purpose_typed_bimanual_operator_generation
        )
        audit_prompt = (
            operator_generation.zhuoran_prompt_general_purpose_typed_action_sequence_audit
        )
        self.assertIn("authoritative boundary", generation_prompt)
        self.assertIn("no added", generation_prompt)
        self.assertIn("authoritative\n   inventory", audit_prompt)
        self.assertIn("additional independent task verb/outcome", audit_prompt)

    def test_video_audit_is_generic_without_explicit_examples(self):
        prompt = audit_semantic_video._audit_prompt(
            "trial",
            1,
            [],
            [],
            {"left_hand": [], "right_hand": []},
            "",
        ).casefold()
        forbidden = {
            "ceramic plate",
            "food container",
            "fridge",
            "countertop",
            "dish rack",
            "tissue box",
            "trash can",
        }
        self.assertEqual([], sorted(term for term in forbidden if term in prompt))
        self.assertIn("egocentric videos", prompt)
        self.assertIn("target-directed body/camera motion", prompt)
        self.assertIn("do not propose a tighter", prompt)
        self.assertIn("acquisition-only label is incorrect", prompt)
        self.assertIn("supporting/stabilizing hand", prompt)
        self.assertIn("archived_sanity_reference", prompt)
        explicit = audit_semantic_video._audit_prompt(
            "trial",
            1,
            [],
            [],
            {"left_hand": [], "right_hand": []},
            '{"example_object": "calibration block"}',
        )
        self.assertIn("calibration block", explicit)
        self.assertIn("non-exhaustive context", explicit)

        with_reference = audit_semantic_video._audit_prompt(
            "trial",
            2,
            [],
            [],
            {"left_hand": [], "right_hand": []},
            "",
            [
                {
                    "hands": "right",
                    "start_time": "00:01",
                    "end_time": "00:02",
                    "action_type": "manipulation",
                    "summary": "Apply lubricant to bearing",
                    "primary_object": "lubricant, bearing",
                }
            ],
        )
        self.assertIn("Apply lubricant to bearing", with_reference)
        self.assertIn("Never copy it blindly", with_reference)

    def test_object_vocabulary_is_annotation_only(self):
        with tempfile.TemporaryDirectory() as temporary_dir:
            annotation_dir = os.path.join(temporary_dir, "manual")
            os.makedirs(annotation_dir)
            annotations = [
                {
                    "type": "hand-object",
                    "hand": "left",
                    "objects": ["calibration block"],
                    "start": "00:01",
                    "end": "00:02",
                },
                {
                    "type": "object-object",
                    "objects": ["calibration block", "fixture base"],
                    "start": "00:02",
                    "end": "00:03",
                },
            ]
            annotation_path = os.path.join(
                annotation_dir, "trial_contact_manual.json"
            )
            with open(annotation_path, "w") as file:
                json.dump(annotations, file)
            vocabulary = segment.build_temporal_segmentation_object_vocabulary(
                temporary_dir, "manual"
            )
            self.assertEqual(
                ["calibration block", "fixture base"],
                vocabulary["canonical_object_names"],
            )
            self.assertEqual(
                vocabulary["canonical_object_names"],
                vocabulary["annotation_observed_object_names"],
            )

    def test_optional_examples_reject_hidden_catalogs_recursively(self):
        with tempfile.TemporaryDirectory() as temporary_dir:
            path = os.path.join(temporary_dir, "examples.json")
            with open(path, "w") as file:
                json.dump(
                    {
                        "examples": [
                            {
                                "nested": {
                                    "canonical_actions": ["hidden action"]
                                }
                            }
                        ]
                    },
                    file,
                )
            with self.assertRaisesRegex(ValueError, "canonical_actions"):
                segment._load_optional_domain_examples(path)

    def test_semantic_review_feedback_is_explicit_and_video_scoped(self):
        with tempfile.TemporaryDirectory() as temporary_dir:
            path = os.path.join(temporary_dir, "review.json")
            with open(path, "w") as file:
                json.dump(
                    {
                        "provenance": {"source": "frame review"},
                        "videos": {
                            "trial_a": [
                                {
                                    "segment_index": 2,
                                    "feedback": (
                                        "Frames show material emitted from the tool "
                                        "onto the target; name the task outcome."
                                    ),
                                }
                            ]
                        },
                    },
                    file,
                )
            feedback, fingerprint, resolved = (
                segment._load_optional_semantic_review_feedback(path)
            )
            self.assertEqual(2, feedback["trial_a"][0]["segment_index"])
            self.assertEqual(segment._sha256_file(path), fingerprint)
            self.assertEqual(os.path.abspath(path), resolved)

            rendered = segment._with_semantic_review_feedback(
                "BASE PROMPT",
                "trial_a",
                feedback["trial_a"],
                [{"summary": "Pick up tool"}],
            )
            self.assertIn("trial_a", rendered)
            self.assertIn("material emitted from the tool", rendered)
            self.assertIn("Pick up tool", rendered)
            self.assertIn("Preserve every unaffected segment", rendered)

    def test_semantic_review_feedback_rejects_exact_output_injection(self):
        with tempfile.TemporaryDirectory() as temporary_dir:
            path = os.path.join(temporary_dir, "review.json")
            with open(path, "w") as file:
                json.dump(
                    {
                        "videos": {
                            "trial": [
                                {
                                    "segment_index": 0,
                                    "feedback": "Revise the observed outcome.",
                                    "exact_output": {"summary": "Injected answer"},
                                }
                            ]
                        }
                    },
                    file,
                )
            with self.assertRaisesRegex(ValueError, "exact output"):
                segment._load_optional_semantic_review_feedback(path)

    def test_mutable_identity_check_distinguishes_clean_action_verb(self):
        valid_action_names = (
            "clean the stain on the work surface",
            "pull the cloth to help clean the stain",
            "wipe and clean component surface",
        )
        for action_name in valid_action_names:
            self.assertIsNone(
                segment._find_action_name_identity_state_modifier(action_name),
                action_name,
            )
        for action_name in (
            "move dirty component into bin",
            "place clean component on rack",
            "pick up wet cloth",
        ):
            self.assertIsNotNone(
                segment._find_action_name_identity_state_modifier(action_name),
                action_name,
            )

    def test_legacy_ontology_is_never_auto_discovered_and_rejects_schemas(self):
        with tempfile.TemporaryDirectory() as temporary_dir:
            path = os.path.join(
                temporary_dir, "task_domain_object_vocabulary.json"
            )
            with open(path, "w") as file:
                json.dump(
                    {
                        "version": "forbidden",
                        "canonical_objects": ["component"],
                        "aliases": {},
                        "pre_rewrites": [],
                        "post_rewrites": [],
                        "forbidden_phrases": [],
                        "action_definition_schemas": {
                            "align component": {
                                "precondition": [
                                    "It is not that the component is aligned."
                                ],
                                "effect": ["The component is aligned."],
                            }
                        },
                    },
                    file,
                )
            ontology, resolved_path = segment._load_task_domain_ontology(
                temporary_dir
            )
            self.assertEqual(segment._empty_task_domain_ontology(), ontology)
            self.assertIsNone(resolved_path)
            with self.assertRaisesRegex(
                ValueError, "may not predefine the generated domain model"
            ):
                segment._load_task_domain_ontology(temporary_dir, path)

    def test_semantic_sequence_audit_response_requires_complete_pass_contract(self):
        valid = {
            "audited_indices": [0, 1],
            "reviews": [
                {
                    "index": 0,
                    "verdict": "pass",
                    "issues": [],
                    "evidence": "The transition is complete.",
                },
                {
                    "index": 1,
                    "verdict": "needs_correction",
                    "issues": ["A required producer effect is missing."],
                    "evidence": "The next action consumes the missing state.",
                },
            ],
            "overall_verdict": "needs_correction",
        }
        self.assertEqual(
            valid,
            segment._validate_action_sequence_semantic_audit_response(valid, 2),
        )
        invalid = json.loads(json.dumps(valid))
        invalid["overall_verdict"] = "pass"
        with self.assertRaisesRegex(ValueError, "disagrees with reviews"):
            segment._validate_action_sequence_semantic_audit_response(
                invalid, 2
            )

    def test_explicit_examples_may_add_auditable_object_names(self):
        base = {
            "source": "converted_manual_contact_annotations",
            "canonical_object_names": ["calibration block"],
            "annotation_observed_object_names": ["calibration block"],
        }
        extended = segment._extend_object_vocabulary_with_explicit_examples(
            base,
            {"additional_object_names": ["fixture base"]},
        )
        self.assertEqual(
            ["calibration block", "fixture base"],
            extended["canonical_object_names"],
        )
        self.assertEqual(
            ["calibration block"],
            extended["annotation_observed_object_names"],
        )
        self.assertEqual(
            "converted_manual_contact_annotations+explicit_user_examples",
            extended["source"],
        )

    def test_explicit_object_aliases_are_generic_and_validator_visible(self):
        vocabulary = {
            "canonical_object_names": ["assembly table", "fixture base"],
        }
        examples = {
            "object_naming_conventions": {
                "required_aliases": {
                    "work bench": "assembly table",
                    "jig": "fixture base",
                    "remaining fixture base": "fixture base",
                }
            }
        }
        source = {
            "summary": "Move the remaining jig from the work bench",
            "detailed_analysis": {
                "description": "The jig leaves the work bench."
            },
        }
        canonical = segment._apply_explicit_object_aliases(
            source, examples, vocabulary
        )
        self.assertEqual(
            "Move the fixture base from the assembly table",
            canonical["summary"],
        )
        self.assertEqual(
            "The fixture base leaves the assembly table.",
            canonical["detailed_analysis"]["description"],
        )
        context = segment._closed_object_vocabulary_validation_context(
            vocabulary, examples
        )
        self.assertEqual(
            ["remaining fixture base", "work bench", "jig"],
            context["forbidden_phrases"],
        )

    def test_explicit_object_alias_target_must_be_in_closed_vocabulary(self):
        with self.assertRaisesRegex(ValueError, "unknown targets"):
            segment._apply_explicit_object_aliases(
                "the jig",
                {
                    "object_naming_conventions": {
                        "required_aliases": {"jig": "unknown fixture"}
                    }
                },
                {"canonical_object_names": ["fixture base"]},
            )

    def test_explicit_object_aliases_restart_after_overlapping_replacement(self):
        vocabulary = {
            "canonical_object_names": [
                "material",
                "material container",
                "sheet",
                "sheet holder",
            ],
        }
        examples = {
            "object_naming_conventions": {
                "required_aliases": {
                    "residual material": "material",
                    "storage container": "material container",
                    "material storage container": "material container",
                }
            }
        }
        canonical = segment._apply_explicit_object_aliases(
            "Move the residual material storage container.",
            examples,
            vocabulary,
        )
        self.assertEqual("Move the material container.", canonical)
        collapsed = segment._apply_explicit_object_aliases(
            "The sheet hangs from the sheet sheet holder.",
            examples,
            vocabulary,
        )
        self.assertEqual("The sheet hangs from the sheet holder.", collapsed)

    def test_action_equivalence_ignores_execution_metadata(self):
        unimanual = {
            "action_name": "align component in fixture",
            "manuality": "unimanual",
            "precondition": ["It is not that the component is aligned."],
            "effect": ["The component is aligned."],
        }
        coordinated = {
            "action_name": "align component in fixture",
            "manuality": "bimanual",
            "bimanual_type": "coordinated",
            "precondition": ["It is not that the component is aligned."],
            "effect": ["The component is aligned."],
        }
        nested = {
            "source_hand": "right",
            **unimanual,
        }
        self.assertEqual(
            segment._action_semantic_payload(unimanual),
            segment._action_semantic_payload(coordinated),
        )
        self.assertEqual(
            segment._action_semantic_payload(unimanual),
            segment._action_semantic_payload(nested),
        )

    def test_material_application_summary_requires_explicit_target(self):
        context = {
            "canonical_objects": ["lubricant", "dispenser", "bearing"],
            "forbidden_phrases": [],
        }
        action = {
            "summary": "Dispense lubricant from the dispenser",
            "primary_object": "lubricant, dispenser, bearing",
        }
        errors = []
        segment._validate_semantic_text_contract(
            action, "semantic[0]", context, errors
        )
        self.assertTrue(
            any("recipient or target" in error for error in errors), errors
        )

        action["summary"] = "Dispense lubricant from the dispenser onto the bearing"
        errors = []
        segment._validate_semantic_text_contract(
            action, "semantic[0]", context, errors
        )
        self.assertEqual([], errors)

    def test_material_transfer_keeps_container_identity_stable(self):
        context = {
            "canonical_objects": ["lubricant", "lubricant bottle", "bearing"],
            "forbidden_phrases": [],
        }
        action = {
            "summary": (
                "Pour the lubricant bottle from the workbench onto the bearing"
            ),
            "primary_object": "lubricant bottle, bearing",
        }
        errors = []
        segment._validate_semantic_text_contract(
            action, "semantic[0]", context, errors
        )
        self.assertTrue(
            any("container/dispenser" in error for error in errors), errors
        )

        action["summary"] = (
            "Pour lubricant from the lubricant bottle onto the bearing"
        )
        action["primary_object"] = "lubricant, lubricant bottle, bearing"
        errors = []
        segment._validate_semantic_text_contract(
            action, "semantic[0]", context, errors
        )
        self.assertEqual([], errors)

    def test_complete_episode_rejects_acquisition_only_summary_when_use_is_evidenced(self):
        context = {
            "canonical_objects": ["lubricant dispenser", "bearing"],
            "forbidden_phrases": [],
        }
        action = {
            "summary": "Pick up the lubricant dispenser",
            "primary_object": "lubricant dispenser",
            "detailed_analysis": {
                "description": (
                    "The hand picks up the dispenser and applies lubricant "
                    "onto the bearing before release."
                ),
                "signal": "Contact begins and later ends.",
                "context": "Lubricating the bearing.",
            },
        }
        errors = []
        segment._validate_semantic_text_contract(
            action, "semantic[0]", context, errors
        )
        self.assertTrue(any("acquisition" in error for error in errors), errors)

        action["summary"] = (
            "Apply lubricant from the lubricant dispenser onto the bearing"
        )
        action["primary_object"] = "lubricant dispenser, bearing"
        errors = []
        segment._validate_semantic_text_contract(
            action, "semantic[0]", context, errors
        )
        self.assertEqual([], errors)

    def test_genuine_acquisition_only_episode_remains_valid(self):
        context = {
            "canonical_objects": ["component", "workbench"],
            "forbidden_phrases": [],
        }
        action = {
            "summary": "Pick up component from workbench",
            "primary_object": "component, workbench",
            "detailed_analysis": {
                "description": "The hand picks up and carries the component.",
                "signal": "The hand contacts and lifts the component.",
                "context": "Acquiring the component for a later action.",
            },
        }
        errors = []
        segment._validate_semantic_text_contract(
            action, "semantic[0]", context, errors
        )
        self.assertEqual([], errors)

    def test_supporting_hand_must_not_copy_coordinated_parent_summary(self):
        left_primitives = [
            "move_free(left)",
            "make_contact(left, workpiece)",
            "move_object(left, workpiece)",
            "break_contact(left, workpiece)",
            "move_free(left)",
        ]
        right_primitives = [
            "move_free(right)",
            "make_contact(right, cutting tool)",
            "move_object(right, cutting tool)",
            "break_contact(right, cutting tool)",
            "move_free(right)",
        ]
        analysis = lambda description, context: {
            "description": description,
            "signal": "The hand approaches, contacts, releases, and withdraws.",
            "context": context,
        }
        action = {
            "hands": "both",
            "bimanual_type": "coordinated",
            "start_time": "00:00",
            "end_time": "00:10",
            "action_type": "manipulation",
            "summary": "Cut the workpiece with the cutting tool",
            "primary_object": "workpiece, cutting tool",
            "contact_primitives": {
                "left_hand": left_primitives,
                "right_hand": right_primitives,
            },
            "unimanual_actions": {
                "left_hand": {
                    "hand": "left",
                    "start_time": "00:00",
                    "end_time": "00:09",
                    "action_type": "manipulation",
                    "summary": "Cut the workpiece with the cutting tool",
                    "primary_object": "workpiece",
                    "contact_primitives": left_primitives,
                    "detailed_analysis": analysis(
                        "The left hand holds and stabilizes the workpiece.",
                        "Supporting the workpiece during cutting.",
                    ),
                },
                "right_hand": {
                    "hand": "right",
                    "start_time": "00:01",
                    "end_time": "00:10",
                    "action_type": "manipulation",
                    "summary": "Cut the workpiece with the cutting tool",
                    "primary_object": "cutting tool",
                    "contact_primitives": right_primitives,
                    "detailed_analysis": analysis(
                        "The right hand cuts the workpiece with the cutting tool.",
                        "Performing the cutting operation.",
                    ),
                },
            },
            "detailed_analysis": analysis(
                "The left hand stabilizes the workpiece while the right hand cuts it.",
                "Cutting the workpiece.",
            ),
            "bimanual_type_rationale": (
                "The actions cannot be executed sequentially with the same "
                "outcome because the left hand provides continuous "
                "stabilization while the right hand cuts."
            ),
        }
        with self.assertRaisesRegex(ValueError, "supporting/stabilizing"):
            segment.validate_high_level_semantic_segmentation([action])

        action["unimanual_actions"]["left_hand"]["summary"] = (
            "Stabilize the workpiece during cutting"
        )
        segment.validate_high_level_semantic_segmentation([action])

    def test_transfer_summary_accepts_source_in_preceding_acquisition_clause(self):
        context = {
            "canonical_objects": ["component", "workbench", "bin"],
            "forbidden_phrases": [],
        }
        action = {
            "summary": (
                "Pick up component from workbench and throw component into bin"
            ),
            "primary_object": "component, workbench, bin",
        }
        errors = []
        segment._validate_semantic_text_contract(
            action, "semantic[0]", context, errors
        )
        self.assertEqual([], errors)

    def test_coordinated_rationale_accepts_natural_dependency_wording(self):
        evidence = segment._bimanual_rationale_evidence(
            "One hand provides continuous stabilization while the other applies "
            "force; sequential execution is impossible without that support."
        )
        self.assertTrue(evidence["serialization_failure"])
        self.assertTrue(evidence["simultaneous_dependency"])
        self.assertFalse(evidence["serialization_success"])

    def test_semantic_summary_distinguishes_state_changing_verb_from_identity(self):
        context = {
            "canonical_objects": ["mark", "component"],
            "forbidden_phrases": [],
        }
        action = {
            "summary": "Clean mark from component",
            "primary_object": "mark, component",
        }
        errors = []
        segment._validate_semantic_text_contract(
            action, "semantic[0]", context, errors
        )
        self.assertEqual([], errors)

        action["summary"] = "Move clean component from station to fixture"
        errors = []
        segment._validate_semantic_text_contract(
            action, "semantic[0]", context, errors
        )
        self.assertTrue(
            any("mutable state" in error for error in errors), errors
        )

    def test_production_entrypoints_do_not_reach_legacy_domain_injection(self):
        source_path = Path(segment.__file__)
        source = source_path.read_text()
        tree = ast.parse(source)
        functions = {
            node.name: node
            for node in tree.body
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        }
        calls = {
            name: {
                call.func.id
                for call in ast.walk(node)
                if isinstance(call, ast.Call)
                and isinstance(call.func, ast.Name)
                and call.func.id in functions
            }
            for name, node in functions.items()
        }
        roots = {
            "segment_video_hierarchically_async",
            "generate_action_description_async",
            "normalize_action_descriptions_async",
            "unify_action_descriptions",
            "unify_all_actions",
            "visualization_temporal_segmentation",
        }
        reachable = set()
        stack = list(roots)
        while stack:
            function_name = stack.pop()
            if function_name in reachable:
                continue
            reachable.add(function_name)
            stack.extend(calls.get(function_name, set()))

        forbidden_functions = {
            "_load_task_domain_ontology",
            "_canonicalize_domain_text",
            "_canonicalize_action_name",
            "_canonicalize_video_operators_for_domain",
            "_validate_domain_canonicalized_operators",
        }
        self.assertEqual(set(), reachable & forbidden_functions)

    def test_general_purpose_runner_scopes_explicit_examples_to_upstream(self):
        with tempfile.TemporaryDirectory() as temporary_dir:
            examples_path = os.path.join(temporary_dir, "examples.json")
            with open(examples_path, "w") as file:
                json.dump(
                    {
                        "additional_object_names": [],
                        "object_naming_conventions": {
                            "required_aliases": {}
                        },
                    },
                    file,
                )
            with mock.patch.object(
                segment, "batch_extract_video_frames"
            ), mock.patch.object(
                segment, "generate_video_from_frames"
            ), mock.patch.object(
                segment, "compress_videos"
            ), mock.patch.object(
                segment, "compress_and_downsample_videos"
            ), mock.patch.object(
                segment, "segment_video_hierarchically_async"
            ) as segmentation, mock.patch.object(
                segment, "generate_action_description_async"
            ) as generation, mock.patch.object(
                segment, "normalize_action_descriptions_async"
            ) as normalization, mock.patch.object(
                segment, "unify_action_descriptions"
            ) as predicate_unification, mock.patch.object(
                segment, "unify_all_actions"
            ) as action_unification, mock.patch.object(
                segment, "visualization_temporal_segmentation"
            ):
                segment.run_general_purpose_typed_bimanual_pipeline(
                    data_dir=temporary_dir,
                    pipeline_stage="all",
                    domain_examples_path=examples_path,
                )
            self.assertEqual(
                examples_path,
                segmentation.call_args.kwargs["domain_examples_path"],
            )
            self.assertEqual(
                examples_path,
                generation.call_args.kwargs["domain_examples_path"],
            )
            self.assertNotIn(
                "domain_examples_path", normalization.call_args.kwargs
            )
            self.assertNotIn(
                "domain_examples_path", predicate_unification.call_args.kwargs
            )
            self.assertNotIn(
                "domain_examples_path", action_unification.call_args.kwargs
            )


if __name__ == "__main__":
    unittest.main()
