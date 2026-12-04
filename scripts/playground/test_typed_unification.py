import copy
import json
import os
import re
import tempfile
import unittest
from unittest import mock

from scripts.playground import segment
from src.paw.foundation_model.prompts.operator_generation import (
    zhuoran_prompt_general_purpose_typed_action_canonical_selection,
    zhuoran_prompt_general_purpose_typed_action_cross_group_consolidation,
    zhuoran_prompt_general_purpose_typed_action_equivalence_grouping,
    zhuoran_prompt_general_purpose_typed_action_group_partition,
    zhuoran_prompt_general_purpose_typed_action_residual_duplicate_audit,
    zhuoran_prompt_general_purpose_typed_predicate_canonical_selection,
    zhuoran_prompt_general_purpose_typed_predicate_equivalence_grouping,
)


def _unimanual_target(summary):
    return {
        "hands": "right",
        "action_type": "manipulation",
        "summary": summary,
        "primary_object": "faucet",
    }


def _operator(action_name, precondition, effect):
    return {
        "action_name": action_name,
        "manuality": "unimanual",
        "precondition": precondition,
        "effect": effect,
    }


def _json_after_marker(text, marker):
    tail = text.split(marker, 1)[1].lstrip()
    value, _ = json.JSONDecoder().raw_decode(tail)
    return value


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


class TypedUnificationTest(unittest.TestCase):
    def test_prompt_rendering_and_examples(self):
        prompts = (
            zhuoran_prompt_general_purpose_typed_predicate_equivalence_grouping.format(
                target_predicate="The faucet is on.",
                candidate_groups_json="[]",
                domain_examples="{}",
            ),
            zhuoran_prompt_general_purpose_typed_predicate_canonical_selection.format(
                group_members_json="[]"
            ),
            zhuoran_prompt_general_purpose_typed_action_equivalence_grouping.format(
                target_action_json="{}",
                candidate_groups_json="[]",
                domain_examples="{}",
            ),
            zhuoran_prompt_general_purpose_typed_action_cross_group_consolidation.format(
                group_records_json="[]",
                serial_separation_constraints_json="[]",
            ),
            zhuoran_prompt_general_purpose_typed_action_residual_duplicate_audit.format(
                group_records_json="[]",
                serial_separation_constraints_json="[]",
            ),
            zhuoran_prompt_general_purpose_typed_action_canonical_selection.format(
                group_members_json="[]"
            ),
        )
        parsed_blocks = 0
        for prompt in prompts:
            for block in re.findall(
                r"```json\s*(.*?)\s*```", prompt, flags=re.DOTALL
            ):
                json.loads(block)
                parsed_blocks += 1
        self.assertGreaterEqual(parsed_blocks, 5)

    def test_strict_id_response_validation(self):
        with self.assertRaisesRegex(ValueError, "unknown group IDs"):
            segment._validate_group_match_response(
                {
                    "matching_group_ids": ["pg9999"],
                    "equivalence_summary": "invented",
                },
                {"pg0000"},
                "predicate grouping",
            )
        with self.assertRaisesRegex(ValueError, "must be one of"):
            segment._validate_canonical_member_response(
                {
                    "canonical_member_id": "p9999",
                    "selection_summary": "invented",
                },
                {"p0000"},
                "predicate canonical selection",
            )

    def test_predicate_canonical_validator_accepts_any_existing_member_only(self):
        members = [
            {
                "member_id": "p0000",
                "predicate": "The food is in the food container.",
            },
            {
                "member_id": "p0001",
                "predicate": (
                    "The leftovers from the ceramic plate are in the food "
                    "container."
                ),
            },
        ]
        self.assertEqual(
            segment._validate_canonical_member_response(
                {
                    "canonical_member_id": "p0001",
                    "selection_summary": "existing member",
                },
                {"p0000", "p0001"},
                "predicate canonical selection",
                member_records=members,
            ),
            "p0001",
        )
        self.assertEqual(
            segment._validate_canonical_member_response(
                {
                    "canonical_member_id": "p0000",
                    "selection_summary": "stable identity",
                },
                {"p0000", "p0001"},
                "predicate canonical selection",
                member_records=members,
            ),
            "p0000",
        )

        number_members = [
            {
                "member_id": "p0002",
                "predicate": "It is not that the tissue is clean.",
            },
            {
                "member_id": "p0003",
                "predicate": "It is not that the tissues are clean.",
            },
        ]
        self.assertEqual(
            segment._validate_canonical_member_response(
                {
                    "canonical_member_id": "p0003",
                    "selection_summary": "plural alias",
                },
                {"p0002", "p0003"},
                "predicate canonical selection",
                member_records=number_members,
            ),
            "p0003",
        )

    def test_predicate_equivalence_is_consistent_across_polarity(self):
        groups = [
            {
                "group_id": "g0000",
                "members": [
                    "The food container is on the table.",
                    "The food container is on the dining table.",
                ],
            },
            {
                "group_id": "g0001",
                "members": [
                    "It is not that the food container is on the table."
                ],
            },
            {
                "group_id": "g0002",
                "members": [
                    "It is not that the food container is on the dining "
                    "table."
                ],
            },
            {
                "group_id": "g0003",
                "members": ["The ceramic plate is clean."],
            },
            {
                "group_id": "g0004",
                "members": ["It is not that the ceramic plate is clean."],
            },
        ]
        closed = segment._enforce_predicate_polarity_equivalence_closure(
            groups
        )
        member_sets = [set(group["members"]) for group in closed]
        self.assertIn(
            {
                "It is not that the food container is on the table.",
                "It is not that the food container is on the dining table.",
            },
            member_sets,
        )
        self.assertIn({"The ceramic plate is clean."}, member_sets)
        self.assertIn(
            {"It is not that the ceramic plate is clean."}, member_sets
        )

    def test_predicate_canonical_bodies_align_across_polarity(self):
        groups = [
            {
                "group_id": "g0000",
                "members": [
                    "The food container is on the dining table.",
                    "The food container is on the table.",
                ],
                "canonical_predicate": (
                    "The food container is on the dining table."
                ),
            },
            {
                "group_id": "g0001",
                "members": [
                    "It is not that the food container is on the dining "
                    "table.",
                    "It is not that the food container is on the table.",
                ],
                "canonical_predicate": (
                    "It is not that the food container is on the table."
                ),
            },
        ]
        segment._align_predicate_canonicals_across_polarity(groups)
        self.assertEqual(
            groups[1]["canonical_predicate"],
            "It is not that the food container is on the dining table.",
        )

    def test_predicate_prompt_supports_component_defined_functional_state(self):
        grouping_prompt = (
            zhuoran_prompt_general_purpose_typed_predicate_equivalence_grouping
        )
        canonical_prompt = (
            zhuoran_prompt_general_purpose_typed_predicate_canonical_selection
        )
        self.assertIn("component-defined functional state", grouping_prompt)
        self.assertIn("The enclosure is open.", grouping_prompt)
        self.assertIn(
            "The enclosure door is open.",
            re.sub(r"\s+", " ", grouping_prompt),
        )
        self.assertIn(
            "The cover is on the workbench.", grouping_prompt
        )
        self.assertIn("whole-artifact state", canonical_prompt)

    def test_component_defined_state_unification_preserves_serial_link(self):
        source = {
            "bimanual_action_definition": {
                "action_name": "open enclosure and load item",
                "manuality": "bimanual",
                "bimanual_type": "uncoordinated",
                "precondition": ["It is not that the enclosure is open."],
                "effect": ["The item is in the enclosure."],
            },
            "sequential_unimanual_action_definitions": [
                {
                    "source_hand": "left",
                    **_operator(
                        "open enclosure",
                        ["It is not that the enclosure is open."],
                        ["The enclosure is open."],
                    ),
                },
                {
                    "source_hand": "right",
                    **_operator(
                        "load item into enclosure",
                        ["The enclosure is open."],
                        ["The item is in the enclosure."],
                    ),
                },
            ],
        }
        mapping = {
            "It is not that the enclosure is open.": (
                "It is not that the enclosure door is open."
            ),
            "The enclosure is open.": "The enclosure door is open.",
            "The item is in the enclosure.": "The item is in the enclosure.",
        }
        output, _ = segment._replace_predicates_in_typed_operator(
            source, mapping, "VIDEO[0]"
        )
        segment.validate_typed_predicate_unification(source, output, mapping)
        nested = output["sequential_unimanual_action_definitions"]
        self.assertEqual(
            {segment._action_chain_fact(item) for item in nested[0]["effect"]}
            & {
                segment._action_chain_fact(item)
                for item in nested[1]["precondition"]
            },
            {
                segment._action_chain_fact(
                    "The enclosure door is open."
                )
            },
        )

    def test_predicate_reconstruction_deduplicates_only_equivalent_items(self):
        source = _operator(
            "turn on faucet",
            [
                "It is not that the faucet is on.",
                "It is not that water flows from the faucet.",
            ],
            ["The faucet is on."],
        )
        mapping = {
            "It is not that the faucet is on.": (
                "It is not that the faucet is on."
            ),
            "It is not that water flows from the faucet.": (
                "It is not that the faucet is on."
            ),
            "The faucet is on.": "The faucet is on.",
        }
        output, removals = segment._replace_predicates_in_typed_operator(
            source, mapping, "V[0]"
        )
        self.assertEqual(
            output["precondition"], ["It is not that the faucet is on."]
        )
        self.assertEqual(len(removals), 1)
        segment.validate_typed_predicate_unification(source, output, mapping)

    def test_typed_action_reconstruction_preserves_nested_source_hands(self):
        source = {
            "bimanual_action_definition": {
                "action_name": "open refrigerator and move box into it",
                "manuality": "bimanual",
                "bimanual_type": "uncoordinated",
                "precondition": [
                    "It is not that the refrigerator door is open.",
                    "The box is on the countertop.",
                ],
                "effect": [
                    "The refrigerator door is open.",
                    "The box is in the refrigerator.",
                    "It is not that the box is on the countertop.",
                ],
            },
            "sequential_unimanual_action_definitions": [
                {
                    "source_hand": "right",
                    "action_name": "open refrigerator door",
                    "manuality": "unimanual",
                    "precondition": [
                        "It is not that the refrigerator door is open."
                    ],
                    "effect": ["The refrigerator door is open."],
                },
                {
                    "source_hand": "left",
                    "action_name": "move box into refrigerator",
                    "manuality": "unimanual",
                    "precondition": [
                        "The refrigerator door is open.",
                        "The box is on the countertop.",
                    ],
                    "effect": [
                        "The box is in the refrigerator.",
                        "It is not that the box is on the countertop.",
                    ],
                },
            ],
        }
        canonical_by_source = {}
        for _, definition in segment._iter_action_definition_objects(source):
            comparable = segment._action_definition_without_source_hand(definition)
            canonical_by_source[
                segment._action_definition_fingerprint(comparable)
            ] = segment._action_semantic_payload(comparable)
        output = segment._replace_actions_in_typed_operator(
            source, canonical_by_source
        )
        self.assertEqual(
            [
                item["source_hand"]
                for item in output[
                    "sequential_unimanual_action_definitions"
                ]
            ],
            ["right", "left"],
        )
        segment.validate_typed_action_unification(
            source, output, canonical_by_source
        )

    def test_exact_action_names_group_without_predicate_equality(self):
        complete = _operator(
            "apply coating to panel",
            [
                "The panel is on the workbench.",
                "The coating bottle is available.",
            ],
            ["The panel has coating."],
        )
        demonstration_specific = _operator(
            "apply coating to panel",
            ["The panel is on the workbench."],
            [
                "The panel has coating.",
                "The coating bottle is on the workbench.",
            ],
        )
        unique_actions = {
            segment._action_definition_fingerprint(action): action
            for action in (complete, demonstration_specific)
        }
        with mock.patch.object(
            segment,
            "get_chat_completions",
            side_effect=AssertionError("exact names must group deterministically"),
        ):
            groups, _ = segment._build_typed_action_groups(
                unique_actions, "mock", "medium"
            )
        self.assertEqual(1, len(groups))
        self.assertEqual(2, len(groups[0]["members"]))

    def test_action_name_semantics_group_despite_predicate_differences(self):
        pour = _operator(
            "pour material from tray into container",
            ["The material is on the tray."],
            ["The material is in the container."],
        )
        transfer = _operator(
            "transfer material from tray into container",
            [
                "The material is on the tray.",
                "The container is available.",
            ],
            [
                "The material is in the container.",
                "It is not that the material is on the tray.",
            ],
        )
        unique_actions = {
            segment._action_definition_fingerprint(action): action
            for action in (pour, transfer)
        }

        def fake_chat(messages, **kwargs):
            prompt = messages[0]["content"]
            candidates = _json_after_marker(prompt, "\nCandidate groups:\n")
            self.assertIn(
                "missing or extra predicates alone", prompt.casefold()
            )
            return [
                "```json\n"
                + json.dumps(
                    {
                        "matching_group_ids": [candidates[0]["group_id"]],
                        "equivalence_summary": (
                            "The names express the same transfer action."
                        ),
                    }
                )
                + "\n```"
            ]

        with mock.patch.object(
            segment, "get_chat_completions", side_effect=fake_chat
        ):
            groups, _ = segment._build_typed_action_groups(
                unique_actions, "mock", "medium"
            )
        self.assertEqual(1, len(groups))
        self.assertEqual(2, len(groups[0]["members"]))

    def test_action_name_surface_normalization_is_typographic_only(self):
        compound = segment._normalize_action_name_surface(
            "  Apply Coating to Panel  "
        )
        self.assertEqual(
            compound,
            "apply coating to panel",
        )
        self.assertNotEqual(
            segment._normalize_action_name_surface("coat panel"), compound
        )

    def test_action_prompt_keeps_core_semantic_conflicts_distinct(self):
        prompt = zhuoran_prompt_general_purpose_typed_action_equivalence_grouping
        self.assertIn("different queried properties or observed", prompt)
        self.assertIn("reversed source/destination", prompt)
        self.assertIn("principal task roles", prompt)
        self.assertIn("Do not collapse a compound action", prompt)
        self.assertIn("additional verb phrase", prompt)
        self.assertIn("representative complete", prompt)
        self.assertNotIn("Missing or extra non-duplicate", prompt)

    def test_cross_group_prompt_handles_means_outcome_without_compound_collapse(self):
        prompt = (
            zhuoran_prompt_general_purpose_typed_action_cross_group_consolidation
        )
        self.assertIn("physically realizes", prompt)
        self.assertIn("Never collapse a compound action", prompt)
        self.assertIn("every input group ID", prompt)

    def test_residual_duplicate_prompt_audits_incidental_phases(self):
        prompt = (
            zhuoran_prompt_general_purpose_typed_action_residual_duplicate_audit
        )
        self.assertIn("Compare every group with every other group", prompt)
        self.assertIn("closure component", prompt)
        self.assertIn("putting down a tool", prompt)
        self.assertIn("emptied source vessel", prompt)
        self.assertIn(
            "must remain in different equivalence classes",
            re.sub(r"\s+", " ", prompt),
        )

    def test_action_group_prompt_record_includes_complete_representatives(self):
        close = _operator(
            "close enclosure",
            ["The enclosure is open."],
            ["It is not that the enclosure is open."],
        )
        covered = _operator(
            "place cover onto enclosure and close it",
            ["The cover is on the workbench."],
            ["The cover is on the enclosure."],
        )
        unique_actions = {
            segment._action_definition_fingerprint(action): action
            for action in (close, covered)
        }
        record = segment._action_group_prompt_record(
            {
                "group_id": "g0000",
                "members": list(unique_actions),
            },
            unique_actions,
        )
        self.assertEqual("g0000", record["group_id"])
        self.assertEqual(2, len(record["representative_action_semantics"]))
        self.assertEqual(
            {"action_name", "precondition", "effect"},
            set(record["representative_action_semantics"][0]),
        )

    def test_cross_group_consolidation_merges_means_but_not_compound(self):
        actions = [
            _operator(
                "close enclosure",
                ["The enclosure is open."],
                ["It is not that the enclosure is open."],
            ),
            _operator(
                "place cover from workbench onto enclosure",
                ["The cover is on the workbench."],
                [
                    "The cover is on the enclosure.",
                    "It is not that the cover is on the workbench.",
                ],
            ),
            _operator(
                "close enclosure and transfer package into cabinet",
                ["The package is on the workbench."],
                [
                    "It is not that the enclosure is open.",
                    "The package is in the cabinet.",
                ],
            ),
        ]
        unique_actions = {
            segment._action_definition_fingerprint(action): action
            for action in actions
        }
        groups = [
            {"group_id": f"g{index:04d}", "members": [fingerprint]}
            for index, fingerprint in enumerate(sorted(unique_actions))
        ]

        def fake_chat(messages, **kwargs):
            records = _json_after_marker(
                messages[0]["content"], "\nProposed groups:\n"
            )
            by_name = {
                record["representative_action_semantics"][0]["action_name"]: (
                    record["group_id"]
                )
                for record in records
            }
            return [
                "```json\n"
                + json.dumps(
                    {
                        "equivalence_classes": [
                            {
                                "member_ids": [
                                    by_name["close enclosure"],
                                    by_name[
                                        "place cover from workbench onto enclosure"
                                    ],
                                ],
                                "equivalence_summary": (
                                    "Cover placement realizes enclosure closure."
                                ),
                            },
                            {
                                "member_ids": [
                                    by_name[
                                        "close enclosure and transfer package into cabinet"
                                    ]
                                ],
                                "equivalence_summary": (
                                    "The transfer is an additional principal subgoal."
                                ),
                            },
                        ]
                    }
                )
                + "\n```"
            ]

        with mock.patch.object(
            segment, "get_chat_completions", side_effect=fake_chat
        ):
            consolidated = segment._consolidate_typed_action_groups(
                groups,
                unique_actions,
                "mock",
                "medium",
            )
        self.assertEqual([1, 2], sorted(len(group["members"]) for group in consolidated))

    def test_action_group_partition_prompt_rejects_component_collapse(self):
        prompt = zhuoran_prompt_general_purpose_typed_action_group_partition
        self.assertIn("never collapse a", prompt.casefold())
        self.assertIn("compound action", prompt.casefold())
        self.assertIn("every input id", prompt.casefold())

    def test_action_group_partition_refinement_splits_overmerge(self):
        component = _operator(
            "transfer package into enclosure",
            ["The package is outside the enclosure."],
            ["The package is in the enclosure."],
        )
        compound = _operator(
            "unlock enclosure and transfer package into enclosure",
            [
                "It is not that the enclosure is unlocked.",
                "The package is outside the enclosure.",
            ],
            [
                "The enclosure is unlocked.",
                "The package is in the enclosure.",
            ],
        )
        unique_actions = {
            segment._action_definition_fingerprint(action): action
            for action in (component, compound)
        }
        fingerprints = sorted(unique_actions)
        member_ids = {
            fingerprint: f"a{index:04d}"
            for index, fingerprint in enumerate(fingerprints)
        }
        groups = [{"group_id": "g0000", "members": fingerprints}]

        def fake_chat(messages, **kwargs):
            records = _json_after_marker(
                messages[0]["content"], "\nProposed group members:\n"
            )
            return [
                "```json\n"
                + json.dumps(
                    {
                        "equivalence_classes": [
                            {
                                "member_ids": [record["member_id"]],
                                "equivalence_summary": "Distinct task identity.",
                            }
                            for record in records
                        ]
                    }
                )
                + "\n```"
            ]

        with mock.patch.object(
            segment, "get_chat_completions", side_effect=fake_chat
        ):
            refined = segment._refine_typed_action_group_partitions(
                groups,
                unique_actions,
                member_ids,
                "mock",
                "medium",
            )
        self.assertEqual(2, len(refined))
        self.assertEqual([1, 1], [len(group["members"]) for group in refined])

    def test_action_group_partition_validator_rejects_duplicate_assignment(self):
        response = {
            "equivalence_classes": [
                {"member_ids": ["a0"], "equivalence_summary": "first"},
                {"member_ids": ["a0", "a1"], "equivalence_summary": "second"},
            ]
        }
        with self.assertRaisesRegex(ValueError, "more than one class"):
            segment._validate_action_group_partition_response(
                response, {"a0", "a1"}, "partition"
            )

    def test_serial_constraint_extraction_and_partition_enforcement(self):
        first = {
            "source_hand": "left",
            **_operator(
                "prepare enclosure",
                ["The enclosure is ready."],
                ["The enclosure is open."],
            ),
        }
        second = {
            "source_hand": "right",
            **_operator(
                "load enclosure",
                ["The enclosure is open."],
                ["The enclosure is loaded."],
            ),
        }
        wrapper = {
            "bimanual_action_definition": {
                **_operator(
                    "prepare and load enclosure",
                    ["The enclosure is ready."],
                    ["The enclosure is loaded."],
                ),
                "manuality": "bimanual",
                "bimanual_type": "uncoordinated",
            },
            "sequential_unimanual_action_definitions": [first, second],
        }
        constraints = segment._serial_nested_action_separation_constraints(
            {"VIDEO": [wrapper]}
        )
        self.assertEqual(1, len(constraints))
        member_pair = {"a0", "a1"}
        with self.assertRaisesRegex(
            ValueError, "serial producer-consumer"
        ):
            segment._validate_action_group_partition_response(
                {
                    "equivalence_classes": [
                        {
                            "member_ids": sorted(member_pair),
                            "equivalence_summary": "incorrect merge",
                        }
                    ]
                },
                member_pair,
                "partition",
                {tuple(sorted(member_pair))},
            )
        accepted = segment._validate_action_group_partition_response(
            {
                "equivalence_classes": [
                    {
                        "member_ids": ["a0"],
                        "equivalence_summary": "producer",
                    },
                    {
                        "member_ids": ["a1"],
                        "equivalence_summary": "consumer",
                    },
                ]
            },
            member_pair,
            "partition",
            {tuple(sorted(member_pair))},
        )
        self.assertEqual([["a0"], ["a1"]], accepted)

    def test_chain_safe_canonical_selection_crosses_equal_score_plateau(self):
        first_a = _operator(
            "prepare enclosure variant a",
            ["The enclosure is ready."],
            ["The enclosure is prepared."],
        )
        first_b = _operator(
            "prepare enclosure variant b",
            ["The enclosure is ready."],
            ["The enclosure is configured."],
        )
        second_a = _operator(
            "load enclosure variant a",
            ["The enclosure is prepared."],
            ["The enclosure is loaded."],
        )
        second_b = _operator(
            "load enclosure variant b",
            ["The enclosure is configured."],
            ["The enclosure is loaded."],
        )

        def output_group(group_id, selected, members):
            return {
                "group_id": group_id,
                "canonical_action_semantics": (
                    segment._action_semantic_payload(selected)
                ),
                "members": [
                    {
                        "member_id": f"{group_id}_{index}",
                        "fingerprint": (
                            segment._action_definition_fingerprint(member)
                        ),
                        "action_semantics": (
                            segment._action_semantic_payload(member)
                        ),
                        "metadata": {"manuality": "unimanual"},
                    }
                    for index, member in enumerate(members)
                ],
            }

        groups = [
            output_group("ag0000", first_a, [first_a, first_b]),
            output_group("ag0001", second_a, [second_a, second_b]),
        ]

        def fake_evaluate(source_by_video, semantic_by_video, candidate_groups):
            selected_names = {
                group["canonical_action_semantics"]["action_name"]
                for group in candidate_groups
            }
            solved = selected_names == {
                "prepare enclosure variant b",
                "load enclosure variant b",
            }
            issues = [] if solved else [{
                "message": "coupled canonical choices remain inconsistent",
                "group_ids": ["ag0000", "ag0001"],
            }]
            return {"VIDEO": []}, issues

        with mock.patch.object(
            segment,
            "_evaluate_action_group_canonicals",
            side_effect=fake_evaluate,
        ):
            selected, _, outputs = (
                segment._select_chain_safe_action_group_canonicals(
                    {"VIDEO": []}, {"VIDEO": []}, groups
                )
            )
        self.assertEqual({"VIDEO": []}, outputs)
        self.assertEqual(
            {
                "prepare enclosure variant b",
                "load enclosure variant b",
            },
            {
                group["canonical_action_semantics"]["action_name"]
                for group in selected
            },
        )

    def test_cross_manuality_semantic_grouping_preserves_typed_variants(self):
        semantic_variants = [
            {
                "action_name": "turn on faucet",
                "manuality": "unimanual",
                "precondition": ["It is not that the faucet is on."],
                "effect": ["The faucet is on."],
            },
            {
                "action_name": "switch faucet on",
                "manuality": "bimanual",
                "bimanual_type": "coordinated",
                "precondition": ["It is not that the faucet is on."],
                "effect": ["The faucet is on."],
            },
            {
                "action_name": "activate faucet",
                "manuality": "bimanual",
                "bimanual_type": "uncoordinated",
                "precondition": ["It is not that the faucet is on."],
                "effect": ["The faucet is on."],
            },
            {
                "source_hand": "left",
                "action_name": "start faucet",
                "manuality": "unimanual",
                "precondition": ["It is not that the faucet is on."],
                "effect": ["The faucet is on."],
            },
        ]
        unique_actions = {
            segment._action_definition_fingerprint(action): (
                segment._action_definition_without_source_hand(action)
            )
            for action in semantic_variants
        }

        def fake_chat(messages, **kwargs):
            prompt = messages[0]["content"]
            if "Candidate groups:\n" in prompt:
                candidates = _json_after_marker(
                    prompt, "\nCandidate groups:\n"
                )
                payload = {
                    "matching_group_ids": [
                        candidate["group_id"] for candidate in candidates
                    ],
                    "equivalence_summary": (
                        "All three semantic fields are equivalent."
                    ),
                }
            elif "Select one complete existing semantic action triple" in prompt:
                members = _json_after_marker(
                    prompt, "Members:\n"
                )
                payload = {
                    "canonical_member_id": members[0]["member_id"],
                    "selection_summary": "Select one existing complete triple.",
                }
            else:
                raise AssertionError("Unexpected prompt")
            return ["```json\n" + json.dumps(payload) + "\n```"]

        with mock.patch.object(
            segment, "get_chat_completions", side_effect=fake_chat
        ):
            groups, member_ids = segment._build_typed_action_groups(
                unique_actions, "mock", "medium"
            )
            (
                output_groups,
                canonical_by_source,
                source_to_group,
            ) = segment._finalize_action_groups(
                groups,
                unique_actions,
                member_ids,
                "mock",
                "medium",
            )

        self.assertEqual(len(output_groups), 1)
        self.assertEqual(
            set(output_groups[0]["canonical_action_semantics"]),
            {"action_name", "precondition", "effect"},
        )
        metadata = [member["metadata"] for member in output_groups[0]["members"]]
        self.assertIn({"manuality": "unimanual"}, metadata)
        self.assertIn(
            {"manuality": "bimanual", "bimanual_type": "coordinated"},
            metadata,
        )
        self.assertIn(
            {"manuality": "bimanual", "bimanual_type": "uncoordinated"},
            metadata,
        )

        unified_variants = [
            segment._replace_actions_in_typed_operator(
                action, canonical_by_source
            )
            for action in semantic_variants
        ]
        self.assertEqual(
            [action["manuality"] for action in unified_variants],
            ["unimanual", "bimanual", "bimanual", "unimanual"],
        )
        self.assertEqual(
            [action.get("bimanual_type") for action in unified_variants],
            [None, "coordinated", "uncoordinated", None],
        )
        self.assertEqual(unified_variants[3]["source_hand"], "left")
        typed_catalog = segment._build_typed_action_catalog(output_groups)
        semantic_catalog = segment._build_action_semantics_catalog(
            output_groups
        )
        self.assertEqual(len(typed_catalog), 1)
        self.assertEqual(len(typed_catalog[0]["execution_variants"]), 3)
        self.assertEqual(len(semantic_catalog), 1)
        source_by_video = {
            f"VIDEO_{index}": [variant]
            for index, variant in enumerate(semantic_variants)
        }
        action_unified_by_video = {
            f"VIDEO_{index}": [variant]
            for index, variant in enumerate(unified_variants)
        }
        semantic_by_video = {
            video_name: [{}]
            for video_name in source_by_video
        }
        collected_actions, occurrences = (
            segment._collect_typed_action_occurrences(source_by_video)
        )
        occurrence_to_group = {
            occurrence["occurrence_id"]: source_to_group[
                occurrence["source_fingerprint"]
            ]
            for occurrence in occurrences
        }
        map_artifact = {
            "version": segment._TYPED_ACTION_UNIFICATION_VERSION,
            "source_fingerprint_to_group_id": dict(
                sorted(source_to_group.items())
            ),
            "occurrence_to_group_id": dict(
                sorted(occurrence_to_group.items())
            ),
        }
        unified_action_predicates = sorted(
            {
                segment._affirmative_base_predicate(predicate)
                for semantics in semantic_catalog
                for field in ("precondition", "effect")
                for predicate in semantics[field]
            },
            key=str.casefold,
        )
        chainability_audit = (
            segment._build_action_unification_chainability_audit(
                semantic_by_video,
                action_unified_by_video,
            )
        )
        semantic_duplicate_audit = (
            segment._build_action_semantic_duplicate_audit(typed_catalog)
        )
        segment._validate_action_unification_artifacts(
            source_by_video,
            semantic_by_video,
            action_unified_by_video,
            collected_actions,
            occurrences,
            output_groups,
            map_artifact,
            semantic_catalog,
            typed_catalog,
            unified_action_predicates,
            chainability_audit,
            semantic_duplicate_audit,
        )
        statistics = segment._action_unification_manifest_statistics(
            collected_actions,
            occurrences,
            output_groups,
            semantic_catalog,
            typed_catalog,
        )
        self.assertEqual(statistics["source_action_semantics_count"], 4)
        self.assertEqual(statistics["canonical_action_semantics_count"], 1)
        self.assertEqual(statistics["canonical_action_definition_count"], 1)
        self.assertEqual(statistics["action_space_reduction"], 3)
        self.assertEqual(statistics["typed_definition_space_reduction"], 3)

    def test_semantic_duplicate_audit_reports_only_exact_semantic_duplicates(self):
        generic = {
            **segment._action_semantic_payload(_operator(
                "throw tissue into trash can",
                ["The tissue is available."],
                ["The tissue is in the trash can."],
            )),
            "execution_variants": [{"manuality": "unimanual"}],
        }
        specific = {
            **segment._action_semantic_payload(_operator(
                "throw tissue from countertop into trash can",
                ["The tissue is on the countertop."],
                ["The tissue is in the trash can."],
            )),
            "execution_variants": [{"manuality": "unimanual"}],
        }
        audit = segment._build_action_semantic_duplicate_audit(
            [generic, specific]
        )
        self.assertTrue(audit["all_semantic_actions_unique"])
        exact_duplicate = copy.deepcopy(generic)
        duplicate_audit = segment._build_action_semantic_duplicate_audit(
            [generic, exact_duplicate]
        )
        self.assertFalse(duplicate_audit["all_semantic_actions_unique"])
        self.assertEqual(
            len(duplicate_audit["exact_semantic_duplicate_groups"]), 1
        )

    def test_validators_reject_metadata_mutation_and_nested_reorder(self):
        source = _operator(
            "turn on faucet",
            ["It is not that the faucet is on."],
            ["The faucet is on."],
        )
        predicate_map = {
            "It is not that the faucet is on.": (
                "It is not that the faucet is on."
            ),
            "The faucet is on.": "The faucet is on.",
        }
        mutated = copy.deepcopy(source)
        mutated["action_name"] = "switch faucet on"
        with self.assertRaisesRegex(ValueError, "changed typed schema"):
            segment.validate_typed_predicate_unification(
                source, mutated, predicate_map
            )

        wrapper = {
            "bimanual_action_definition": {
                "action_name": "open refrigerator and move box into it",
                "manuality": "bimanual",
                "bimanual_type": "uncoordinated",
                "precondition": [
                    "It is not that the refrigerator door is open.",
                    "The box is on the countertop.",
                ],
                "effect": [
                    "The refrigerator door is open.",
                    "The box is in the refrigerator.",
                    "It is not that the box is on the countertop.",
                ],
            },
            "sequential_unimanual_action_definitions": [
                {
                    "source_hand": "right",
                    "action_name": "open refrigerator door",
                    "manuality": "unimanual",
                    "precondition": [
                        "It is not that the refrigerator door is open."
                    ],
                    "effect": ["The refrigerator door is open."],
                },
                {
                    "source_hand": "left",
                    "action_name": "move box into refrigerator",
                    "manuality": "unimanual",
                    "precondition": [
                        "The refrigerator door is open.",
                        "The box is on the countertop.",
                    ],
                    "effect": [
                        "The box is in the refrigerator.",
                        "It is not that the box is on the countertop.",
                    ],
                },
            ],
        }
        canonical_by_source = {
            segment._action_definition_fingerprint(definition): (
                segment._action_semantic_payload(definition)
            )
            for _, definition in segment._iter_action_definition_objects(
                wrapper
            )
        }
        reordered = copy.deepcopy(wrapper)
        reordered["sequential_unimanual_action_definitions"].reverse()
        with self.assertRaisesRegex(ValueError, "deterministic canonical"):
            segment.validate_typed_action_unification(
                wrapper, reordered, canonical_by_source
            )
        metadata_mutated = segment._replace_actions_in_typed_operator(
            wrapper, canonical_by_source
        )
        metadata_mutated["bimanual_action_definition"]["bimanual_type"] = (
            "coordinated"
        )
        with self.assertRaisesRegex(ValueError, "metadata"):
            segment.validate_typed_action_unification(
                wrapper, metadata_mutated, canonical_by_source
            )

    def test_mocked_two_video_pipeline_retry_skip_and_stale_regeneration(self):
        with tempfile.TemporaryDirectory() as data_dir:
            semantic_dir = os.path.join(data_dir, "semantic")
            operator_dir = os.path.join(data_dir, "operators")
            os.mkdir(semantic_dir)
            os.mkdir(operator_dir)

            video_a_raw = _operator(
                "turn on faucet",
                ["It is not that the faucet is on."],
                ["The faucet is on."],
            )
            video_b_raw = _operator(
                "switch faucet on",
                ["It is not that water flows from the faucet."],
                ["Water flows from the faucet."],
            )
            for video_name, raw in (
                ("VIDEO_A", video_a_raw),
                ("VIDEO_B", video_b_raw),
            ):
                with open(
                    os.path.join(semantic_dir, f"{video_name}.json"), "w"
                ) as file:
                    json.dump([_unimanual_target(raw["action_name"])], file)
                with open(
                    os.path.join(operator_dir, f"{video_name}.json"), "w"
                ) as file:
                    json.dump([raw], file)
                with open(
                    os.path.join(
                        operator_dir, f"{video_name}_normalized.json"
                    ),
                    "w",
                ) as file:
                    json.dump([raw], file)
            _write_general_purpose_upstream_manifests(
                semantic_dir, operator_dir, ["VIDEO_A", "VIDEO_B"]
            )
            semantic_audit_path = os.path.join(
                operator_dir, "action_definition_semantic_sequence_audit.json"
            )
            with open(semantic_audit_path) as file:
                failed_audit = json.load(file)
            failed_audit["all_videos_pass"] = False
            with open(semantic_audit_path, "w") as file:
                json.dump(failed_audit, file)
            with self.assertRaisesRegex(
                ValueError, "audit manifest is invalid or incomplete"
            ):
                segment._load_typed_normalized_domain_inputs(
                    data_dir, "semantic", "operators"
                )
            _write_general_purpose_upstream_manifests(
                semantic_dir, operator_dir, ["VIDEO_A", "VIDEO_B"]
            )

            calls = []
            invalid_first = {"value": True}

            def fake_chat(messages, **kwargs):
                prompt = messages[0]["content"]
                calls.append(prompt)
                if "Group normalized planning predicates" in prompt:
                    if invalid_first["value"]:
                        invalid_first["value"] = False
                        return [
                            "```json\n"
                            + json.dumps(
                                {
                                    "matching_group_ids": ["unknown"],
                                    "equivalence_summary": "invalid first",
                                }
                            )
                            + "\n```"
                        ]
                    target = prompt.split("Target predicate:\n", 1)[1].split(
                        "\n\nCandidate groups:", 1
                    )[0]
                    candidates = _json_after_marker(
                        prompt, "\nCandidate groups:\n"
                    )
                    matching = []
                    if "water flows from the faucet" in target.casefold():
                        negative = target.startswith("It is not that ")
                        for group in candidates:
                            members = " ".join(group["members"]).casefold()
                            if "faucet is on" in members and any(
                                member.startswith("It is not that ")
                                == negative
                                for member in group["members"]
                            ):
                                matching.append(group["group_id"])
                    payload = {
                        "matching_group_ids": matching,
                        "equivalence_summary": "mock predicate decision",
                    }
                elif "Select one existing member of a verified equivalent-predicate group" in prompt:
                    members = _json_after_marker(
                        prompt, "Members:\n"
                    )
                    chosen = next(
                        (
                            member
                            for member in members
                            if "faucet is on" in member["predicate"].casefold()
                        ),
                        members[0],
                    )
                    payload = {
                        "canonical_member_id": chosen["member_id"],
                        "selection_summary": "mock canonical predicate",
                    }
                elif "Proposed group members:\n" in prompt:
                    members = _json_after_marker(
                        prompt, "\nProposed group members:\n"
                    )
                    payload = {
                        "equivalence_classes": [
                            {
                                "member_ids": [
                                    member["member_id"] for member in members
                                ],
                                "equivalence_summary": (
                                    "mock internally equivalent action group"
                                ),
                            }
                        ]
                    }
                elif "Candidate groups:\n" in prompt:
                    candidates = _json_after_marker(
                        prompt, "\nCandidate groups:\n"
                    )
                    payload = {
                        "matching_group_ids": [
                            group["group_id"] for group in candidates
                        ],
                        "equivalence_summary": "mock equivalent actions",
                    }
                elif "Select one complete existing semantic action triple" in prompt:
                    members = _json_after_marker(
                        prompt, "Members:\n"
                    )
                    chosen = next(
                        (
                            member
                            for member in members
                            if member["action_semantics"]["action_name"]
                            == "turn on faucet"
                        ),
                        members[0],
                    )
                    payload = {
                        "canonical_member_id": chosen["member_id"],
                        "selection_summary": "mock canonical action",
                    }
                else:
                    raise AssertionError("Unexpected prompt")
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
            self.assertTrue(
                any("Previous Attempt Validation Feedback" in call for call in calls)
            )
            with open(
                os.path.join(operator_dir, "unified_predicates.json")
            ) as file:
                predicates = json.load(file)
            with open(os.path.join(operator_dir, "unified_actions.json")) as file:
                actions = json.load(file)
            with open(
                os.path.join(operator_dir, "unified_action_semantics.json")
            ) as file:
                action_semantics = json.load(file)
            self.assertEqual(
                predicates,
                [
                    "It is not that the faucet is on.",
                    "The faucet is on.",
                ],
            )
            self.assertEqual(len(actions), 1)
            self.assertEqual(len(action_semantics), 1)
            self.assertEqual(
                set(action_semantics[0]),
                {"action_name", "precondition", "effect"},
            )
            self.assertEqual(actions[0]["action_name"], "turn on faucet")

            def forbidden_chat(*args, **kwargs):
                raise AssertionError("validated outputs must skip model calls")

            with mock.patch.object(
                segment, "get_chat_completions", side_effect=forbidden_chat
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

            action_manifest_path = os.path.join(
                operator_dir, "action_unification_manifest.json"
            )
            with open(action_manifest_path) as file:
                corrupt_action_manifest = json.load(file)
            corrupt_action_manifest["canonical_action_definition_count"] = 999
            with open(action_manifest_path, "w") as file:
                json.dump(corrupt_action_manifest, file)
            action_regeneration_calls = []
            with mock.patch.object(
                segment,
                "get_chat_completions",
                side_effect=lambda messages, **kwargs: (
                    action_regeneration_calls.append(messages[0]["content"])
                    or fake_chat(messages, **kwargs)
                ),
            ):
                segment.unify_all_actions(
                    data_dir=data_dir,
                    segmentation_version_name="semantic",
                    operator_version_name="operators",
                    writer_engine="mock",
                )
            self.assertTrue(action_regeneration_calls)
            with open(action_manifest_path) as file:
                repaired_action_manifest = json.load(file)
            self.assertEqual(
                repaired_action_manifest["canonical_action_definition_count"],
                1,
            )

            predicate_manifest_path = os.path.join(
                operator_dir, "predicate_unification_manifest.json"
            )
            with open(predicate_manifest_path) as file:
                corrupt_predicate_manifest = json.load(file)
            corrupt_predicate_manifest["canonical_predicate_count"] = 999
            with open(predicate_manifest_path, "w") as file:
                json.dump(corrupt_predicate_manifest, file)
            predicate_regeneration_calls = []
            with mock.patch.object(
                segment,
                "get_chat_completions",
                side_effect=lambda messages, **kwargs: (
                    predicate_regeneration_calls.append(messages[0]["content"])
                    or fake_chat(messages, **kwargs)
                ),
            ):
                segment.unify_action_descriptions(
                    data_dir=data_dir,
                    segmentation_version_name="semantic",
                    operator_version_name="operators",
                    writer_engine="mock",
                )
            self.assertTrue(predicate_regeneration_calls)

    def test_retry_exhaustion_does_not_write_manifest(self):
        prompt = zhuoran_prompt_general_purpose_typed_predicate_equivalence_grouping.format(
            target_predicate="The faucet is on.",
            candidate_groups_json="[]",
            domain_examples="{}",
        )
        with mock.patch.object(
            segment, "_TYPED_UNIFICATION_MAX_RETRIES", 2
        ), mock.patch.object(
            segment,
            "get_chat_completions",
            return_value=["```json\n{}\n```"],
        ):
            with self.assertRaisesRegex(RuntimeError, "failed after 2 attempts"):
                segment._call_typed_unification_json(
                    prompt,
                    lambda response: segment._validate_group_match_response(
                        response, set(), "predicate grouping"
                    ),
                    "predicate grouping",
                    "mock",
                    "medium",
                )

    def test_failed_stage_writes_no_partial_outputs(self):
        with tempfile.TemporaryDirectory() as data_dir:
            semantic_dir = os.path.join(data_dir, "semantic")
            operator_dir = os.path.join(data_dir, "operators")
            os.mkdir(semantic_dir)
            os.mkdir(operator_dir)
            operator = _operator(
                "turn on faucet",
                ["It is not that the faucet is on."],
                ["The faucet is on.", "Water flows from the faucet."],
            )
            with open(os.path.join(semantic_dir, "V.json"), "w") as file:
                json.dump([_unimanual_target("turn on faucet")], file)
            for filename in ("V.json", "V_normalized.json"):
                with open(os.path.join(operator_dir, filename), "w") as file:
                    json.dump([operator], file)
            _write_general_purpose_upstream_manifests(
                semantic_dir, operator_dir, ["V"]
            )
            with mock.patch.object(
                segment, "_TYPED_UNIFICATION_MAX_RETRIES", 2
            ), mock.patch.object(
                segment,
                "get_chat_completions",
                return_value=["```json\n{}\n```"],
            ):
                with self.assertRaises(RuntimeError):
                    segment.unify_action_descriptions(
                        data_dir=data_dir,
                        segmentation_version_name="semantic",
                        operator_version_name="operators",
                        writer_engine="mock",
                    )
            self.assertFalse(
                os.path.exists(
                    os.path.join(
                        operator_dir, "predicate_unification_manifest.json"
                    )
                )
            )
            self.assertFalse(
                os.path.exists(os.path.join(operator_dir, "V_unified.json"))
            )


if __name__ == "__main__":
    unittest.main()
