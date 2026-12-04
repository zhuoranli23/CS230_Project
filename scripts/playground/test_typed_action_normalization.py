import copy
import json
import os
import tempfile
import unittest
from unittest import mock

from scripts.playground import segment


class PredicateLanguageNormalizationTest(unittest.TestCase):
    def assert_normalizes(self, source, normalized):
        errors = []
        segment._validate_normalized_predicate(
            source, normalized, "predicate", errors
        )
        self.assertEqual(errors, [])

    def assert_rejected(self, source, normalized, expected_fragment):
        errors = []
        segment._validate_normalized_predicate(
            source, normalized, "predicate", errors
        )
        self.assertTrue(
            any(expected_fragment in error for error in errors),
            msg=f"expected {expected_fragment!r}, got {errors}",
        )

    def test_double_negative_state_normalizes_to_positive_form(self):
        self.assert_normalizes(
            "The access panel is not closed.",
            "The access panel is open.",
        )
        self.assert_normalizes(
            "The indicator is not off.",
            "The indicator is on.",
        )
        self.assert_normalizes(
            "The component is not unavailable.",
            "The component is available.",
        )
        self.assert_normalizes(
            "The reservoir is not nonempty.",
            "The reservoir is empty.",
        )
        self.assertFalse(
            segment._predicate_is_semantically_negative(
                "The access panel is not closed."
            )
        )

    def test_complete_retained_legacy_mechanism(self):
        cases = (
            (
                "Water is flowing from the faucet.",
                "Water flows from the faucet.",
            ),
            (
                "Water has flowed from the faucet.",
                "Water flows from the faucet.",
            ),
            (
                "Water will flow from the faucet.",
                "Water flows from the faucet.",
            ),
            (
                "The kettle was on the power base.",
                "The kettle is on the power base.",
            ),
            (
                "The lid is secured by the latch.",
                "The latch secures the lid.",
            ),
            (
                "The kettle is filled with water.",
                "The kettle contains water.",
            ),
            (
                "The kettle is seated on the power base.",
                "The kettle is on the power base.",
            ),
            (
                "The kettle rests on the power base.",
                "The kettle is on the power base.",
            ),
            (
                "The kettle is resting on the power base.",
                "The kettle is on the power base.",
            ),
            (
                "The kettle is placed on the power base.",
                "The kettle is on the power base.",
            ),
            (
                "The kettle is located on the power base.",
                "The kettle is on the power base.",
            ),
            (
                "The cup is inserted into the cabinet.",
                "The cup is inside the cabinet.",
            ),
            (
                "The cup is put into the cabinet.",
                "The cup is inside the cabinet.",
            ),
            (
                "The cup is removed from the cabinet.",
                "It is not that the cup is inside the cabinet.",
            ),
            (
                "The cup is taken out of the cabinet.",
                "It is not that the cup is inside the cabinet.",
            ),
            (
                "The kettle is currently on the power base.",
                "The kettle is on the power base.",
            ),
            (
                "The kettle was previously on the power base.",
                "The kettle is on the power base.",
            ),
            (
                "The kettle is still on the power base.",
                "The kettle is on the power base.",
            ),
            (
                "The kettle is already on the power base.",
                "The kettle is on the power base.",
            ),
            (
                "The kettle is no longer on the power base.",
                "It is not that the kettle is on the power base.",
            ),
            (
                "The kettle is no more on the power base.",
                "It is not that the kettle is on the power base.",
            ),
            (
                "The lid should be open.",
                "The lid is open.",
            ),
            (
                "The latch can secure the lid.",
                "The latch secures the lid.",
            ),
            (
                "The door is closed.",
                "It is not that the door is open.",
            ),
            (
                "The door is shut.",
                "It is not that the door is open.",
            ),
            (
                "The faucet is off.",
                "It is not that the faucet is on.",
            ),
            (
                "The faucet is on.",
                "The faucet is on.",
            ),
            (
                "The faucet is turned on.",
                "The faucet is on.",
            ),
            (
                "The stove is not turned on.",
                "It is not that the stove is on.",
            ),
            (
                "The microwave is turned off.",
                "It is not that the microwave is on.",
            ),
            (
                "The kettle is off.",
                "It is not that the kettle is on.",
            ),
            (
                "The kettle is unplugged.",
                "It is not that the kettle is plugged in.",
            ),
            (
                "The door is unlocked.",
                "It is not that the door is locked.",
            ),
            (
                "The cup is outside the cabinet.",
                "It is not that the cup is inside the cabinet.",
            ),
            (
                "The cup is not inside the cabinet.",
                "It is not that the cup is inside the cabinet.",
            ),
            (
                "The cup is not empty.",
                "It is not that the cup is empty.",
            ),
            (
                "The cup is nonempty.",
                "It is not that the cup is empty.",
            ),
            (
                "The cup is empty.",
                "The cup is empty.",
            ),
            (
                "The kettle does not contain water.",
                "It is not that the kettle contains water.",
            ),
            (
                "Whether the kettle contains water is unknown.",
                "It is not that it is known whether the kettle contains water.",
            ),
            (
                "Whether the kettle contains water is known.",
                "It is known whether the kettle contains water.",
            ),
            (
                "The ceramic plate is dirty.",
                "It is not that the ceramic plate is clean.",
            ),
            (
                "The bowl is on the drying rack.",
                "The bowl is on the drying rack.",
            ),
        )
        for source, normalized in cases:
            with self.subTest(source=source):
                self.assert_normalizes(source, normalized)

    def test_entity_named_trash_can_is_not_treated_as_a_modal(self):
        self.assert_normalizes(
            "The paper plate is in the trash can",
            "The paper plate is in the trash can.",
        )
        self.assert_rejected(
            "The paper plate is movable",
            "The paper plate can be moved.",
            "contains a modal",
        )

    def test_negative_predicate_with_compound_subject_remains_atomic(self):
        normalized = (
            "It is not that the fries and chicken nuggets are on the paper plate."
        )
        self.assert_normalizes(
            "The fries and chicken nuggets are not on the paper plate",
            normalized,
        )
        errors = []
        segment._validate_action_predicate_list(
            [normalized], "effect", errors
        )
        self.assertEqual(errors, [])

    def test_adversarial_semantic_drift_is_rejected(self):
        cases = (
            (
                "The ceramic plate is in the sink.",
                "The bowl is in the sink.",
                "changes predicate meaning",
            ),
            (
                "The latch secures the lid.",
                "The lid secures the latch.",
                "changes predicate meaning",
            ),
            (
                "The ceramic plate is on the countertop.",
                "The ceramic plate is in the countertop.",
                "changes predicate meaning",
            ),
            (
                "The faucet is off.",
                "The faucet is turned on.",
                "negative source fact",
            ),
            (
                "The faucet is on.",
                "It is not that the faucet is on.",
                "adds a negation",
            ),
            (
                "The faucet is off.",
                "It is not that the faucet is not on.",
                "direct negation",
            ),
            (
                "Water is flowing from the faucet.",
                "Water is flowing from the faucet.",
                "progressive construction",
            ),
            (
                "Water will flow from the faucet.",
                "Water will flow from the faucet.",
                "contains a modal",
            ),
            (
                "The kettle is currently on the base.",
                "The kettle is currently on the base.",
                "temporal or history language",
            ),
            (
                "The faucet is on.",
                "The faucet is turned on.",
                "event-like 'turned on/off'",
            ),
            (
                "The lid is secured by the latch.",
                "The lid is secured by the latch.",
                "passive construction",
            ),
            (
                "The kettle was on the base.",
                "The kettle was on the base.",
                "not in simple present tense",
            ),
            (
                "Water flowed from the faucet.",
                "Water flowed from the faucet.",
                "not in simple present tense",
            ),
            (
                "The cabinet is empty.",
                "The cabinet is observed to be empty.",
                "inspection-process language",
            ),
            (
                "The bowl is on the dish rack.",
                "The bowl is on the drying rack.",
                "dish rack",
            ),
            (
                "The ceramic plate is not clean.",
                "The dirty ceramic plate is on the countertop.",
                "changes predicate meaning",
            ),
        )
        for source, normalized, expected_fragment in cases:
            with self.subTest(source=source, normalized=normalized):
                self.assert_rejected(source, normalized, expected_fragment)


class TypedSchemaNormalizationTest(unittest.TestCase):
    def setUp(self):
        self.standalone_source = {
            "action_name": "inspect cabinet and determine it is empty",
            "manuality": "unimanual",
            "precondition": [
                "Whether the cabinet is empty is unknown",
                "The cabinet door is closed",
            ],
            "effect": [
                "Whether the cabinet is empty is known",
                "The cabinet is empty",
                "The cabinet door is open",
            ],
        }
        self.standalone_normalized = {
            "action_name": "inspect cabinet and determine it is empty",
            "manuality": "unimanual",
            "precondition": [
                "It is not that it is known whether the cabinet is empty.",
                "It is not that the cabinet door is open.",
            ],
            "effect": [
                "It is known whether the cabinet is empty.",
                "The cabinet is empty.",
                "The cabinet door is open.",
            ],
        }
        self.coordinated_source = {
            "action_name": "wash ceramic plate with sponge",
            "manuality": "bimanual",
            "bimanual_type": "coordinated",
            "precondition": [
                "The ceramic plate is not clean",
                "The ceramic plate is in the sink",
                "The faucet is on",
            ],
            "effect": [
                "The ceramic plate is clean",
                "The ceramic plate does not have soap suds",
            ],
        }
        self.coordinated_normalized = {
            "action_name": "wash ceramic plate with sponge",
            "manuality": "bimanual",
            "bimanual_type": "coordinated",
            "precondition": [
                "It is not that the ceramic plate is clean.",
                "The ceramic plate is in the sink.",
                "The faucet is on.",
            ],
            "effect": [
                "The ceramic plate is clean.",
                "It is not that the ceramic plate has soap suds.",
            ],
        }
        self.uncoordinated_source = {
            "bimanual_action_definition": {
                "action_name": "open cabinet and move cup into cabinet",
                "manuality": "bimanual",
                "bimanual_type": "uncoordinated",
                "precondition": [
                    "The cabinet door is closed",
                    "The cup is on the countertop",
                ],
                "effect": [
                    "The cabinet door is open",
                    "The cup is inside the cabinet",
                    "The cup is not on the countertop",
                ],
            },
            "sequential_unimanual_action_definitions": [
                {
                    "source_hand": "right",
                    "action_name": "open cabinet door",
                    "manuality": "unimanual",
                    "precondition": ["The cabinet door is closed"],
                    "effect": ["The cabinet door is open"],
                },
                {
                    "source_hand": "left",
                    "action_name": "move cup from countertop into cabinet",
                    "manuality": "unimanual",
                    "precondition": [
                        "The cabinet door is open",
                        "The cup is on the countertop",
                    ],
                    "effect": [
                        "The cup is inside the cabinet",
                        "The cup is not on the countertop",
                    ],
                },
            ],
        }

    @staticmethod
    def response_for_request(request, normalized_by_source):
        return {
            "normalized_predicates": [
                {
                    "predicate_id": record["predicate_id"],
                    "normalized_predicate": normalized_by_source[
                        record["source_predicate"]
                    ],
                }
                for record in request["predicates"]
            ]
        }

    def test_standalone_and_coordinated_schema_are_preserved(self):
        for source, expected in (
            (self.standalone_source, self.standalone_normalized),
            (self.coordinated_source, self.coordinated_normalized),
        ):
            request = segment.build_typed_action_normalization_request(source)
            normalized_by_source = {}
            for _, definition in segment._iter_action_definition_objects(expected):
                for field in ("precondition", "effect"):
                    source_definition = dict(
                        segment._iter_action_definition_objects(source)
                    )[_]
                    normalized_by_source.update(
                        zip(source_definition[field], definition[field])
                    )
            response = self.response_for_request(request, normalized_by_source)
            reconstructed = (
                segment.reconstruct_typed_action_from_normalized_predicates(
                    source, request, response
                )
            )
            segment.validate_typed_action_definition_normalization(
                source, reconstructed
            )
            self.assertEqual(reconstructed, expected)

    def test_uncoordinated_wrapper_order_and_shared_predicates_are_preserved(self):
        request = segment.build_typed_action_normalization_request(
            self.uncoordinated_source
        )
        sources = [record["source_predicate"] for record in request["predicates"]]
        self.assertEqual(sources.count("The cabinet door is closed"), 1)
        closed_record = next(
            record
            for record in request["predicates"]
            if record["source_predicate"] == "The cabinet door is closed"
        )
        self.assertEqual(len(closed_record["occurrences"]), 2)

        normalized_by_source = {
            "The cabinet door is closed": (
                "It is not that the cabinet door is open."
            ),
            "The cup is on the countertop": "The cup is on the countertop.",
            "The cabinet door is open": "The cabinet door is open.",
            "The cup is inside the cabinet": "The cup is inside the cabinet.",
            "The cup is not on the countertop": (
                "It is not that the cup is on the countertop."
            ),
        }
        response = self.response_for_request(request, normalized_by_source)
        reconstructed = segment.reconstruct_typed_action_from_normalized_predicates(
            self.uncoordinated_source, request, response
        )
        segment.validate_typed_action_definition_normalization(
            self.uncoordinated_source, reconstructed
        )
        self.assertEqual(
            reconstructed["sequential_unimanual_action_definitions"][0][
                "source_hand"
            ],
            "right",
        )
        self.assertEqual(
            reconstructed["sequential_unimanual_action_definitions"][1][
                "source_hand"
            ],
            "left",
        )
        self.assertEqual(
            reconstructed["bimanual_action_definition"]["precondition"][0],
            reconstructed["sequential_unimanual_action_definitions"][0][
                "precondition"
            ][0],
        )

    def test_response_id_and_metadata_mutations_are_rejected(self):
        request = segment.build_typed_action_normalization_request(
            self.standalone_source
        )
        response = {
            "normalized_predicates": [
                {
                    "predicate_id": record["predicate_id"],
                    "normalized_predicate": record["source_predicate"] + ".",
                }
                for record in request["predicates"]
            ]
        }
        response["normalized_predicates"].pop()
        with self.assertRaisesRegex(ValueError, "exactly match input order"):
            segment.reconstruct_typed_action_from_normalized_predicates(
                self.standalone_source, request, response
            )

        mutated = copy.deepcopy(self.standalone_normalized)
        mutated["manuality"] = "bimanual"
        with self.assertRaisesRegex(ValueError, "changed schema"):
            segment.validate_typed_action_definition_normalization(
                self.standalone_source, mutated
            )

    def test_retry_feedback_and_validated_skip(self):
        target = {
            "hands": "right",
            "action_type": "information_gathering",
            "summary": "Inspect the cabinet to determine whether it is empty",
            "primary_object": "cabinet",
        }
        with tempfile.TemporaryDirectory() as data_dir:
            os.mkdir(os.path.join(data_dir, "T1_processed"))
            open(os.path.join(data_dir, "T1_fps_20.mp4"), "wb").close()
            segmentation_dir = os.path.join(data_dir, "segments")
            operator_dir = os.path.join(data_dir, "operators")
            os.mkdir(segmentation_dir)
            os.mkdir(operator_dir)
            with open(os.path.join(segmentation_dir, "T1.json"), "w") as file:
                json.dump([target], file)
            with open(os.path.join(operator_dir, "T1.json"), "w") as file:
                json.dump([self.standalone_source], file)
            generation_manifest_path = os.path.join(
                operator_dir, "action_definition_generation_manifest.json"
            )
            with open(generation_manifest_path, "w") as file:
                json.dump(
                    {
                        "version": "general-purpose-typed-action-generation-v1",
                        "video_count": 1,
                        "videos": {
                            "T1": {
                                "semantic_sha256": segment._sha256_file(
                                    os.path.join(segmentation_dir, "T1.json")
                                ),
                                "output_sha256": segment._sha256_file(
                                    os.path.join(operator_dir, "T1.json")
                                ),
                            }
                        },
                    },
                    file,
                )
            semantic_audit_path = os.path.join(
                operator_dir, "action_definition_semantic_sequence_audit.json"
            )
            with open(semantic_audit_path, "w") as file:
                json.dump(
                    {
                        "version": segment._ACTION_SEQUENCE_SEMANTIC_AUDIT_VERSION,
                        "all_videos_pass": True,
                        "video_count": 1,
                        "videos": {
                            "T1": {
                                "overall_verdict": "pass",
                                "semantic_sha256": segment._sha256_file(
                                    os.path.join(segmentation_dir, "T1.json")
                                ),
                                "operator_sha256": segment._sha256_file(
                                    os.path.join(operator_dir, "T1.json")
                                ),
                            }
                        },
                    },
                    file,
                )

            request = segment.build_typed_action_normalization_request(
                self.standalone_source
            )
            valid_by_source = dict(
                zip(
                    self.standalone_source["precondition"]
                    + self.standalone_source["effect"],
                    self.standalone_normalized["precondition"]
                    + self.standalone_normalized["effect"],
                )
            )
            valid_response = self.response_for_request(request, valid_by_source)
            invalid_response = copy.deepcopy(valid_response)
            invalid_response["normalized_predicates"].pop()
            responses = [invalid_response, valid_response]
            prompts = []

            def fake_chat(messages, **kwargs):
                prompts.append(messages[0]["content"])
                response = responses[len(prompts) - 1]
                return ["```json\n" + json.dumps(response) + "\n```"]

            with mock.patch.object(
                segment, "get_chat_completions", side_effect=fake_chat
            ):
                segment.normalize_action_descriptions_async(
                    data_dir=data_dir,
                    segmentation_version_name="segments",
                    operator_version_name="operators",
                    writer_engine="fake-engine",
                    reasoning_effort="medium",
                    max_concurrency=1,
                )
            self.assertEqual(len(prompts), 2)
            self.assertIn("Previous Attempt Validation Feedback", prompts[1])
            self.assertIn("Previous Attempt JSON To Repair", prompts[1])
            self.assertIn('"normalized_predicates"', prompts[1])
            normalized_path = os.path.join(
                operator_dir, "T1_normalized.json"
            )
            with open(normalized_path) as file:
                self.assertEqual(json.load(file), [self.standalone_normalized])

            with mock.patch.object(
                segment,
                "get_chat_completions",
                side_effect=AssertionError("validated output must skip API"),
            ):
                segment.normalize_action_descriptions_async(
                    data_dir=data_dir,
                    segmentation_version_name="segments",
                    operator_version_name="operators",
                    writer_engine="fake-engine",
                    reasoning_effort="medium",
                    max_concurrency=1,
                )


if __name__ == "__main__":
    unittest.main()
