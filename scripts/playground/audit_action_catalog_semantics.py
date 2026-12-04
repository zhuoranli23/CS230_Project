"""Independent LLM audit of a final typed action catalog's semantic triples."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

from paw.foundation_model.gpt import get_chat_completions
from scripts.playground.segment import _sha256_file, _write_json_atomically, parse_json


def _validate_response(response, action_ids, pair_count, catalog_hash, semantic_hash):
    required = {
        "catalog_sha256",
        "semantic_catalog_sha256",
        "audited_action_ids",
        "audited_pair_count",
        "equivalent_pairs",
        "under_specified_cases",
        "catalog_complete_and_nonredundant",
        "summary",
    }
    if not isinstance(response, dict) or set(response) != required:
        raise ValueError(f"response fields must be exactly {sorted(required)}")
    if response["catalog_sha256"] != catalog_hash:
        raise ValueError("catalog_sha256 does not match the audited input")
    if response["semantic_catalog_sha256"] != semantic_hash:
        raise ValueError("semantic_catalog_sha256 does not match the audited input")
    if response["audited_action_ids"] != action_ids:
        raise ValueError("audited_action_ids must equal the supplied ordered ID list")
    if response["audited_pair_count"] != pair_count:
        raise ValueError(f"audited_pair_count must be {pair_count}")
    if not isinstance(response["equivalent_pairs"], list):
        raise ValueError("equivalent_pairs must be a list")
    known_ids = set(action_ids)
    seen_pairs = set()
    for index, pair in enumerate(response["equivalent_pairs"]):
        if not isinstance(pair, dict) or set(pair) != {
            "first_action_id",
            "second_action_id",
            "rationale",
        }:
            raise ValueError(f"equivalent_pairs[{index}] has invalid fields")
        first = pair["first_action_id"]
        second = pair["second_action_id"]
        if first not in known_ids or second not in known_ids or first == second:
            raise ValueError(f"equivalent_pairs[{index}] uses invalid action IDs")
        key = tuple(sorted((first, second)))
        if key in seen_pairs:
            raise ValueError("equivalent_pairs contains a duplicate unordered pair")
        seen_pairs.add(key)
        if not isinstance(pair["rationale"], str) or not pair["rationale"].strip():
            raise ValueError(f"equivalent_pairs[{index}].rationale must be non-empty")
    if not isinstance(response["under_specified_cases"], list):
        raise ValueError("under_specified_cases must be a list")
    for index, case in enumerate(response["under_specified_cases"]):
        if not isinstance(case, dict) or set(case) != {
            "action_id",
            "more_specific_action_ids",
            "rationale",
        }:
            raise ValueError(f"under_specified_cases[{index}] has invalid fields")
        if case["action_id"] not in known_ids:
            raise ValueError(f"under_specified_cases[{index}] uses an unknown action ID")
        more_specific = case["more_specific_action_ids"]
        if (
            not isinstance(more_specific, list)
            or not more_specific
            or any(value not in known_ids for value in more_specific)
        ):
            raise ValueError(
                f"under_specified_cases[{index}].more_specific_action_ids is invalid"
            )
        if not isinstance(case["rationale"], str) or not case["rationale"].strip():
            raise ValueError(
                f"under_specified_cases[{index}].rationale must be non-empty"
            )
    expected_pass = not response["equivalent_pairs"] and not response[
        "under_specified_cases"
    ]
    if response["catalog_complete_and_nonredundant"] is not expected_pass:
        raise ValueError(
            "catalog_complete_and_nonredundant disagrees with the reported issues"
        )
    if not isinstance(response["summary"], str) or not response["summary"].strip():
        raise ValueError("summary must be non-empty")
    return response


def _parse_response_json(content):
    """Accept either strict raw JSON or the repository's fenced JSON format."""
    try:
        return json.loads(content)
    except (TypeError, json.JSONDecodeError):
        return parse_json(content)


def audit_catalog(operator_dir: Path, output_path: Path, max_attempts: int = 5):
    semantic_path = operator_dir / "unified_action_semantics.json"
    typed_path = operator_dir / "unified_actions.json"
    semantic_catalog = json.loads(semantic_path.read_text())
    typed_catalog = json.loads(typed_path.read_text())
    if not isinstance(semantic_catalog, list) or not semantic_catalog:
        raise ValueError("unified_action_semantics.json must be a non-empty list")
    if len(typed_catalog) != len(semantic_catalog):
        raise ValueError("typed and semantic catalog counts differ")
    records = []
    for index, action in enumerate(semantic_catalog):
        if not isinstance(action, dict) or set(action) != {
            "action_name",
            "precondition",
            "effect",
        }:
            raise ValueError(f"semantic catalog action[{index}] has invalid schema")
        records.append({"action_id": f"A{index:02d}", **action})
    action_ids = [record["action_id"] for record in records]
    pair_count = len(records) * (len(records) - 1) // 2
    catalog_hash = _sha256_file(str(typed_path))
    semantic_hash = _sha256_file(str(semantic_path))
    prompt = f"""
You are an independent planning-domain auditor. Audit the complete action
catalog below for semantic duplicates and genuinely under-specified action
identities.

The compared semantic payload contains action_name, precondition, and effect.
Use the action-name task semantics as the PRIMARY criterion. Ignore manuality,
bimanual type, source hand, observed timing, and execution-variant metadata.

Two actions are equivalent when their names denote the same main operation and
task outcome over the same stable entities, tools, semantic roles, source, and
destination. Exact wording does not matter: verb paraphrases and different
levels of motion detail can express the same task action.

Preconditions and effects are SECONDARY evidence, not equality gates. Their
wording, order, number, specificity, optional context, or incidental physical
details may differ because independently generated definitions are stochastic.
Missing or extra predicates alone must never block equivalence. Use them only
to clarify an ambiguous action name or to identify a genuine conflict in the
core action identity: a different object, reversed source/destination, opposite
activation outcome, different queried property or observed value, or a
different principal task result.

Distinguish principal task roles from incidental implementation details. A
location or motion that only explains how an auxiliary component, tool, cover,
or support was handled does not create a different task action. A different
source or destination of the principal moved, disposed, or queried object does.

Do not collapse a compound action into one component action. An additional
verb phrase is a distinct principal subgoal only when it establishes an
independent task goal or reusable planning interface. The presence of `and` or
multiple verbs alone is not sufficient. In a continuous episode, acquiring,
unfolding, tearing, preparing, tensioning, releasing, or putting down an
auxiliary tool or material may be implementation detail for the named principal
operation. After transferring contents out of a source carrier, placing the
now-empty carrier on a support may likewise be cleanup/release detail when that
placement is not a later planning requirement; different cleanup-support
locations then do not define different principal transfer actions. A means
phrase such as "open an enclosure by moving its cover" may elaborate one
operation when that component motion physically realizes the same outcome.
Opening, closing, locking, or unlocking an access structure is nevertheless an
independent principal state transition when the resulting access state persists
after release. An action that both establishes that access state and transfers
an object is not equivalent to a transfer-only action that assumes the access
state already holds. Treat the cover motion as a means only when it is another
description of the same opening/closing outcome, not when opening/closing is an
additional persistent outcome alongside transfer.

Inspect every unordered pair among the {len(records)} actions, exactly
{pair_count} pairs. Report an under-specified case only when its action name
omits a core entity, operation, source/destination, or outcome needed to decide
which otherwise-similar task action it denotes. Do not label an action
under-specified merely because its predicate lists are shorter.

Typed catalog SHA-256: {catalog_hash}
Semantic catalog SHA-256: {semantic_hash}
Ordered action IDs: {json.dumps(action_ids)}

Catalog:
```json
{json.dumps(records, indent=2)}
```

Return exactly one JSON object with these fields:
{{
  "catalog_sha256": "{catalog_hash}",
  "semantic_catalog_sha256": "{semantic_hash}",
  "audited_action_ids": {json.dumps(action_ids)},
  "audited_pair_count": {pair_count},
  "equivalent_pairs": [
    {{
      "first_action_id": "A00",
      "second_action_id": "A01",
      "rationale": "why the two names denote the same core task action and why predicates do not reveal a core conflict"
    }}
  ],
  "under_specified_cases": [
    {{
      "action_id": "A00",
      "more_specific_action_ids": ["A01"],
      "rationale": "what core action-identity detail is missing"
    }}
  ],
  "catalog_complete_and_nonredundant": true,
  "summary": "concise audit conclusion"
}}

Use empty arrays when no issues exist. Output JSON only.
""".strip()

    feedback = ""
    last_error = None
    for attempt in range(max_attempts):
        attempt_prompt = prompt
        if feedback:
            attempt_prompt += (
                "\n\nYour previous response failed deterministic validation. "
                f"Correct it using this feedback:\n{feedback}"
            )
        try:
            completions = get_chat_completions(
                [{"role": "user", "content": attempt_prompt}],
                engine="gpt-5.6-sol",
                reasoning_effort="medium",
            )
            if not completions:
                raise ValueError("model returned no completion")
            parsed = _parse_response_json(completions[0])
            validated = _validate_response(
                parsed, action_ids, pair_count, catalog_hash, semantic_hash
            )
            report = {
                "schema_version": 2,
                "model": "gpt-5.6-sol",
                "reasoning_effort": "medium",
                "audited_at_utc": datetime.now(timezone.utc).isoformat(),
                **validated,
            }
            _write_json_atomically(str(output_path), report)
            if not report["catalog_complete_and_nonredundant"]:
                raise RuntimeError(
                    "Independent catalog audit found semantic issues; see "
                    f"{output_path}"
                )
            return report
        except RuntimeError:
            raise
        except Exception as exc:
            last_error = exc
            feedback = str(exc)
            print(f"Independent catalog audit attempt {attempt + 1} failed: {exc}")
    raise RuntimeError(
        f"Independent catalog audit failed after {max_attempts} attempts: {last_error}"
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--operator-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    output = args.output or args.operator_dir / (
        "action_unification_independent_semantic_audit.json"
    )
    report = audit_catalog(args.operator_dir, output)
    print(
        "Independent action-catalog audit PASS: "
        f"{len(report['audited_action_ids'])} actions, "
        f"{report['audited_pair_count']} unordered pairs"
    )
    print(output)


if __name__ == "__main__":
    main()
