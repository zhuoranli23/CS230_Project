import argparse
import hashlib
import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path

from paw.foundation_model.gpt import get_chat_completions


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _parse_response_json(text: str):
    decoder = json.JSONDecoder()
    stripped = text.strip()
    if stripped.startswith("```"):
        lines = stripped.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        stripped = "\n".join(lines).strip()
    value, end = decoder.raw_decode(stripped)
    if stripped[end:].strip():
        raise ValueError("response contains content after the JSON object")
    return value


def _write_json_atomically(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_path = tempfile.mkstemp(
        dir=path.parent, prefix=f".{path.name}.", suffix=".tmp"
    )
    try:
        with os.fdopen(descriptor, "w") as file:
            json.dump(value, file, indent=2)
            file.write("\n")
        os.replace(temporary_path, path)
    except Exception:
        try:
            os.unlink(temporary_path)
        except FileNotFoundError:
            pass
        raise


def _semantic_records(actions, prefix):
    records = []
    for index, action in enumerate(actions):
        if not isinstance(action, dict):
            raise ValueError(f"catalog entry {index} must be an object")
        semantic = {
            key: action.get(key)
            for key in ("action_name", "precondition", "effect")
        }
        if not isinstance(semantic["action_name"], str) or not semantic[
            "action_name"
        ].strip():
            raise ValueError(f"catalog entry {index} has no action_name")
        for key in ("precondition", "effect"):
            if not isinstance(semantic[key], list) or not all(
                isinstance(item, str) and item.strip() for item in semantic[key]
            ):
                raise ValueError(f"catalog entry {index} has invalid {key}")
        records.append({"action_id": f"{prefix}{index:02d}", **semantic})
    return records


def _validate_response(
    response,
    current_ids,
    reference_ids,
    current_hash,
    reference_hash,
):
    expected_fields = {
        "current_catalog_sha256",
        "reference_catalog_sha256",
        "audited_current_action_ids",
        "audited_reference_action_ids",
        "semantic_alignment",
        "unmatched_current_action_ids",
        "unmatched_reference_action_ids",
        "bijective_semantic_alignment",
        "summary",
    }
    if not isinstance(response, dict) or set(response) != expected_fields:
        raise ValueError("response fields do not match the required schema")
    if response["current_catalog_sha256"] != current_hash:
        raise ValueError("current catalog hash mismatch")
    if response["reference_catalog_sha256"] != reference_hash:
        raise ValueError("reference catalog hash mismatch")
    if response["audited_current_action_ids"] != current_ids:
        raise ValueError("audited current IDs must preserve exact input order")
    if response["audited_reference_action_ids"] != reference_ids:
        raise ValueError("audited reference IDs must preserve exact input order")

    mappings = response["semantic_alignment"]
    if not isinstance(mappings, list):
        raise ValueError("semantic_alignment must be a list")
    mapped_current = []
    mapped_reference = []
    for index, mapping in enumerate(mappings):
        if not isinstance(mapping, dict) or set(mapping) != {
            "current_action_id",
            "reference_action_id",
            "rationale",
        }:
            raise ValueError(f"semantic_alignment[{index}] has invalid fields")
        current_id = mapping["current_action_id"]
        reference_id = mapping["reference_action_id"]
        if current_id not in current_ids or reference_id not in reference_ids:
            raise ValueError(f"semantic_alignment[{index}] uses an unknown ID")
        if not isinstance(mapping["rationale"], str) or not mapping[
            "rationale"
        ].strip():
            raise ValueError(f"semantic_alignment[{index}] needs a rationale")
        mapped_current.append(current_id)
        mapped_reference.append(reference_id)
    if len(mapped_current) != len(set(mapped_current)):
        raise ValueError("a current action is mapped more than once")
    if len(mapped_reference) != len(set(mapped_reference)):
        raise ValueError("a reference action is mapped more than once")

    expected_unmatched_current = [
        action_id for action_id in current_ids if action_id not in mapped_current
    ]
    expected_unmatched_reference = [
        action_id
        for action_id in reference_ids
        if action_id not in mapped_reference
    ]
    if response["unmatched_current_action_ids"] != expected_unmatched_current:
        raise ValueError("unmatched current IDs are incomplete or out of order")
    if response["unmatched_reference_action_ids"] != expected_unmatched_reference:
        raise ValueError("unmatched reference IDs are incomplete or out of order")

    expected_bijection = (
        not expected_unmatched_current
        and not expected_unmatched_reference
        and len(mappings) == len(current_ids) == len(reference_ids)
    )
    if response["bijective_semantic_alignment"] is not expected_bijection:
        raise ValueError("bijective_semantic_alignment is inconsistent")
    if not isinstance(response["summary"], str) or not response["summary"].strip():
        raise ValueError("summary must be non-empty")
    return response


def audit_reference_alignment(
    current_operator_dir: Path,
    reference_catalog_path: Path,
    output_path: Path,
    max_attempts: int = 5,
):
    current_catalog_path = current_operator_dir / "unified_action_semantics.json"
    current_actions = json.loads(current_catalog_path.read_text())
    reference_actions = json.loads(reference_catalog_path.read_text())
    current_records = _semantic_records(current_actions, "C")
    reference_records = _semantic_records(reference_actions, "R")
    current_ids = [record["action_id"] for record in current_records]
    reference_ids = [record["action_id"] for record in reference_records]
    current_hash = _sha256_file(current_catalog_path)
    reference_hash = _sha256_file(reference_catalog_path)

    prompt = f"""
You are an independent planning-domain auditor. Compare a current generated
action catalog against an archived semantic reference. The reference is audit
evidence only: do not rewrite either catalog and do not infer implementation
rules from reference wording.

Construct the maximum one-to-one semantic alignment. Action-name task semantics
are primary. Preconditions and effects are secondary evidence; differences in
wording, order, number, specificity, optional context, or incidental physical
details do not block a match. A match requires the same principal operation,
stable entities and semantic roles, principal source/destination, queried
property and observed value when applicable, and net principal task outcome.

Ignore manuality, bimanual type, source hand, timing, provenance, and execution
metadata. Verb paraphrases such as discard/throw or apply/dispense may match.
Acquiring, unfolding, tearing, preparing, releasing, or putting down an
auxiliary tool/material can be an implementation detail. Placing an empty
source carrier after transferring its contents can be cleanup detail when it
does not establish a separately reused planning goal.

Do not collapse a true compound action into one component. Opening, closing,
locking, or unlocking an access structure is an independent principal state
transition when the resulting access state persists after release. Therefore
an action that establishes that access state and transfers an object is not
equivalent to the transfer-only action that assumes the access state already
holds. A component-motion phrase is merely another expression of opening or
closing only when it physically realizes that same outcome.

Audit every action in both catalogs. Map each action at most once. Include every
unmapped ID in its corresponding unmatched list, preserving source order.

Current catalog SHA-256: {current_hash}
Reference catalog SHA-256: {reference_hash}
Current IDs: {json.dumps(current_ids)}
Reference IDs: {json.dumps(reference_ids)}

Current catalog:
```json
{json.dumps(current_records, indent=2)}
```

Archived reference catalog:
```json
{json.dumps(reference_records, indent=2)}
```

Return exactly one JSON object:
{{
  "current_catalog_sha256": "{current_hash}",
  "reference_catalog_sha256": "{reference_hash}",
  "audited_current_action_ids": {json.dumps(current_ids)},
  "audited_reference_action_ids": {json.dumps(reference_ids)},
  "semantic_alignment": [
    {{
      "current_action_id": "C00",
      "reference_action_id": "R00",
      "rationale": "why these denote the same principal task action"
    }}
  ],
  "unmatched_current_action_ids": [],
  "unmatched_reference_action_ids": [],
  "bijective_semantic_alignment": true,
  "summary": "concise audit conclusion"
}}

Output JSON only.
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
                parsed,
                current_ids,
                reference_ids,
                current_hash,
                reference_hash,
            )
            report = {
                "schema_version": 1,
                "model": "gpt-5.6-sol",
                "reasoning_effort": "medium",
                "audited_at_utc": datetime.now(timezone.utc).isoformat(),
                **validated,
            }
            _write_json_atomically(output_path, report)
            if not report["bijective_semantic_alignment"]:
                raise RuntimeError(
                    "Current catalog is not in one-to-one semantic alignment "
                    f"with the archived reference; see {output_path}"
                )
            return report
        except RuntimeError:
            raise
        except Exception as exc:
            last_error = exc
            feedback = str(exc)
            print(
                f"Reference-alignment audit attempt {attempt + 1} failed: {exc}"
            )
    raise RuntimeError(
        "Reference-alignment audit failed after "
        f"{max_attempts} attempts: {last_error}"
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--current-operator-dir", type=Path, required=True)
    parser.add_argument("--reference-catalog", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = audit_reference_alignment(
        args.current_operator_dir, args.reference_catalog, args.output
    )
    print(
        "Reference-alignment audit PASS: "
        f"{len(report['semantic_alignment'])} one-to-one action mappings"
    )
    print(args.output)


if __name__ == "__main__":
    main()
