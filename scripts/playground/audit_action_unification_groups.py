"""Independent semantic integrity audit for typed action-unification groups."""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

from paw.foundation_model.gpt import get_chat_completions
from scripts.playground.segment import _sha256_file, _write_json_atomically, parse_json


def _stable_hash(value):
    payload = json.dumps(
        value, ensure_ascii=True, sort_keys=True, separators=(",", ":")
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _parse_response(content):
    try:
        return json.loads(content)
    except (TypeError, json.JSONDecodeError):
        return parse_json(content)


def _validate_group_response(response, group_id, payload_hash, member_ids):
    required = {
        "group_id",
        "group_payload_sha256",
        "audited_member_ids",
        "audited_pair_count",
        "non_equivalent_pairs",
        "group_internally_equivalent",
        "summary",
    }
    if not isinstance(response, dict) or set(response) != required:
        raise ValueError(f"response fields must be exactly {sorted(required)}")
    if response["group_id"] != group_id:
        raise ValueError("group_id does not match the audited group")
    if response["group_payload_sha256"] != payload_hash:
        raise ValueError("group_payload_sha256 does not match the audited input")
    if response["audited_member_ids"] != member_ids:
        raise ValueError("audited_member_ids must equal the supplied ordered IDs")
    pair_count = len(member_ids) * (len(member_ids) - 1) // 2
    if response["audited_pair_count"] != pair_count:
        raise ValueError(f"audited_pair_count must be {pair_count}")
    issues = response["non_equivalent_pairs"]
    if not isinstance(issues, list):
        raise ValueError("non_equivalent_pairs must be a list")
    known_ids = set(member_ids)
    seen = set()
    for index, issue in enumerate(issues):
        if not isinstance(issue, dict) or set(issue) != {
            "first_member_id",
            "second_member_id",
            "rationale",
        }:
            raise ValueError(f"non_equivalent_pairs[{index}] has invalid fields")
        first = issue["first_member_id"]
        second = issue["second_member_id"]
        if first not in known_ids or second not in known_ids or first == second:
            raise ValueError(f"non_equivalent_pairs[{index}] has invalid IDs")
        pair = tuple(sorted((first, second)))
        if pair in seen:
            raise ValueError("non_equivalent_pairs contains a duplicate pair")
        seen.add(pair)
        if not isinstance(issue["rationale"], str) or not issue["rationale"].strip():
            raise ValueError(f"non_equivalent_pairs[{index}] needs a rationale")
    if response["group_internally_equivalent"] is not (not issues):
        raise ValueError(
            "group_internally_equivalent disagrees with non_equivalent_pairs"
        )
    if not isinstance(response["summary"], str) or not response["summary"].strip():
        raise ValueError("summary must be non-empty")
    return response


def _audit_prompt(group_id, payload_hash, records):
    member_ids = [record["member_id"] for record in records]
    pair_count = len(member_ids) * (len(member_ids) - 1) // 2
    return f"""
You are an independent planning-domain auditor. Check whether every source
member in one proposed action-unification group denotes the same core task
action.

Use action-name task semantics as the primary criterion. Ignore manuality,
bimanual type, source hand, provenance, and timing. Preconditions and effects
are secondary evidence, not equality gates: wording, order, number,
specificity, optional context, and incidental physical details may differ.

Distinguish principal task outcomes from implementation details. Acquisition,
release, cleanup placement, component motion, tool motion, and means phrases
may realize the same action. Do not split a group for those differences alone.
The presence of `and` or an additional verb is not by itself evidence of an
additional planning action. In one continuous episode, acquiring, unfolding,
tearing, preparing, tensioning, releasing, or putting down an auxiliary tool or
material is an implementation detail when it only enables or completes the
named principal operation and does not establish a separately reusable task
goal. Likewise, after transferring contents out of a source carrier, placing
the now-empty carrier on a support is cleanup/release detail when the principal
outcome remains the contents transfer and the carrier placement is not a later
planning requirement. Different cleanup-support locations do not split that
principal transfer action.

A compound action is not equivalent to one of its components only when the
additional clause establishes an independent principal state transition that
is itself a task goal or planning interface, rather than a means, preparation,
release, or cleanup detail. Also separate different principal objects, reversed
principal source/destination, opposite activation outcomes, different queried
properties or observed values, and different net principal task results.
Opening, closing, locking, or unlocking an access structure is an independent
principal state transition when the resulting access state persists after
release. Therefore an action that both establishes such an access state and
transfers an object is not equivalent to the transfer-only action that assumes
the access state already holds. Component motion is merely a means only when it
physically describes how that same opening, closing, locking, or unlocking
outcome is realized.

Inspect every unordered pair among the {len(records)} members, exactly
{pair_count} pairs. Report only pairs that are genuinely non-equivalent under
this policy.

Group ID: {group_id}
Group payload SHA-256: {payload_hash}
Ordered member IDs: {json.dumps(member_ids)}
Members:
```json
{json.dumps(records, indent=2)}
```

Return exactly one JSON object:
{{
  "group_id": "{group_id}",
  "group_payload_sha256": "{payload_hash}",
  "audited_member_ids": {json.dumps(member_ids)},
  "audited_pair_count": {pair_count},
  "non_equivalent_pairs": [
    {{
      "first_member_id": "<existing ID>",
      "second_member_id": "<existing ID>",
      "rationale": "why these are different task actions"
    }}
  ],
  "group_internally_equivalent": true,
  "summary": "concise conclusion"
}}

Use an empty non_equivalent_pairs array when every pair is equivalent. Output
JSON only.
""".strip()


def audit_groups(operator_dir: Path, output_path: Path, max_attempts: int = 5):
    groups_path = operator_dir / "action_unification_groups.json"
    groups = json.loads(groups_path.read_text())
    reports = []
    for group in groups:
        group_id = group["group_id"]
        records = [
            {
                "member_id": member["member_id"],
                "action_semantics": member["action_semantics"],
            }
            for member in group["members"]
        ]
        records.sort(key=lambda record: record["member_id"])
        payload_hash = _stable_hash(records)
        member_ids = [record["member_id"] for record in records]
        pair_count = len(member_ids) * (len(member_ids) - 1) // 2
        if len(records) == 1:
            reports.append(
                {
                    "group_id": group_id,
                    "group_payload_sha256": payload_hash,
                    "audited_member_ids": member_ids,
                    "audited_pair_count": 0,
                    "non_equivalent_pairs": [],
                    "group_internally_equivalent": True,
                    "summary": "Singleton group.",
                }
            )
            continue

        prompt = _audit_prompt(group_id, payload_hash, records)
        feedback = ""
        last_error = None
        for attempt in range(max_attempts):
            attempt_prompt = prompt
            if feedback:
                attempt_prompt += (
                    "\n\nThe previous response failed deterministic validation. "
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
                reports.append(
                    _validate_group_response(
                        _parse_response(completions[0]),
                        group_id,
                        payload_hash,
                        member_ids,
                    )
                )
                break
            except Exception as exc:
                last_error = exc
                feedback = str(exc)
                print(f"{group_id} audit attempt {attempt + 1} failed: {exc}")
        else:
            raise RuntimeError(
                f"{group_id} audit failed after {max_attempts} attempts: {last_error}"
            )

    all_pass = all(report["group_internally_equivalent"] for report in reports)
    report = {
        "schema_version": 1,
        "model": "gpt-5.6-sol",
        "reasoning_effort": "medium",
        "audited_at_utc": datetime.now(timezone.utc).isoformat(),
        "action_unification_groups_sha256": _sha256_file(str(groups_path)),
        "group_count": len(groups),
        "source_member_count": sum(len(group["members"]) for group in groups),
        "audited_within_group_pair_count": sum(
            item["audited_pair_count"] for item in reports
        ),
        "all_groups_internally_equivalent": all_pass,
        "groups": reports,
    }
    _write_json_atomically(str(output_path), report)
    if not all_pass:
        raise RuntimeError(
            "Independent group-integrity audit found over-merged actions; see "
            f"{output_path}"
        )
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--operator-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    output = args.output or args.operator_dir / (
        "action_unification_independent_group_integrity_audit.json"
    )
    report = audit_groups(args.operator_dir, output)
    print(
        "Independent action-group integrity audit PASS: "
        f"{report['group_count']} groups, "
        f"{report['audited_within_group_pair_count']} within-group pairs"
    )
    print(output)


if __name__ == "__main__":
    main()
