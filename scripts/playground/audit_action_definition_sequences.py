"""Independent per-video audit for generated typed action definitions."""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import tempfile
from pathlib import Path

from paw.foundation_model.gpt import get_chat_completions
from scripts.playground import segment


AUDIT_VERSION = "general-purpose-typed-action-sequence-audit-v3"
VERDICTS = {"pass", "needs_correction", "uncertain"}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json_atomically(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_path = tempfile.mkstemp(
        prefix=path.name + ".tmp.", dir=path.parent
    )
    try:
        with os.fdopen(fd, "w") as file:
            json.dump(value, file, indent=2)
        os.replace(temporary_path, path)
    finally:
        if os.path.exists(temporary_path):
            os.remove(temporary_path)


def _prompt(
    video: str,
    semantics: list,
    operators: list,
    vocabulary: list,
    domain_examples: dict,
) -> str:
    records = [
        {
            "index": index,
            "semantic_target": semantic,
            "generated_action_definition": operator,
        }
        for index, (semantic, operator) in enumerate(zip(semantics, operators))
    ]
    return f"""
You are an independent planning-domain auditor. Review every generated typed
action definition for one video. The semantic segmentation is the trusted
demonstration interpretation; the action definitions are proposals.

For every index, check all of the following:

1. The action name denotes the same complete task outcome as the semantic
   target, with stable object identities and no mutable state embedded in an
   object name.
2. Preconditions describe the states required immediately before execution;
   effects describe the complete net state transition. Reject a missing
   planning-critical source, destination, object state, queried property, or
   observed value. Reject invented or contradictory state transitions and
   applicability restrictions unsupported by the target.
3. `manuality`, `bimanual_type`, wrapper shape, and `source_hand` traceability
   match the semantic target. Standalone definitions intentionally have no
   `source_hand`; only nested definitions inside an uncoordinated wrapper carry
   it. A coordinated parent must have no nested action definitions. An
   uncoordinated wrapper must have exactly two nested
   definitions in the semantically executable serial order, regardless of
   observed start times; its parent must equal their net serial transition.
4. Across indices, later preconditions must be feasible after earlier effects.
   A fact never mentioned earlier may be a reasonable initial-state
   assumption. Do not demand irrelevant visual details as predicates.
5. Predicates must be atomic world states. Hand-related predicates are
   forbidden. Cleanliness uses only `clean` / `not clean`. Device state uses
   `is on` / `is not on`, never `turned on/off`. The contact-derived closed
   vocabulary constrains annotated task-object identities in the semantic
   target. It is not an exhaustive predicate ontology: state-bearing entities,
   materials, availability concepts, and explicit user-provided examples may
   legitimately introduce terms absent from contact annotations.
6. The optional user-provided examples below are authoritative, explicit
   task-domain guidance, but are non-exhaustive. Do not reject a required
   cleanliness role, device-state entity, or object relation that these
   examples explicitly require. Action definitions abstract world-state
   transitions; they need not encode every visible intermediate placement
   unless it is part of the semantic outcome or required by a later action.
7. This audit occurs before predicate normalization. Do not report a problem
   solely because equivalent raw wording uses `closed` versus `not open`, `off`
   versus `not on`, or another normalization rewrite. Do report a causal gap
   when a later precondition is not logically established by any earlier
   effect and cannot be an unchanged initial fact. A producer and consumer may
   use different equivalent wording only when that equivalence is logically
   clear; `container lid is not on container` does not by itself establish a
   separately asserted `container lid is open` state.
8. The canonical cleanliness transition of the cleaned supporting object or
   surface (`not clean` to `clean`) is sufficient for a cleaning action. Do not
   additionally require `stain is on/not on surface` unless an explicit example
   requires it. Do not require unchanged effects or require an action name to
   mention returning an object to the same initial location. If an effect is
   already true before an action, omitting it is correct rather than a missing
   net change.

Closed object vocabulary:
{json.dumps(vocabulary)}

Optional explicit user-provided domain examples:
```json
{json.dumps(domain_examples, indent=2)}
```

Input records:
```json
{json.dumps(records, indent=2)}
```

Return JSON only, with exactly this schema:
{{
  "video": "{video}",
  "audited_indices": {json.dumps(list(range(len(records))))},
  "reviews": [
    {{
      "index": 0,
      "verdict": "pass | needs_correction | uncertain",
      "issues": ["specific issue, empty when passing"],
      "evidence": "concise justification covering name, transition, typed schema, and sequence role"
    }}
  ],
  "overall_verdict": "pass | needs_correction | uncertain"
}}
""".strip()


def _validate(result, video: str, count: int) -> dict:
    required = {"video", "audited_indices", "reviews", "overall_verdict"}
    if not isinstance(result, dict) or set(result) != required:
        raise ValueError("audit response has invalid top-level schema")
    indices = list(range(count))
    if result["video"] != video or result["audited_indices"] != indices:
        raise ValueError("audit response identifies incomplete or wrong inputs")
    if result["overall_verdict"] not in VERDICTS:
        raise ValueError("audit response has invalid overall_verdict")
    reviews = result["reviews"]
    if not isinstance(reviews, list) or len(reviews) != count:
        raise ValueError("audit response must review every action exactly once")
    if [review.get("index") for review in reviews] != indices:
        raise ValueError("audit review indices are missing or out of order")
    for review in reviews:
        if set(review) != {"index", "verdict", "issues", "evidence"}:
            raise ValueError("audit review has invalid schema")
        if review["verdict"] not in VERDICTS:
            raise ValueError("audit review has invalid verdict")
        if not isinstance(review["issues"], list) or any(
            not isinstance(issue, str) or not issue.strip()
            for issue in review["issues"]
        ):
            raise ValueError("audit issues must be a list of non-empty strings")
        if review["verdict"] == "pass" and review["issues"]:
            raise ValueError("passing audit reviews must have no issues")
        if review["verdict"] == "needs_correction" and not review["issues"]:
            raise ValueError("needs_correction reviews must identify an issue")
        if not isinstance(review["evidence"], str) or not review["evidence"].strip():
            raise ValueError("audit evidence must be non-empty")
    verdicts = {review["verdict"] for review in reviews}
    expected = (
        "needs_correction"
        if "needs_correction" in verdicts
        else "uncertain" if "uncertain" in verdicts else "pass"
    )
    if result["overall_verdict"] != expected:
        raise ValueError("overall_verdict disagrees with per-action reviews")
    return result


def _audit_one(
    video: str,
    semantic_path: Path,
    operator_path: Path,
    vocabulary: list,
    domain_examples: dict,
    output_dir: Path,
    model: str,
    reasoning_effort: str,
    max_attempts: int,
) -> dict:
    semantics = json.loads(semantic_path.read_text())
    operators = json.loads(operator_path.read_text())
    segment.validate_typed_action_definition_sequence(semantics, operators)
    prompt = _prompt(video, semantics, operators, vocabulary, domain_examples)
    feedback = ""
    last_error = None
    for attempt in range(1, max_attempts + 1):
        attempt_prompt = prompt
        if feedback:
            attempt_prompt += (
                "\n\nYour previous response failed deterministic response "
                f"validation. Correct it using this feedback:\n{feedback}"
            )
        try:
            responses = get_chat_completions(
                [{"role": "user", "content": attempt_prompt}],
                engine=model,
                reasoning_effort=reasoning_effort,
            )
            if not responses:
                raise ValueError("audit model returned no response")
            try:
                parsed = json.loads(responses[0])
            except json.JSONDecodeError:
                parsed = segment.parse_json(responses[0])
            validated = _validate(parsed, video, len(semantics))
            report = {
                "version": AUDIT_VERSION,
                "model": model,
                "reasoning_effort": reasoning_effort,
                "semantic_sha256": _sha256(semantic_path),
                "operator_sha256": _sha256(operator_path),
                "attempts": attempt,
                **validated,
            }
            _write_json_atomically(output_dir / f"{video}.json", report)
            return report
        except Exception as exc:
            last_error = exc
            feedback = str(exc)
    raise RuntimeError(f"{video} audit failed after {max_attempts}: {last_error}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--semantic-version", required=True)
    parser.add_argument("--operator-version", required=True)
    parser.add_argument("--manual-contact-version", default="manual_contact_annotation")
    parser.add_argument("--domain-examples-path", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model", default="gpt-5.6-sol")
    parser.add_argument("--reasoning-effort", default="medium")
    parser.add_argument("--max-concurrency", type=int, default=4)
    parser.add_argument("--max-attempts", type=int, default=5)
    args = parser.parse_args()

    semantic_dir = args.data_dir / args.semantic_version
    operator_dir = args.data_dir / args.operator_version
    vocabulary_payload = segment.build_temporal_segmentation_object_vocabulary(
        str(args.data_dir), args.manual_contact_version
    )
    domain_examples, _, domain_examples_fingerprint = (
        segment._load_optional_domain_examples(
            str(args.domain_examples_path) if args.domain_examples_path else None
        )
    )
    vocabulary_payload = segment._extend_object_vocabulary_with_explicit_examples(
        vocabulary_payload, domain_examples
    )
    vocabulary = vocabulary_payload["canonical_object_names"]
    videos = sorted(path.stem for path in semantic_dir.glob("IMG_*.json"))
    results = {}
    with concurrent.futures.ThreadPoolExecutor(
        max_workers=args.max_concurrency
    ) as executor:
        futures = {
            executor.submit(
                _audit_one,
                video,
                semantic_dir / f"{video}.json",
                operator_dir / f"{video}.json",
                vocabulary,
                domain_examples,
                args.output_dir,
                args.model,
                args.reasoning_effort,
                args.max_attempts,
            ): video
            for video in videos
        }
        for future in concurrent.futures.as_completed(futures):
            video = futures[future]
            results[video] = future.result()
            print(video, results[video]["overall_verdict"])

    summary = {
        "version": AUDIT_VERSION,
        "model": args.model,
        "reasoning_effort": args.reasoning_effort,
        "domain_examples_fingerprint": domain_examples_fingerprint,
        "video_count": len(videos),
        "all_videos_pass": all(
            result["overall_verdict"] == "pass" for result in results.values()
        ),
        "verdict_counts": {
            verdict: sum(
                result["overall_verdict"] == verdict for result in results.values()
            )
            for verdict in sorted(VERDICTS)
        },
        "videos": {
            video: {
                "overall_verdict": results[video]["overall_verdict"],
                "semantic_sha256": results[video]["semantic_sha256"],
                "operator_sha256": results[video]["operator_sha256"],
            }
            for video in videos
        },
    }
    _write_json_atomically(args.output_dir / "summary.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
