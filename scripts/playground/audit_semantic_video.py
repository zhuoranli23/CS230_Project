"""Adversarial video-grounded audit for typed high-level segmentation.

This tool is read-only with respect to pipeline outputs. It asks Gemini to
inspect every top-level semantic segment against the corresponding 20 fps
video, validates complete per-segment coverage, and saves review evidence for
human follow-up. It never applies model-proposed corrections automatically.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import tempfile
import time
from pathlib import Path

from paw.foundation_model.gemini import (
    query_gemini,
    remove_video_from_gemini,
    upload_video_to_gemini,
)
from paw.foundation_model.parsing import parse_json
from scripts.playground import segment


MODEL = "gemini-3.5-flash"
AUDIT_PROMPT_VERSION = "general-purpose-typed-semantic-video-audit-v3-reference-grounded"
VERDICTS = {"pass", "needs_correction", "uncertain"}
REVIEW_FIELDS = {
    "index",
    "semantic_label_verdict",
    "manuality_and_type_verdict",
    "start_boundary_verdict",
    "end_boundary_verdict",
    "proposed_summary",
    "proposed_bimanual_type",
    "proposed_start_time",
    "proposed_end_time",
    "evidence",
}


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


def _compact_semantics(segments: list[dict]) -> list[dict]:
    compact = []
    for index, segment in enumerate(segments):
        record = {
            "index": index,
            "hands": segment.get("hands"),
            "bimanual_type": segment.get("bimanual_type"),
            "start_time": segment.get("start_time"),
            "end_time": segment.get("end_time"),
            "action_type": segment.get("action_type"),
            "summary": segment.get("summary"),
            "primary_object": segment.get("primary_object"),
        }
        if segment.get("hands") == "both":
            nested = segment.get("unimanual_actions", {})
            record["nested_actions"] = {
                hand: {
                    "start_time": nested.get(hand, {}).get("start_time"),
                    "end_time": nested.get(hand, {}).get("end_time"),
                    "summary": nested.get(hand, {}).get("summary"),
                    "primary_object": nested.get(hand, {}).get(
                        "primary_object"
                    ),
                }
                for hand in ("left_hand", "right_hand")
            }
            record["bimanual_type_rationale"] = segment.get(
                "bimanual_type_rationale"
            )
        compact.append(record)
    return compact


def _compact_contacts(contacts: list[dict]) -> list[dict]:
    return [
        {
            key: contact.get(key)
            for key in ("type", "hand", "objects", "start", "end")
            if key in contact
        }
        for contact in contacts
    ]


def _compact_primitives(primitives: dict) -> dict:
    return {
        hand: [
            {
                "primitive_type": item.get("primitive_type"),
                "start_time": item.get("start_time"),
                "end_time": item.get("end_time"),
            }
            for item in primitives.get(hand, [])
        ]
        for hand in ("left_hand", "right_hand")
    }


def _audit_prompt(
    video_name: str,
    pass_id: int,
    segments: list[dict],
    contacts: list[dict],
    primitives: dict,
    domain_examples_text: str,
    reference_segments: list[dict] | None = None,
) -> str:
    pass_instruction = (
        "Perform a holistic first-pass review. Verify task semantics, hand "
        "attribution, bimanual type, and both boundaries."
        if pass_id == 1
        else
        "Perform an independent adversarial review. Try to falsify every "
        "segment, focusing especially on premature starts, late ends, omitted "
        "sub-actions, incorrect action direction, and coordinated versus "
        "uncoordinated classification. Do not copy an apparent first-pass "
        "conclusion."
    )
    payload = {
        "video": video_name,
        "semantic_segments": _compact_semantics(segments),
        "archived_sanity_reference": (
            _compact_semantics(reference_segments)
            if reference_segments is not None
            else None
        ),
        "manual_contact_annotation": _compact_contacts(contacts),
        "low_level_contact_primitives": _compact_primitives(primitives),
    }
    optional_examples = (
        "\n\nOPTIONAL USER-PROVIDED DOMAIN EXAMPLES (non-exhaustive context; "
        "never treat these as a required action catalog):\n```json\n"
        + domain_examples_text
        + "\n```"
        if domain_examples_text
        else ""
    )
    return f"""
You are the final independent visual auditor for a typed-bimanual temporal
segmentation research pipeline. Inspect the attached 20 fps video itself at
every supplied timestamp. The JSON is a proposal, not ground truth.

The optional `archived_sanity_reference` comes from a superseded pipeline and
is supplied only to expose possible omissions, incorrect splits, type drift,
or boundary drift. Compare its action count, order, semantics, manuality/type,
and timestamps against the current proposal. Never copy it blindly: the video,
manual contacts, and validated primitives are authoritative. For every current
versus reference difference, inspect the video and explain in `evidence` why
the current result is correct or why it needs correction. If the reference
contains an action absent from the current proposal, mark the nearest affected
current segment `needs_correction` and explain the omission.

{pass_instruction}

Audit every top-level segment index exactly once. Apply these definitions:

1. A standalone or nested unimanual semantic action is exactly one complete
   hand-free-to-hand-free episode: meaningful target-directed free approach,
   uninterrupted contact/use/release, then cleanup withdrawal to hand-free.
   Acquisition, use, and release inside one uninterrupted contact episode are
   phases of one action, not separate actions. Do not include unrelated idle
   footage before approach or after cleanup.
   If the hand acquires an object or tool and then uses it before release to
   create a visible task outcome, the semantic label must name that use or
   outcome. An acquisition-only label is incorrect for such a complete episode.
2. A typed bimanual parent is the exact union of two overlapping complete
   left/right episodes. `uncoordinated` means some sequential execution of the
   two complete actions reaches the same result without simultaneous physical
   support. `coordinated` requires simultaneous stabilization, support,
   counter-force, tension, alignment, or load sharing. Temporal overlap alone
   is insufficient.
   Each coordinated nested action must name that hand's own contribution. A
   supporting/stabilizing hand must not simply copy the joint parent label.
3. A start boundary passes only when it is the onset of the meaningful
   preparatory free motion for that action, or a genuinely justified video
   start. An end boundary passes only after task outcome, release, and cleanup
   withdrawal, and before unrelated idle or the next action. Brief hand-free
   portions at the edges are expected; long unrelated footage is not.
   These are egocentric videos: when a hand is outside the camera view but the
   camera wearer is walking or moving toward the action target, the hand is
   still physically free and that target-directed body/camera motion is valid
   preparatory `move_free`. A segment may therefore validly start at 00:00.
   Likewise, preserve the continuous post-release withdrawal until the hand is
   free; do not truncate exactly at contact release. Do not propose a tighter
   timestamp merely because another point inside the same uninterrupted
   approach or cleanup motion is also plausible. Mark `needs_correction` only
   when the existing boundary includes unrelated idle, another action, or
   excludes an evidenced part of the complete episode.
4. Check state-transition direction from visible before/after state. Check
   every transfer source and destination. Touching adjacent boundaries are not
   temporal overlap.
5. Judge visible evidence conservatively. Use `uncertain` when the video does
   not support a precise judgment. Never invent a correction merely to be
   helpful. Proposed timestamps must be `MM:SS` or `MM:SS.sss` and must refer
   to the attached video.

Return exactly one fenced JSON object with this schema and no prose after it:

```json
{{
  "video": "{video_name}",
  "pass_id": {pass_id},
  "segments": [
    {{
      "index": 0,
      "semantic_label_verdict": "pass | needs_correction | uncertain",
      "manuality_and_type_verdict": "pass | needs_correction | uncertain",
      "start_boundary_verdict": "pass | needs_correction | uncertain",
      "end_boundary_verdict": "pass | needs_correction | uncertain",
      "proposed_summary": null,
      "proposed_bimanual_type": null,
      "proposed_start_time": null,
      "proposed_end_time": null,
      "evidence": "Concrete visual evidence for all four verdicts."
    }}
  ],
  "overall_verdict": "pass | needs_correction | uncertain"
}}
```

When a verdict is `needs_correction`, populate the corresponding proposal.
When it is `pass`, leave that proposal null. For standalone actions,
`proposed_bimanual_type` must be null. Preserve the exact input indices.

INPUT DATA:
```json
{json.dumps(payload, indent=2)}
```
{optional_examples}
"""


def _validate_result(
    result,
    video_name: str,
    pass_id: int,
    segment_count: int,
) -> dict:
    expected_top_fields = {
        "video",
        "pass_id",
        "segments",
        "overall_verdict",
    }
    if not isinstance(result, dict) or set(result) != expected_top_fields:
        raise ValueError("audit response has invalid top-level schema")
    if result["video"] != video_name or result["pass_id"] != pass_id:
        raise ValueError("audit response identifies the wrong video or pass")
    if result["overall_verdict"] not in VERDICTS:
        raise ValueError("audit response has invalid overall verdict")
    reviews = result["segments"]
    if not isinstance(reviews, list) or len(reviews) != segment_count:
        raise ValueError("audit response does not cover every segment")
    if [review.get("index") for review in reviews] != list(
        range(segment_count)
    ):
        raise ValueError("audit segment indices are missing or out of order")
    for review in reviews:
        if not isinstance(review, dict) or set(review) != REVIEW_FIELDS:
            raise ValueError("audit segment review has invalid schema")
        for field in (
            "semantic_label_verdict",
            "manuality_and_type_verdict",
            "start_boundary_verdict",
            "end_boundary_verdict",
        ):
            if review[field] not in VERDICTS:
                raise ValueError(f"invalid verdict in {field}")
        if not isinstance(review["evidence"], str) or not review[
            "evidence"
        ].strip():
            raise ValueError("audit segment evidence must be non-empty")
    derived = "pass"
    verdicts = [
        review[field]
        for review in reviews
        for field in (
            "semantic_label_verdict",
            "manuality_and_type_verdict",
            "start_boundary_verdict",
            "end_boundary_verdict",
        )
    ]
    if "needs_correction" in verdicts:
        derived = "needs_correction"
    elif "uncertain" in verdicts:
        derived = "uncertain"
    if result["overall_verdict"] != derived:
        raise ValueError(
            f"overall verdict {result['overall_verdict']!r} disagrees with "
            f"segment verdicts ({derived!r})"
        )
    return result


def _audit_one(
    data_dir: Path,
    semantic_dir: Path,
    contact_dir: Path,
    primitive_dir: Path,
    output_dir: Path,
    mapping_path: Path,
    video_name: str,
    domain_examples_text: str,
    domain_examples_sha256: str | None,
    reference_dir: Path | None,
) -> dict:
    semantic_path = semantic_dir / f"{video_name}.json"
    contact_path = contact_dir / f"{video_name}_contact_manual.json"
    primitive_path = primitive_dir / f"{video_name}.json"
    video_path = data_dir / f"{video_name}_fps_20_compressed_crf_20.mp4"
    with semantic_path.open() as file:
        segments = json.load(file)
    with contact_path.open() as file:
        contacts = json.load(file)
    with primitive_path.open() as file:
        primitives = json.load(file)
    reference_path = (
        reference_dir / f"{video_name}.json"
        if reference_dir is not None
        else None
    )
    if reference_path is not None:
        if not reference_path.exists():
            raise FileNotFoundError(
                f"Missing archived sanity reference: {reference_path}"
            )
        with reference_path.open() as file:
            reference_segments = json.load(file)
    else:
        reference_segments = None

    passes_by_id = {}
    missing_pass_ids = []
    for pass_id in (1, 2):
        output_path = output_dir / f"{video_name}_pass_{pass_id}.json"
        expected_identity = {
            "video_sha256": _sha256(video_path),
            "semantic_sha256": _sha256(semantic_path),
            "contact_sha256": _sha256(contact_path),
            "primitive_sha256": _sha256(primitive_path),
            "model": MODEL,
            "audit_prompt_version": AUDIT_PROMPT_VERSION,
            "domain_examples_sha256": domain_examples_sha256,
            "reference_semantic_sha256": (
                _sha256(reference_path) if reference_path is not None else None
            ),
            "pass_id": pass_id,
        }
        if output_path.exists():
            try:
                with output_path.open() as file:
                    existing = json.load(file)
                if existing.get("input_fingerprints") != expected_identity:
                    raise ValueError("stale fingerprints")
                validated = _validate_result(
                    existing["result"], video_name, pass_id, len(segments)
                )
                passes_by_id[pass_id] = validated
                continue
            except Exception:
                pass
        missing_pass_ids.append(pass_id)

    video_id = None
    if missing_pass_ids:
        output_dir.mkdir(parents=True, exist_ok=True)
        video_id = upload_video_to_gemini(str(video_path), str(mapping_path))

    try:
        for pass_id in missing_pass_ids:
            output_path = output_dir / f"{video_name}_pass_{pass_id}.json"
            expected_identity = {
                "video_sha256": _sha256(video_path),
                "semantic_sha256": _sha256(semantic_path),
                "contact_sha256": _sha256(contact_path),
                "primitive_sha256": _sha256(primitive_path),
                "model": MODEL,
                "audit_prompt_version": AUDIT_PROMPT_VERSION,
                "domain_examples_sha256": domain_examples_sha256,
                "reference_semantic_sha256": (
                    _sha256(reference_path) if reference_path is not None else None
                ),
                "pass_id": pass_id,
            }
            prompt = _audit_prompt(
                video_name,
                pass_id,
                segments,
                contacts,
                primitives,
                domain_examples_text,
                reference_segments,
            )
            previous_text = None
            error = None
            for attempt in range(1, 7):
                repair = ""
                if error:
                    repair = (
                        "\n\nYour previous response failed deterministic validation: "
                        + str(error)
                        + "\nReturn the complete corrected JSON."
                    )
                    if previous_text:
                        repair += "\nPrevious response:\n" + previous_text[:30000]
                try:
                    response = query_gemini(
                        video_id,
                        prompt + repair,
                        model=MODEL,
                        verbose=False,
                    )
                    previous_text = response.text
                    parsed = parse_json(previous_text)
                    validated = _validate_result(
                        parsed, video_name, pass_id, len(segments)
                    )
                    _write_json_atomically(
                        output_path,
                        {
                            "input_fingerprints": expected_identity,
                            "result": validated,
                        },
                    )
                    passes_by_id[pass_id] = validated
                    break
                except Exception as exc:
                    error = exc
                    if attempt == 6:
                        raise
                    time.sleep(min(2 ** (attempt - 1), 16))
    finally:
        if video_id is not None:
            try:
                remove_video_from_gemini(video_id, str(mapping_path))
            except Exception as exc:
                print(
                    f"[{video_name}] Warning: failed to release Gemini video "
                    f"{video_id.name}: {exc}"
                )

    passes = [passes_by_id[pass_id] for pass_id in (1, 2)]

    flagged = []
    for index in range(len(segments)):
        reviews = [result["segments"][index] for result in passes]
        fields = (
            "semantic_label_verdict",
            "manuality_and_type_verdict",
            "start_boundary_verdict",
            "end_boundary_verdict",
        )
        if any(review[field] != "pass" for review in reviews for field in fields):
            flagged.append(index)
    return {
        "video": video_name,
        "segment_count": len(segments),
        "pass_verdicts": [result["overall_verdict"] for result in passes],
        "flagged_segment_indices": flagged,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--semantic-version", required=True)
    parser.add_argument("--contact-version", required=True)
    parser.add_argument("--primitive-version", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-concurrency", type=int, default=4)
    parser.add_argument("--domain-examples-path", type=Path)
    parser.add_argument("--reference-semantic-version")
    args = parser.parse_args()

    semantic_dir = args.data_dir / args.semantic_version
    reference_dir = (
        args.data_dir / args.reference_semantic_version
        if args.reference_semantic_version
        else None
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    videos = sorted(path.stem for path in semantic_dir.glob("*.json"))
    mapping_path = args.output_dir / "gemini_video_id_mapping.json"
    (
        _domain_examples,
        domain_examples_text,
        domain_examples_sha256,
    ) = segment._load_optional_domain_examples(
        str(args.domain_examples_path) if args.domain_examples_path else None
    )
    summaries = []
    with concurrent.futures.ThreadPoolExecutor(
        max_workers=args.max_concurrency
    ) as executor:
        futures = {
            executor.submit(
                _audit_one,
                args.data_dir,
                semantic_dir,
                args.data_dir / args.contact_version,
                args.data_dir / args.primitive_version,
                args.output_dir,
                mapping_path,
                video,
                domain_examples_text,
                domain_examples_sha256,
                reference_dir,
            ): video
            for video in videos
        }
        for future in concurrent.futures.as_completed(futures):
            video = futures[future]
            summary = future.result()
            summaries.append(summary)
            print(
                f"[{video}] passes={summary['pass_verdicts']} "
                f"flagged={summary['flagged_segment_indices']}"
            )
    summaries.sort(key=lambda item: item["video"])
    manifest = {
        "schema_version": 1,
        "model": MODEL,
        "audit_prompt_version": AUDIT_PROMPT_VERSION,
        "domain_examples_path": (
            str(args.domain_examples_path.resolve())
            if args.domain_examples_path
            else None
        ),
        "domain_examples_sha256": domain_examples_sha256,
        "reference_semantic_version": args.reference_semantic_version,
        "reference_semantic_directory": (
            str(reference_dir.resolve()) if reference_dir is not None else None
        ),
        "video_count": len(summaries),
        "segment_count": sum(item["segment_count"] for item in summaries),
        "flagged_video_count": sum(
            bool(item["flagged_segment_indices"]) for item in summaries
        ),
        "flagged_segment_count": sum(
            len(item["flagged_segment_indices"]) for item in summaries
        ),
        "videos": summaries,
    }
    _write_json_atomically(args.output_dir / "manifest.json", manifest)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
