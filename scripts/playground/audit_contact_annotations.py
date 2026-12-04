"""Visual data-quality audit for externally supplied kitchen contact annotations."""

import argparse
import concurrent.futures
import json
import os
from pathlib import Path

from paw.foundation_model.gemini import query_gemini, upload_video_to_gemini
from paw.foundation_model.parsing import parse_json


MODEL = "gemini-3.5-flash"


DOMAIN_CONTRACT = """
The videos depict cleaning up a kitchen. Apply these annotation rules exactly:
- Plate washing has only these five object-object relations: stain/ceramic plate
  from video start through wash completion; soap suds/ceramic plate from suds
  landing through wash completion; water/ceramic plate and sponge/ceramic plate
  from their shared contact onset through wash completion; ceramic plate/sink
  continuously from placement in the sink until removal toward the dish rack.
- Countertop wiping uses stain/countertop from video start until the first
  hand/tissue episode ends; stain/tissue from wiping contact through video end;
  tissue/trash can from disposal through video end. Never annotate tissue/paper
  plate merely because both are inside the trash can.
- Stain can occur only on a ceramic plate or countertop; ignore apparent marks on
  paper plates. Food can occur only on a ceramic plate, paper plate, or food
  container. Repeated stain/food instances use the unsuffixed names.
""".strip()


def _load_effective_annotations(data_dir: Path, raw_path: Path):
    manifest_path = (
        data_dir
        / "manual_contact_annotation"
        / "contact_annotation_conversion_manifest.json"
    )
    manifest = json.loads(manifest_path.read_text())
    repaired_ranges = {
        (item["raw_file"], item["label_index"]): item["repaired_frame_range"]
        for item in manifest.get("applied_frame_range_repairs", [])
    }
    excluded = {
        (item["raw_file"], item["label_index"])
        for item in manifest.get("applied_label_exclusions", [])
    }
    repaired_objects = {
        (item["raw_file"], item["label_index"]): item["repaired_objects"]
        for item in manifest.get("applied_object_repairs", [])
    }
    repaired_metadata = {
        (item["raw_file"], item["label_index"]): item
        for item in manifest.get("applied_contact_metadata_repairs", [])
    }
    aliases = manifest.get("object_name_aliases", {})
    fps = manifest["video_fps"]
    raw = json.loads(raw_path.read_text())
    effective = []
    for index, label in enumerate(raw.get("labels", [])):
        key = (raw_path.name, index)
        if key in excluded:
            continue
        data = label.get("data", {})
        attributes = data.get("attributes", {})
        contact_label = str(attributes.get("contact", ""))
        frame_range = repaired_ranges.get(key, data.get("frameRange", []))
        if not isinstance(frame_range, list) or len(frame_range) < 2:
            continue
        try:
            start_frame, end_frame = [int(value) for value in frame_range[:2]]
        except (TypeError, ValueError):
            continue
        objects = repaired_objects.get(
            key,
            [
                aliases.get(obj.strip().lower(), obj.strip().lower())
                for text in data.get("textNode", [])
                for obj in str(text).replace("-", " ").split(",")
                if obj.strip()
            ],
        )
        metadata = repaired_metadata.get(key)
        if metadata is not None:
            contact_type = metadata["repaired_type"]
            hand = metadata.get("repaired_hand")
        else:
            hand = None
            if "Left Hand" in contact_label:
                hand = "left"
            elif "Right Hand" in contact_label:
                hand = "right"
            contact_type = (
                "hand-object" if "Hand-Object" in contact_label else "object-object"
            )
        effective.append(
            {
                "raw_label_index": index,
                "contact_type": contact_type,
                "hand": hand,
                "objects": objects,
                "start_frame": start_frame,
                "end_frame": end_frame,
                "start_seconds": round(start_frame / fps, 3),
                "end_seconds": round(end_frame / fps, 3),
            }
        )
    for item in manifest.get("applied_added_annotations", []):
        if item.get("raw_file") != raw_path.name:
            continue
        start_frame, end_frame = item["frame_range"]
        effective.append(
            {
                "raw_label_index": -1,
                "addition_index": item["addition_index"],
                "contact_type": item["type"],
                "hand": item.get("hand"),
                "objects": item["objects"],
                "start_frame": start_frame,
                "end_frame": end_frame,
                "start_seconds": round(start_frame / fps, 3),
                "end_seconds": round(end_frame / fps, 3),
            }
        )
    effective.sort(
        key=lambda item: (
            item["start_frame"],
            item["end_frame"],
            item["contact_type"],
            item.get("hand") or "",
            item["objects"],
        )
    )
    return effective


def _audit_prompt(video_name, annotations):
    return f"""
You are auditing human contact annotations against one egocentric kitchen video.
The video timeline and supplied annotation seconds use the same slowed 20-fps
frame clock. Inspect the complete video carefully and audit every annotation.

{DOMAIN_CONTRACT}

For hand-object contact, require visible or continuity-supported direct physical
contact between the named hand and object. Reaching toward an object is not
contact. Once contact is established, brief occlusion may preserve it until a
visible release. For object-object contact, require actual contact or a persistent
state relation explicitly required above.

Report only high-confidence material errors: wrong hand, wrong object, an onset
or end displaced by more than about 0.75 seconds, an invalid/duplicate relation,
or a clearly missing required relation. Do not propose stylistic renaming. Do not
rewrite correct annotations. Timestamps must be grounded in visible cues and use
the supplied 20-fps timeline. Review your proposed corrections once more against
the video before returning them.

Video: {video_name}
Effective annotations after existing audited repairs:
{json.dumps(annotations, indent=2)}

Return exactly one fenced JSON object with this schema:
```json
{{
  "video": "{video_name}",
  "audited_annotation_count": {len(annotations)},
  "status": "pass | corrections_proposed",
  "corrections": [
    {{
      "operation": "replace_interval | change_hand | change_objects | delete | add",
      "raw_label_index": 0,
      "contact_type": "hand-object | object-object",
      "hand": "left | right | null",
      "objects": ["object"],
      "start_seconds": 0.0,
      "end_seconds": 1.0,
      "confidence": "high",
      "visual_evidence": "specific visible onset and release cues"
    }}
  ],
  "audit_summary": "concise summary"
}}
```

For `add`, use `raw_label_index: -1`. For `delete`, repeat the original fields and
interval. If there are no high-confidence errors, return an empty corrections
list and status `pass`.
""".strip()


def _validate_audit(result, video_name, annotation_count, valid_indices):
    if not isinstance(result, dict):
        raise ValueError("audit result must be an object")
    if result.get("video") != video_name:
        raise ValueError("audit result video mismatch")
    if result.get("audited_annotation_count") != annotation_count:
        raise ValueError("audit annotation count mismatch")
    corrections = result.get("corrections")
    if not isinstance(corrections, list):
        raise ValueError("audit corrections must be a list")
    if result.get("status") not in {"pass", "corrections_proposed"}:
        raise ValueError("audit status is invalid")
    if bool(corrections) != (result.get("status") == "corrections_proposed"):
        raise ValueError("audit status disagrees with corrections")
    for index, correction in enumerate(corrections):
        if not isinstance(correction, dict):
            raise ValueError(f"correction {index} must be an object")
        operation = correction.get("operation")
        if operation not in {
            "replace_interval",
            "change_hand",
            "change_objects",
            "delete",
            "add",
        }:
            raise ValueError(f"correction {index} operation is invalid")
        raw_index = correction.get("raw_label_index")
        if operation == "add":
            if raw_index != -1:
                raise ValueError(f"correction {index} add must use raw_label_index -1")
        elif raw_index not in valid_indices:
            raise ValueError(f"correction {index} references unknown raw label")
        if correction.get("confidence") != "high":
            raise ValueError(f"correction {index} is not high confidence")
        start = correction.get("start_seconds")
        end = correction.get("end_seconds")
        if not isinstance(start, (int, float)) or not isinstance(end, (int, float)):
            raise ValueError(f"correction {index} interval is not numeric")
        if start < 0 or end <= start:
            raise ValueError(f"correction {index} interval is invalid")
        if not str(correction.get("visual_evidence", "")).strip():
            raise ValueError(f"correction {index} has no visual evidence")


def audit_domain(data_dir, output_dir, max_concurrency=4, retries=3):
    data_dir = Path(data_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    mapping_path = data_dir / "gemini_video_id_mapping_zhuoran_api.json"
    raw_paths = sorted((data_dir / "contact_annotation_raw").glob("*.json"))

    def audit_one(raw_path):
        video_name = raw_path.stem
        output_path = output_dir / f"{video_name}_audit.json"
        annotations = _load_effective_annotations(data_dir, raw_path)
        valid_indices = {item["raw_label_index"] for item in annotations}
        video_path = (
            data_dir
            / f"{video_name}_fps_20_downsp_3_compressed_crf_20.mp4"
        )
        video_id = upload_video_to_gemini(str(video_path), str(mapping_path))
        feedback = ""
        for attempt in range(1, retries + 1):
            prompt = _audit_prompt(video_name, annotations)
            if feedback:
                prompt += (
                    "\n\nThe previous response failed deterministic validation. "
                    f"Correct it: {feedback[:2000]}"
                )
            try:
                response = query_gemini(
                    video_id,
                    prompt,
                    model=MODEL,
                    verbose=False,
                )
                result = parse_json(response.text)
                _validate_audit(
                    result,
                    video_name,
                    len(annotations),
                    valid_indices,
                )
                temporary = output_path.with_suffix(".json.tmp")
                temporary.write_text(json.dumps(result, indent=2))
                os.replace(temporary, output_path)
                print(
                    f"[{video_name}] audit passed with "
                    f"{len(result['corrections'])} proposed corrections"
                )
                return result
            except Exception as exc:
                feedback = str(exc)
                print(f"[{video_name}] audit attempt {attempt}/{retries} failed: {exc}")
        raise RuntimeError(f"[{video_name}] annotation audit exhausted retries")

    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_concurrency) as pool:
        futures = {pool.submit(audit_one, path): path for path in raw_paths}
        for future in concurrent.futures.as_completed(futures):
            results.append(future.result())
    results.sort(key=lambda result: result["video"])
    summary = {
        "model": MODEL,
        "video_count": len(results),
        "videos_with_proposed_corrections": [
            result["video"] for result in results if result["corrections"]
        ],
        "proposed_correction_count": sum(
            len(result["corrections"]) for result in results
        ),
    }
    summary_path = output_dir / "contact_annotation_visual_audit_summary.json"
    temporary = summary_path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(summary, indent=2))
    os.replace(temporary, summary_path)
    print(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--max-concurrency", type=int, default=4)
    parser.add_argument("--retries", type=int, default=3)
    args = parser.parse_args()
    audit_domain(
        args.data_dir,
        args.output_dir,
        max_concurrency=args.max_concurrency,
        retries=args.retries,
    )


if __name__ == "__main__":
    main()
