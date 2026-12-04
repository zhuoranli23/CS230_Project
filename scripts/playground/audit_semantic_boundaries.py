"""Build frame-accurate review sheets for high-level semantic segmentation.

This utility is deliberately read-only. It maps semantic timestamps to the
fps-20 extracted-frame timeline and renders the frames around every standalone,
typed-parent, and nested unimanual boundary for human inspection.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps


SAMPLE_OFFSETS = (
    ("start -0.5s", "start", -0.5),
    ("start", "start", 0.0),
    ("start +0.5s", "start", 0.5),
    ("midpoint", "midpoint", 0.0),
    ("end -0.5s", "end", -0.5),
    ("end", "end", 0.0),
    ("end +0.5s", "end", 0.5),
)


def parse_timestamp(value: str) -> float:
    minutes, seconds = value.split(":", 1)
    result = int(minutes) * 60 + float(seconds)
    if result < 0:
        raise ValueError(f"Negative timestamp: {value}")
    return result


def format_timestamp(seconds: float) -> str:
    seconds = max(0.0, seconds)
    minutes = int(seconds // 60)
    remainder = seconds - minutes * 60
    return f"{minutes:02d}:{remainder:05.2f}"


def iter_visual_actions(segments: list[dict]):
    for index, segment in enumerate(segments):
        hands = segment.get("hands")
        prefix = f"S{index + 1:02d}"
        if hands == "both":
            bimanual_type = segment.get("bimanual_type", "unknown")
            yield {
                "path": f"semantic[{index}]",
                "label": f"{prefix} PARENT [{bimanual_type}] {segment.get('summary', '')}",
                "start_time": segment["start_time"],
                "end_time": segment["end_time"],
            }
            nested = segment.get("unimanual_actions", {})
            for hand_key, short_label in (("left_hand", "L"), ("right_hand", "R")):
                action = nested.get(hand_key)
                if not isinstance(action, dict):
                    continue
                yield {
                    "path": f"semantic[{index}].unimanual_actions.{hand_key}",
                    "label": f"{prefix} {short_label} NESTED {action.get('summary', '')}",
                    "start_time": action["start_time"],
                    "end_time": action["end_time"],
                }
        else:
            hand_label = "L" if hands == "left" else "R"
            yield {
                "path": f"semantic[{index}]",
                "label": f"{prefix} {hand_label} STANDALONE {segment.get('summary', '')}",
                "start_time": segment["start_time"],
                "end_time": segment["end_time"],
            }


def iter_top_level_visual_actions(segments: list[dict]):
    for index, segment in enumerate(segments):
        hands = segment.get("hands")
        prefix = f"S{index + 1:02d}"
        if hands == "both":
            role = f"PARENT [{segment.get('bimanual_type', 'unknown')}]"
        else:
            role = f"{'L' if hands == 'left' else 'R'} STANDALONE"
        yield {
            "path": f"semantic[{index}]",
            "label": f"{prefix} {role} {segment.get('summary', '')}",
            "start_time": segment["start_time"],
            "end_time": segment["end_time"],
        }


def load_font(size: int, bold: bool = False):
    candidates = (
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf" if bold else
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/System/Library/Fonts/Supplemental/Helvetica.ttc",
    )
    for candidate in candidates:
        try:
            return ImageFont.truetype(candidate, size=size)
        except OSError:
            continue
    return ImageFont.load_default()


def fit_text(draw: ImageDraw.ImageDraw, text: str, width: int, font, max_lines: int):
    words = text.split()
    lines: list[str] = []
    current = ""
    for word in words:
        proposed = f"{current} {word}".strip()
        if draw.textbbox((0, 0), proposed, font=font)[2] <= width:
            current = proposed
            continue
        if current:
            lines.append(current)
        current = word
        if len(lines) == max_lines:
            break
    if current and len(lines) < max_lines:
        lines.append(current)
    if len(lines) == max_lines and len(" ".join(lines)) < len(text):
        lines[-1] = lines[-1].rstrip(" .") + "..."
    return lines


def nearest_frame_path(frame_dir: Path, seconds: float, fps: int, max_index: int):
    frame_index = min(max(int(round(seconds * fps)), 0), max_index)
    return frame_dir / f"frame_{frame_index:06d}.jpg", frame_index


def build_sheet(
    video_name: str,
    actions: list[dict],
    frame_dir: Path,
    output_path: Path,
    fps: int,
):
    frame_paths = sorted(frame_dir.glob("frame_*.jpg"))
    if not frame_paths:
        raise FileNotFoundError(f"No extracted frames in {frame_dir}")
    max_index = max(int(path.stem.split("_")[-1]) for path in frame_paths)

    label_width = 430
    thumb_width = 224
    thumb_height = 126
    header_height = 72
    row_height = 164
    gutter = 8
    width = label_width + len(SAMPLE_OFFSETS) * (thumb_width + gutter) + gutter
    height = header_height + len(actions) * row_height
    sheet = Image.new("RGB", (width, height), "#f7f8fa")
    draw = ImageDraw.Draw(sheet)
    title_font = load_font(28, bold=True)
    label_font = load_font(17, bold=True)
    path_font = load_font(13)
    overlay_font = load_font(14, bold=True)
    draw.text((16, 14), f"{video_name} semantic boundary audit", fill="#17202a", font=title_font)
    draw.text(
        (16, 46),
        f"fps={fps} | {len(actions)} visual action rows | frame 0..{max_index}",
        fill="#4d5b6a",
        font=path_font,
    )

    for row_index, action in enumerate(actions):
        y = header_height + row_index * row_height
        background = "#ffffff" if row_index % 2 == 0 else "#eef2f5"
        draw.rectangle((0, y, width, y + row_height), fill=background)
        draw.line((0, y, width, y), fill="#c6ced6", width=1)
        start = parse_timestamp(action["start_time"])
        end = parse_timestamp(action["end_time"])
        midpoint = (start + end) / 2
        label_lines = fit_text(draw, action["label"], label_width - 28, label_font, 4)
        draw.multiline_text(
            (16, y + 14), "\n".join(label_lines), fill="#152536", font=label_font, spacing=4
        )
        draw.text(
            (16, y + 112),
            f"{action['start_time']} -> {action['end_time']}  |  {action['path']}",
            fill="#536273",
            font=path_font,
        )

        for column, (sample_label, anchor, offset) in enumerate(SAMPLE_OFFSETS):
            anchor_time = {"start": start, "end": end, "midpoint": midpoint}[anchor]
            sample_time = min(max(anchor_time + offset, 0.0), max_index / fps)
            frame_path, frame_index = nearest_frame_path(
                frame_dir, sample_time, fps, max_index
            )
            if not frame_path.exists():
                raise FileNotFoundError(f"Missing extracted frame: {frame_path}")
            with Image.open(frame_path) as frame:
                frame = ImageOps.fit(
                    frame.convert("RGB"),
                    (thumb_width, thumb_height),
                    method=Image.Resampling.LANCZOS,
                )
            x = label_width + gutter + column * (thumb_width + gutter)
            sheet.paste(frame, (x, y + 8))
            draw.rectangle((x, y + 8, x + thumb_width, y + 34), fill="#101820")
            draw.text(
                (x + 6, y + 12),
                f"{sample_label} | f{frame_index} | {format_timestamp(sample_time)}",
                fill="#ffffff",
                font=overlay_font,
            )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(output_path, quality=95)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--semantic-version", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--fps", type=int, default=20)
    parser.add_argument("--top-level-only", action="store_true")
    args = parser.parse_args()

    semantic_dir = args.data_dir / args.semantic_version
    manifest = []
    for semantic_path in sorted(semantic_dir.glob("*.json")):
        video_name = semantic_path.stem
        with semantic_path.open() as file:
            segments = json.load(file)
        actions = list(
            iter_top_level_visual_actions(segments)
            if args.top_level_only
            else iter_visual_actions(segments)
        )
        suffix = (
            "top_level_boundaries"
            if args.top_level_only
            else "semantic_boundaries"
        )
        output_path = args.output_dir / f"{video_name}_{suffix}.jpg"
        build_sheet(
            video_name,
            actions,
            args.data_dir / f"{video_name}_processed",
            output_path,
            args.fps,
        )
        manifest.append(
            {
                "video": video_name,
                "semantic_path": str(semantic_path),
                "sheet_path": str(output_path),
                "top_level_action_count": len(segments),
                "visual_action_row_count": len(actions),
                "actions": actions,
            }
        )
        print(f"Wrote {output_path}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "manifest.json").open("w") as file:
        json.dump(manifest, file, indent=2)
    print(f"Wrote {len(manifest)} review sheets")


if __name__ == "__main__":
    main()
