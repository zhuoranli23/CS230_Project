import os
import cv2

from glob import glob
from termcolor import colored
from typing import List, Union
from tqdm import tqdm
import numpy as np
import re

import ffmpeg


def extract_frames(video_path: str, rotation_degree: int = 0):
    

    # read the video
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"FPS: {fps}, Frame count: {frame_count}")

    frames = []

    # extract frames
    for i in tqdm(range(frame_count), desc="Extracting frames"):
        ret, frame = cap.read()
        if not ret:
            break
        if rotation_degree != 0:
            # use numpy to rotate the frame
            frame = np.rot90(frame, k=-rotation_degree // 90)
        frames.append(frame)

    # release the video
    cap.release()

    return frames, fps


def get_video_fps(video_path: str):
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    return fps


def compile_frames(frames: List[np.ndarray], output_video_path: str, fps: Union[int, float]):

    output_dir = os.path.dirname(output_video_path)
    os.makedirs(output_dir, exist_ok=True)

    width, height = frames[0].shape[1], frames[0].shape[0]

    # read the frames to a video
    out = cv2.VideoWriter(output_video_path, cv2.VideoWriter_fourcc(*'mp4v'), fps, (width, height), isColor=True)
    for frame in tqdm(frames, desc="Compiling frames"):
        out.write(frame)
    out.release()

    print(f"Video saved to {output_video_path}")


def save_frames_to_folder(frames: List[np.ndarray], output_folder: str):
    
    os.makedirs(output_folder, exist_ok=True)
    for i, frame in enumerate(tqdm(frames, desc="Saving frames")):
        cv2.imwrite(os.path.join(output_folder, f"frame_{i:06d}.jpg"), frame)
    print(f"Frames saved to {output_folder}")


def load_frames_from_folder(input_folder: str, required_file_prefix: str = ""):
    frames = []
    files = [f for f in os.listdir(input_folder) if f.endswith(".jpg")]
    if required_file_prefix:
        files = [f for f in files if f.startswith(required_file_prefix)]
    
    # extract numbers from the file name using regex
    indices = [int(re.search(r'\d+', f).group()) for f in files]
    # sort the files by index
    files = [f for _, f in sorted(zip(indices, files))]
    # print(f"Files: {files}")
    for file in tqdm(files, desc="Loading frames"):
        frame = cv2.imread(os.path.join(input_folder, file))
        frames.append(frame)
    return frames


def from_mmss_to_seconds(mmss: str):
    minutes, seconds = mmss.split(":")
    total_seconds = int(minutes) * 60 + float(seconds)
    return int(total_seconds) if total_seconds.is_integer() else total_seconds


def get_frame_indices_from_start_and_end_seconds(start_seconds: int, end_seconds: int, fps: int):
    if start_seconds == end_seconds:
        start_seconds = start_seconds - 1
    elif start_seconds > end_seconds:
        raise ValueError(f"Start time is greater than end time for video {video_base_name} segment {si}")

    # get the start and end frame index
    start_frame_index = int(start_seconds * fps)
    end_frame_index = int(end_seconds * fps)

    return start_frame_index, end_frame_index


def wrap_text(text, font, font_scale, thickness, max_width):
    """
    Split `text` into multiple lines so that each line’s pixel width ≤ max_width.
    """
    words = text.split(" ")
    lines = []
    current_line = ""
    for word in words:
        # Try adding one more word to the current line
        candidate = current_line + ("" if current_line == "" else " ") + word
        (w, _), _ = cv2.getTextSize(candidate, font, font_scale, thickness)
        if w <= max_width:
            current_line = candidate
        else:
            # Commit the current line and start a new one
            if current_line:
                lines.append(current_line)
            current_line = word
    if current_line:
        lines.append(current_line)
    return lines


def annotate_image(
    image,
    text_dict,
    font=cv2.FONT_HERSHEY_SIMPLEX,
    font_scale=0.6,
    color=(255, 255, 255),
    thickness=1,
    line_spacing=5,
    margin=10,
):
    """
    Returns a copy of `image` with each key: value from `text_dict` drawn on top.
    - `font`, `font_scale`, `color`, `thickness` → control cv2.putText() style.
    - `margin` → left/top padding in pixels.
    - `line_spacing` → extra vertical pixels between lines (and between entries).
    
    Each "key: value" pair is rendered as one paragraph. Long lines are
    automatically wrapped to fit within (image_width − 2*margin) pixels.
    """
    img = image.copy()
    h, w = img.shape[:2]

    # Starting (x,y) position for the first line of text
    x = margin
    # Use the height of a generic glyph (e.g. "Tg") to offset the top margin
    text_height = cv2.getTextSize("Tg", font, font_scale, thickness)[0][1]
    y = margin + text_height

    # Maximum pixel width available for any text line
    max_text_width = w - 2 * margin

    for key, value in text_dict.items():
        full_text = f"{key}: {value}"
        # Wrap into multiple lines
        lines = wrap_text(full_text, font, font_scale, thickness, max_text_width)

        for line in lines:
            cv2.putText(img, line, (x, y), font, font_scale, color, thickness, cv2.LINE_AA)
            # Advance y by the height of this line + extra spacing
            actual_text_height = cv2.getTextSize(line, font, font_scale, thickness)[0][1]
            y += actual_text_height + line_spacing

        # Add a bit of blank spacing before the next dictionary entry
        y += line_spacing

    return img


def compress_video_with_ffmpeg(input_path, output_path, crf=28):
    """
    Compress a video with ffmpeg.

    Args:
        input_path: _description_
        output_path: _description_
        crf: compression rate factor, 0 is lossless, 51 is worst quality. use 28 for okay quality.
    """
    (
        ffmpeg
        .input(input_path)
        .output(output_path, vcodec='libx264', crf=crf)
        .run()
    )


def compress_and_downsample_video_with_ffmpeg(input_path, output_path, crf=28, fps=None):
    """
    Compress a video with ffmpeg, and optionally downsample its FPS.

    Args:
        input_path: Path to the input video.
        output_path: Path to save the output video.
        crf: Constant Rate Factor (0 = lossless, 51 = worst). Default: 28.
        fps: Target FPS for downsampling (e.g., 3). If None, keeps original FPS.
    """
    if fps is None:
        (
            ffmpeg
            .input(input_path)
            .output(output_path, vcodec='libx264', crf=crf)
            .run()
        )
    else:
        (
            ffmpeg
            .input(input_path)
            .filter('fps', fps=fps)
            .output(output_path, vcodec='libx264', crf=crf)
            .run()
        )
