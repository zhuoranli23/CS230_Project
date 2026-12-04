import os
from argparse import ArgumentParser
from paw.utils.video_processing import get_video_fps, load_frames_from_folder, compile_frames


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--video_path", type=str, required=True)
    parser.add_argument("--input_frames_dir", type=str, required=True)
    parser.add_argument("--output_video_path", type=str, required=True)
    args = parser.parse_args()

    input_frames_dir = args.input_frames_dir
    output_video_path = args.output_video_path
    video_path = args.video_path

    frames = load_frames_from_folder(input_frames_dir)
    fps = get_video_fps(video_path)
    compile_frames(frames, output_video_path, fps)