import os
from argparse import ArgumentParser
from paw.utils.video_processing import extract_frames, save_frames_to_folder


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--video_path", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--portait", action="store_true")
    args = parser.parse_args()

    video_path = args.video_path
    output_dir = args.output_dir
    is_portait = args.portait

    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    frames, _ = extract_frames(video_path, rotation_degree=90 if is_portait else 0)
    save_frames_to_folder(frames, output_dir)
    
