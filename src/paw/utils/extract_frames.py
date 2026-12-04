import os
import cv2

from glob import glob
from termcolor import colored


VIDOES_DIR = "/path/to/data/videos/train/P01/"
FRAMES_DIR = "/path/to/data/frames"
# Add the videos you want to download here:
VIDEOS = ["P01_01.MP4", "P01_05.MP4"]

def extract_frames(video_list, fps=60):
    """
    Extract frames from the specified videos using ffmpeg.
    
    Args:
        video_list (list): List of video file paths.
        fps (int): Frames per second to extract.
    """
    if not os.path.exists(FRAMES_DIR):
        os.makedirs(FRAMES_DIR)
    
    for video in video_list:
        video_name = os.path.splitext(os.path.basename(video))[0]
        video = VIDOES_DIR + video

        frames_dir = os.path.join(FRAMES_DIR, video_name)
        # Check if the directory exists
        if not os.path.exists(frames_dir):
            # Create the directory if it does not exist
            os.makedirs(frames_dir)
            print(f"Directory '{frames_dir}' created.")
        else:
            print(f"Directory '{frames_dir}' already exists.")
        output_pattern = os.path.join(FRAMES_DIR, f"{video_name}/frame_%06d.jpg")
        
        print(colored(f"Extracting frames from {video_name}...", "blue"))
        if not os.path.exists(output_pattern):
            os.system(f"ffmpeg -i {video} -vf \"fps={fps}\" {output_pattern}")
        else:
            print(f"skipping {output_pattern} as it already exists.")
            pass
        print(colored(f"✅ Frames extracted for {video}", "green"))

if __name__ == "__main__":
    extract_frames(VIDEOS)
