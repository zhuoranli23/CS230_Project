import os
from typing import Optional
import glob

from paw.utils.video_processing import load_frames_from_folder, get_video_fps, compile_frames, compress_video_with_ffmpeg, extract_frames, save_frames_to_folder


# WL: Very likely to have bugs. Need more testing.

class RawVideo:

    def __init__(self, input_video_path: str="", input_frames_folder: str="", fps: Optional[int]=60, frame_file_prefix: str=""):

        assert input_video_path != "" or input_frames_folder != "", "Either video_path or frames_folder must be provided"

        self.video_id = None
        self.base_dir = None
        self.frames_folder = None
        self.video_path = None
        self.frame_file_prefix = frame_file_prefix

        if input_video_path != "":
            self.video_path = input_video_path
            self.video_id = os.path.splitext(os.path.basename(input_video_path))[0]
            self.base_dir = os.path.split(self.video_path)[0]
            self.frames_folder = os.path.join(self.base_dir, f"{self.video_id}_frames")
        else:
            video_id = os.path.splitext(os.path.basename(input_frames_folder))[0]
            if video_id.endswith("_processed"):
                self.video_id = video_id[:-len("_processed")]
            elif video_id.endswith("_frames"):
                self.video_id = video_id[:-len("_frames")]
            else:
                self.video_id = video_id
            self.base_dir = os.path.split(input_frames_folder)[0]
            self.frames_folder = os.path.join(self.base_dir, f"{self.video_id}_frames")
            self.video_path = os.path.join(self.base_dir, f"{self.video_id}.mp4")

        if os.path.exists(self.video_path):
            self.fps = get_video_fps(self.video_path)
        else:
            self.fps = fps

    def __str__(self):
        return f"RawVideo(video_id={self.video_id}, video_path={self.video_path})"

    def get_video_path(self, processed: bool=False):
        if processed:
            return os.path.join(self.base_dir, f"{self.video_id}_processed.mp4")
        else:
            return self.video_path

    def get_frames_folder(self, processed: bool=False):
        if processed:
            return os.path.join(self.base_dir, f"{self.video_id}_processed")
        else:
            return self.frames_folder

    def get_subsampled_video_path(self, fps: int, processed: bool=False):
        if processed:
            return os.path.join(self.base_dir, f"{self.video_id}_processed_fps_{fps}.mp4")
        else:
            return os.path.join(self.base_dir, f"{self.video_id}_fps_{fps}.mp4")

    def get_compressed_video_path(self, crf: int, processed: bool=False):
        if processed:
            return os.path.join(self.base_dir, f"{self.video_id}_processed_compressed_crf_{crf}.mp4")
        else:
            return os.path.join(self.base_dir, f"{self.video_id}_compressed_crf_{crf}.mp4")

    def get_subsampled_compressed_video_path(self, fps: int, crf: Optional[int]=None, processed: bool=False):
        if crf is None:
            if processed:
                return os.path.join(self.base_dir, f"{self.video_id}_processed_fps_{fps}_compressed.mp4")
            else:
                return os.path.join(self.base_dir, f"{self.video_id}_fps_{fps}_compressed.mp4")
        else:
            if processed:
                return os.path.join(self.base_dir, f"{self.video_id}_processed_fps_{fps}_compressed_crf_{crf}.mp4")
            else:
                return os.path.join(self.base_dir, f"{self.video_id}_fps_{fps}_compressed_crf_{crf}.mp4")

    def load_frames(self, processed: bool=False):
        if os.path.exists(self.get_frames_folder(processed=processed)):
            return load_frames_from_folder(self.get_frames_folder(processed=processed), required_file_prefix=self.frame_file_prefix)
        else:
            frames, _ = extract_frames(self.get_video_path(processed=processed))
            save_frames_to_folder(frames, self.get_frames_folder(processed=processed))
            return frames

    def get_video(self, processed: bool=False):
        if os.path.exists(self.get_video_path(processed=processed)):
            return self.get_video_path(processed=processed)
        else:
            return compile_frames(self.load_frames(processed=processed), self.get_video_path(processed=processed), self.fps)

    def subsample_compress_video(self, processed: bool=False, fps: Optional[int]=None, crf: Optional[int]=None, dry_run: bool=False):

        # modes:
        # 1. fps is None, crf is None, return the original video
        # 2. fps is not None, crf is None, fps == original_fps, return the original video
        # 3. fps is not None, crf is None, fps != original_fps, return the subsampled video
        # 4. fps is None, crf is not None, return the compressed video
        # 5. fps is not None, crf is not None, fps == original_fps, return the compressed video
        # 6. fps is not None, crf is not None, fps != original_fps, return the subsampled and compressed video

        mode = None
        if fps is None and crf is None:
            mode = 1
        elif fps is not None and crf is None:
            if fps == self.fps:
                mode = 2
            else:
                mode = 3
        elif fps is None and crf is not None:
            mode = 4
        elif fps is not None and crf is not None:
            if fps == self.fps:
                mode = 5
            else:
                mode = 6

        # # need to prepare frames for mode 3, 6
        # if mode in [3, 6]:
        #     frames = self.load_frames(processed=processed)

        # # need to prepare the original video for mode 1, 2, 4, 5
        # if mode in [1, 2, 4, 5]:
        #     self.get_video(processed=processed)

        if mode == 1 or mode == 2:
            self.get_video(processed=processed)
            return self.video_path
        elif mode == 3:
            new_video_path = self.get_subsampled_video_path(fps=fps, processed=processed)
            if not os.path.exists(new_video_path) and not dry_run:
                frames = self.load_frames(processed=processed)
                compile_frames(frames, new_video_path, fps)
            else:
                print(f"Video {new_video_path} already exists, skipping compilation with new fps {fps}")
            return new_video_path
        elif mode == 4 or mode == 5:
            self.get_video(processed=processed)
            new_video_path = self.get_compressed_video_path(crf=crf, processed=processed)
            if not os.path.exists(new_video_path) and not dry_run:
                compress_video_with_ffmpeg(self.video_path, new_video_path, crf=crf)
            else:
                print(f"Compressed video {new_video_path} already exists, skipping compression with crf {crf}")
            return new_video_path
        elif mode == 6:
            new_video_path = self.get_subsampled_compressed_video_path(fps=fps, crf=crf, processed=processed)
            if not os.path.exists(new_video_path) and not dry_run:
                new_subsampled_video_path = self.get_subsampled_video_path(fps=fps, processed=processed)
                if not os.path.exists(new_subsampled_video_path) and not dry_run:
                    frames = self.load_frames(processed=processed)
                    compile_frames(frames, new_subsampled_video_path, fps)
                else:
                    print(f"Subsampled video {new_subsampled_video_path} already exists, skipping compilation with new fps {fps}")
                compress_video_with_ffmpeg(new_subsampled_video_path, new_video_path, crf=crf)
            else:
                print(f"Subsampled and compressed video {new_video_path} already exists, skipping compression with crf {crf}")
            return new_video_path
        else:
            raise ValueError(f"Invalid mode: {mode}")


class RawVideos:

    def __init__(self, base_dir: str, regex_pattern: str, frame_file_prefix: str=""):

        self.base_dir = base_dir
        self.regex_pattern = regex_pattern

        self.videos = []

        for video_path in glob.glob(os.path.join(self.base_dir, self.regex_pattern)):
            if video_path.endswith(".MOV") or video_path.endswith(".mp4"):
                self.videos.append(RawVideo(input_video_path=video_path))
            else:
                self.videos.append(RawVideo(input_frames_folder=video_path, frame_file_prefix=frame_file_prefix))




