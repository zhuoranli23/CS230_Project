import os
import cv2
import json
import matplotlib.pyplot as plt

# Config
video_path = "ego4d_data/v2/full_scale/ca6e9ec9-46ac-4a02-8034-7c31157dc52c.mp4"
frames_dir = "frames"
output_dir = "outputs"
os.makedirs(frames_dir, exist_ok=True)
os.makedirs(output_dir, exist_ok=True)

def extract_frames(video_path, frames_dir, frame_interval=10):
    """Extracts and saves frames from video."""
    cap = cv2.VideoCapture(video_path)
    frame_count = 0
    extracted_frames = []

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        if frame_count % frame_interval == 0:
            frame_path = os.path.join(frames_dir, f"frame_{frame_count:05d}.jpg")
            cv2.imwrite(frame_path, frame)
            extracted_frames.append(frame_path)
        frame_count += 1

    cap.release()

    with open(os.path.join(output_dir, "extracted_frames.json"), "w") as f:
        json.dump(extracted_frames, f, indent=4)

    # Visualize first 10 extracted frames
    fig, axes = plt.subplots(2, 5, figsize=(15, 6))
    for i, frame_path in enumerate(extracted_frames[:10]):
        img = cv2.imread(frame_path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        ax = axes[i // 5, i % 5]
        ax.imshow(img)
        ax.set_title(f"Frame {i * frame_interval}")
        ax.axis("off")
    plt.savefig(os.path.join(output_dir, "extracted_frames_preview.png"))
    plt.show()

    print(f"[INFO] Extracted {len(extracted_frames)} frames from the video.")
    """Example output:
    [INFO] Extracted 85 frames from the video.
    """
    return extracted_frames

if __name__ == "__main__":
    extract_frames(video_path, frames_dir)
