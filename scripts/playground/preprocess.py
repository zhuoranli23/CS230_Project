import cv2
import os
import numpy as np

# Define paths
video_path = "ego4d_data/v2/full_scale/ca6e9ec9-46ac-4a02-8034-7c31157dc52c.mp4"
frames_dir = "frames"

# Create directory for frames
os.makedirs(frames_dir, exist_ok=True)

# Extract frames
cap = cv2.VideoCapture(video_path)
frame_count = 0
while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break
    frame_path = os.path.join(frames_dir, f"frame_{frame_count:05d}.jpg")
    cv2.imwrite(frame_path, frame)
    frame_count += 1

cap.release()
print(f"Extracted {frame_count} frames from the video.")
