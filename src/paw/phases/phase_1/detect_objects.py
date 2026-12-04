import os
import json
import torch
from PIL import Image
import cv2
import matplotlib.pyplot as plt
from transformers import DetrImageProcessor, DetrForObjectDetection

frames_file = "outputs/extracted_frames.json"
output_json = "outputs/detected_objects.json"
# output file
output_dir = "outputs/labeled"

def detect_objects(frames):
    """Detects objects in frames and visualizes them."""
    processor = DetrImageProcessor.from_pretrained("facebook/detr-resnet-50")
    model = DetrForObjectDetection.from_pretrained("facebook/detr-resnet-50")
    model.eval()

    detected_objects = set()
    detections_per_frame = {}

    for frame_path in frames:
        image = Image.open(frame_path).convert("RGB")
        inputs = processor(images=image, return_tensors="pt")
        with torch.no_grad():
            outputs = model(**inputs)

        labels = outputs.logits.softmax(-1)[0, :, :-1].argmax(dim=-1).tolist()
        frame_objects = [model.config.id2label[label] for label in labels]
        detected_objects.update(frame_objects)
        detections_per_frame[frame_path] = frame_objects

        # Visualize detection
        img = cv2.imread(frame_path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        plt.imshow(img)
        plt.title(f"Detected Objects: {', '.join(frame_objects)}")
        plt.axis("off")
        plt.savefig(os.path.join(output_dir, f"detected_{os.path.basename(frame_path)}.png"))
        plt.close()

    with open(output_json, "w") as f:
        json.dump(list(detected_objects), f, indent=4)

    with open("outputs/detections_per_frame.json", "w") as f:
        json.dump(detections_per_frame, f, indent=4)

    print(f"[INFO] Detected objects: {detected_objects}")
    """Example output:
    [INFO] Detected objects: {'frisbee', 'bed', 'oven', 'remote', 'sink', 'scissors', 'toilet', 'bottle', 'apple', 'person', 'cake', 'sports ball', 'toaster', 'dining table', 'cell phone', 'book', 'cup', 'donut', 'microwave', 'refrigerator', 'clock', 'chair', 'tv', 'handbag', 'mouse', 'vase', 'umbrella', 'teddy bear', 'hair drier', 'banana', 'bowl', 'toothbrush', 'sandwich', 'spoon', 'wine glass', 'potted plant', 'knife', 'pizza', 'fork'}
    """
    return list(detected_objects)

if __name__ == "__main__":
    if not os.path.exists(frames_file):
        print("[ERROR] Run `extract_frames.py` first.")
    else:
        with open(frames_file, "r") as f:
            frames = json.load(f)
        detect_objects(frames)
