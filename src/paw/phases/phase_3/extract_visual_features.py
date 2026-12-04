# Extract CNN-based embeddings from each task-relevant snippet

import torch
import torchvision.transforms as transforms
from torchvision import models
from PIL import Image
import json
import os
import numpy as np

FEATURES_FILE = "outputs/task_step_features.json"
FRAMES_DIR = "frames"

class FeatureExtractor(torch.nn.Module):
    def __init__(self):
        super(FeatureExtractor, self).__init__()
        self.resnet = models.resnet50(pretrained=True)
        self.resnet.fc = torch.nn.Identity()  

    def forward(self, x):
        return self.resnet(x)

def extract_features():
    """Extracts ResNet features for task frames."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = FeatureExtractor().to(device)
    model.eval()

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    step_features = {}
    for frame in os.listdir(FRAMES_DIR):
        image_path = os.path.join(FRAMES_DIR, frame)
        image = Image.open(image_path).convert("RGB")
        image_tensor = transform(image).unsqueeze(0).to(device)

        with torch.no_grad():
            features = model(image_tensor).cpu().numpy().flatten()
        step_features[frame] = features.tolist()

    with open(FEATURES_FILE, "w") as f:
        json.dump(step_features, f, indent=4)
    print(f"[INFO] Features saved to {FEATURES_FILE}")

if __name__ == "__main__":
    extract_features()
