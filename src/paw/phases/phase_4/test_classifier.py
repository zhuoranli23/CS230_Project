"""Example output:
[INFO] Executing step: Pick up, open lid, fill, replace lid, put down
[INFO] Executing step: There is no action associated with 'sports ball' in this task.
[INFO] Executing step: Filling the kettle
[INFO] Executing step: The water is used to fill the kettle
[INFO] All task steps completed!
[INFO] Task execution sequence saved to outputs/task_execution_sequence.png
"""

import torch
import torch.nn as nn
import torchvision.models as models
import json
import os
import matplotlib.pyplot as plt

# Paths
TASK_STEPS_FILE = "outputs/ordered_task_steps.json"
CLASSIFIER_MODEL = "outputs/fuzzy_step_classifier.pth"
MODEL_METADATA = "outputs/model_metadata.json"
EXECUTION_SEQUENCE_PATH = "outputs/task_execution_sequence.png"

# Load Metadata to Ensure Correct Feature Size
if not os.path.exists(MODEL_METADATA):
    print("[ERROR] Missing model metadata. Run `train_fuzzy_classifier.py` first.")
    exit()
with open(MODEL_METADATA, "r") as f:
    metadata = json.load(f)
num_classes = metadata["num_classes"]
feature_dim = metadata["feature_dim"]

# Define Classifier
class FuzzyStepClassifier(nn.Module):
    def __init__(self, feature_dim, num_classes):
        super(FuzzyStepClassifier, self).__init__()
        self.fc = nn.Linear(feature_dim, num_classes)

    def forward(self, x):
        return torch.softmax(self.fc(x), dim=1)

# Load trained model
model = FuzzyStepClassifier(feature_dim=feature_dim, num_classes=num_classes)
model.load_state_dict(torch.load(CLASSIFIER_MODEL))
model.eval()
# Load task steps
if not os.path.exists(TASK_STEPS_FILE):
    print("[ERROR] Missing ordered_task_steps.json. Run `extract_task_steps.py`\
           first.")
    exit()
with open(TASK_STEPS_FILE, "r") as f:
    ordered_steps = json.load(f)
# Define feature extractor (ResNet50)
resnet = models.resnet50(pretrained=True)
resnet = torch.nn.Sequential(*(list(resnet.children())[:-1]))  # Remove final classification layer
resnet.eval()

def extract_features(image_tensor):
    """Extracts 2048-dimensional features from an image."""
    with torch.no_grad():
        features = resnet(image_tensor)  # Output shape: (1, 2048, 1, 1)
        features = torch.flatten(features, start_dim=1)  # Convert to (1, 2048)
    return features

# Get Feasible Actions
def get_feasible_actions(completed_steps, ordered_steps):
    """
    Returns a list of actions that can be executed next based on dependencies.
    """
    feasible_actions = []
    for step in ordered_steps:
        if step["action"] not in completed_steps:
            preceding_actions = step["preceding_actions"]
            if all(pre in completed_steps for pre in preceding_actions):
                feasible_actions.append(step["action"])
    return feasible_actions

# Simulate Image Input (Replace with actual images)
test_image = torch.randn(1, 3, 224, 224)  # Fake test image
test_features = extract_features(test_image)

completed_steps = set()
executed_steps = []

while True:
    feasible_actions = get_feasible_actions(completed_steps, ordered_steps)
    if not feasible_actions:
        print("[INFO] All task steps completed!")
        break  # Exit when no more steps to execute

    with torch.no_grad():
        outputs = model(test_features)
        probs = outputs.squeeze().tolist()  # Convert tensor to list
        sorted_indices = sorted(range(len(probs)), key=lambda i: probs[i], reverse=True)  # Sort actions by confidence
    # Select the highest-ranked feasible action
    selected_step = None
    for idx in sorted_indices:
        predicted_step = ordered_steps[idx]["action"]
        if predicted_step in feasible_actions and predicted_step not in completed_steps:
            selected_step = predicted_step
            break  # Pick the first valid action
    if selected_step:
        print(f"[INFO] Executing step: {selected_step}")
        completed_steps.add(selected_step)
        executed_steps.append(selected_step)
    else:
        print("[WARNING] No valid step found. Exiting.")
        break  # Prevent infinite loops

# Save Execution Sequence Visualization
plt.figure(figsize=(10, 5))
plt.plot(range(len(executed_steps)), executed_steps, marker="o", linestyle="-", color="green")
plt.xlabel("Execution Step")
plt.ylabel("Task Step")
plt.title("Task Execution Sequence")
plt.grid(True)
plt.savefig(EXECUTION_SEQUENCE_PATH)
plt.close()
print(f"[INFO] Task execution sequence saved to {EXECUTION_SEQUENCE_PATH}")
