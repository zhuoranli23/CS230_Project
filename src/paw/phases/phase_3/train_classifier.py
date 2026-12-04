import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.models as models
import json
import os
import matplotlib.pyplot as plt

# Paths
TASK_STEPS_FILE = "outputs/ordered_task_steps.json"
CLASSIFIER_MODEL = "outputs/fuzzy_step_classifier.pth"
MODEL_METADATA = "outputs/model_metadata.json"
LOSS_CURVE_PATH = "outputs/training_loss_curve.png"

# Load task steps
if not os.path.exists(TASK_STEPS_FILE):
    print("[ERROR] Missing ordered_task_steps.json. Run `extract_task_steps.py` first.")
    exit()
with open(TASK_STEPS_FILE, "r") as f:
    task_steps = json.load(f)
num_classes = len(task_steps)
feature_dim = 2048  # Matches ResNet50 feature output

# Define classifier
class FuzzyStepClassifier(nn.Module):
    def __init__(self, feature_dim, num_classes):
        super(FuzzyStepClassifier, self).__init__()
        self.fc = nn.Linear(feature_dim, num_classes)

    def forward(self, x):
        return torch.softmax(self.fc(x), dim=1)

# Init model
model = FuzzyStepClassifier(feature_dim=feature_dim, num_classes=num_classes)
# Define training components
optimizer = optim.Adam(model.parameters(), lr=0.001)
criterion = nn.CrossEntropyLoss()

dummy_data = torch.randn(100, feature_dim)  # Simulating 100 training samples
dummy_labels = torch.randint(0, num_classes, (100,))
losses = []

# Training Loop
for epoch in range(20):
    optimizer.zero_grad()
    outputs = model(dummy_data)
    loss = criterion(outputs, torch.nn.functional.one_hot(dummy_labels, num_classes=num_classes).float())
    loss.backward()
    optimizer.step()
    losses.append(loss.item())
    print(f"[INFO] Epoch {epoch+1}, Loss: {loss.item():.4f}")

torch.save(model.state_dict(), CLASSIFIER_MODEL)
metadata = {"num_classes": num_classes, "feature_dim": feature_dim}
with open(MODEL_METADATA, "w") as f:
    json.dump(metadata, f)
print(f"[INFO] Model saved to {CLASSIFIER_MODEL} with feature size {feature_dim}")

plt.figure(figsize=(8, 5))
plt.plot(losses, marker="o", linestyle="-", color="blue")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Training Loss Curve")
plt.grid(True)
plt.savefig(LOSS_CURVE_PATH)
plt.close()
print(f"[INFO] Loss curve saved to {LOSS_CURVE_PATH}")
