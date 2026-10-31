import os
import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import torch.nn as nn
from torchvision import models
from sklearn.metrics import classification_report, confusion_matrix
import numpy as np

# 1. Dataset stats
data_dir = "data/raw/user_faces"
print(f"Dataset stats for {data_dir}:")
for c in os.listdir(data_dir):
    p = os.path.join(data_dir, c)
    if os.path.isdir(p):
        print(f"  {c}: {len(os.listdir(p))} images")

# 2. Evaluate model
model_path = "ml/models/emotion_model.pth"
checkpoint = torch.load(model_path, map_location='cpu', weights_only=True)
classes = checkpoint['classes']

model = models.mobilenet_v2()
model.classifier[1] = nn.Linear(model.last_channel, len(classes))
model.load_state_dict(checkpoint['state_dict'])
model.eval()

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
])

dataset = datasets.ImageFolder(data_dir, transform=transform)
loader = DataLoader(dataset, batch_size=32, shuffle=False)

# Map ImageFolder classes to Model classes
dataset_classes = dataset.classes
print("\nMapping dataset classes to model classes...")
print(f"Dataset: {dataset_classes}")
print(f"Model: {classes}")

all_preds = []
all_labels = []

print("\nRunning inference...")
with torch.no_grad():
    for inputs, labels in loader:
        outputs = model(inputs)
        _, preds = torch.max(outputs, 1)
        
        # We must align the labels since ImageFolder sorts alphabetically 
        # but the model checkpoint might have a different order.
        for i in range(len(labels)):
            true_class = dataset_classes[labels[i].item()]
            try:
                model_label_idx = classes.index(true_class)
            except ValueError:
                # E.g. 'Suprise' vs 'surprise'
                model_label_idx = -1
                for idx, c in enumerate(classes):
                    if c.lower() == true_class.lower():
                        model_label_idx = idx
                        break
            
            all_labels.append(model_label_idx)
            all_preds.append(preds[i].item())

# Remove any -1 if mapping failed
valid = [(p, l) for p, l in zip(all_preds, all_labels) if l != -1]
all_preds = [p for p, l in valid]
all_labels = [l for p, l in valid]

print("\n--- CLASSIFICATION REPORT ---")
print(classification_report(all_labels, all_preds, target_names=[classes[i] for i in sorted(list(set(all_labels)))]))

print("\n--- CONFUSION MATRIX ---")
cm = confusion_matrix(all_labels, all_preds)
print(cm)
