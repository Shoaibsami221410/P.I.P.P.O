import os
import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Subset
import torch.nn as nn
from torchvision import models
from sklearn.metrics import classification_report, confusion_matrix
import numpy as np
import random

data_dir = "data/raw/user_faces"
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

# Sample 1000 random images for quick evaluation
indices = random.sample(range(len(dataset)), 1000)
subset = Subset(dataset, indices)
loader = DataLoader(subset, batch_size=32, shuffle=False)

dataset_classes = dataset.classes
all_preds = []
all_labels = []

with torch.no_grad():
    for inputs, labels in loader:
        outputs = model(inputs)
        _, preds = torch.max(outputs, 1)
        
        for i in range(len(labels)):
            true_class = dataset_classes[labels[i].item()]
            model_label_idx = classes.index(true_class)
            all_labels.append(model_label_idx)
            all_preds.append(preds[i].item())

print("\n--- QUICK SAMPLE CLASSIFICATION REPORT (1000 images) ---")
print(classification_report(all_labels, all_preds, target_names=[classes[i] for i in sorted(list(set(all_labels)))]))

print("\n--- CONFUSION MATRIX ---")
cm = confusion_matrix(all_labels, all_preds)
print(cm)
