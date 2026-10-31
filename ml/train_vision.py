import os
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, random_split, Dataset
import time

from torchvision import datasets, transforms, models

def main():
    data_dir = os.path.join("data", "raw", "user_faces")
    models_dir = os.path.join("ml", "models")
    os.makedirs(models_dir, exist_ok=True)
    
    # Check if dataset exists and has folders
    if not os.path.exists(data_dir) or len(os.listdir(data_dir)) == 0:
        print(f"Error: Dataset directory {data_dir} is empty or missing.")
        print("Make sure you organized your images into folders (happy, sad, etc.).")
        return
        
    print("Setting up data transformations...")
    train_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
    ])
    
    val_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
    ])
    
    # Load the base dataset just to get the length and classes
    base_dataset = datasets.ImageFolder(root=data_dir)
    num_classes = len(base_dataset.classes)
    
    if num_classes < 2:
        print("Error: You need at least 2 emotion folders to train the AI (e.g., 'happy' and 'sad').")
        return
        
    print(f"Found {len(base_dataset)} images belonging to {num_classes} classes: {base_dataset.classes}")
    
    # Split indices
    train_size = int(0.8 * len(base_dataset))
    val_size = int(0.1 * len(base_dataset))
    test_size = len(base_dataset) - train_size - val_size
    
    # Stratified splitting would be ideal here, but random_split is used as a baseline
    # (Upgrade this to StratifiedShuffleSplit from sklearn in Phase 1)
    generator = torch.Generator().manual_seed(42)
    train_dataset, val_dataset, test_dataset = random_split(base_dataset, [train_size, val_size, test_size], generator=generator)
    
    # Custom Dataset Wrapper to apply different transforms to subsets
    class TransformWrapper(Dataset):
        def __init__(self, subset, transform=None):
            self.subset = subset
            self.transform = transform
        def __getitem__(self, index):
            x, y = self.subset[index]
            if self.transform:
                x = self.transform(x)
            return x, y
        def __len__(self):
            return len(self.subset)
            
    train_dataset = TransformWrapper(train_dataset, train_transform)
    val_dataset = TransformWrapper(val_dataset, val_transform)
    test_dataset = TransformWrapper(test_dataset, val_transform)
    
    train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False)
    
    # Setup the model, loss function, and optimizer
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on device: {device}")
    
    # Use MobileNetV2 pre-trained on ImageNet
    model = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.DEFAULT)
    
    # [NEW] Removed the "freeze" loop! The ENTIRE brain will now train!
        
    # Added Dropout to prevent overfitting
    model.classifier = nn.Sequential(
        nn.Dropout(0.5),
        nn.Linear(model.last_channel, num_classes)
    )
    model = model.to(device)
    criterion = nn.CrossEntropyLoss()
    
    # [NEW] We are now training ALL parameters (model.parameters()) 
    # with an ultra-low learning rate to safely fine-tune the ImageNet weights.
    optimizer = optim.Adam(model.parameters(), lr=0.00005)
    
    model_path = os.path.join(models_dir, "emotion_model.pth")
    num_epochs = 15
    print("\n--- Starting Training ---")
    
    best_val_acc = 0.0
    
    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        
        start_time = time.time()
        
        # Training loop
        for i, (inputs, labels) in enumerate(train_loader):
            inputs, labels = inputs.to(device), labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            
            # Print live progress every 50 batches on the same line
            if (i + 1) % 50 == 0 or (i + 1) == len(train_loader):
                progress = (i + 1) / len(train_loader) * 100
                print(f"\r  Epoch {epoch+1} Progress: [{i+1}/{len(train_loader)} batches] ({progress:.1f}%)", end="", flush=True)
                
        print() # Move to the next line after the epoch finishes
        train_acc = 100 * correct / total
        
        # Validation loop
        model.eval()
        val_correct = 0
        val_total = 0
        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs, labels = inputs.to(device), labels.to(device)
                outputs = model(inputs)
                _, predicted = torch.max(outputs.data, 1)
                val_total += labels.size(0)
                val_correct += (predicted == labels).sum().item()
                
        val_acc = 100 * val_correct / val_total if val_total > 0 else 0
        
        epoch_time = time.time() - start_time
        print(f"Epoch [{epoch+1}/{num_epochs}] - Time: {epoch_time:.1f}s - Loss: {running_loss/len(train_loader):.4f} - Train Acc: {train_acc:.1f}% - Val Acc: {val_acc:.1f}%")
        
        # Checkpoint Saving: Save the model ONLY if validation accuracy improves
        if val_acc >= best_val_acc:
            best_val_acc = val_acc
            checkpoint = {
                'state_dict': model.state_dict(),
                'classes': base_dataset.classes
            }
            torch.save(checkpoint, model_path)
            print(f"Saved Checkpoint to {model_path} (Best Val Acc: {best_val_acc:.1f}%)")
        
    print(f"--- Training Complete (Best Validation Accuracy: {best_val_acc:.1f}%) ---")

if __name__ == "__main__":
    main()
