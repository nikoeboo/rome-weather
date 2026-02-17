# Imports & Seed
import random
import json
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms, models
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Paths & Settings
path = "/mnt/c/Users/Dell Latitude 7490/Downloads/archive/Rome Weather"
IMG_SIZE = 224
BATCH_SIZE = 32
EPOCHS = 5

# Transforms
baseline_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

augmented_transform = transforms.Compose([
    transforms.RandomResizedCrop(IMG_SIZE, scale=(0.8, 1.0)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(15),
    transforms.ColorJitter(0.2, 0.2, 0.2),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

# Dataset & Split (ONCE)
full_dataset = datasets.ImageFolder(path)
num_classes = len(full_dataset.classes)

print("Classes:", full_dataset.classes)
print("Total images:", len(full_dataset))

indices = list(range(len(full_dataset)))
random.shuffle(indices)

train_end = int(0.7 * len(indices))
val_end   = int(0.85 * len(indices))

train_idx = indices[:train_end]
val_idx   = indices[train_end:val_end]
test_idx  = indices[val_end:]

# Datasets with different transforms
train_base = Subset(datasets.ImageFolder(path, transform=baseline_transform), train_idx)
train_aug  = Subset(datasets.ImageFolder(path, transform=augmented_transform), train_idx)
test_set   = Subset(datasets.ImageFolder(path, transform=baseline_transform), test_idx)

train_loader_base = DataLoader(train_base, batch_size=BATCH_SIZE, shuffle=True)
train_loader_aug  = DataLoader(train_aug, batch_size=BATCH_SIZE, shuffle=True)
test_loader       = DataLoader(test_set, batch_size=BATCH_SIZE, shuffle=False)

# Model helpers
def create_model():
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model.to(device)

def train_model(model, loader, optimizer, criterion):
    model.train()
    for epoch in range(EPOCHS):
        loss_sum = 0
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
            loss_sum += loss.item()
        print(f"Epoch [{epoch+1}/{EPOCHS}] - Loss: {loss_sum / len(loader):.4f}")

def evaluate(model):
    model.eval()
    y_true, y_pred = [], []
    with torch.no_grad():
        for x, y in test_loader:
            x = x.to(device)
            preds = torch.argmax(model(x), dim=1)
            y_true.extend(y.numpy())
            y_pred.extend(preds.cpu().numpy())
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "f1_macro": f1_score(y_true, y_pred, average="macro"),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist()
    }

# Baseline training
print("\nTraining baseline model...")
model_base = create_model()
optimizer = torch.optim.Adam(model_base.parameters(), lr=1e-3)
criterion = nn.CrossEntropyLoss()

train_model(model_base, train_loader_base, optimizer, criterion)
metrics_base = evaluate(model_base)

torch.save(model_base.state_dict(), "baseline_model.pt")

# Augmented training (Part 3)
print("\nTraining augmented model...")
model_aug = create_model()
optimizer = torch.optim.Adam(model_aug.parameters(), lr=1e-3)

train_model(model_aug, train_loader_aug, optimizer, criterion)
metrics_aug = evaluate(model_aug)

torch.save(model_aug.state_dict(), "augmented_model.pt")

# Save metrics
with open("metrics.json", "w") as f:
    json.dump({
        "baseline": metrics_base,
        "augmented": metrics_aug
    }, f, indent=4)

print("\nResults saved:")
print("- baseline_model.pt")
print("- augmented_model.pt")
print("- metrics.json")
