# import
import torch
import json
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader, random_split
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


path = "/mnt/c/Users/Dell Latitude 7490/Downloads/archive/Rome Weather"
IMG_SIZE = 224

# Test / Validation transform (no augmentation)
test_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

dataset = datasets.ImageFolder(root=path, transform=test_transform)
num_classes = len(dataset.classes)
print("Classes:", dataset.classes)
print("Total images:", len(dataset))

# Split same as training
train_ratio, val_ratio, test_ratio = 0.7, 0.15, 0.15
total_size = len(dataset)
train_size = int(train_ratio * total_size)
val_size = int(val_ratio * total_size)
test_size = total_size - train_size - val_size
generator = torch.Generator().manual_seed(42)
_, _, test_dataset = random_split(
    dataset, [train_size, val_size, test_size], generator=generator
)

test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

# Evaluation function
def evaluate_model(model, dataloader):
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for images, labels in dataloader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            preds = torch.argmax(outputs, dim=1)
            all_preds.append(preds.cpu())
            all_labels.append(labels.cpu())
    import numpy as np
    all_preds = torch.cat(all_preds).numpy()
    all_labels = torch.cat(all_labels).numpy()
    return all_labels, all_preds

# Load & evaluate a model
def load_model(path):
    model = models.resnet18(weights=None)
    model.fc = torch.nn.Linear(model.fc.in_features, num_classes)
    model.load_state_dict(torch.load(path, map_location=device))
    model.to(device)
    return model

for model_file in ["baseline_model.pt", "augmented_model.pt"]:
    print(f"\nEvaluating {model_file}...")
    model = load_model(model_file)
    y_true, y_pred = evaluate_model(model, test_loader)
    acc = accuracy_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred, average="macro")
    cm = confusion_matrix(y_true, y_pred)

    print(f"Accuracy: {acc:.4f}")
    print(f"F1 Score (macro): {f1:.4f}")
    print("Confusion Matrix:")
    print(cm)

    # Save metrics
    metrics = {"accuracy": float(acc), "f1_macro": float(f1), "confusion_matrix": cm.tolist()}
    json_file = model_file.replace(".pt", "_metrics.json")
    with open(json_file, "w") as f:
        json.dump(metrics, f, indent=4)
    print(f"Metrics saved to {json_file}")
