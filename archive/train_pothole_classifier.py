"""
Train MobileNetV2 pothole severity classifier.
Dataset structure:
  pothole_severity/
    train/ minor/ moderate/ severe/
    valid/ minor/ moderate/ severe/
"""
import torch
import torch.nn as nn
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader
from pathlib import Path
import argparse

IMG_SIZE = 224
BATCH    = 32
EPOCHS   = 30
LR       = 1e-3

def get_loaders(data_dir):
    train_tf = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.3, contrast=0.3),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    val_tf = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    train_ds = datasets.ImageFolder(str(Path(data_dir) / "train"), transform=train_tf)
    val_ds   = datasets.ImageFolder(str(Path(data_dir) / "valid"), transform=val_tf)
    print(f"Classes: {train_ds.classes}")
    print(f"Train: {len(train_ds)}  Val: {len(val_ds)}")
    return (DataLoader(train_ds, batch_size=BATCH, shuffle=True,  num_workers=4),
            DataLoader(val_ds,   batch_size=BATCH, shuffle=False, num_workers=4),
            train_ds.classes)

def build_model(num_classes):
    model = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.DEFAULT)
    model.classifier[1] = nn.Linear(model.last_channel, num_classes)
    return model

def train(data_dir, save_path, epochs):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    train_loader, val_loader, classes = get_loaders(data_dir)
    model = build_model(len(classes)).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=7, gamma=0.1)

    best_acc = 0.0
    for epoch in range(epochs):
        model.train()
        running_loss = correct = total = 0
        for imgs, labels in train_loader:
            imgs, labels = imgs.to(device), labels.to(device)
            optimizer.zero_grad()
            out = model(imgs)
            loss = criterion(out, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * imgs.size(0)
            correct += (out.argmax(1) == labels).sum().item()
            total   += labels.size(0)
        scheduler.step()

        model.eval()
        val_correct = val_total = 0
        with torch.no_grad():
            for imgs, labels in val_loader:
                imgs, labels = imgs.to(device), labels.to(device)
                val_correct += (model(imgs).argmax(1) == labels).sum().item()
                val_total   += labels.size(0)

        val_acc = val_correct / val_total
        print(f"Epoch {epoch+1}/{epochs}  loss={running_loss/total:.4f}  "
              f"train_acc={correct/total:.2%}  val_acc={val_acc:.2%}")

        if val_acc > best_acc:
            best_acc = val_acc
            torch.save({"model_state": model.state_dict(), "classes": classes}, save_path)
            print(f"  → Saved best model (val_acc={best_acc:.2%})")

    print(f"\nDone. Best val_acc={best_acc:.2%}  Saved: {save_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data",   default="pothole_severity")
    parser.add_argument("--save",   default="model_pothole_classifier.pt")
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    args = parser.parse_args()
    train(args.data, args.save, args.epochs)
