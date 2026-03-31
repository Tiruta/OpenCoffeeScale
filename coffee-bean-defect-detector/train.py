"""
Train an EfficientNet-B0 classifier to detect defective green coffee beans.

Dataset layout expected:
    data/
        defect/   <- images of defective beans
        good/     <- images of good beans

Usage:
    python train.py
    python train.py --data_dir /path/to/data --epochs 20 --batch_size 32
"""

import argparse
import os
import copy
import time

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, models, transforms
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tqdm import tqdm

# ── constants ──────────────────────────────────────────────────────────────────
CLASSES = ["defect", "good"]
IMG_SIZE = 224
MEAN = [0.485, 0.456, 0.406]   # ImageNet stats
STD  = [0.229, 0.224, 0.225]


def get_transforms():
    train_tf = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
    val_tf = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
    return train_tf, val_tf


def load_datasets(data_dir, train_split=0.8):
    train_tf, val_tf = get_transforms()

    # Load full dataset with train transforms first to get labels, then split
    full = datasets.ImageFolder(data_dir, transform=train_tf)

    n_train = int(len(full) * train_split)
    n_val   = len(full) - n_train
    train_ds, val_ds = random_split(full, [n_train, n_val],
                                    generator=torch.Generator().manual_seed(42))

    # Apply val transforms to the validation subset
    val_ds.dataset = copy.deepcopy(full)
    val_ds.dataset.transform = val_tf

    print(f"Dataset: {len(full)} images  |  train={n_train}  val={n_val}")
    print(f"Classes: {full.classes}")
    return train_ds, val_ds, full.classes


def build_model(num_classes=2, freeze_backbone=True):
    model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)

    if freeze_backbone:
        for param in model.parameters():
            param.requires_grad = False

    # Replace classifier head
    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.3, inplace=True),
        nn.Linear(in_features, num_classes),
    )
    return model


def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    running_loss, correct, total = 0.0, 0, 0
    for images, labels in tqdm(loader, desc="  train", leave=False):
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        running_loss += loss.item() * images.size(0)
        preds = outputs.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total   += labels.size(0)
    return running_loss / total, correct / total


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    running_loss, correct, total = 0.0, 0, 0
    all_preds, all_labels = [], []
    for images, labels in tqdm(loader, desc="  val  ", leave=False):
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        loss = criterion(outputs, labels)
        running_loss += loss.item() * images.size(0)
        preds = outputs.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total   += labels.size(0)
        all_preds.extend(preds.cpu().tolist())
        all_labels.extend(labels.cpu().tolist())
    return running_loss / total, correct / total, all_preds, all_labels


def plot_history(history, out_dir):
    epochs = range(1, len(history["train_loss"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].plot(epochs, history["train_loss"], label="train")
    axes[0].plot(epochs, history["val_loss"],   label="val")
    axes[0].set_title("Loss"); axes[0].set_xlabel("Epoch")
    axes[0].legend()

    axes[1].plot(epochs, history["train_acc"], label="train")
    axes[1].plot(epochs, history["val_acc"],   label="val")
    axes[1].set_title("Accuracy"); axes[1].set_xlabel("Epoch")
    axes[1].legend()

    fig.tight_layout()
    path = os.path.join(out_dir, "training_curves.png")
    fig.savefig(path)
    print(f"Saved training curves → {path}")


def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    os.makedirs(args.output_dir, exist_ok=True)

    train_ds, val_ds, classes = load_datasets(args.data_dir, args.train_split)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size,
                              shuffle=True,  num_workers=args.workers, pin_memory=True)
    val_loader   = DataLoader(val_ds,   batch_size=args.batch_size,
                              shuffle=False, num_workers=args.workers, pin_memory=True)

    model = build_model(num_classes=len(classes), freeze_backbone=True).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()),
                           lr=args.lr)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    best_val_acc = 0.0
    best_weights = None

    print(f"\nTraining for {args.epochs} epochs …\n")
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        tr_loss, tr_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        vl_loss, vl_acc, vl_preds, vl_labels = evaluate(model, val_loader, criterion, device)
        scheduler.step()

        history["train_loss"].append(tr_loss)
        history["train_acc"].append(tr_acc)
        history["val_loss"].append(vl_loss)
        history["val_acc"].append(vl_acc)

        elapsed = time.time() - t0
        print(f"Epoch {epoch:3d}/{args.epochs}  "
              f"train_loss={tr_loss:.4f}  train_acc={tr_acc:.4f}  "
              f"val_loss={vl_loss:.4f}  val_acc={vl_acc:.4f}  "
              f"({elapsed:.1f}s)")

        if vl_acc > best_val_acc:
            best_val_acc = vl_acc
            best_weights = copy.deepcopy(model.state_dict())
            print(f"  ↑ New best val_acc={best_val_acc:.4f} — saving checkpoint")

    # Save best model
    model.load_state_dict(best_weights)
    model_path = os.path.join(args.output_dir, "bean_model.pth")
    torch.save({"model_state": model.state_dict(), "classes": classes}, model_path)
    print(f"\nModel saved → {model_path}")

    # Final report on val set
    print("\nClassification report (validation set):")
    print(classification_report(vl_labels, vl_preds, target_names=classes))
    print("Confusion matrix:")
    print(confusion_matrix(vl_labels, vl_preds))

    plot_history(history, args.output_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train coffee bean defect detector")
    parser.add_argument("--data_dir",    default="data",     help="Root data dir with defect/ and good/ subfolders")
    parser.add_argument("--output_dir",  default="output",   help="Where to save model and plots")
    parser.add_argument("--epochs",      type=int, default=15)
    parser.add_argument("--batch_size",  type=int, default=32)
    parser.add_argument("--lr",          type=float, default=1e-3)
    parser.add_argument("--train_split", type=float, default=0.8, help="Fraction of data used for training")
    parser.add_argument("--workers",     type=int, default=4, help="DataLoader worker processes")
    args = parser.parse_args()
    main(args)
