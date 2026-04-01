"""
Train an EfficientNet-B0 classifier to detect and classify coffee bean defects.

Two dataset formats are supported:

  1. Folder-per-class (default):
        data/
            normal/    <- defect-free beans
            burnt/     <- overroasted beans
            frag/      <- bean fragments
            quaker/    <- underdeveloped beans
            insect/    <- insect-damaged beans
            mold/      <- mold-damaged beans
            under/     <- underroasted beans

  2. CSV + flat image directory (RoastedCoffeeDefectDataset format):
        python train.py --csv beans.csv --img_dir data/images/

     The CSV must have at minimum two columns:
       img_name      — filename of the image
       defect_class  — one of: normal, burnt, frag, quaker, insect, mold, under

Usage:
    python train.py
    python train.py --data_dir /path/to/data --epochs 20 --batch_size 32
    python train.py --csv beans.csv --img_dir data/ --epochs 20
"""

import argparse
import os
import copy
import time

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset, random_split
from torchvision import datasets, models, transforms
from PIL import Image
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tqdm import tqdm

# ── constants ──────────────────────────────────────────────────────────────────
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


# ── CSV dataset ────────────────────────────────────────────────────────────────

class CsvCoffeeBeanDataset(Dataset):
    """
    Dataset that loads images from a flat directory using a CSV annotation file.
    Compatible with the RoastedCoffeeDefectDataset format.
    """

    def __init__(self, csv_path: str, img_dir: str, transform=None):
        import pandas as pd
        df = pd.read_csv(csv_path)

        required = {"img_name", "defect_class"}
        if not required.issubset(df.columns):
            raise ValueError(f"CSV must contain columns: {required}. Found: {set(df.columns)}")

        self.img_dir   = img_dir
        self.transform = transform

        # Sort classes for deterministic label indices
        self.classes      = sorted(df["defect_class"].unique().tolist())
        self.class_to_idx = {c: i for i, c in enumerate(self.classes)}

        self.samples = [
            (os.path.join(img_dir, row["img_name"]),
             self.class_to_idx[row["defect_class"]])
            for _, row in df.iterrows()
        ]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        image = Image.open(path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, label


# ── data loading ───────────────────────────────────────────────────────────────

def load_datasets(data_dir=None, train_split=0.8, csv_path=None, img_dir=None):
    train_tf, val_tf = get_transforms()

    if csv_path:
        # CSV mode: flat directory + annotation file
        full_train = CsvCoffeeBeanDataset(csv_path, img_dir, transform=train_tf)
        full_val   = CsvCoffeeBeanDataset(csv_path, img_dir, transform=val_tf)
        classes    = full_train.classes
    else:
        # Folder mode: one sub-directory per class
        full_train = datasets.ImageFolder(data_dir, transform=train_tf)
        full_val   = datasets.ImageFolder(data_dir, transform=val_tf)
        classes    = full_train.classes

    n_total = len(full_train)
    n_train = int(n_total * train_split)
    n_val   = n_total - n_train

    # Use the same random indices for both train and val datasets so transforms differ
    generator = torch.Generator().manual_seed(42)
    indices   = torch.randperm(n_total, generator=generator).tolist()
    train_indices = indices[:n_train]
    val_indices   = indices[n_train:]

    from torch.utils.data import Subset
    train_ds = Subset(full_train, train_indices)
    val_ds   = Subset(full_val,   val_indices)

    print(f"Dataset: {n_total} images  |  train={n_train}  val={n_val}")
    print(f"Classes: {classes}")
    return train_ds, val_ds, classes


# ── model ──────────────────────────────────────────────────────────────────────

def build_model(num_classes: int, freeze_backbone=True):
    model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)

    if freeze_backbone:
        for param in model.parameters():
            param.requires_grad = False

    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.3, inplace=True),
        nn.Linear(in_features, num_classes),
    )
    # RPi4 deployment tip: after training, export with torch.onnx.export() and apply
    # INT8 dynamic quantization (torch.quantization.quantize_dynamic) to cut inference
    # latency by ~2–3× and halve the model's memory footprint on ARM Cortex-A72.
    return model


# ── training loop ──────────────────────────────────────────────────────────────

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


# ── main ───────────────────────────────────────────────────────────────────────

def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    os.makedirs(args.output_dir, exist_ok=True)

    if args.csv:
        if not args.img_dir:
            raise ValueError("--img_dir is required when using --csv")
        train_ds, val_ds, classes = load_datasets(
            train_split=args.train_split,
            csv_path=args.csv,
            img_dir=args.img_dir,
        )
    else:
        train_ds, val_ds, classes = load_datasets(
            data_dir=args.data_dir,
            train_split=args.train_split,
        )

    # pin_memory only benefits CUDA (pinned CPU→GPU transfers); it wastes memory on CPU-only devices
    use_pin_memory = torch.cuda.is_available()
    train_loader = DataLoader(train_ds, batch_size=args.batch_size,
                              shuffle=True,  num_workers=args.workers, pin_memory=use_pin_memory)
    val_loader   = DataLoader(val_ds,   batch_size=args.batch_size,
                              shuffle=False, num_workers=args.workers, pin_memory=use_pin_memory)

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
    parser = argparse.ArgumentParser(description="Train coffee bean defect classifier")
    # Folder-mode arguments
    parser.add_argument("--data_dir",    default="data",
                        help="Root data dir with one subfolder per class (folder mode)")
    # CSV-mode arguments
    parser.add_argument("--csv",         default=None,
                        help="Path to CSV annotation file (CSV mode)")
    parser.add_argument("--img_dir",     default=None,
                        help="Flat image directory to use with --csv")
    # Shared arguments
    parser.add_argument("--output_dir",  default="output",   help="Where to save model and plots")
    parser.add_argument("--epochs",      type=int,   default=15)
    parser.add_argument("--batch_size",  type=int,   default=32,
                        help="Mini-batch size (use 16 on RPi4 to stay within 4 GB RAM)")

    parser.add_argument("--lr",          type=float, default=1e-3)
    parser.add_argument("--train_split", type=float, default=0.8,
                        help="Fraction of data used for training")
    parser.add_argument("--workers",     type=int,   default=2,
                        help="DataLoader worker processes (2 is safe on RPi4; 4 can cause OOM)")
    args = parser.parse_args()
    main(args)
