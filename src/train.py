import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torch.utils.tensorboard import SummaryWriter
from sklearn.metrics import f1_score, recall_score, precision_score, roc_auc_score
import numpy as np
from tqdm import tqdm

from models.cnn_classifier import DeepfakeDetector


import sys

# ── Config ──────────────────────────────────────────────────────────────────
BACKBONE    = sys.argv[1] if len(sys.argv) > 1 else "efficientnet"
DATA_DIR    = "data/processed"
BATCH_SIZE  = 16
NUM_EPOCHS  = 15
LR          = 1e-4
THRESHOLD   = 0.5
DEVICE      = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SAVE_DIR    = f"experiments/{BACKBONE}"
os.makedirs(SAVE_DIR, exist_ok=True)


# ── Transforms ──────────────────────────────────────────────────────────────
train_transforms = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(brightness=0.2, contrast=0.2),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225]),
])

val_transforms = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225]),
])


# ── Datasets ─────────────────────────────────────────────────────────────────
def get_loaders():
    # ImageFolder expects: data/processed/train/real, data/processed/train/fake
    # Label assignment: alphabetical → fake=0, real=1
    # We want fake=1, real=0 → we'll flip labels in training loop
    train_ds = datasets.ImageFolder(
        os.path.join(DATA_DIR, "train"), transform=train_transforms
    )
    val_ds = datasets.ImageFolder(
        os.path.join(DATA_DIR, "val"), transform=val_transforms
    )

    print(f"Classes: {train_ds.classes}")  # ['fake', 'real']
    print(f"Train: {len(train_ds)} | Val: {len(val_ds)}")

    train_loader = DataLoader(
        train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0
    )
    val_loader = DataLoader(
        val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0
    )
    return train_loader, val_loader, train_ds.class_to_idx


# ── Metrics ──────────────────────────────────────────────────────────────────
def compute_metrics(all_labels, all_probs, threshold=THRESHOLD):
    preds = (np.array(all_probs) >= threshold).astype(int)
    labels = np.array(all_labels)

    f1        = f1_score(labels, preds, zero_division=0)
    recall    = recall_score(labels, preds, zero_division=0)
    precision = precision_score(labels, preds, zero_division=0)
    try:
        auc = roc_auc_score(labels, all_probs)
    except Exception:
        auc = 0.0

    return {"f1": f1, "recall": recall, "precision": precision, "auc": auc}


# ── Train one epoch ───────────────────────────────────────────────────────────
def train_epoch(model, loader, optimizer, criterion, fake_idx):
    model.train()
    total_loss = 0
    all_labels, all_probs = [], []

    for images, labels in tqdm(loader, desc="  Training", leave=False):
        images = images.to(DEVICE)

        # Flip labels: fake=1, real=0
        labels = (labels == fake_idx).float().unsqueeze(1).to(DEVICE)

        optimizer.zero_grad()
        probs = model(images)
        loss = criterion(probs, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        all_probs.extend(probs.detach().cpu().numpy().flatten())
        all_labels.extend(labels.cpu().numpy().flatten())

    avg_loss = total_loss / len(loader)
    metrics = compute_metrics(all_labels, all_probs)
    return avg_loss, metrics


# ── Validate ──────────────────────────────────────────────────────────────────
def validate(model, loader, criterion, fake_idx):
    model.eval()
    total_loss = 0
    all_labels, all_probs = [], []

    with torch.no_grad():
        for images, labels in tqdm(loader, desc="  Validating", leave=False):
            images = images.to(DEVICE)
            labels = (labels == fake_idx).float().unsqueeze(1).to(DEVICE)

            probs = model(images)
            loss = criterion(probs, labels)

            total_loss += loss.item()
            all_probs.extend(probs.cpu().numpy().flatten())
            all_labels.extend(labels.cpu().numpy().flatten())

    avg_loss = total_loss / len(loader)
    metrics = compute_metrics(all_labels, all_probs)
    return avg_loss, metrics


# ── Main ─────────────────────────────────────────────────────────────────────
def main():
    print(f"Device: {DEVICE}")

    train_loader, val_loader, class_to_idx = get_loaders()
    fake_idx = class_to_idx["fake"]   # index assigned to fake class

    model     = DeepfakeDetector(backbone=BACKBONE, freeze_backbone=True).to(DEVICE)
    criterion = nn.BCELoss()
    optimizer = torch.optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()), lr=LR
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", patience=3, factor=0.5
    )

    writer = SummaryWriter(log_dir=os.path.join(SAVE_DIR, "tensorboard"))

    best_auc = 0.0
    best_model_path = os.path.join(SAVE_DIR, "best_model.pth")

    for epoch in range(1, NUM_EPOCHS + 1):
        print(f"\nEpoch {epoch}/{NUM_EPOCHS}")

        train_loss, train_m = train_epoch(
            model, train_loader, optimizer, criterion, fake_idx
        )
        val_loss, val_m = validate(
            model, val_loader, criterion, fake_idx
        )

        scheduler.step(val_m["auc"])

        # Log to TensorBoard
        writer.add_scalars("Loss",      {"train": train_loss, "val": val_loss}, epoch)
        writer.add_scalars("AUC",       {"train": train_m["auc"], "val": val_m["auc"]}, epoch)
        writer.add_scalars("F1",        {"train": train_m["f1"], "val": val_m["f1"]}, epoch)
        writer.add_scalars("Recall",    {"train": train_m["recall"], "val": val_m["recall"]}, epoch)

        # Print to terminal
        print(f"  Train — loss: {train_loss:.4f} | AUC: {train_m['auc']:.4f} | "
              f"F1: {train_m['f1']:.4f} | Recall: {train_m['recall']:.4f}")
        print(f"  Val   — loss: {val_loss:.4f} | AUC: {val_m['auc']:.4f} | "
              f"F1: {val_m['f1']:.4f} | Recall: {val_m['recall']:.4f}")

        # Save best model (by val AUC)
        if val_m["auc"] > best_auc:
            best_auc = val_m["auc"]
            torch.save(model.state_dict(), best_model_path)
            print(f"  ✓ Best model saved (AUC: {best_auc:.4f})")

    writer.close()
    print(f"\nTraining complete. Best val AUC: {best_auc:.4f}")
    print(f"Backbone: {BACKBONE} | Best model: {best_model_path}")


if __name__ == "__main__":
    main()