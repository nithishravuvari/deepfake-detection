import os
import sys
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torch.utils.tensorboard import SummaryWriter
from sklearn.metrics import f1_score, recall_score, roc_auc_score
import numpy as np
from tqdm import tqdm

from models.cnn_classifier import DeepfakeDetector


# ── Config ────────────────────────────────────────────────────────────────────
BACKBONE       = sys.argv[1] if len(sys.argv) > 1 else "efficientnet"
DATA_DIR       = "data/processed"
BATCH_SIZE     = 16
NUM_EPOCHS     = 10          # fewer epochs — we're fine-tuning, not training from scratch
LR             = 3e-5        # much lower LR than Phase A (was 1e-4)
THRESHOLD      = 0.5
DEVICE         = torch.device("cuda" if torch.cuda.is_available() else "cpu")
PHASE_A_MODEL  = f"experiments/{BACKBONE}/best_model.pth"
SAVE_DIR       = f"experiments/{BACKBONE}_finetuned"
os.makedirs(SAVE_DIR, exist_ok=True)


# ── Transforms ────────────────────────────────────────────────────────────────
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


# ── Loaders ───────────────────────────────────────────────────────────────────
def get_loaders():
    train_ds = datasets.ImageFolder(
        os.path.join(DATA_DIR, "train"), transform=train_transforms
    )
    val_ds = datasets.ImageFolder(
        os.path.join(DATA_DIR, "val"), transform=val_transforms
    )
    print(f"Classes: {train_ds.classes}")
    print(f"Train: {len(train_ds)} | Val: {len(val_ds)}")

    train_loader = DataLoader(
        train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0
    )
    val_loader = DataLoader(
        val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0
    )
    return train_loader, val_loader, train_ds.class_to_idx


# ── Metrics ───────────────────────────────────────────────────────────────────
def compute_metrics(all_labels, all_probs):
    preds = (np.array(all_probs) >= THRESHOLD).astype(int)
    labels = np.array(all_labels)
    f1     = f1_score(labels, preds, zero_division=0)
    recall = recall_score(labels, preds, zero_division=0)
    try:
        auc = roc_auc_score(labels, all_probs)
    except Exception:
        auc = 0.0
    return {"f1": f1, "recall": recall, "auc": auc}


# ── Train one epoch ───────────────────────────────────────────────────────────
def run_epoch(model, loader, optimizer, criterion, fake_idx, train=True):
    model.train() if train else model.eval()
    total_loss = 0
    all_labels, all_probs = [], []

    ctx = torch.enable_grad() if train else torch.no_grad()
    with ctx:
        for images, labels in tqdm(loader, desc="  Train" if train else "  Val", leave=False):
            images = images.to(DEVICE)
            labels = (labels == fake_idx).float().unsqueeze(1).to(DEVICE)

            if train:
                optimizer.zero_grad()

            probs = model(images)
            loss  = criterion(probs, labels)

            if train:
                loss.backward()
                optimizer.step()

            total_loss += loss.item()
            all_probs.extend(probs.detach().cpu().numpy().flatten())
            all_labels.extend(labels.cpu().numpy().flatten())

    return total_loss / len(loader), compute_metrics(all_labels, all_probs)


# ── Unfreeze late layers only ─────────────────────────────────────────────────
def unfreeze_late_layers(model, backbone_name):
    # First freeze everything
    for param in model.parameters():
        param.requires_grad = False

    if backbone_name == "efficientnet":
        # Unfreeze last 2 feature blocks + classifier
        for block in [model.backbone.features[7],
                      model.backbone.features[8],
                      model.backbone.classifier]:
            for param in block.parameters():
                param.requires_grad = True

    elif backbone_name == "resnet":
        # Unfreeze layer4 + fc
        for block in [model.backbone.layer4, model.backbone.fc]:
            for param in block.parameters():
                param.requires_grad = True

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Trainable params after unfreezing: {trainable:,}")


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    print(f"Device: {DEVICE}")
    print(f"Loading Phase A weights from: {PHASE_A_MODEL}")

    train_loader, val_loader, class_to_idx = get_loaders()
    fake_idx = class_to_idx["fake"]

    # Load Phase A model
    model = DeepfakeDetector(backbone=BACKBONE, freeze_backbone=False).to(DEVICE)
    model.load_state_dict(torch.load(PHASE_A_MODEL, map_location=DEVICE))

    # Unfreeze late layers for Phase B
    unfreeze_late_layers(model, BACKBONE)

    criterion = nn.BCELoss()
    optimizer = torch.optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()), lr=LR
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", patience=2, factor=0.5
    )

    writer = SummaryWriter(log_dir=os.path.join(SAVE_DIR, "tensorboard"))
    best_auc = 0.0
    best_model_path = os.path.join(SAVE_DIR, "best_model.pth")

    for epoch in range(1, NUM_EPOCHS + 1):
        print(f"\nEpoch {epoch}/{NUM_EPOCHS}")

        train_loss, train_m = run_epoch(
            model, train_loader, optimizer, criterion, fake_idx, train=True
        )
        val_loss, val_m = run_epoch(
            model, val_loader, optimizer, criterion, fake_idx, train=False
        )

        scheduler.step(val_m["auc"])

        writer.add_scalars("Loss", {"train": train_loss, "val": val_loss}, epoch)
        writer.add_scalars("AUC",  {"train": train_m["auc"], "val": val_m["auc"]}, epoch)
        writer.add_scalars("F1",   {"train": train_m["f1"],  "val": val_m["f1"]},  epoch)

        print(f"  Train — loss: {train_loss:.4f} | AUC: {train_m['auc']:.4f} | "
              f"F1: {train_m['f1']:.4f} | Recall: {train_m['recall']:.4f}")
        print(f"  Val   — loss: {val_loss:.4f} | AUC: {val_m['auc']:.4f} | "
              f"F1: {val_m['f1']:.4f} | Recall: {val_m['recall']:.4f}")

        if val_m["auc"] > best_auc:
            best_auc = val_m["auc"]
            torch.save(model.state_dict(), best_model_path)
            print(f"  ✓ Best model saved (AUC: {best_auc:.4f})")

    writer.close()
    print(f"\nPhase B complete. Best val AUC: {best_auc:.4f}")
    print(f"Model saved to: {best_model_path}")


if __name__ == "__main__":
    main()