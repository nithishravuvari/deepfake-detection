import os
import torch
import numpy as np
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from sklearn.metrics import (
    confusion_matrix, roc_curve, auc,
    classification_report, ConfusionMatrixDisplay
)
from tqdm import tqdm

from models.cnn_classifier import DeepfakeDetector


import sys

# ── Config ───────────────────────────────────────────────────────────────────
BACKBONE   = sys.argv[1] if len(sys.argv) > 1 else "efficientnet"
SUFFIX     = sys.argv[2] if len(sys.argv) > 2 else ""
DATA_DIR   = "data/processed"
MODEL_PATH = f"experiments/{BACKBONE}{SUFFIX}/best_model.pth"
THRESHOLD  = 0.5
DEVICE     = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SAVE_DIR   = f"experiments/{BACKBONE}{SUFFIX}/eval_results"
os.makedirs(SAVE_DIR, exist_ok=True)

val_transforms = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225]),
])


def evaluate():
    # Load test set
    test_ds = datasets.ImageFolder(
        os.path.join(DATA_DIR, "test"), transform=val_transforms
    )
    test_loader = DataLoader(test_ds, batch_size=16, shuffle=False, num_workers=0)
    fake_idx = test_ds.class_to_idx["fake"]
    print(f"Test set: {len(test_ds)} images | Classes: {test_ds.classes}")

    # Load model
    model = DeepfakeDetector(backbone=BACKBONE, freeze_backbone=False).to(DEVICE)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    model.eval()
    print(f"Model loaded from {MODEL_PATH}")

    all_labels, all_probs = [], []

    with torch.no_grad():
        for images, labels in tqdm(test_loader, desc="Evaluating"):
            images = images.to(DEVICE)
            labels = (labels == fake_idx).float()
            probs = model(images).cpu().numpy().flatten()
            all_probs.extend(probs)
            all_labels.extend(labels.numpy())

    all_labels = np.array(all_labels)
    all_probs  = np.array(all_probs)
    all_preds  = (all_probs >= THRESHOLD).astype(int)

    # ── Classification report ────────────────────────────────────────────────
    print("\nClassification Report:")
    print(classification_report(all_labels, all_preds,
                                target_names=["real", "fake"]))

    # ── Confusion matrix ─────────────────────────────────────────────────────
    cm = confusion_matrix(all_labels, all_preds)
    disp = ConfusionMatrixDisplay(cm, display_labels=["real", "fake"])
    fig, ax = plt.subplots(figsize=(6, 5))
    disp.plot(ax=ax, colorbar=False)
    ax.set_title("Confusion Matrix — Test Set")
    plt.tight_layout()
    plt.savefig(os.path.join(SAVE_DIR, "confusion_matrix.png"), dpi=150)
    plt.close()
    print("Confusion matrix saved.")

    # ── ROC curve ────────────────────────────────────────────────────────────
    fpr, tpr, _ = roc_curve(all_labels, all_probs)
    roc_auc = auc(fpr, tpr)

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(fpr, tpr, color="darkorange", lw=2,
            label=f"ROC curve (AUC = {roc_auc:.4f})")
    ax.plot([0, 1], [0, 1], color="navy", lw=1, linestyle="--")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve — Test Set")
    ax.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(os.path.join(SAVE_DIR, "roc_curve.png"), dpi=150)
    plt.close()
    print(f"ROC curve saved. AUC = {roc_auc:.4f}")

    print(f"\nAll results saved to {SAVE_DIR}/")


if __name__ == "__main__":
    evaluate()