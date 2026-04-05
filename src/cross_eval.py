import os
import sys
import cv2
import numpy as np
import torch
import matplotlib.pyplot as plt
from PIL import Image
from tqdm import tqdm
from facenet_pytorch import MTCNN
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from sklearn.metrics import (
    roc_auc_score, classification_report,
    confusion_matrix, ConfusionMatrixDisplay, roc_curve, auc
)

from models.cnn_classifier import DeepfakeDetector


# ── Config ────────────────────────────────────────────────────────────────────
BACKBONE       = sys.argv[1] if len(sys.argv) > 1 else "efficientnet"
MODEL_PATH     = f"experiments/{BACKBONE}_finetuned/best_model.pth"
CELEBDF_REAL   = "data/celebdf/real"
CELEBDF_FAKE   = "data/celebdf/fake"
FRAMES_DIR     = "data/celebdf/frames"
FACES_DIR      = "data/celebdf/faces"
SAVE_DIR       = f"experiments/{BACKBONE}_finetuned/celebdf_eval"
THRESHOLD      = 0.5
DEVICE         = torch.device("cpu")
os.makedirs(SAVE_DIR, exist_ok=True)
os.makedirs(FRAMES_DIR + "/real", exist_ok=True)
os.makedirs(FRAMES_DIR + "/fake", exist_ok=True)
os.makedirs(FACES_DIR  + "/real", exist_ok=True)
os.makedirs(FACES_DIR  + "/fake", exist_ok=True)


# ── Step 1: Extract frames ────────────────────────────────────────────────────
def extract_frames(video_dir, output_root, label):
    videos = [v for v in os.listdir(video_dir) if v.endswith(".mp4")]
    print(f"  Extracting frames from {len(videos)} {label} videos...")
    for video in tqdm(videos):
        cap = cv2.VideoCapture(os.path.join(video_dir, video))
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        if fps == 0:
            cap.release()
            continue
        out_dir = os.path.join(output_root, label, video.replace(".mp4", ""))
        os.makedirs(out_dir, exist_ok=True)
        frame_id, saved = 0, 0
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            if frame_id % fps == 0:
                cv2.imwrite(os.path.join(out_dir, f"frame_{saved:04d}.jpg"), frame)
                saved += 1
            frame_id += 1
        cap.release()


# ── Step 2: Detect and crop faces ─────────────────────────────────────────────
def detect_faces(frames_root, faces_root, label):
    mtcnn = MTCNN(image_size=224, margin=20, keep_all=False, post_process=False)
    folders = [f for f in os.listdir(os.path.join(frames_root, label))
               if os.path.isdir(os.path.join(frames_root, label, f))]
    print(f"  Detecting faces in {len(folders)} {label} folders...")
    os.makedirs(os.path.join(faces_root, label), exist_ok=True)
    for folder in tqdm(folders):
        in_dir = os.path.join(frames_root, label, folder)
        for img_name in os.listdir(in_dir):
            if not img_name.endswith(".jpg"):
                continue
            try:
                img = Image.open(os.path.join(in_dir, img_name)).convert("RGB")
                face = mtcnn(img)
                if face is not None:
                    face_np = face.permute(1, 2, 0).numpy().astype(np.uint8)
                    save_name = f"{folder}__{img_name}"
                    Image.fromarray(face_np).save(
                        os.path.join(faces_root, label, save_name)
                    )
            except Exception:
                continue


# ── Step 3: Dataset ───────────────────────────────────────────────────────────
class FaceDataset(Dataset):
    def __init__(self, faces_dir, transform):
        self.samples = []
        self.transform = transform
        for label_name, label_idx in [("real", 0), ("fake", 1)]:
            label_dir = os.path.join(faces_dir, label_name)
            if not os.path.exists(label_dir):
                continue
            for fname in os.listdir(label_dir):
                if fname.endswith(".jpg"):
                    self.samples.append(
                        (os.path.join(label_dir, fname), label_idx)
                    )

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        img = Image.open(path).convert("RGB")
        return self.transform(img), label


# ── Step 4: Evaluate ──────────────────────────────────────────────────────────
def evaluate(model, faces_dir):
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225]),
    ])

    dataset = FaceDataset(faces_dir, transform)
    loader  = DataLoader(dataset, batch_size=16, shuffle=False, num_workers=0)
    print(f"  Celeb-DF faces: {len(dataset)} total")

    real_count = sum(1 for _, l in dataset.samples if l == 0)
    fake_count = sum(1 for _, l in dataset.samples if l == 1)
    print(f"  Real: {real_count} | Fake: {fake_count}")

    all_labels, all_probs = [], []
    with torch.no_grad():
        for images, labels in tqdm(loader, desc="  Evaluating"):
            probs = model(images.to(DEVICE)).cpu().numpy().flatten()
            all_probs.extend(probs)
            all_labels.extend(labels.numpy())

    all_labels = np.array(all_labels)
    all_probs  = np.array(all_probs)
    all_preds  = (all_probs >= THRESHOLD).astype(int)

    print("\nClassification Report (Celeb-DF):")
    print(classification_report(all_labels, all_preds,
                                target_names=["real", "fake"]))

    test_auc = roc_auc_score(all_labels, all_probs)
    print(f"Celeb-DF AUC: {test_auc:.4f}")

    # Confusion matrix
    cm = confusion_matrix(all_labels, all_preds)
    disp = ConfusionMatrixDisplay(cm, display_labels=["real", "fake"])
    fig, ax = plt.subplots(figsize=(6, 5))
    disp.plot(ax=ax, colorbar=False)
    ax.set_title("Confusion Matrix — Celeb-DF (cross-dataset)")
    plt.tight_layout()
    plt.savefig(os.path.join(SAVE_DIR, "confusion_matrix.png"), dpi=150)
    plt.close()

    # ROC curve
    fpr, tpr, _ = roc_curve(all_labels, all_probs)
    roc_auc_val = auc(fpr, tpr)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(fpr, tpr, color="darkorange", lw=2,
            label=f"ROC (AUC = {roc_auc_val:.4f})")
    ax.plot([0, 1], [0, 1], color="navy", lw=1, linestyle="--")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve — Celeb-DF (cross-dataset)")
    ax.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(os.path.join(SAVE_DIR, "roc_curve.png"), dpi=150)
    plt.close()

    print(f"Results saved to {SAVE_DIR}/")
    return test_auc


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    # Step 1: Extract frames
    print("\n[1/4] Extracting frames...")
    extract_frames(CELEBDF_REAL, FRAMES_DIR, "real")
    extract_frames(CELEBDF_FAKE, FRAMES_DIR, "fake")

    # Step 2: Detect faces
    print("\n[2/4] Detecting faces...")
    detect_faces(FRAMES_DIR, FACES_DIR, "real")
    detect_faces(FRAMES_DIR, FACES_DIR, "fake")

    # Step 3: Load model
    print("\n[3/4] Loading model...")
    model = DeepfakeDetector(backbone=BACKBONE, freeze_backbone=False).to(DEVICE)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    model.eval()
    print(f"  Loaded: {MODEL_PATH}")

    # Step 4: Evaluate
    print("\n[4/4] Evaluating on Celeb-DF...")
    celebdf_auc = evaluate(model, FACES_DIR)

    print(f"\n{'='*50}")
    print(f"FF++ C23 test AUC  (Phase B): 0.9608")
    print(f"Celeb-DF test AUC  (cross):   {celebdf_auc:.4f}")
    print(f"Generalization gap:            {0.9608 - celebdf_auc:.4f}")
    print(f"{'='*50}")


if __name__ == "__main__":
    main()