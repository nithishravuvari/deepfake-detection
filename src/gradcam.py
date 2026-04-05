import os
import sys
import numpy as np
import torch
import cv2
from PIL import Image
from torchvision import transforms, datasets

from models.cnn_classifier import DeepfakeDetector


# ── Config ────────────────────────────────────────────────────────────────────
BACKBONE    = sys.argv[1] if len(sys.argv) > 1 else "efficientnet"
MODEL_PATH  = f"experiments/{BACKBONE}/best_model.pth"
DATA_DIR    = "data/processed/test"
SAVE_DIR    = f"experiments/{BACKBONE}/gradcam"
DEVICE      = torch.device("cpu")
os.makedirs(SAVE_DIR, exist_ok=True)


# ── Transform ─────────────────────────────────────────────────────────────────
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225]),
])


# ── Grad-CAM ──────────────────────────────────────────────────────────────────
class GradCAM:
    def __init__(self, model, backbone_name):
        self.model = model
        self.gradients = None
        self.activations = None

        if backbone_name == "efficientnet":
            target_layer = model.backbone.features[-1]
        elif backbone_name == "resnet":
            target_layer = model.backbone.layer4[-1]

        target_layer.register_forward_hook(self._save_activation)
        target_layer.register_full_backward_hook(self._save_gradient)

    def _save_activation(self, module, input, output):
        self.activations = output.detach()

    def _save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0].detach()

    def generate(self, input_tensor):
        self.model.zero_grad()
        output = self.model(input_tensor)
        output.backward()

        weights = self.gradients.mean(dim=[2, 3], keepdim=True)
        cam = (weights * self.activations).sum(dim=1, keepdim=True)
        cam = torch.relu(cam)

        cam = cam.squeeze().numpy()
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        return cam, output.item()


# ── Overlay heatmap on image ──────────────────────────────────────────────────
def apply_heatmap(original_img, cam):
    img = np.array(original_img.resize((224, 224)))
    cam_resized = cv2.resize(cam, (224, 224))
    heatmap = cv2.applyColorMap(
        (cam_resized * 255).astype(np.uint8), cv2.COLORMAP_JET
    )
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
    overlay = (0.5 * img + 0.5 * heatmap).astype(np.uint8)
    return overlay


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    model = DeepfakeDetector(backbone=BACKBONE, freeze_backbone=False)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    model.eval()
    print(f"Model loaded: {MODEL_PATH}")

    grad_cam = GradCAM(model, BACKBONE)

    dataset = datasets.ImageFolder(DATA_DIR, transform=transform)
    fake_idx = dataset.class_to_idx["fake"]
    print(f"Test samples: {len(dataset)} | fake_idx={fake_idx}")

    # Score all samples first
    print("Scoring all test samples...")
    all_scored = []
    with torch.no_grad():
        for idx in range(len(dataset)):
            img_tensor, label = dataset[idx]
            path = dataset.samples[idx][0]
            prob = model(img_tensor.unsqueeze(0)).item()
            all_scored.append((img_tensor, label, path, prob))

    # Top 4 most confident real (lowest fake probability)
    real_samples = sorted(
        [(t, l, p, s) for t, l, p, s in all_scored if l != fake_idx],
        key=lambda x: x[3]
    )[:4]

    # Top 4 most confident fake (highest fake probability)
    fake_samples = sorted(
        [(t, l, p, s) for t, l, p, s in all_scored if l == fake_idx],
        key=lambda x: -x[3]
    )[:4]

    all_samples = real_samples + fake_samples
    label_names = {fake_idx: "fake", 1 - fake_idx: "real"}

    print("Generating Grad-CAM heatmaps...")
    for i, (img_tensor, label, path, prob) in enumerate(all_samples):
        input_tensor = img_tensor.unsqueeze(0).requires_grad_(True)
        cam, prob_grad = grad_cam.generate(input_tensor)

        original_img = Image.open(path).convert("RGB")
        overlay = apply_heatmap(original_img, cam)

        label_name = label_names[label]
        pred = "fake" if prob >= 0.5 else "real"
        correct = "correct" if pred == label_name else "wrong"

        save_path = os.path.join(
            SAVE_DIR, f"{i:02d}_{label_name}_pred{pred}_{correct}_p{prob:.2f}.jpg"
        )
        Image.fromarray(overlay).save(save_path)
        print(f"  Saved: {save_path}")

    print(f"\nGrad-CAM complete. 8 high-confidence images saved to {SAVE_DIR}/")


if __name__ == "__main__":
    main()