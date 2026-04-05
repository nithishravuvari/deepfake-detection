import torch
import torch.nn as nn
from torchvision import models


class DeepfakeDetector(nn.Module):
    def __init__(self, backbone="efficientnet", freeze_backbone=True):
        super(DeepfakeDetector, self).__init__()

        self.backbone_name = backbone

        if backbone == "efficientnet":
            self.backbone = models.efficientnet_b0(weights="IMAGENET1K_V1")
            in_features = self.backbone.classifier[1].in_features
            self.backbone.classifier = nn.Sequential(
                nn.Dropout(p=0.3),
                nn.Linear(in_features, 1)
            )

        elif backbone == "resnet":
            self.backbone = models.resnet50(weights="IMAGENET1K_V1")
            in_features = self.backbone.fc.in_features
            self.backbone.fc = nn.Sequential(
                nn.Dropout(p=0.3),
                nn.Linear(in_features, 1)
            )

        else:
            raise ValueError(f"Unknown backbone: {backbone}. Choose 'efficientnet' or 'resnet'.")

        if freeze_backbone:
            self._freeze()

    def _freeze(self):
        for name, param in self.backbone.named_parameters():
            # Only keep classifier/fc trainable
            if self.backbone_name == "efficientnet":
                if "classifier" not in name:
                    param.requires_grad = False
            elif self.backbone_name == "resnet":
                if "fc" not in name:
                    param.requires_grad = False

    def forward(self, x):
        logits = self.backbone(x)
        return torch.sigmoid(logits)

    def unfreeze_backbone(self):
        for param in self.backbone.parameters():
            param.requires_grad = True
        print(f"Backbone ({self.backbone_name}) unfrozen for fine-tuning.")


if __name__ == "__main__":
    for backbone in ["efficientnet", "resnet"]:
        model = DeepfakeDetector(backbone=backbone, freeze_backbone=True)
        dummy = torch.randn(2, 3, 224, 224)
        out = model(dummy)
        total = sum(p.numel() for p in model.parameters())
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"\n{backbone}")
        print(f"  Output shape : {out.shape}")
        print(f"  Total params : {total:,}")
        print(f"  Trainable    : {trainable:,}")