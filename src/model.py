import torch
import torch.nn as nn
from torchvision import models
from torchvision.models import EfficientNet_B3_Weights


def get_model(freeze_backbone: bool = True) -> nn.Module:
    model = models.efficientnet_b3(weights=EfficientNet_B3_Weights.IMAGENET1K_V1)

    if freeze_backbone:
        for param in model.parameters():
            param.requires_grad = False

    # Replace the classifier head (default: Dropout + Linear(1536, 1000))
    in_features = model.classifier[1].in_features  # 1536 for B3
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.3),
        nn.Linear(in_features, 512),
        nn.ReLU(),
        nn.Dropout(p=0.2),
        nn.Linear(512, 1),
    )

    return model


def unfreeze_last_blocks(model: nn.Module, n: int = 2) -> None:
    # model.features is a Sequential of 9 blocks (indices 0–8)
    blocks = list(model.features.children())
    for block in blocks[-n:]:
        for param in block.parameters():
            param.requires_grad = True


def count_trainable(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    m = get_model(freeze_backbone=True)
    print(f"Trainable params (frozen backbone): {count_trainable(m):,}")
    unfreeze_last_blocks(m, n=2)
    print(f"Trainable params (last 2 blocks unfrozen): {count_trainable(m):,}")
    dummy = torch.randn(2, 3, 280, 280)
    out = m(dummy)
    print(f"Output shape: {out.shape}")  # (2, 1)
