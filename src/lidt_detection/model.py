"""ConvNeXt model definition and checkpoint loading."""

from __future__ import annotations

from pathlib import Path

import torch
from torch import Tensor, nn
from torchvision import models


class ConvNeXtDamageClassifier(nn.Module):
    """ConvNeXt-Base with dropout and a two-logit binary head."""

    def __init__(self, *, pretrained: bool = False, dropout: float = 0.05) -> None:
        super().__init__()
        weights = models.ConvNeXt_Base_Weights.IMAGENET1K_V1 if pretrained else None
        source = models.convnext_base(weights=weights)
        feature_dim = int(source.classifier[-1].in_features)
        source.classifier[-1] = nn.Identity()
        self.backbone = source
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(feature_dim, 2))

    def forward(self, image: Tensor) -> Tensor:
        return self.head(self.backbone(image))


def load_checkpoint(path: str | Path, device: torch.device) -> ConvNeXtDamageClassifier:
    checkpoint = torch.load(Path(path), map_location="cpu", weights_only=False)
    state = checkpoint.get("ema", checkpoint.get("model", checkpoint))
    if not isinstance(state, dict):
        raise ValueError("Checkpoint does not contain a model or EMA state dictionary")
    model = ConvNeXtDamageClassifier(pretrained=False)
    model.load_state_dict(state, strict=True)
    return model.to(device).eval()

