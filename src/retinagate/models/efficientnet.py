"""Shared EfficientNet-B0 model factory for training and ONNX export."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0

DR_CLASS_ORDER: tuple[int, ...] = (0, 1, 2, 3, 4)
DR_CLASS_NAMES: tuple[str, ...] = (
    "No apparent DR (0)",
    "Mild NPDR (1)",
    "Moderate NPDR (2)",
    "Severe NPDR (3)",
    "Proliferative DR (4)",
)

IMAGENET_MEAN: tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: tuple[float, float, float] = (0.229, 0.224, 0.225)


@dataclass(frozen=True)
class ModelSpec:
    """Explicit specification for the shared EfficientNet-B0 DR classification architecture."""

    architecture: str = "torchvision.models.efficientnet_b0"
    num_classes: int = 5
    class_order: tuple[int, ...] = DR_CLASS_ORDER
    input_shape: tuple[int, int, int, int] = (1, 3, 512, 512)
    input_dtype: str = "float32"
    input_layout: str = "NCHW"
    channel_order: str = "RGB"
    imagenet_mean: tuple[float, float, float] = IMAGENET_MEAN
    imagenet_std: tuple[float, float, float] = IMAGENET_STD
    output_interpretation: str = (
        "5 raw logits corresponding to ICDR DR grades [0, 1, 2, 3, 4]; "
        "apply softmax for class probabilities and sum probs[2:] for referable DR (grade >= 2)."
    )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


MODEL_SPEC = ModelSpec()


def build_efficientnet_b0(num_classes: int = 5, pretrained: bool = False) -> nn.Module:
    """Build the shared EfficientNet-B0 model for both PyTorch training and ONNX export.

    Args:
        num_classes: Number of output logits (default 5 for DR grades [0, 1, 2, 3, 4]).
        pretrained: If True, loads torchvision EfficientNet_B0_Weights.IMAGENET1K_V1
            (BSD-3-Clause torchvision model definition, ImageNet-1K weights). If False,
            initializes weights randomly with no network downloads.
    """
    if num_classes <= 0:
        raise ValueError(f"num_classes must be positive, got {num_classes}")

    weights = EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
    model = efficientnet_b0(weights=weights)

    in_features = model.classifier[1].in_features
    dropout_p = getattr(model.classifier[0], "p", 0.2)
    model.classifier = nn.Sequential(
        nn.Dropout(p=dropout_p, inplace=True),
        nn.Linear(in_features, num_classes),
    )
    return model


class EfficientNetB0WithCAM(nn.Module):
    """Wrap EfficientNet-B0 to emit exact logits and spatial CAM maps [B, C, H, W]."""

    def __init__(self, base_model: nn.Module) -> None:
        super().__init__()
        self.base = base_model

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        spatial = self.base.features(x)
        pooled = torch.flatten(self.base.avgpool(spatial), 1)
        logits = self.base.classifier(pooled)
        linear = self.base.classifier[1]
        num_classes, in_features = linear.weight.shape
        cam_weight = linear.weight.view(num_classes, in_features, 1, 1)
        cam_maps = F.conv2d(spatial, cam_weight, bias=None)
        return logits, cam_maps
