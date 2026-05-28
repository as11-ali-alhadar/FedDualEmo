# src/models/backbones.py
"""Backbone wrappers via timm."""
from __future__ import annotations

import torch.nn as nn
import timm


def get_convnext_b(pretrained: bool = True, drop_path_rate: float = 0.2) -> nn.Module:
    """Return ConvNeXt-B with classifier head removed.

    Args:
        pretrained: use ImageNet-1k pretrained weights.
        drop_path_rate: stochastic depth rate.

    Returns:
        Feature extractor ending in a global-pooled vector.
    """
    return timm.create_model(
        "convnext_base",
        pretrained=pretrained,
        num_classes=0,
        drop_path_rate=drop_path_rate,
    )


def get_mobilenetv3_large(pretrained: bool = True) -> nn.Module:
    """Return MobileNetV3-Large with classifier head removed.

    Args:
        pretrained: use ImageNet-1k pretrained weights.

    Returns:
        Feature extractor ending in a global-pooled vector.
    """
    return timm.create_model(
        "mobilenetv3_large_100",
        pretrained=pretrained,
        num_classes=0,
    )
