# src/models/feddualemo.py
"""Top-level FedDualEmo teacher and student models."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.backbones import get_convnext_b, get_mobilenetv3_large
from src.models.cbam import CBAM
from src.models.dual_head import DualHead
from src.models.proxies import EmotionProxies


class FedDualEmoTeacher(nn.Module):
    """ConvNeXt-B + CBAM + dual head with emotion proxies.

    Args:
        num_classes: number of emotion classes.
        embedding_dim: dimension of joint embedding.
        cbam_reduction: CBAM MLP reduction ratio.
        drop_path_rate: ConvNeXt stochastic depth rate.
    """

    def __init__(
        self,
        num_classes: int = 8,
        embedding_dim: int = 256,
        cbam_reduction: int = 16,
        drop_path_rate: float = 0.2,
    ):
        super().__init__()
        self.backbone = get_convnext_b(pretrained=True, drop_path_rate=drop_path_rate)
        backbone_dim = self.backbone.num_features

        self.cbam = CBAM(backbone_dim, reduction=cbam_reduction)
        self.dual_head = DualHead(backbone_dim, num_classes, embedding_dim)
        self.proxies = EmotionProxies(num_classes, embedding_dim, init="orthogonal")

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (logits, embeddings).

        Args:
            x: images of shape (B, 3, H, W).

        Returns:
            logits of shape (B, num_classes).
            embeddings of shape (B, embedding_dim), L2-normalised.
        """
        features = self.backbone.forward_features(x)
        features = self.cbam(features)
        features = self.backbone.forward_head(features, pre_logits=True)
        logits, embedding = self.dual_head(features)
        return logits, embedding


class FedDualEmoStudent(nn.Module):
    """MobileNetV3-Large + dual head (no CBAM for edge efficiency).

    Args:
        num_classes: number of emotion classes.
        embedding_dim: dimension of joint embedding.
    """

    def __init__(self, num_classes: int = 8, embedding_dim: int = 256):
        super().__init__()
        self.backbone = get_mobilenetv3_large(pretrained=True)
        backbone_dim = self.backbone.num_features
        self.dual_head = DualHead(backbone_dim, num_classes, embedding_dim)
        self.proxies = EmotionProxies(num_classes, embedding_dim, init="orthogonal")

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (logits, embeddings).

        Args:
            x: images of shape (B, 3, H, W).

        Returns:
            logits of shape (B, num_classes).
            embeddings of shape (B, embedding_dim), L2-normalised.
        """
        features = self.backbone(x)
        logits, embedding = self.dual_head(features)
        return logits, embedding
