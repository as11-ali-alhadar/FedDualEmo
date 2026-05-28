# src/models/__init__.py
"""Model components."""
from src.models.backbones import get_convnext_b, get_mobilenetv3_large
from src.models.cbam import CBAM
from src.models.dual_head import DualHead
from src.models.feddualemo import FedDualEmoStudent, FedDualEmoTeacher
from src.models.proxies import EmotionProxies

__all__ = [
    "get_convnext_b",
    "get_mobilenetv3_large",
    "CBAM",
    "DualHead",
    "FedDualEmoStudent",
    "FedDualEmoTeacher",
    "EmotionProxies",
]
