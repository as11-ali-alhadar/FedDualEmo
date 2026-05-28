# src/losses/__init__.py
"""Loss functions."""
from src.losses.joint import JointLoss
from src.losses.proxy_nca import ProxyNCALoss
from src.losses.triplet import HardTripletLoss

__all__ = ["JointLoss", "ProxyNCALoss", "HardTripletLoss"]
