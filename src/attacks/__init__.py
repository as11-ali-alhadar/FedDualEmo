# src/attacks/__init__.py
"""Privacy attack implementations."""
from src.attacks.gradient_inversion import gradient_inversion_attack
from src.attacks.membership_inference import run_mia

__all__ = ["gradient_inversion_attack", "run_mia"]
