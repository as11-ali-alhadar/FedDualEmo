# src/distillation/quantize.py
"""PyTorch INT8 post-training static quantisation for edge deployment."""
from __future__ import annotations

from pathlib import Path

import torch
import torch.quantization

from src.models.feddualemo import FedDualEmoStudent


def quantize_student(
    model: FedDualEmoStudent,
    example_input: torch.Tensor,
    save_path: str | Path,
) -> torch.jit.ScriptModule:
    """Quantise student model to INT8 using static quantisation.

    Args:
        model: trained student model.
        example_input: representative input tensor for tracing.
        save_path: where to save the quantised model.

    Returns:
        Quantised TorchScript model.
    """
    model.cpu()
    model.eval()

    # Fuse common patterns if possible
    model.qconfig = torch.quantization.get_default_qconfig("fbgemm")
    torch.quantization.prepare(model, inplace=True)
    model(example_input)
    torch.quantization.convert(model, inplace=True)

    traced = torch.jit.trace(model, example_input)
    traced = torch.jit.script(traced)

    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    traced.save(str(save_path))
    return traced
