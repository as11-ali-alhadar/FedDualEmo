# src/distillation/distill.py
"""Knowledge distillation from federated teacher to student."""
from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from src.distillation.kd_loss import DualKDLoss
from src.models.feddualemo import FedDualEmoStudent, FedDualEmoTeacher
from src.utils.logging import logger


def distill_teacher_to_student(
    teacher: FedDualEmoTeacher,
    student: FedDualEmoStudent,
    train_dataset: Dataset,
    val_dataset: Dataset | None,
    epochs: int,
    batch_size: int,
    lr: float,
    temperature: float,
    alpha: float,
    beta: float,
    device: torch.device,
    checkpoint_dir: str | Path,
) -> FedDualEmoStudent:
    """Run distillation and return trained student.

    Args:
        teacher: federated teacher model (frozen).
        student: student model to train.
        train_dataset: training data.
        val_dataset: optional validation data.
        epochs: distillation epochs.
        batch_size: batch size.
        lr: AdamW learning rate.
        temperature: KD temperature.
        alpha: hard loss weight.
        beta: embedding loss weight.
        device: torch device.
        checkpoint_dir: where to save checkpoints.

    Returns:
        Trained student model.
    """
    teacher.to(device)
    student.to(device)
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad = False

    loss_fn = DualKDLoss(temperature=temperature, alpha=alpha, beta=beta)
    optimizer = torch.optim.AdamW(student.parameters(), lr=lr, weight_decay=5e-5)
    loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=2, pin_memory=True)

    checkpoint_dir = Path(checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    for epoch in range(epochs):
        student.train()
        epoch_loss = 0.0
        for images, labels in tqdm(loader, desc=f"Distill epoch {epoch+1}/{epochs}"):
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            with torch.no_grad():
                t_logits, t_emb = teacher(images)
            s_logits, s_emb = student(images)

            loss_dict = loss_fn(s_logits, s_emb, t_logits, t_emb, labels)
            loss = loss_dict["loss"]

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()

        logger.info(f"Distill epoch {epoch+1} | loss={epoch_loss / len(loader):.4f}")

    torch.save(student.state_dict(), checkpoint_dir / "student_distilled.pt")
    logger.info(f"Student saved to {checkpoint_dir / 'student_distilled.pt'}")
    return student
