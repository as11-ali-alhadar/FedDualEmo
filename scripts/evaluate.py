# scripts/evaluate.py
"""Comprehensive evaluation script for all metrics."""
from __future__ import annotations

import argparse
from pathlib import Path

import torch
import torchvision.transforms as T
from omegaconf import OmegaConf
from torch.utils.data import DataLoader, Subset

from src.datasets.fi import FIDataset
from src.evaluation.classification import evaluate_classification
from src.evaluation.retrieval import compute_map, compute_ndcg_at_k, compute_precision_at_k
from src.models.feddualemo import FedDualEmoTeacher
from src.utils.logging import setup_logger
from src.utils.seeds import set_seed


def get_transforms() -> T.Compose:
    return T.Compose([
        T.Resize(256),
        T.CenterCrop(224),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/feddualemo.yaml")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--gpus", type=str, default="0")
    args = parser.parse_args()

    cfg = OmegaConf.load(args.config)
    set_seed(args.seed)
    setup_logger(level=cfg.logging.level)

    device = torch.device(f"cuda:{args.gpus}" if torch.cuda.is_available() else "cpu")
    dataset = FIDataset(cfg.data.data_dir, transform=get_transforms())
    num_total = len(dataset)
    indices = torch.randperm(num_total, generator=torch.Generator().manual_seed(args.seed)).tolist()
    test_indices = indices[int(0.85 * num_total):]
    test_dataset = Subset(dataset, test_indices)
    test_loader = DataLoader(test_dataset, batch_size=cfg.training.batch_size, shuffle=False, num_workers=cfg.data.num_workers)

    model = FedDualEmoTeacher(num_classes=cfg.model.teacher.num_classes, embedding_dim=cfg.model.teacher.embedding_dim)
    model.load_state_dict(torch.load(args.checkpoint, map_location=device))
    model.to(device)
    model.eval()

    all_logits, all_embeddings, all_labels = [], [], []
    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            logits, embeddings = model(images)
            all_logits.append(logits.cpu())
            all_embeddings.append(embeddings.cpu())
            all_labels.append(labels)

    logits = torch.cat(all_logits)
    embeddings = torch.cat(all_embeddings)
    labels = torch.cat(all_labels)

    cls_metrics = evaluate_classification(logits, labels, cfg.model.teacher.num_classes)
    map_val = compute_map(embeddings, embeddings, labels, labels)
    prec = compute_precision_at_k(embeddings, embeddings, labels, labels)
    ndcg = compute_ndcg_at_k(embeddings, embeddings, labels, labels)

    print("Evaluation Results:")
    print(f"  Accuracy:  {cls_metrics['accuracy']:.2f}%")
    print(f"  Precision: {cls_metrics['precision']:.2f}%")
    print(f"  Recall:    {cls_metrics['recall']:.2f}%")
    print(f"  F1:        {cls_metrics['f1']:.2f}%")
    print(f"  mAP:       {map_val:.4f}")
    print(f"  P@1:       {prec[1]:.4f}")
    print(f"  P@5:       {prec[5]:.4f}")
    print(f"  P@10:      {prec[10]:.4f}")
    print(f"  nDCG@1:    {ndcg[1]:.4f}")
    print(f"  nDCG@5:    {ndcg[5]:.4f}")
    print(f"  nDCG@10:   {ndcg[10]:.4f}")


if __name__ == "__main__":
    main()
