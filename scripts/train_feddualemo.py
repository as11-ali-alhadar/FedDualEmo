# scripts/train_feddualemo.py
"""Main training entry point for FedDualEmo."""
from __future__ import annotations

import argparse
from pathlib import Path

import torch
import torchvision.transforms as T
from omegaconf import OmegaConf
from torch.utils.data import DataLoader, Subset

from src.datasets.federated_partition import dirichlet_partition
from src.datasets.fi import FIDataset
from src.distillation.distill import distill_teacher_to_student
from src.distillation.quantize import quantize_student
from src.evaluation.classification import evaluate_classification
from src.evaluation.retrieval import compute_map, compute_ndcg_at_k, compute_precision_at_k
from src.federated.client import FederatedClient
from src.federated.dp_mechanism import compute_epsilon
from src.federated.feddualemo_server import FedDualEmoServer
from src.losses.joint import JointLoss
from src.models.feddualemo import FedDualEmoStudent, FedDualEmoTeacher
from src.utils.logging import setup_logger
from src.utils.seeds import set_seed


def get_transforms() -> T.Compose:
    return T.Compose([
        T.Resize(256),
        T.CenterCrop(224),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])


def evaluate_model(model: torch.nn.Module, loader: DataLoader, device: torch.device, num_classes: int):
    model.eval()
    all_logits = []
    all_embeddings = []
    all_labels = []

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            logits, embeddings = model(images)
            all_logits.append(logits.cpu())
            all_embeddings.append(embeddings.cpu())
            all_labels.append(labels)

    logits = torch.cat(all_logits)
    embeddings = torch.cat(all_embeddings)
    labels = torch.cat(all_labels)

    cls_metrics = evaluate_classification(logits, labels, num_classes)
    map_val = compute_map(embeddings, embeddings, labels, labels)
    prec = compute_precision_at_k(embeddings, embeddings, labels, labels)
    ndcg = compute_ndcg_at_k(embeddings, embeddings, labels, labels)

    return {
        **cls_metrics,
        "mAP": map_val,
        "P@1": prec[1],
        "P@5": prec[5],
        "P@10": prec[10],
        "nDCG@1": ndcg[1],
        "nDCG@5": ndcg[5],
        "nDCG@10": ndcg[10],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/feddualemo.yaml")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--gpus", type=str, default="0")
    args = parser.parse_args()

    cfg = OmegaConf.load(args.config)
    set_seed(args.seed)

    log_dir = Path(cfg.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    setup_logger(log_dir / f"seed_{args.seed}.log", level=cfg.logging.level)

    device = torch.device(f"cuda:{args.gpus}" if torch.cuda.is_available() else "cpu")

    # Load dataset
    full_dataset = FIDataset(cfg.data.data_dir, transform=get_transforms())
    labels = torch.tensor([lbl for _, lbl in full_dataset]).numpy()

    # Train / val / test split 80/5/15
    num_total = len(full_dataset)
    indices = torch.randperm(num_total, generator=torch.Generator().manual_seed(args.seed)).tolist()
    train_end = int(0.80 * num_total)
    val_end = int(0.85 * num_total)
    train_indices = indices[:train_end]
    val_indices = indices[train_end:val_end]
    test_indices = indices[val_end:]

    train_labels = labels[train_indices]
    client_partitions = dirichlet_partition(
        train_labels, cfg.training.num_clients, alpha=cfg.training.dirichlet_alpha, seed=args.seed
    )
    client_datasets = [Subset(full_dataset, [train_indices[i] for i in part]) for part in client_partitions]
    val_dataset = Subset(full_dataset, val_indices)
    test_dataset = Subset(full_dataset, test_indices)

    val_loader = DataLoader(val_dataset, batch_size=cfg.training.batch_size, shuffle=False, num_workers=cfg.data.num_workers)
    test_loader = DataLoader(test_dataset, batch_size=cfg.training.batch_size, shuffle=False, num_workers=cfg.data.num_workers)

    # Initialise teacher
    teacher = FedDualEmoTeacher(
        num_classes=cfg.model.teacher.num_classes,
        embedding_dim=cfg.model.teacher.embedding_dim,
        cbam_reduction=cfg.model.teacher.cbam_reduction,
        drop_path_rate=cfg.model.teacher.drop_path_rate,
    )

    # Server
    server = FedDualEmoServer(
        teacher,
        num_clients=cfg.training.num_clients,
        clip_bound=cfg.dp.clip_bound,
        noise_multiplier=cfg.dp.noise_multiplier,
    )

    loss_fn = JointLoss(
        num_classes=cfg.model.teacher.num_classes,
        embedding_dim=cfg.model.teacher.embedding_dim,
        lambda_cls=cfg.loss.lambda_cls,
        lambda_prox=cfg.loss.lambda_prox,
        lambda_trip=cfg.loss.lambda_trip,
        proxy_temperature=cfg.loss.proxy_temperature,
        triplet_margin=cfg.loss.triplet_margin,
    )

    clients = [FederatedClient(cid, device) for cid in range(cfg.training.num_clients)]

    checkpoint_dir = Path(cfg.checkpoint_dir) / f"seed_{args.seed}"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    best_acc = 0.0

    for round_idx in range(1, cfg.training.num_rounds + 1):
        global_state = server.get_global_state()
        client_updates = []

        for client_id, client in enumerate(clients):
            delta, n_samples = client.local_train(
                global_state=global_state,
                model=teacher,
                dataset=client_datasets[client_id],
                num_epochs=cfg.training.local_epochs,
                batch_size=cfg.training.batch_size,
                lr=cfg.training.lr,
                weight_decay=cfg.training.weight_decay,
                loss_fn=loss_fn,
            )
            client_updates.append((delta, n_samples))

        server.run_round(client_updates)

        if round_idx % 5 == 0 or round_idx == cfg.training.num_rounds:
            teacher.load_state_dict(server.get_global_state())
            metrics = evaluate_model(teacher, val_loader, device, cfg.model.teacher.num_classes)
            print(
                f"Round {round_idx:03d} | Acc: {metrics['accuracy']:.2f}% | "
                f"F1: {metrics['f1']:.2f}% | mAP: {metrics['mAP']:.4f}"
            )
            if metrics["accuracy"] > best_acc:
                best_acc = metrics["accuracy"]
                torch.save(teacher.state_dict(), checkpoint_dir / "best_teacher.pt")

        if round_idx % 10 == 0:
            torch.save(teacher.state_dict(), checkpoint_dir / f"round_{round_idx}.pt")

    # Final evaluation on test set
    teacher.load_state_dict(server.get_global_state())
    test_metrics = evaluate_model(teacher, test_loader, device, cfg.model.teacher.num_classes)

    sample_rate = 1.0  # all clients participate
    epsilon = compute_epsilon(
        num_rounds=cfg.training.num_rounds,
        noise_multiplier=cfg.dp.noise_multiplier,
        sample_rate=sample_rate,
        delta=cfg.dp.delta,
    )

    print(f"\nFedDualEmo final results (seed={args.seed}, epsilon={epsilon:.3f}):")
    print(f"  Accuracy:  {test_metrics['accuracy']:.1f}%")
    print(f"  Precision: {test_metrics['precision']:.1f}%")
    print(f"  Recall:    {test_metrics['recall']:.1f}%")
    print(f"  F1:        {test_metrics['f1']:.1f}%")
    print(f"  mAP:       {test_metrics['mAP']:.4f}")
    print(f"Privacy guarantee: (epsilon={epsilon:.3f}, delta={cfg.dp.delta})-DP")

    # Distillation
    student = FedDualEmoStudent(
        num_classes=cfg.model.student.num_classes,
        embedding_dim=cfg.model.student.embedding_dim,
    )
    distill_teacher_to_student(
        teacher=teacher,
        student=student,
        train_dataset=Subset(full_dataset, train_indices),
        val_dataset=val_dataset,
        epochs=cfg.distillation.epochs,
        batch_size=cfg.distillation.batch_size,
        lr=cfg.distillation.lr,
        temperature=cfg.distillation.temperature,
        alpha=cfg.distillation.alpha,
        beta=cfg.distillation.beta,
        device=device,
        checkpoint_dir=checkpoint_dir,
    )

    # INT8 quantisation
    example_input = torch.randn(1, 3, 224, 224).to(device)
    quantize_student(student, example_input.cpu(), checkpoint_dir / "student_int8.pt")


if __name__ == "__main__":
    main()
