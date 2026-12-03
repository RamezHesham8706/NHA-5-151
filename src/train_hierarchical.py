"""Train the hierarchical EuroSAT-MS models (Main + Agriculture + Water).

Run from the project root:
    python -u -m src.train_hierarchical --data-dir data/raw/EuroSAT_MS
"""

import argparse
import csv
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.optim import AdamW

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.hierarchical_config import (
    DEFAULT_HIERARCHICAL_CONFIG_PATH,
    build_hierarchical_config,
    save_hierarchical_config,
)
from src.hierarchical_dataset import get_hierarchical_loaders
from src.model import SmallCNN
from src.train import get_device, run_epoch, save_json, set_seed

ALL_STAGES = ("main", "agriculture", "water")


def _compute_class_weights(train_loader, num_classes, device):
    counts = torch.zeros(num_classes, dtype=torch.float32)
    samples = train_loader.dataset.samples
    for sample_index in train_loader.dataset.indices:
        _, label, _ = samples[int(sample_index)]
        counts[label] += 1.0
    if torch.any(counts <= 0):
        raise ValueError(
            "Every class in the training split must have at least one sample."
        )
    weights = counts.sum() / (num_classes * counts)
    return weights.to(device)


def _log_stage_to_mlflow(stage, args, summary, history, device, artifact_paths):
    try:
        from src.tracking import log_experiment

        last = history[-1]
        log_experiment(
            params={
                "pipeline": "multispectral_hierarchical",
                "hierarchy_stage": stage,
                "model": summary["model"],
                "data_dir": summary["dataset"],
                "num_channels": args.num_channels,
                "epochs": args.epochs,
                "batch_size": args.batch_size,
                "learning_rate": args.learning_rate,
                "weight_decay": args.weight_decay,
                "patience": args.patience,
                "min_delta": args.min_delta,
                "class_weighted": args.class_weighted,
                "optimizer": "AdamW",
                "loss_function": "CrossEntropyLoss",
                "seed": args.seed,
                "num_classes": summary["num_classes"],
                "device": str(device),
            },
            metrics={
                "train_loss": last["train_loss"],
                "train_accuracy": last["train_accuracy"],
                "validation_loss": summary["best_validation_loss"],
                "validation_accuracy": summary["best_validation_accuracy"],
                "test_loss": summary["test_loss"],
                "test_accuracy": summary["test_accuracy"],
                "best_epoch": summary["best_epoch"],
                "epochs_completed": summary["epochs_completed"],
            },
            artifact_paths=artifact_paths,
            history=history,
            run_name=f"hierarchical-{stage}",
        )
        print(f"[{stage}] MLflow run logged", flush=True)
    except Exception as error:  # noqa: BLE001 - never discard finished training
        print(
            f"WARNING: MLflow logging failed for stage {stage!r} ({error!r}). "
            "Training artifacts were still saved.",
            flush=True,
        )


def train_stage(stage, data_dir, output_dir, args, device):
    """Train and save one hierarchical stage ('main', 'agriculture', or 'water')."""
    set_seed(args.seed)
    stage_dir = output_dir / stage
    stage_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n=== Training stage: {stage} ===", flush=True)
    train_loader, val_loader, test_loader, classes = get_hierarchical_loaders(
        stage=stage,
        data_dir=data_dir,
        batch_size=args.batch_size,
        seed=args.seed,
        num_workers=args.num_workers,
        num_channels=args.num_channels,
        splits_path=args.splits_path,
    )

    save_json(
        stage_dir / "classes.json",
        {str(index): name for index, name in enumerate(classes)},
    )

    model = SmallCNN(
        num_classes=len(classes),
        in_channels=args.num_channels,
    ).to(device)

    weight = (
        _compute_class_weights(train_loader, len(classes), device)
        if args.class_weighted
        else None
    )
    criterion = nn.CrossEntropyLoss(weight=weight)
    optimizer = AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )

    checkpoint_path = stage_dir / "best_model.pth"
    history_path = stage_dir / "metrics.csv"
    summary_path = stage_dir / "metrics.json"

    history = []
    best_val_loss = float("inf")
    best_epoch = 0
    epochs_without_improvement = 0
    start_time = time.time()

    print(
        f"[{stage}] classes={classes} | train={len(train_loader.dataset)} "
        f"| val={len(val_loader.dataset)} | test={len(test_loader.dataset)}",
        flush=True,
    )

    for epoch in range(1, args.epochs + 1):
        epoch_start = time.time()
        train_metrics = run_epoch(
            model=model,
            loader=train_loader,
            criterion=criterion,
            device=device,
            optimizer=optimizer,
            phase=f"[{stage}] Training",
        )
        val_metrics = run_epoch(
            model=model,
            loader=val_loader,
            criterion=criterion,
            device=device,
            optimizer=None,
            phase=f"[{stage}] Validation",
        )

        row = {
            "epoch": epoch,
            "train_loss": train_metrics["loss"],
            "train_accuracy": train_metrics["accuracy"],
            "val_loss": val_metrics["loss"],
            "val_accuracy": val_metrics["accuracy"],
            "epoch_seconds": time.time() - epoch_start,
        }
        history.append(row)

        print(
            f"[{stage}] Epoch {epoch:02d}/{args.epochs} | "
            f"train loss: {row['train_loss']:.4f} | "
            f"train acc: {row['train_accuracy']:.4f} | "
            f"val loss: {row['val_loss']:.4f} | "
            f"val acc: {row['val_accuracy']:.4f} | "
            f"{row['epoch_seconds']:.1f}s",
            flush=True,
        )

        if val_metrics["loss"] < best_val_loss - args.min_delta:
            best_val_loss = val_metrics["loss"]
            best_epoch = epoch
            epochs_without_improvement = 0
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "best_val_loss": best_val_loss,
                    "val_accuracy": val_metrics["accuracy"],
                    "classes": classes,
                    "num_channels": args.num_channels,
                    "seed": args.seed,
                    "model_name": "SmallCNN",
                    "hierarchy_stage": stage,
                },
                checkpoint_path,
            )
        else:
            epochs_without_improvement += 1

        with history_path.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=list(history[0].keys()))
            writer.writeheader()
            writer.writerows(history)

        if epochs_without_improvement >= args.patience:
            print(
                f"[{stage}] Early stopping after {args.patience} epochs "
                "without validation loss improvement.",
                flush=True,
            )
            break

    if not checkpoint_path.exists():
        raise RuntimeError(
            f"Training for stage {stage!r} ended without saving a checkpoint."
        )

    try:
        checkpoint = torch.load(
            checkpoint_path, map_location=device, weights_only=False
        )
    except TypeError:
        checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])

    test_metrics = run_epoch(
        model=model,
        loader=test_loader,
        criterion=criterion,
        device=device,
        optimizer=None,
        phase=f"[{stage}] Test",
    )

    summary = {
        "hierarchy_stage": stage,
        "model": "SmallCNN",
        "dataset": str(data_dir),
        "num_channels": args.num_channels,
        "num_classes": len(classes),
        "classes": classes,
        "seed": args.seed,
        "device": str(device),
        "best_epoch": best_epoch,
        "best_validation_loss": best_val_loss,
        "best_validation_accuracy": checkpoint["val_accuracy"],
        "test_loss": test_metrics["loss"],
        "test_accuracy": test_metrics["accuracy"],
        "epochs_completed": len(history),
        "training_seconds": round(time.time() - start_time, 2),
        "hyperparameters": {
            "batch_size": args.batch_size,
            "learning_rate": args.learning_rate,
            "weight_decay": args.weight_decay,
            "patience": args.patience,
            "min_delta": args.min_delta,
            "class_weighted": args.class_weighted,
        },
        "artifacts": {
            "checkpoint": str(checkpoint_path),
            "classes": str(stage_dir / "classes.json"),
            "history": str(history_path),
        },
    }
    save_json(summary_path, summary)

    if not args.no_tracking:
        _log_stage_to_mlflow(
            stage,
            args,
            summary,
            history,
            device,
            artifact_paths=[
                checkpoint_path,
                summary_path,
                history_path,
                stage_dir / "classes.json",
            ],
        )
    return summary


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=(
            "Train hierarchical EuroSAT-MS models (Main + Agriculture + Water)."
        )
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=PROJECT_ROOT / "data" / "raw" / "EuroSAT_MS",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "hierarchical",
    )
    parser.add_argument(
        "--splits-path",
        type=Path,
        default=PROJECT_ROOT / "data" / "processed" / "splits.csv",
    )
    parser.add_argument(
        "--config-path",
        type=Path,
        default=DEFAULT_HIERARCHICAL_CONFIG_PATH,
    )
    parser.add_argument(
        "--stages",
        nargs="+",
        choices=ALL_STAGES,
        default=list(ALL_STAGES),
    )
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--min-delta", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--num-channels", type=int, default=13)
    parser.add_argument("--class-weighted", action="store_true")
    parser.add_argument("--no-tracking", action="store_true")
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
    )
    args = parser.parse_args(argv)
    if args.epochs < 1:
        parser.error("--epochs must be at least 1.")
    if args.patience < 1:
        parser.error("--patience must be at least 1.")
    if args.batch_size < 1:
        parser.error("--batch-size must be at least 1.")
    if args.num_channels < 1:
        parser.error("--num-channels must be at least 1.")
    if len(args.stages) != len(set(args.stages)):
        parser.error("--stages cannot contain duplicates.")
    return args


def main(argv=None):
    args = parse_args(argv)
    device = get_device(args.device)

    data_dir = (
        args.data_dir
        if args.data_dir.is_absolute()
        else PROJECT_ROOT / args.data_dir
    )
    if not data_dir.exists():
        raise FileNotFoundError(
            f"Dataset directory was not found: {data_dir}\n"
            "Pass the correct folder using --data-dir."
        )

    output_dir = (
        args.output_dir
        if args.output_dir.is_absolute()
        else PROJECT_ROOT / args.output_dir
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    splits_path = (
        args.splits_path
        if args.splits_path.is_absolute()
        else PROJECT_ROOT / args.splits_path
    )
    args.splits_path = splits_path

    summaries = {}
    for stage in args.stages:
        summaries[stage] = train_stage(stage, data_dir, output_dir, args, device)

    config = build_hierarchical_config(
        output_dir=output_dir,
        splits_path=splits_path,
        num_channels=args.num_channels,
        seed=args.seed,
    )
    save_hierarchical_config(config, output_dir / "hierarchical_config.json")
    if args.config_path is not None:
        config_path = (
            args.config_path
            if args.config_path.is_absolute()
            else PROJECT_ROOT / args.config_path
        )
        save_hierarchical_config(config, config_path)

    save_json(output_dir / "training_summary.json", summaries)
    print("\nHierarchical training complete.", flush=True)
    for stage, summary in summaries.items():
        print(
            f"  {stage:<12} best_epoch={summary['best_epoch']} "
            f"val_acc={summary['best_validation_accuracy']:.4f} "
            f"test_acc={summary['test_accuracy']:.4f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
