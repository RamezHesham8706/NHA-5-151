"""Evaluate hierarchical EuroSAT-MS models and compare against the baseline.

Run from the project root:
    python -u -m src.evaluate_hierarchical --data-dir data/raw/EuroSAT_MS
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    classification_report,
    confusion_matrix,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluate import validate_checkpoint
from src.hierarchical_config import (
    AGRICULTURE_CLASSES,
    DEFAULT_HIERARCHICAL_CONFIG_PATH,
    FINE_CLASSES,
    FINE_TO_MAIN,
    MAIN_CLASSES,
    WATER_CLASSES,
    load_hierarchical_config,
    resolve_config_path,
)
from src.hierarchical_dataset import get_hierarchical_loaders
from src.model import SmallCNN


def _load_stage_model(checkpoint_path, classes, num_channels, device):
    path = Path(checkpoint_path)
    if not path.is_file():
        raise FileNotFoundError(f"Model checkpoint not found: {path}")

    model = SmallCNN(
        num_classes=len(classes),
        in_channels=num_channels,
    ).to(device)

    try:
        checkpoint = torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        checkpoint = torch.load(path, map_location=device)

    validate_checkpoint(
        checkpoint,
        model,
        num_channels=num_channels,
        model_name="SmallCNN",
        classes=classes,
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, checkpoint


def _write_classification_report_csv(path, report, classes):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.writer(file)
        writer.writerow(["class", "precision", "recall", "f1-score", "support"])
        for class_name in classes:
            row = report[class_name]
            writer.writerow(
                [
                    class_name,
                    row["precision"],
                    row["recall"],
                    row["f1-score"],
                    row["support"],
                ]
            )
        for average_name in ("macro avg", "weighted avg"):
            row = report[average_name]
            writer.writerow(
                [
                    average_name,
                    row["precision"],
                    row["recall"],
                    row["f1-score"],
                    row["support"],
                ]
            )


def _save_confusion_outputs(output_dir, matrix, classes, title):
    output_dir.mkdir(parents=True, exist_ok=True)
    np.savetxt(
        output_dir / "confusion_matrix.csv",
        matrix,
        delimiter=",",
        fmt="%d",
    )

    fig_size = (12, 10) if len(classes) >= 7 else (7, 6)
    fig, ax = plt.subplots(figsize=fig_size)
    display = ConfusionMatrixDisplay(
        confusion_matrix=matrix,
        display_labels=classes,
    )
    display.plot(
        ax=ax,
        xticks_rotation=45 if len(classes) > 3 else 0,
        cmap="Blues",
        colorbar=True,
        values_format="d",
    )
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(
        output_dir / "confusion_matrix.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(fig)


def compute_metrics_bundle(
    y_true,
    y_pred,
    classes,
    output_dir,
    title,
    extra_summary=None,
):
    """Compute classification report, confusion matrix, and summary JSON."""
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)
    if y_true.size == 0 or y_true.shape != y_pred.shape:
        raise ValueError("y_true and y_pred must be non-empty and identically shaped.")

    accuracy = float(np.mean(y_true == y_pred))
    report = classification_report(
        y_true,
        y_pred,
        labels=list(range(len(classes))),
        target_names=classes,
        output_dict=True,
        zero_division=0,
    )
    matrix = confusion_matrix(
        y_true,
        y_pred,
        labels=list(range(len(classes))),
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    _write_classification_report_csv(
        output_dir / "classification_report.csv", report, classes
    )
    _save_confusion_outputs(output_dir, matrix, classes, title)

    summary = {
        "num_classes": len(classes),
        "classes": list(classes),
        "test_samples": int(y_true.size),
        "test_accuracy": accuracy,
        "test_accuracy_percent": accuracy * 100.0,
        "macro_precision": float(report["macro avg"]["precision"]),
        "macro_recall": float(report["macro avg"]["recall"]),
        "macro_f1": float(report["macro avg"]["f1-score"]),
        "weighted_precision": float(report["weighted avg"]["precision"]),
        "weighted_recall": float(report["weighted avg"]["recall"]),
        "weighted_f1": float(report["weighted avg"]["f1-score"]),
    }
    if extra_summary:
        summary.update(extra_summary)

    with (output_dir / "evaluation_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    return summary, report, matrix


def evaluate_single_model(
    model,
    loader,
    classes,
    device,
    output_dir,
    title,
    extra_summary=None,
):
    """Evaluate one classifier checkpoint on its test loader."""
    criterion = torch.nn.CrossEntropyLoss()
    y_true = []
    y_pred = []
    total_loss = 0.0
    total_samples = 0

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device, dtype=torch.long)
            logits = model(images)
            loss = criterion(logits, labels)
            preds = logits.argmax(dim=1)
            batch_size = labels.size(0)
            total_loss += loss.item() * batch_size
            total_samples += batch_size
            y_true.extend(labels.cpu().tolist())
            y_pred.extend(preds.cpu().tolist())

    if total_samples == 0:
        raise RuntimeError(f"No samples found while evaluating {title}.")

    summary_extra = {"test_loss": float(total_loss / total_samples)}
    if extra_summary:
        summary_extra.update(extra_summary)

    return compute_metrics_bundle(
        y_true=y_true,
        y_pred=y_pred,
        classes=classes,
        output_dir=output_dir,
        title=title,
        extra_summary=summary_extra,
    )


def evaluate_integrated_hierarchy(
    main_model,
    agri_model,
    water_model,
    fine_test_loader,
    device,
    output_dir,
):
    """Run Level 3 end-to-end hierarchical prediction on the 10-class test split."""
    fine_classes = list(FINE_CLASSES)
    main_classes = list(MAIN_CLASSES)
    agri_classes = list(AGRICULTURE_CLASSES)
    water_classes = list(WATER_CLASSES)

    fine_to_idx = {name: idx for idx, name in enumerate(fine_classes)}
    agri_idx = main_classes.index("Agriculture")
    water_idx = main_classes.index("Water")

    y_true = []
    y_pred = []
    main_true = []
    main_pred = []
    routed_to_agri = 0
    routed_to_water = 0
    routed_direct = 0
    level1_errors = 0
    level2_agri_errors = 0
    level2_water_errors = 0

    with torch.no_grad():
        for images, labels in fine_test_loader:
            images = images.to(device)
            labels_list = labels.cpu().tolist()
            main_logits = main_model(images)
            batch_main_preds = main_logits.argmax(dim=1).cpu().tolist()

            # Prepare index masks for Level 2 sub-models
            agri_positions = [
                i for i, pred in enumerate(batch_main_preds) if pred == agri_idx
            ]
            water_positions = [
                i for i, pred in enumerate(batch_main_preds) if pred == water_idx
            ]

            agri_preds_map = {}
            if agri_positions:
                agri_inputs = images[agri_positions]
                agri_out = agri_model(agri_inputs).argmax(dim=1).cpu().tolist()
                for pos, sub_idx in zip(agri_positions, agri_out):
                    agri_preds_map[pos] = fine_to_idx[agri_classes[sub_idx]]

            water_preds_map = {}
            if water_positions:
                water_inputs = images[water_positions]
                water_out = water_model(water_inputs).argmax(dim=1).cpu().tolist()
                for pos, sub_idx in zip(water_positions, water_out):
                    water_preds_map[pos] = fine_to_idx[water_classes[sub_idx]]

            for i, (true_fine_idx, pred_main_idx) in enumerate(
                zip(labels_list, batch_main_preds)
            ):
                true_fine_name = fine_classes[true_fine_idx]
                true_main_name = FINE_TO_MAIN[true_fine_name]
                true_main_idx = main_classes.index(true_main_name)
                pred_main_name = main_classes[pred_main_idx]

                if pred_main_idx == agri_idx:
                    pred_fine_idx = agri_preds_map[i]
                    routed_to_agri += 1
                elif pred_main_idx == water_idx:
                    pred_fine_idx = water_preds_map[i]
                    routed_to_water += 1
                else:
                    pred_fine_idx = fine_to_idx[pred_main_name]
                    routed_direct += 1

                if pred_main_idx != true_main_idx:
                    level1_errors += 1
                elif pred_fine_idx != true_fine_idx:
                    if pred_main_idx == agri_idx:
                        level2_agri_errors += 1
                    elif pred_main_idx == water_idx:
                        level2_water_errors += 1

                y_true.append(true_fine_idx)
                y_pred.append(pred_fine_idx)
                main_true.append(true_main_idx)
                main_pred.append(pred_main_idx)

    total_errors = sum(int(t != p) for t, p in zip(y_true, y_pred))
    routing_analysis = {
        "total_samples": len(y_true),
        "routed_to_agriculture": routed_to_agri,
        "routed_to_water": routed_to_water,
        "routed_direct": routed_direct,
        "total_errors": total_errors,
        "level1_routing_errors": level1_errors,
        "level2_agriculture_errors": level2_agri_errors,
        "level2_water_errors": level2_water_errors,
    }

    summary, report, matrix = compute_metrics_bundle(
        y_true=y_true,
        y_pred=y_pred,
        classes=fine_classes,
        output_dir=output_dir,
        title="EuroSAT MS Hierarchical Pipeline - Test Confusion Matrix",
        extra_summary={"model": "HierarchicalSmallCNN", **routing_analysis},
    )
    with (output_dir / "routing_analysis.json").open("w", encoding="utf-8") as f:
        json.dump(routing_analysis, f, indent=2, ensure_ascii=False)

    return summary, report, matrix, routing_analysis


def _load_recorded_baseline(summary_path, report_path):
    with Path(summary_path).open("r", encoding="utf-8") as f:
        summary = json.load(f)
    report = {}
    with Path(report_path).open("r", newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            report[row["class"]] = {
                "precision": float(row["precision"]),
                "recall": float(row["recall"]),
                "f1-score": float(row["f1-score"]),
                "support": float(row["support"]),
            }
    return summary, report


def _write_comparison_outputs(
    output_dir,
    baseline_summary,
    baseline_report,
    baseline_source,
    hier_summary,
    hier_report,
    main_summary,
    agri_summary,
    water_summary,
):
    output_dir.mkdir(parents=True, exist_ok=True)

    comparison = {
        "baseline_source": baseline_source,
        "baseline": {
            "accuracy": baseline_summary["test_accuracy"],
            "macro_precision": baseline_summary["macro_precision"],
            "macro_recall": baseline_summary["macro_recall"],
            "macro_f1": baseline_summary["macro_f1"],
            "weighted_f1": baseline_summary["weighted_f1"],
        },
        "hierarchical_end_to_end": {
            "accuracy": hier_summary["test_accuracy"],
            "macro_precision": hier_summary["macro_precision"],
            "macro_recall": hier_summary["macro_recall"],
            "macro_f1": hier_summary["macro_f1"],
            "weighted_f1": hier_summary["weighted_f1"],
        },
        "deltas_hierarchical_minus_baseline": {
            "accuracy": hier_summary["test_accuracy"] - baseline_summary["test_accuracy"],
            "macro_f1": hier_summary["macro_f1"] - baseline_summary["macro_f1"],
            "weighted_f1": hier_summary["weighted_f1"] - baseline_summary["weighted_f1"],
        },
        "stage_models": {
            "main_7class": {
                "test_accuracy": main_summary["test_accuracy"],
                "macro_f1": main_summary["macro_f1"],
                "weighted_f1": main_summary["weighted_f1"],
                "test_samples": main_summary["test_samples"],
            },
            "agriculture_submodel_3class": {
                "test_accuracy": agri_summary["test_accuracy"],
                "macro_f1": agri_summary["macro_f1"],
                "weighted_f1": agri_summary["weighted_f1"],
                "test_samples": agri_summary["test_samples"],
            },
            "water_submodel_2class": {
                "test_accuracy": water_summary["test_accuracy"],
                "macro_f1": water_summary["macro_f1"],
                "weighted_f1": water_summary["weighted_f1"],
                "test_samples": water_summary["test_samples"],
            },
        },
    }

    with (output_dir / "comparison_summary.json").open("w", encoding="utf-8") as f:
        json.dump(comparison, f, indent=2, ensure_ascii=False)

    per_class_path = output_dir / "comparison_per_class.csv"
    with per_class_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "class",
                "group",
                "baseline_precision",
                "hierarchical_precision",
                "delta_precision",
                "baseline_recall",
                "hierarchical_recall",
                "delta_recall",
                "baseline_f1",
                "hierarchical_f1",
                "delta_f1",
                "support",
            ]
        )
        for class_name in FINE_CLASSES:
            b = baseline_report[class_name]
            h = hier_report[class_name]
            writer.writerow(
                [
                    class_name,
                    FINE_TO_MAIN[class_name],
                    b["precision"],
                    h["precision"],
                    h["precision"] - b["precision"],
                    b["recall"],
                    h["recall"],
                    h["recall"] - b["recall"],
                    b["f1-score"],
                    h["f1-score"],
                    h["f1-score"] - b["f1-score"],
                    h["support"],
                ]
            )
    return comparison


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate Main, Agriculture, Water, and Integrated Hierarchical models."
        )
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=PROJECT_ROOT / "data" / "raw" / "EuroSAT_MS",
    )
    parser.add_argument(
        "--config-path",
        type=Path,
        default=DEFAULT_HIERARCHICAL_CONFIG_PATH,
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "hierarchical" / "evaluation",
    )
    parser.add_argument(
        "--splits-path",
        type=Path,
        default=None,
    )
    parser.add_argument(
        "--baseline-checkpoint",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "baseline" / "best_model.pth",
    )
    parser.add_argument(
        "--baseline-summary",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "evaluation" / "evaluation_summary.json",
    )
    parser.add_argument(
        "--baseline-report",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "evaluation" / "classification_report.csv",
    )
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
    )
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    config_path = (
        args.config_path
        if args.config_path.is_absolute()
        else PROJECT_ROOT / args.config_path
    )
    config = load_hierarchical_config(config_path)

    data_dir = (
        args.data_dir
        if args.data_dir.is_absolute()
        else PROJECT_ROOT / args.data_dir
    )
    if not data_dir.exists():
        raise FileNotFoundError(f"Dataset folder not found: {data_dir}")

    output_dir = (
        args.output_dir
        if args.output_dir.is_absolute()
        else PROJECT_ROOT / args.output_dir
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    splits_path = args.splits_path or resolve_config_path(config["splits_path"])
    if not splits_path.is_absolute():
        splits_path = PROJECT_ROOT / splits_path
    if not splits_path.exists():
        raise FileNotFoundError(f"Dataset split file not found: {splits_path}")

    device = torch.device(
        ("cuda" if torch.cuda.is_available() else "cpu")
        if args.device == "auto"
        else args.device
    )
    num_channels = int(config["num_channels"])

    main_ckpt = resolve_config_path(config["main_checkpoint"])
    agri_ckpt = resolve_config_path(config["submodels"]["agriculture"]["checkpoint"])
    water_ckpt = resolve_config_path(config["submodels"]["water"]["checkpoint"])

    main_model, main_meta = _load_stage_model(
        main_ckpt, list(MAIN_CLASSES), num_channels, device
    )
    agri_model, agri_meta = _load_stage_model(
        agri_ckpt, list(AGRICULTURE_CLASSES), num_channels, device
    )
    water_model, water_meta = _load_stage_model(
        water_ckpt, list(WATER_CLASSES), num_channels, device
    )

    _, _, main_loader, _ = get_hierarchical_loaders(
        "main",
        data_dir=data_dir,
        batch_size=args.batch_size,
        seed=args.seed,
        num_channels=num_channels,
        splits_path=splits_path,
    )
    _, _, agri_loader, _ = get_hierarchical_loaders(
        "agriculture",
        data_dir=data_dir,
        batch_size=args.batch_size,
        seed=args.seed,
        num_channels=num_channels,
        splits_path=splits_path,
    )
    _, _, water_loader, _ = get_hierarchical_loaders(
        "water",
        data_dir=data_dir,
        batch_size=args.batch_size,
        seed=args.seed,
        num_channels=num_channels,
        splits_path=splits_path,
    )
    _, _, fine_loader, _ = get_hierarchical_loaders(
        "fine",
        data_dir=data_dir,
        batch_size=args.batch_size,
        seed=args.seed,
        num_channels=num_channels,
        splits_path=splits_path,
    )

    main_summary, _, _ = evaluate_single_model(
        main_model,
        main_loader,
        list(MAIN_CLASSES),
        device,
        output_dir / "main",
        "EuroSAT MS Level 1 (Main 7-Class) - Test Confusion Matrix",
        extra_summary={"model": "SmallCNN-Main", "best_epoch": main_meta.get("epoch")},
    )
    agri_summary, _, _ = evaluate_single_model(
        agri_model,
        agri_loader,
        list(AGRICULTURE_CLASSES),
        device,
        output_dir / "agriculture",
        "EuroSAT MS Level 2A (Agriculture Sub-model) - Test Confusion Matrix",
        extra_summary={"model": "SmallCNN-Agriculture", "best_epoch": agri_meta.get("epoch")},
    )
    water_summary, _, _ = evaluate_single_model(
        water_model,
        water_loader,
        list(WATER_CLASSES),
        device,
        output_dir / "water",
        "EuroSAT MS Level 2B (Water Sub-model) - Test Confusion Matrix",
        extra_summary={"model": "SmallCNN-Water", "best_epoch": water_meta.get("epoch")},
    )

    hier_summary, hier_report, _, routing = evaluate_integrated_hierarchy(
        main_model=main_model,
        agri_model=agri_model,
        water_model=water_model,
        fine_test_loader=fine_loader,
        device=device,
        output_dir=output_dir / "hierarchical",
    )

    baseline_ckpt = (
        args.baseline_checkpoint
        if args.baseline_checkpoint.is_absolute()
        else PROJECT_ROOT / args.baseline_checkpoint
    )
    baseline_summary_path = (
        args.baseline_summary
        if args.baseline_summary.is_absolute()
        else PROJECT_ROOT / args.baseline_summary
    )
    baseline_report_path = (
        args.baseline_report
        if args.baseline_report.is_absolute()
        else PROJECT_ROOT / args.baseline_report
    )

    baseline_summary = None
    baseline_report = None
    baseline_source = None
    if baseline_ckpt.is_file():
        baseline_model, base_meta = _load_stage_model(
            baseline_ckpt, list(FINE_CLASSES), num_channels, device
        )
        baseline_summary, baseline_report, _ = evaluate_single_model(
            baseline_model,
            fine_loader,
            list(FINE_CLASSES),
            device,
            output_dir / "baseline",
            "EuroSAT MS Flat Baseline - Test Confusion Matrix",
            extra_summary={"model": "SmallCNN-Baseline", "best_epoch": base_meta.get("epoch")},
        )
        baseline_source = f"checkpoint_evaluated:{baseline_ckpt}"
    elif baseline_summary_path.is_file() and baseline_report_path.is_file():
        baseline_summary, baseline_report = _load_recorded_baseline(
            baseline_summary_path, baseline_report_path
        )
        baseline_source = f"recorded_artifacts:{baseline_summary_path}"

    print("\n" + "=" * 65)
    print("HIERARCHICAL EVALUATION RESULTS")
    print("=" * 65)
    print(
        f"Level 1 Main (7-class)      : acc={main_summary['test_accuracy']:.4f}, "
        f"macro_f1={main_summary['macro_f1']:.4f}"
    )
    print(
        f"Level 2A Agriculture (3-cls): acc={agri_summary['test_accuracy']:.4f}, "
        f"macro_f1={agri_summary['macro_f1']:.4f}"
    )
    print(
        f"Level 2B Water (2-class)    : acc={water_summary['test_accuracy']:.4f}, "
        f"macro_f1={water_summary['macro_f1']:.4f}"
    )
    print(
        f"Level 3 Integrated (10-cls) : acc={hier_summary['test_accuracy']:.4f}, "
        f"macro_f1={hier_summary['macro_f1']:.4f}, "
        f"weighted_f1={hier_summary['weighted_f1']:.4f}"
    )
    print(f"Routing breakdown           : {routing}")

    if baseline_summary is not None and baseline_report is not None:
        comparison = _write_comparison_outputs(
            output_dir=output_dir,
            baseline_summary=baseline_summary,
            baseline_report=baseline_report,
            baseline_source=baseline_source,
            hier_summary=hier_summary,
            hier_report=hier_report,
            main_summary=main_summary,
            agri_summary=agri_summary,
            water_summary=water_summary,
        )
        print(
            f"Baseline ({baseline_source}): "
            f"acc={baseline_summary['test_accuracy']:.4f}, "
            f"macro_f1={baseline_summary['macro_f1']:.4f}"
        )
        print(
            "Delta (Hierarchical - Baseline): "
            f"acc={comparison['deltas_hierarchical_minus_baseline']['accuracy']:+.4f}, "
            f"macro_f1={comparison['deltas_hierarchical_minus_baseline']['macro_f1']:+.4f}"
        )


if __name__ == "__main__":
    main()
