"""Synthetic regression tests for the hierarchical EuroSAT-MS pipeline."""

import base64
import io
import json

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient

from app.main import create_app
from src.hierarchical_config import (
    AGRICULTURE_CLASSES,
    FINE_CLASSES,
    FINE_TO_MAIN,
    MAIN_CLASSES,
    WATER_CLASSES,
    build_hierarchical_config,
    load_hierarchical_config,
    save_hierarchical_config,
    validate_hierarchy_definition,
)
from src.hierarchical_dataset import (
    build_stage_samples_and_splits,
    get_hierarchical_loaders,
    resolve_or_create_splits,
)
from src.hierarchical_predict import (
    HierarchicalPredictor,
    load_hierarchical_predictor,
)
from src.model import SmallCNN
from src import evaluate_hierarchical, train_hierarchical


def _make_synthetic_eurosat_ms(root, images_per_class=10, size=8):
    rng = np.random.default_rng(7)
    for class_name in FINE_CLASSES:
        class_dir = root / class_name
        class_dir.mkdir(parents=True, exist_ok=True)
        for index in range(images_per_class):
            arr = rng.uniform(0.0, 1.0, size=(13, size, size)).astype(np.float32)
            np.save(class_dir / f"{class_name}_{index}.npy", arr)
    return root


def _make_biased_smallcnn(classes, target_class, bias_value=5.0):
    model = SmallCNN(num_classes=len(classes), in_channels=13)
    with torch.no_grad():
        for param in model.parameters():
            param.zero_()
        model.head[-1].bias[classes.index(target_class)] = bias_value
    return model


def _save_stage_checkpoint(path, model, classes, stage):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "epoch": 1,
            "model_state_dict": model.state_dict(),
            "classes": list(classes),
            "num_channels": 13,
            "seed": 42,
            "model_name": "SmallCNN",
            "hierarchy_stage": stage,
        },
        path,
    )


def test_hierarchy_definition_and_config_roundtrip(tmp_path):
    validate_hierarchy_definition()
    config = build_hierarchical_config(output_dir=tmp_path / "hier")
    config_path = save_hierarchical_config(config, tmp_path / "hierarchical_config.json")
    loaded = load_hierarchical_config(config_path)

    assert loaded["main_classes"] == list(MAIN_CLASSES)
    assert loaded["submodels"]["agriculture"]["classes"] == list(AGRICULTURE_CLASSES)
    assert loaded["submodels"]["water"]["classes"] == list(WATER_CLASSES)
    assert set(loaded["fine_to_main"]) == set(FINE_CLASSES)


def test_stage_splits_are_leakage_free_and_preserve_class_counts(tmp_path):
    data_dir = _make_synthetic_eurosat_ms(tmp_path / "EuroSAT_MS", images_per_class=10)
    splits_path = tmp_path / "splits.csv"

    samples = []
    for fine_idx, class_name in enumerate(FINE_CLASSES):
        for p in sorted((data_dir / class_name).glob("*.npy")):
            samples.append((p, fine_idx, class_name))

    train_idx, val_idx, test_idx = resolve_or_create_splits(
        samples, data_dir, splits_path=splits_path, seed=42
    )

    train_paths = {samples[i][0] for i in train_idx}
    val_paths = {samples[i][0] for i in val_idx}
    test_paths = {samples[i][0] for i in test_idx}

    for stage, expected_total in (("main", 100), ("agriculture", 30), ("water", 20)):
        stage_samples, s_train, s_val, s_test, _ = build_stage_samples_and_splits(
            samples, train_idx, val_idx, test_idx, stage=stage
        )
        assert len(stage_samples) == expected_total
        assert len(s_train) + len(s_val) + len(s_test) == expected_total
        assert {stage_samples[i][0] for i in s_train}.issubset(train_paths)
        assert {stage_samples[i][0] for i in s_val}.issubset(val_paths)
        assert {stage_samples[i][0] for i in s_test}.issubset(test_paths)

    _, _, test_loader, classes = get_hierarchical_loaders(
        "agriculture",
        data_dir=data_dir,
        batch_size=4,
        splits_path=splits_path,
    )
    assert classes == list(AGRICULTURE_CLASSES)
    assert len(test_loader.dataset) > 0


@pytest.mark.parametrize(
    ("main_target", "expected_submodel", "expected_final"),
    [
        ("Agriculture", "agriculture", "PermanentCrop"),
        ("Water", "water", "River"),
        ("Forest", None, "Forest"),
    ],
)
def test_hierarchical_predictor_routing_and_probability_sum(
    main_target, expected_submodel, expected_final
):
    main_model = _make_biased_smallcnn(list(MAIN_CLASSES), main_target)
    agri_model = _make_biased_smallcnn(list(AGRICULTURE_CLASSES), "PermanentCrop")
    water_model = _make_biased_smallcnn(list(WATER_CLASSES), "River")

    predictor = HierarchicalPredictor(main_model, agri_model, water_model)
    sample = np.full((13, 64, 64), 5000.0, dtype=np.float32)
    result = predictor.predict(sample)

    assert result.main_category == main_target
    assert result.routed_submodel == expected_submodel
    assert result.predicted_class == expected_final
    assert set(result.probabilities) == set(FINE_CLASSES)
    assert sum(result.probabilities.values()) == pytest.approx(1.0, rel=1e-5)
    assert sum(result.main_probabilities.values()) == pytest.approx(1.0, rel=1e-5)


def test_end_to_end_synthetic_training_and_evaluation(tmp_path):
    data_dir = _make_synthetic_eurosat_ms(tmp_path / "EuroSAT_MS", images_per_class=10)
    output_dir = tmp_path / "hierarchical_out"
    splits_path = tmp_path / "splits.csv"
    config_path = tmp_path / "hierarchical_config.json"

    train_hierarchical.main(
        [
            "--data-dir",
            str(data_dir),
            "--output-dir",
            str(output_dir),
            "--splits-path",
            str(splits_path),
            "--config-path",
            str(config_path),
            "--epochs",
            "1",
            "--batch-size",
            "4",
            "--no-tracking",
            "--device",
            "cpu",
        ]
    )

    for stage in ("main", "agriculture", "water"):
        assert (output_dir / stage / "best_model.pth").is_file()
        assert (output_dir / stage / "classes.json").is_file()
        assert (output_dir / stage / "metrics.json").is_file()

    # Also write a dummy baseline summary/report to exercise comparison output
    baseline_summary_path = tmp_path / "baseline_summary.json"
    baseline_report_path = tmp_path / "baseline_report.csv"
    baseline_summary_path.write_text(
        json.dumps(
            {
                "test_accuracy": 0.5,
                "macro_precision": 0.5,
                "macro_recall": 0.5,
                "macro_f1": 0.5,
                "weighted_f1": 0.5,
            }
        ),
        encoding="utf-8",
    )
    rows = ["class,precision,recall,f1-score,support"]
    for name in FINE_CLASSES:
        rows.append(f"{name},0.5,0.5,0.5,2")
    baseline_report_path.write_text("\n".join(rows), encoding="utf-8")

    eval_dir = output_dir / "evaluation"
    evaluate_hierarchical.main(
        [
            "--data-dir",
            str(data_dir),
            "--config-path",
            str(config_path),
            "--output-dir",
            str(eval_dir),
            "--splits-path",
            str(splits_path),
            "--baseline-checkpoint",
            str(tmp_path / "missing_baseline.pth"),
            "--baseline-summary",
            str(baseline_summary_path),
            "--baseline-report",
            str(baseline_report_path),
            "--batch-size",
            "4",
            "--device",
            "cpu",
        ]
    )

    for sub in ("main", "agriculture", "water", "hierarchical"):
        assert (eval_dir / sub / "evaluation_summary.json").is_file()
        assert (eval_dir / sub / "classification_report.csv").is_file()
        assert (eval_dir / sub / "confusion_matrix.csv").is_file()
        assert (eval_dir / sub / "confusion_matrix.png").is_file()

    assert (eval_dir / "comparison_summary.json").is_file()
    assert (eval_dir / "comparison_per_class.csv").is_file()


def test_fastapi_supports_hierarchical_mode(monkeypatch, tmp_path):
    main_ckpt = tmp_path / "main.pth"
    agri_ckpt = tmp_path / "agri.pth"
    water_ckpt = tmp_path / "water.pth"
    _save_stage_checkpoint(
        main_ckpt,
        _make_biased_smallcnn(list(MAIN_CLASSES), "Agriculture"),
        MAIN_CLASSES,
        "main",
    )
    _save_stage_checkpoint(
        agri_ckpt,
        _make_biased_smallcnn(list(AGRICULTURE_CLASSES), "Pasture"),
        AGRICULTURE_CLASSES,
        "agriculture",
    )
    _save_stage_checkpoint(
        water_ckpt,
        _make_biased_smallcnn(list(WATER_CLASSES), "SeaLake"),
        WATER_CLASSES,
        "water",
    )

    config = build_hierarchical_config(output_dir=tmp_path)
    config["main_checkpoint"] = str(main_ckpt)
    config["submodels"]["agriculture"]["checkpoint"] = str(agri_ckpt)
    config["submodels"]["water"]["checkpoint"] = str(water_ckpt)
    config_path = save_hierarchical_config(config, tmp_path / "hierarchical_config.json")

    monkeypatch.setenv("EUROSAT_MS_HIERARCHICAL_CONFIG_PATH", str(config_path))
    monkeypatch.setenv(
        "EUROSAT_MS_PREDICTION_LOG_PATH", str(tmp_path / "predictions.jsonl")
    )
    monkeypatch.delenv("EUROSAT_MS_CHECKPOINT_PATH", raising=False)

    predictor = load_hierarchical_predictor(config_path=config_path)
    assert FINE_TO_MAIN[predictor.predict(np.zeros((13, 64, 64), dtype=np.float32)).predicted_class] == "Agriculture"

    buf = io.BytesIO()
    np.save(buf, np.zeros((13, 64, 64), dtype=np.float32), allow_pickle=False)
    payload = {
        "image_base64": base64.b64encode(buf.getvalue()).decode("ascii"),
        "layout": "CHW",
    }

    with TestClient(create_app()) as client:
        health = client.get("/health").json()
        assert health["model_loaded"] is True
        assert health["model_mode"] == "hierarchical"

        resp = client.post("/predict", json=payload)
        assert resp.status_code == 200
        body = resp.json()
        assert body["model_mode"] == "hierarchical"
        assert body["main_category"] == "Agriculture"
        assert body["routed_submodel"] == "agriculture"
        assert body["predicted_class"] == "Pasture"
        assert set(body["probabilities"]) == set(FINE_CLASSES)
        assert sum(body["probabilities"].values()) == pytest.approx(1.0, rel=1e-5)
