import base64
import io
import json
import math

import numpy as np
import joblib
import pytest
import torch
from fastapi.testclient import TestClient
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

import app.main as api_main
import app.inference as api_inference
import app.onnx_inference as api_onnx
from app.inference import convert_multispectral_tiff_to_npy
from app.inference import PCAInferenceCNN
from app.main import create_app
from src.dataset_ms import CLASS_NAMES, preprocess_multispectral_array
from src.model import SmallCNN


def _image_payload(channels=13, layout="CHW"):
    shape = (
        (channels, 64, 64)
        if layout == "CHW"
        else (64, 64, channels)
    )
    buffer = io.BytesIO()
    np.save(buffer, np.zeros(shape, dtype=np.float32), allow_pickle=False)
    return {
        "image_base64": base64.b64encode(buffer.getvalue()).decode("ascii"),
        "layout": layout,
    }


def _tif_bytes(image):
    import rasterio

    with rasterio.MemoryFile() as memory_file:
        with memory_file.open(
            driver="GTiff",
            height=image.shape[1],
            width=image.shape[2],
            count=image.shape[0],
            dtype=image.dtype,
        ) as dataset:
            dataset.write(image)
        return memory_file.read()


def _write_controlled_checkpoint(path):
    """A PCA checkpoint whose head always prefers the first class.

    Every weight is zero and one head bias carries the signal, so the served
    class and confidence are known without training.
    """
    model = PCAInferenceCNN(num_classes=len(CLASS_NAMES), in_channels=4)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
        model.classifier[-1].bias[0] = 5.0

    torch.save(model.state_dict(), path)


def _configure_monitor(monkeypatch, tmp_path):
    monkeypatch.setenv(
        "EUROSAT_MS_PREDICTION_LOG_PATH",
        str(tmp_path / "predictions.jsonl"),
    )
    monkeypatch.delenv("EUROSAT_MS_CHECKPOINT_PATH", raising=False)
    monkeypatch.delenv("EUROSAT_MS_CHECKPOINT_URL", raising=False)
    monkeypatch.delenv("EUROSAT_MS_HIERARCHICAL_CONFIG_PATH", raising=False)
    monkeypatch.delenv("EUROSAT_MS_ONNX_PATH", raising=False)
    # Tests opt in to the ONNX path; by default it is treated as absent so the
    # torch checkpoints they build are the ones under test.
    monkeypatch.setattr(api_main, "DEFAULT_ONNX_PATH", tmp_path / "missing.onnx")


def _configure_api(monkeypatch, tmp_path):
    _configure_monitor(monkeypatch, tmp_path)
    checkpoint_path = tmp_path / "test-checkpoint.pth"
    _write_controlled_checkpoint(checkpoint_path)
    monkeypatch.setenv("EUROSAT_MS_CHECKPOINT_PATH", str(checkpoint_path))


def test_api_preprocessing_preserves_training_scale_and_shape():
    raw_image = np.full((13, 64, 64), 5000, dtype=np.float32)

    tensor = preprocess_multispectral_array(raw_image, num_channels=13)

    assert tensor.shape == (13, 64, 64)
    assert tensor.dtype == torch.float32
    assert torch.all(tensor == 0.5)


def test_geotiff_conversion_produces_prediction_ready_npy_bytes():
    image = np.full((13, 64, 64), 5000, dtype=np.uint16)

    converted = convert_multispectral_tiff_to_npy(_tif_bytes(image))
    decoded = np.load(io.BytesIO(converted), allow_pickle=False)

    assert converted.startswith(b"\x93NUMPY")
    np.testing.assert_array_equal(decoded, image)


def test_api_startup_uses_default_checkpoint_when_environment_is_unset(
    monkeypatch, tmp_path
):
    _configure_monitor(monkeypatch, tmp_path)

    rng = np.random.default_rng(42)
    samples = rng.random((32, 13))
    scaler = StandardScaler().fit(samples)
    pca = PCA(n_components=4).fit(scaler.transform(samples))
    scaler_path = tmp_path / "scaler.pkl"
    pca_path = tmp_path / "pca.pkl"
    joblib.dump(scaler, scaler_path)
    joblib.dump(pca, pca_path)
    monkeypatch.setattr(api_inference, "SCALER_PATH", scaler_path)
    monkeypatch.setattr(api_inference, "PCA_PATH", pca_path)

    checkpoint_path = tmp_path / "pca-smallcnn.pth"
    model = PCAInferenceCNN(num_classes=10, in_channels=4)
    torch.save(model.state_dict(), checkpoint_path)
    monkeypatch.setattr(api_main, "DEFAULT_CHECKPOINT_PATH", checkpoint_path)

    with TestClient(create_app()) as client:
        response = client.get("/health")
        prediction = client.post("/predict", json=_image_payload())

    assert response.status_code == 200
    assert response.json()["model_loaded"] is True
    assert prediction.status_code == 200
    assert set(prediction.json()["probabilities"]) == set(
        api_inference.CLASS_NAMES
    )


def test_api_boots_degraded_when_the_default_checkpoint_is_missing(
    monkeypatch, tmp_path
):
    _configure_monitor(monkeypatch, tmp_path)
    monkeypatch.setattr(
        api_main,
        "DEFAULT_CHECKPOINT_PATH",
        tmp_path / "missing-default-checkpoint.pth",
    )

    with TestClient(create_app()) as client:
        health = client.get("/health")
        prediction = client.post("/predict", json=_image_payload())

    assert health.status_code == 200
    assert health.json()["status"] == "degraded"
    assert health.json()["model_loaded"] is False
    assert "Checkpoint not found" in health.json()["detail"]
    assert prediction.status_code == 503
    assert "Checkpoint not found" in prediction.json()["detail"]


def test_api_boots_degraded_when_the_configured_checkpoint_is_missing(
    monkeypatch, tmp_path
):
    _configure_monitor(monkeypatch, tmp_path)
    monkeypatch.setenv(
        "EUROSAT_MS_CHECKPOINT_PATH",
        str(tmp_path / "missing-checkpoint.pth"),
    )

    with TestClient(create_app()) as client:
        health = client.get("/health")

    assert health.status_code == 200
    assert health.json()["status"] == "degraded"
    assert health.json()["model_loaded"] is False
    assert "Checkpoint not found" in health.json()["detail"]


def test_repository_pca_checkpoint_serves_ten_classes(monkeypatch, tmp_path):
    """The committed PCA artifacts must load and answer with 10 classes."""
    _configure_monitor(monkeypatch, tmp_path)
    checkpoint = api_main.DEFAULT_CHECKPOINT_PATH
    assert checkpoint.is_file(), f"missing committed checkpoint: {checkpoint}"

    with TestClient(create_app()) as client:
        health = client.get("/health")
        response = client.post("/predict", json=_image_payload())

    assert health.json()["model_loaded"] is True
    assert health.json()["model_mode"] == "flat"
    assert response.status_code == 200
    result = response.json()
    assert set(result["probabilities"]) == set(CLASS_NAMES)
    assert result["predicted_class"] in CLASS_NAMES
    assert sum(result["probabilities"].values()) == pytest.approx(1.0)


def test_predict_rejects_non_13_band_input(monkeypatch, tmp_path):
    _configure_api(monkeypatch, tmp_path)
    with TestClient(create_app()) as client:
        response = client.post("/predict", json=_image_payload(channels=3))

    assert response.status_code == 422


def test_predict_rejects_invalid_base64_or_non_npy_payload(
    monkeypatch, tmp_path
):
    _configure_api(monkeypatch, tmp_path)
    with TestClient(create_app()) as client:
        invalid_base64 = client.post(
            "/predict",
            json={"image_base64": "not-base64!", "layout": "CHW"},
        )
        invalid_npy = client.post(
            "/predict",
            json={
                "image_base64": base64.b64encode(b"not an npy file").decode(
                    "ascii"
                ),
                "layout": "CHW",
            },
        )

    assert invalid_base64.status_code == 422
    assert invalid_npy.status_code == 422


def test_inference_uses_checkpoint_weights_and_logs_prediction(
    monkeypatch, tmp_path
):
    _configure_monitor(monkeypatch, tmp_path)
    checkpoint_path = tmp_path / "controlled-test-checkpoint.pth"
    _write_controlled_checkpoint(checkpoint_path)
    monkeypatch.setenv("EUROSAT_MS_CHECKPOINT_PATH", str(checkpoint_path))

    with TestClient(create_app()) as client:
        health = client.get("/health")
        assert health.json()["model_loaded"] is True

        converted_tiff = convert_multispectral_tiff_to_npy(
            _tif_bytes(np.zeros((13, 64, 64), dtype=np.float32))
        )
        response = client.post(
            "/predict",
            json={
                "image_base64": base64.b64encode(converted_tiff).decode(
                    "ascii"
                ),
                "layout": "CHW",
            },
        )
        assert response.status_code == 200
        result = response.json()

        expected_confidence = math.exp(5.0) / (
            math.exp(5.0) + len(CLASS_NAMES) - 1
        )
        assert result["predicted_class"] == CLASS_NAMES[0]
        assert result["confidence"] == pytest.approx(expected_confidence, rel=1e-5)
        assert result["low_confidence"] is False
        assert set(result["probabilities"]) == set(CLASS_NAMES)
        assert sum(result["probabilities"].values()) == pytest.approx(1.0)

        status = client.get("/monitor/status").json()
        assert status["predictions_in_window"] == 1
        assert (
            status["latest_predictions"][0]["predicted_class"] == CLASS_NAMES[0]
        )

    log_path = tmp_path / "predictions.jsonl"
    record = json.loads(log_path.read_text(encoding="utf-8").strip())
    assert record["predicted_class"] == CLASS_NAMES[0]
    assert record["confidence"] == pytest.approx(expected_confidence, rel=1e-5)
    assert record["timestamp"]


def test_committed_onnx_model_serves_ten_classes(monkeypatch, tmp_path):
    """The exported graph in the repo answers with the 10 class probabilities."""
    pytest.importorskip("onnxruntime")
    _configure_monitor(monkeypatch, tmp_path)
    monkeypatch.setattr(api_main, "DEFAULT_ONNX_PATH", api_onnx.DEFAULT_ONNX_PATH)
    assert api_onnx.DEFAULT_ONNX_PATH.is_file()

    with TestClient(create_app()) as client:
        health = client.get("/health")
        response = client.post("/predict", json=_image_payload())

    assert health.json()["model_loaded"] is True
    assert health.json()["model_mode"] == "flat"
    assert health.json()["detail"] == "onnxruntime: pca_smallcnn.onnx"
    assert response.status_code == 200
    result = response.json()
    assert set(result["probabilities"]) == set(CLASS_NAMES)
    assert result["predicted_class"] in CLASS_NAMES


def test_onnx_graph_matches_the_torch_pipeline():
    """The exported graph must reproduce the torch pipeline it replaced."""
    pytest.importorskip("onnxruntime")
    pytest.importorskip("onnx")
    from src.export_onnx import compare

    worst, mismatches, samples = compare(samples=10)

    assert samples == 10
    assert mismatches == 0
    assert worst < 1e-5
