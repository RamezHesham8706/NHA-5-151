"""Export the PCA inference pipeline (scaler -> PCA -> SmallCNN) to one ONNX graph.

Run from the project root:

    python -m src.export_onnx

The exported graph takes a preprocessed tile of shape (1, 13, 64, 64) in 0..1
and returns the 10-class softmax probabilities, so a host needs onnxruntime
and numpy only: no torch, no scikit-learn, no joblib at run time.
"""

import argparse
from pathlib import Path

import joblib
import numpy as np
import torch
import torch.nn as nn

from app.inference import (
    CHANNELS,
    PCA_CHANNELS,
    PCA_PATH,
    PCAInferenceCNN,
    SCALER_PATH,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CHECKPOINT = (
    PROJECT_ROOT
    / "notebooks"
    / "outputs"
    / "pca"
    / "phase3"
    / "models"
    / "pca_smallcnn_best.pth"
)
DEFAULT_ONNX = (
    PROJECT_ROOT
    / "notebooks"
    / "outputs"
    / "pca"
    / "phase3"
    / "models"
    / "pca_smallcnn.onnx"
)


class PCAOnnxPipeline(nn.Module):
    """StandardScaler -> first PCA components -> CNN, folded into one graph."""

    def __init__(self, model, scaler, pca):
        super().__init__()
        self.model = model
        self.register_buffer(
            "scaler_mean",
            torch.as_tensor(scaler.mean_, dtype=torch.float32),
        )
        self.register_buffer(
            "scaler_scale",
            torch.as_tensor(scaler.scale_, dtype=torch.float32),
        )
        self.register_buffer(
            "pca_mean",
            torch.as_tensor(pca.mean_, dtype=torch.float32),
        )
        self.register_buffer(
            "pca_components",
            torch.as_tensor(
                pca.components_[:PCA_CHANNELS],
                dtype=torch.float32,
            ),
        )

    def forward(self, tile):
        batch, channels, height, width = tile.shape
        pixels = tile.reshape(batch, channels, height * width).transpose(1, 2)
        scaled = (pixels - self.scaler_mean) / self.scaler_scale
        components = torch.matmul(
            scaled - self.pca_mean,
            self.pca_components.transpose(0, 1),
        )
        image = components.transpose(1, 2).reshape(
            batch,
            PCA_CHANNELS,
            height,
            width,
        )
        return torch.softmax(self.model(image), dim=1)


def build_pipeline(checkpoint_path):
    state_dict = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )
    model = PCAInferenceCNN(num_classes=10, in_channels=PCA_CHANNELS)
    model.load_state_dict(state_dict, strict=True)
    model.eval()
    scaler = joblib.load(SCALER_PATH)
    pca = joblib.load(PCA_PATH)
    return PCAOnnxPipeline(model, scaler, pca).eval()


def export(checkpoint_path=DEFAULT_CHECKPOINT, output_path=DEFAULT_ONNX):
    pipeline = build_pipeline(checkpoint_path)
    dummy = torch.rand(1, CHANNELS, 64, 64)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        pipeline,
        dummy,
        str(output_path),
        input_names=["tile"],
        output_names=["probabilities"],
        opset_version=17,
        dynamo=False,
    )
    return output_path


def compare(checkpoint_path=DEFAULT_CHECKPOINT, onnx_path=DEFAULT_ONNX, samples=50):
    """Max probability difference between the torch pipeline and the ONNX graph."""
    import onnxruntime as ort

    pipeline = build_pipeline(checkpoint_path)
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name

    rng = np.random.default_rng(0)
    worst = 0.0
    class_mismatches = 0
    for _ in range(samples):
        tile = rng.integers(0, 9000, size=(1, CHANNELS, 64, 64)).astype(np.float32)
        tile = np.clip(tile / 10000.0, 0.0, 1.0)
        with torch.no_grad():
            reference = pipeline(torch.from_numpy(tile)).numpy()[0]
        exported = session.run(None, {input_name: tile})[0][0]
        worst = max(worst, float(np.abs(reference - exported).max()))
        class_mismatches += int(reference.argmax() != exported.argmax())
    return worst, class_mismatches, samples


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default=str(DEFAULT_CHECKPOINT))
    parser.add_argument("--output", default=str(DEFAULT_ONNX))
    parser.add_argument("--samples", type=int, default=50)
    arguments = parser.parse_args()

    path = export(Path(arguments.checkpoint), Path(arguments.output))
    worst, mismatches, samples = compare(
        Path(arguments.checkpoint),
        Path(arguments.output),
        arguments.samples,
    )
    print(f"exported: {path} ({path.stat().st_size / 1024 / 1024:.2f} MB)")
    print(f"max |torch - onnx| probability gap: {worst:.3e} over {samples} tiles")
    print(f"class mismatches: {mismatches}")
