"""onnxruntime predictor for the exported PCA pipeline.

`src/export_onnx.py` folds the StandardScaler, the PCA projection and the CNN
into one graph that takes a (1, 13, 64, 64) tile in 0..1 and returns the ten
class probabilities. Running that graph needs numpy and onnxruntime only.
"""

import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from app.contract import CLASS_NAMES
from app.multispectral import CHANNELS, preprocess_multispectral_array

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ONNX_PATH_ENV = "EUROSAT_MS_ONNX_PATH"
DEFAULT_ONNX_PATH = (
    PROJECT_ROOT
    / "notebooks"
    / "outputs"
    / "pca"
    / "phase3"
    / "models"
    / "pca_smallcnn.onnx"
)


@dataclass(frozen=True)
class Prediction:
    predicted_class: str
    confidence: float
    probabilities: dict


class OnnxPredictor:
    """Wraps an InferenceSession behind the same predict() the torch path has."""

    def __init__(self, session, classes=CLASS_NAMES):
        self.session = session
        self.classes = list(classes)
        self.input_name = session.get_inputs()[0].name
        self.output_name = session.get_outputs()[0].name

    def predict(self, image_chw):
        tile = preprocess_multispectral_array(image_chw, num_channels=CHANNELS)
        batch = tile[np.newaxis, ...].astype(np.float32)
        scores = self.session.run(
            [self.output_name],
            {self.input_name: batch},
        )[0][0]
        probabilities = {
            name: float(scores[index])
            for index, name in enumerate(self.classes)
        }
        predicted_class = self.classes[int(np.argmax(scores))]
        return Prediction(
            predicted_class=predicted_class,
            confidence=probabilities[predicted_class],
            probabilities=probabilities,
        )


def load_onnx_predictor(onnx_path=None):
    """Load the exported graph; raises FileNotFoundError when it is missing."""
    import onnxruntime as ort

    path = Path(onnx_path or os.getenv(ONNX_PATH_ENV) or DEFAULT_ONNX_PATH).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"ONNX model not found: {path}")

    session = ort.InferenceSession(
        str(path),
        providers=["CPUExecutionProvider"],
    )
    return OnnxPredictor(session)
