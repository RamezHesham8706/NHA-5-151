import base64
import binascii
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path

import joblib
import numpy as np
import torch
import torch.nn as nn
from src.model import SmallCNN

from src.dataset_ms import (
    preprocess_multispectral_array,
    CLASS_NAMES,
)


# ============================================================
# Configuration
# ============================================================

CHANNELS = 13
PCA_CHANNELS = 4

IMAGE_HEIGHT = 64
IMAGE_WIDTH = 64

PROJECT_ROOT = Path(__file__).resolve().parents[1]

SCALER_PATH = (
    PROJECT_ROOT
    / "outputs"
    / "pca"
    / "phase1"
    / "scaler.pkl"
)

PCA_PATH = (
    PROJECT_ROOT
    / "outputs"
    / "pca"
    / "phase1"
    / "pca_transformer.pkl"
)


# ============================================================
# Result Structure
# ============================================================

@dataclass(frozen=True)
class InferenceResult:
    predicted_class: str
    confidence: float
    probabilities: dict[str, float]


class ModelContractError(ValueError):
    """Raised when a checkpoint does not match the trained model."""


# ============================================================
# PCA CNN Architecture
# Matches the saved checkpoint structure
# ============================================================

class PCAInferenceCNN(nn.Module):

    def __init__(self, num_classes=10, in_channels=4):

        super().__init__()

        self.features = nn.Sequential(

            # Block 1
            nn.Conv2d(
                in_channels,
                32,
                kernel_size=3,
                padding=1,
            ),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),

            nn.Conv2d(
                32,
                32,
                kernel_size=3,
                padding=1,
            ),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),

            nn.MaxPool2d(2),

            # Block 2
            nn.Conv2d(
                32,
                64,
                kernel_size=3,
                padding=1,
            ),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),

            nn.Conv2d(
                64,
                64,
                kernel_size=3,
                padding=1,
            ),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),

            nn.MaxPool2d(2),

            # Block 3
            nn.Conv2d(
                64,
                128,
                kernel_size=3,
                padding=1,
            ),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),

            nn.Conv2d(
                128,
                128,
                kernel_size=3,
                padding=1,
            ),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),

            nn.MaxPool2d(2),
        )

        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(0.4),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):

        x = self.features(x)
        x = self.classifier(x)

        return x


# ============================================================
# Decode NPY Image
# ============================================================

def decode_multispectral_npy(image_base64, layout):

    try:
        encoded_image = base64.b64decode(
            image_base64,
            validate=True,
        )

    except (binascii.Error, ValueError) as exc:
        raise ValueError(
            "Invalid base64 image."
        ) from exc

    if not encoded_image.startswith(b"\x93NUMPY"):
        raise ValueError(
            "Expected a NumPy .npy file."
        )

    try:
        image = np.load(
            BytesIO(encoded_image),
            allow_pickle=False,
        )

    except (EOFError, OSError, ValueError) as exc:
        raise ValueError(
            "Invalid NumPy file."
        ) from exc

    if not isinstance(image, np.ndarray):
        raise ValueError(
            "The file must contain a NumPy array."
        )

    if image.dtype.kind not in "iuf":
        raise ValueError(
            "Image must contain numeric values."
        )

    if layout == "CHW":

        expected_shape = (
            CHANNELS,
            IMAGE_HEIGHT,
            IMAGE_WIDTH,
        )

        if image.shape != expected_shape:
            raise ValueError(
                f"Expected shape {expected_shape}, "
                f"got {image.shape}."
            )

    elif layout == "HWC":

        expected_shape = (
            IMAGE_HEIGHT,
            IMAGE_WIDTH,
            CHANNELS,
        )

        if image.shape != expected_shape:
            raise ValueError(
                f"Expected shape {expected_shape}, "
                f"got {image.shape}."
            )

        image = np.transpose(
            image,
            (2, 0, 1),
        )

    else:
        raise ValueError(
            "layout must be CHW or HWC."
        )

    return image


# ============================================================
# Convert GeoTIFF to NPY
# ============================================================

def convert_multispectral_tiff_to_npy(tiff_bytes):

    from rasterio.errors import RasterioIOError
    from rasterio.io import MemoryFile

    try:

        with MemoryFile(tiff_bytes) as memory_file:

            with memory_file.open() as dataset:
                image = dataset.read()

    except RasterioIOError as exc:

        raise ValueError(
            "Invalid GeoTIFF file."
        ) from exc

    buffer = BytesIO()

    np.save(
        buffer,
        image,
        allow_pickle=False,
    )

    return buffer.getvalue()


# ============================================================
# Model Predictor
# ============================================================

class ModelPredictor:

    def __init__(
        self,
        model,
        classes,
        scaler,
        pca,
    ):

        self.model = model
        self.classes = list(classes)

        self.scaler = scaler
        self.pca = pca

        self.model.eval()

    # --------------------------------------------------------
    # Apply Scaler and PCA
    # --------------------------------------------------------

    def transform_image(self, image_chw):

        image_tensor = preprocess_multispectral_array(
            image_chw,
            num_channels=CHANNELS,
        )

        image = image_tensor.numpy()

        # CHW -> HWC
        image = np.transpose(
            image,
            (1, 2, 0),
        )

        height, width, channels = image.shape

        # Convert pixels into rows
        pixels = image.reshape(
            -1,
            channels,
        )

        # Apply StandardScaler
        scaled_pixels = self.scaler.transform(
            pixels
        )

        # Apply PCA
        pca_pixels = self.pca.transform(
            scaled_pixels
        )

        # Keep first 4 PCA components
        pca_pixels = pca_pixels[:, :PCA_CHANNELS]

        # Restore image dimensions
        pca_image = pca_pixels.reshape(
            height,
            width,
            PCA_CHANNELS,
        )

        # HWC -> CHW
        pca_image = np.transpose(
            pca_image,
            (2, 0, 1),
        )

        return torch.from_numpy(
            np.ascontiguousarray(
                pca_image,
                dtype=np.float32,
            )
        )

    # --------------------------------------------------------
    # Prediction
    # --------------------------------------------------------

    def predict(self, image_chw):

        image_tensor = self.transform_image(
            image_chw
        )

        with torch.no_grad():

            logits = self.model(
                image_tensor.unsqueeze(0)
            )

            if logits.ndim != 2:
                raise RuntimeError(
                    "Invalid model output."
                )

            if logits.shape[1] != len(self.classes):
                raise RuntimeError(
                    "Model output does not match class list."
                )

            if not torch.isfinite(logits).all():
                raise RuntimeError(
                    "Model produced non-finite values."
                )

            probabilities_tensor = torch.softmax(
                logits,
                dim=1,
            )[0]

        probabilities = {

            name: float(
                probabilities_tensor[index].item()
            )

            for index, name in enumerate(self.classes)
        }

        predicted_index = int(
            torch.argmax(
                probabilities_tensor
            ).item()
        )

        predicted_class = self.classes[predicted_index]

        return InferenceResult(
            predicted_class=predicted_class,
            confidence=probabilities[predicted_class],
            probabilities=probabilities,
        )


# ============================================================
# Load PCA Model
# ============================================================

def load_predictor(checkpoint_path):

    checkpoint_path = Path(
        checkpoint_path
    ).expanduser()

    # Check checkpoint
    if not checkpoint_path.is_file():

        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}"
        )

    # --------------------------------------------------------
    # Load checkpoint
    # --------------------------------------------------------

    try:
        checkpoint = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=False,
        )

    except TypeError:
        checkpoint = torch.load(
            checkpoint_path,
            map_location="cpu",
        )

    if not isinstance(checkpoint, dict):

        raise ModelContractError(
            "Invalid model checkpoint."
        )

    # Standard 13-band checkpoints contain model_state_dict and metadata.
    if "model_state_dict" in checkpoint:
        num_channels = int(checkpoint.get("num_channels", CHANNELS))
        if num_channels != CHANNELS:
            raise ModelContractError(
                f"Expected {CHANNELS} input channels, got {num_channels}."
            )

        classes_value = checkpoint.get("classes")
        if isinstance(classes_value, dict):
            classes = [
                classes_value[key]
                for key in sorted(classes_value, key=int)
            ]
        elif isinstance(classes_value, (list, tuple)):
            classes = list(classes_value)
        else:
            classes = list(CLASS_NAMES)
        if not classes:
            raise ModelContractError("Checkpoint has no class names.")

        model = SmallCNN(
            num_classes=len(classes),
            in_channels=CHANNELS,
        )
        model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        model.eval()

        class FlatPredictor:
            def __init__(self, model, classes):
                self.model = model
                self.classes = list(classes)

            def predict(self, image_chw):
                image_tensor = preprocess_multispectral_array(
                    image_chw,
                    num_channels=CHANNELS,
                )
                with torch.no_grad():
                    logits = self.model(image_tensor.unsqueeze(0))
                    probabilities_tensor = torch.softmax(logits, dim=1)[0]
                probabilities = {
                    name: float(probabilities_tensor[index].item())
                    for index, name in enumerate(self.classes)
                }
                predicted_index = int(torch.argmax(probabilities_tensor).item())
                predicted_class = self.classes[predicted_index]
                return InferenceResult(
                    predicted_class=predicted_class,
                    confidence=probabilities[predicted_class],
                    probabilities=probabilities,
                )

        return FlatPredictor(model, classes)

    state_dict = checkpoint

    # Check PCA artifacts
    if not SCALER_PATH.is_file():
        raise FileNotFoundError(f"Scaler not found: {SCALER_PATH}")

    if not PCA_PATH.is_file():
        raise FileNotFoundError(f"PCA transformer not found: {PCA_PATH}")

    # --------------------------------------------------------
    # Validate checkpoint architecture
    # --------------------------------------------------------

    first_layer = state_dict.get(
        "features.0.weight"
    )

    if first_layer is None:

        raise ModelContractError(
            "Checkpoint does not contain features.0.weight."
        )

    if first_layer.shape[1] != PCA_CHANNELS:

        raise ModelContractError(
            f"Expected {PCA_CHANNELS} input channels, "
            f"got {first_layer.shape[1]}."
        )

    # --------------------------------------------------------
    # Load preprocessing objects
    # --------------------------------------------------------

    scaler = joblib.load(
        SCALER_PATH
    )

    pca = joblib.load(
        PCA_PATH
    )

    if scaler.n_features_in_ != CHANNELS:

        raise ModelContractError(
            "Scaler must accept 13 input bands."
        )

    if pca.n_features_in_ != CHANNELS:

        raise ModelContractError(
            "PCA must accept 13 input bands."
        )

    if pca.n_components_ < PCA_CHANNELS:

        raise ModelContractError(
            "PCA does not contain enough components."
        )

    # --------------------------------------------------------
    # Load class names
    # --------------------------------------------------------

    classes = list(CLASS_NAMES)

    # --------------------------------------------------------
    # Build matching model architecture
    # --------------------------------------------------------

    model = PCAInferenceCNN(
        num_classes=len(classes),
        in_channels=PCA_CHANNELS,
    )

    # Load trained weights
    model.load_state_dict(
        state_dict,
        strict=True,
    )

    model.eval()

    # Return predictor
    

    return ModelPredictor(
        model=model,
        classes=classes,
        scaler=scaler,
        pca=pca,
    )