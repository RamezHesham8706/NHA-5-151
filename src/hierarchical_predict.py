"""Level 3 integrated hierarchical prediction pipeline for EuroSAT-MS.

Pipeline steps:
1. Receive a 13-band Sentinel-2 image (64x64 CHW or file path).
2. Preprocess with the exact training scaling/validation contract.
3. Pass through the Level 1 Main Classification Model (7 broad categories).
4. Route Agriculture -> Level 2A Agriculture Sub-model (AnnualCrop/Pasture/PermanentCrop).
5. Route Water -> Level 2B Water Sub-model (River/SeaLake).
6. Preserve direct predictions for all other categories and return full probabilities.

Run from the project root:
    python -m src.hierarchical_predict --input path/to/image.tif
"""

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.dataset_ms import (
    load_multispectral_image,
    preprocess_multispectral_array,
)
from src.evaluate import validate_checkpoint
from src.hierarchical_config import (
    AGRICULTURE_CLASSES,
    DEFAULT_HIERARCHICAL_CONFIG_PATH,
    FINE_CLASSES,
    MAIN_CLASSES,
    WATER_CLASSES,
    load_hierarchical_config,
    resolve_config_path,
)
from src.model import SmallCNN

CHANNELS = 13


@dataclass(frozen=True)
class HierarchicalPredictionResult:
    predicted_class: str
    confidence: float
    main_category: str
    main_confidence: float
    routed_submodel: str | None
    submodel_confidence: float | None
    probabilities: dict[str, float]
    main_probabilities: dict[str, float]
    submodel_probabilities: dict[str, float] | None


def _load_validated_checkpoint(checkpoint_path, expected_classes, num_channels, device):
    path = Path(checkpoint_path).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {path}")

    try:
        checkpoint = torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        checkpoint = torch.load(path, map_location=device)

    model = SmallCNN(num_classes=len(expected_classes), in_channels=num_channels).to(
        device
    )
    validate_checkpoint(
        checkpoint,
        model,
        num_channels=num_channels,
        model_name="SmallCNN",
        classes=list(expected_classes),
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model


def _softmax_dict(model, tensor_bchw, classes):
    logits = model(tensor_bchw)
    if logits.ndim != 2 or logits.shape[1] != len(classes):
        raise RuntimeError(
            f"Model output shape {tuple(logits.shape)} does not match "
            f"{len(classes)} classes."
        )
    if not torch.isfinite(logits).all():
        raise RuntimeError("Model produced non-finite logits.")
    probs = torch.softmax(logits, dim=1)[0]
    return {
        name: float(probs[index].item())
        for index, name in enumerate(classes)
    }, int(torch.argmax(probs).item())


class HierarchicalPredictor:
    """Two-level hierarchical classifier (Main -> Agriculture / Water)."""

    def __init__(
        self,
        main_model,
        agriculture_model,
        water_model,
        *,
        fine_classes=FINE_CLASSES,
        main_classes=MAIN_CLASSES,
        agriculture_classes=AGRICULTURE_CLASSES,
        water_classes=WATER_CLASSES,
        num_channels=CHANNELS,
        device="cpu",
    ):
        self.main_model = main_model.eval()
        self.agriculture_model = agriculture_model.eval()
        self.water_model = water_model.eval()
        self.fine_classes = list(fine_classes)
        self.main_classes = list(main_classes)
        self.agriculture_classes = list(agriculture_classes)
        self.water_classes = list(water_classes)
        self.num_channels = int(num_channels)
        self.device = torch.device(device)

    def predict(self, image_chw):
        """Predict fine-grained land cover for one CHW multispectral array."""
        image_tensor = preprocess_multispectral_array(
            image_chw,
            num_channels=self.num_channels,
        )
        batch_tensor = image_tensor.unsqueeze(0).to(self.device)

        with torch.no_grad():
            main_probs, main_idx = _softmax_dict(
                self.main_model, batch_tensor, self.main_classes
            )
            main_category = self.main_classes[main_idx]
            main_confidence = main_probs[main_category]

            agri_probs, agri_idx = _softmax_dict(
                self.agriculture_model, batch_tensor, self.agriculture_classes
            )
            water_probs, water_idx = _softmax_dict(
                self.water_model, batch_tensor, self.water_classes
            )

        if main_category == "Agriculture":
            routed_submodel = "agriculture"
            submodel_probs = agri_probs
            predicted_class = self.agriculture_classes[agri_idx]
            submodel_confidence = agri_probs[predicted_class]
        elif main_category == "Water":
            routed_submodel = "water"
            submodel_probs = water_probs
            predicted_class = self.water_classes[water_idx]
            submodel_confidence = water_probs[predicted_class]
        else:
            routed_submodel = None
            submodel_probs = None
            predicted_class = main_category
            submodel_confidence = None

        # Combine Level 1 and Level 2 probabilities into a calibrated 10-class
        # distribution summing to 1.0 across all original dataset classes.
        joint_probabilities = {}
        p_agri = main_probs["Agriculture"]
        p_water = main_probs["Water"]
        for class_name in self.fine_classes:
            if class_name in agri_probs:
                joint_probabilities[class_name] = p_agri * agri_probs[class_name]
            elif class_name in water_probs:
                joint_probabilities[class_name] = p_water * water_probs[class_name]
            else:
                joint_probabilities[class_name] = main_probs[class_name]

        return HierarchicalPredictionResult(
            predicted_class=predicted_class,
            confidence=joint_probabilities[predicted_class],
            main_category=main_category,
            main_confidence=main_confidence,
            routed_submodel=routed_submodel,
            submodel_confidence=submodel_confidence,
            probabilities=joint_probabilities,
            main_probabilities=main_probs,
            submodel_probabilities=submodel_probs,
        )

    def predict_file(self, image_path):
        """Load a GeoTIFF/.npy/.npz file and run hierarchical prediction."""
        image_chw = load_multispectral_image(image_path)
        return self.predict(image_chw)


def load_hierarchical_predictor(
    config_path=DEFAULT_HIERARCHICAL_CONFIG_PATH,
    main_checkpoint=None,
    agriculture_checkpoint=None,
    water_checkpoint=None,
    device="cpu",
):
    """Load the config and all three validated hierarchical checkpoints."""
    config = load_hierarchical_config(config_path)
    config_dir = Path(config_path).expanduser().resolve().parent

    num_channels = int(config["num_channels"])
    main_classes = list(config["main_classes"])
    agri_classes = list(config["submodels"]["agriculture"]["classes"])
    water_classes = list(config["submodels"]["water"]["classes"])
    fine_classes = list(config["fine_classes"])

    def _pick_path(override, config_value):
        if override is not None:
            return Path(override).expanduser()
        candidate = Path(config_value).expanduser()
        if candidate.is_absolute():
            return candidate
        in_config_dir = (config_dir / candidate).resolve()
        if in_config_dir.exists():
            return in_config_dir
        return resolve_config_path(config_value, base_dir=PROJECT_ROOT)

    main_path = _pick_path(main_checkpoint, config["main_checkpoint"])
    agri_path = _pick_path(
        agriculture_checkpoint,
        config["submodels"]["agriculture"]["checkpoint"],
    )
    water_path = _pick_path(
        water_checkpoint,
        config["submodels"]["water"]["checkpoint"],
    )

    torch_device = torch.device(device)
    main_model = _load_validated_checkpoint(
        main_path, main_classes, num_channels, torch_device
    )
    agri_model = _load_validated_checkpoint(
        agri_path, agri_classes, num_channels, torch_device
    )
    water_model = _load_validated_checkpoint(
        water_path, water_classes, num_channels, torch_device
    )

    return HierarchicalPredictor(
        main_model=main_model,
        agriculture_model=agri_model,
        water_model=water_model,
        fine_classes=fine_classes,
        main_classes=main_classes,
        agriculture_classes=agri_classes,
        water_classes=water_classes,
        num_channels=num_channels,
        device=torch_device,
    )


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Run Level 3 hierarchical prediction on one Sentinel-2 patch."
    )
    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="Path to a 13-band .tif, .npy, or .npz EuroSAT_MS image.",
    )
    parser.add_argument(
        "--config-path",
        type=Path,
        default=DEFAULT_HIERARCHICAL_CONFIG_PATH,
    )
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    predictor = load_hierarchical_predictor(
        config_path=args.config_path,
        device=args.device,
    )
    result = predictor.predict_file(args.input)
    payload = {
        "predicted_class": result.predicted_class,
        "confidence": result.confidence,
        "main_category": result.main_category,
        "main_confidence": result.main_confidence,
        "routed_submodel": result.routed_submodel,
        "submodel_confidence": result.submodel_confidence,
        "probabilities": result.probabilities,
        "main_probabilities": result.main_probabilities,
        "submodel_probabilities": result.submodel_probabilities,
    }
    print(json.dumps(payload, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
