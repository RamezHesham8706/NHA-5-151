"""Hierarchy definitions and configuration helpers for EuroSAT-MS.

Defines the 2-level class taxonomy built strictly from the 10 actual EuroSAT
classes in ``src.dataset_ms.CLASS_NAMES``:
- Level 1 (Main): 7 broad classes (Agriculture, Forest, HerbaceousVegetation,
  Highway, Industrial, Residential, Water)
- Level 2A (Agriculture sub-model): AnnualCrop, Pasture, PermanentCrop
- Level 2B (Water sub-model): River, SeaLake
"""

import json
from pathlib import Path

from src.dataset_ms import CLASS_NAMES as EUROSAT_MS_CLASSES

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_HIERARCHICAL_CONFIG_PATH = (
    PROJECT_ROOT / "configs" / "hierarchical_config.json"
)

FINE_CLASSES = tuple(EUROSAT_MS_CLASSES)

AGRICULTURE_CLASSES = (
    "AnnualCrop",
    "Pasture",
    "PermanentCrop",
)

WATER_CLASSES = (
    "River",
    "SeaLake",
)

FINE_TO_MAIN = {
    "AnnualCrop": "Agriculture",
    "Forest": "Forest",
    "HerbaceousVegetation": "HerbaceousVegetation",
    "Highway": "Highway",
    "Industrial": "Industrial",
    "Pasture": "Agriculture",
    "PermanentCrop": "Agriculture",
    "Residential": "Residential",
    "River": "Water",
    "SeaLake": "Water",
}

MAIN_CLASSES = (
    "Agriculture",
    "Forest",
    "HerbaceousVegetation",
    "Highway",
    "Industrial",
    "Residential",
    "Water",
)

MAIN_TO_SUBMODEL = {
    "Agriculture": "agriculture",
    "Water": "water",
}

SUBMODEL_CLASSES = {
    "agriculture": AGRICULTURE_CLASSES,
    "water": WATER_CLASSES,
}


def validate_hierarchy_definition(
    fine_classes=FINE_CLASSES,
    main_classes=MAIN_CLASSES,
    fine_to_main=FINE_TO_MAIN,
    submodel_classes=SUBMODEL_CLASSES,
    main_to_submodel=MAIN_TO_SUBMODEL,
):
    """Validate that the hierarchy forms an exact partition of fine classes."""
    fine_set = set(fine_classes)
    if len(fine_set) != len(fine_classes) or not fine_classes:
        raise ValueError("fine_classes must be non-empty and unique.")

    main_set = set(main_classes)
    if len(main_set) != len(main_classes) or not main_classes:
        raise ValueError("main_classes must be non-empty and unique.")

    if set(fine_to_main) != fine_set:
        raise ValueError(
            "fine_to_main keys must match fine_classes exactly."
        )

    for fine_name, main_name in fine_to_main.items():
        if main_name not in main_set:
            raise ValueError(
                f"fine_to_main maps {fine_name!r} to unknown main class "
                f"{main_name!r}."
            )

    for main_name in main_classes:
        members = [
            fine_name
            for fine_name in fine_classes
            if fine_to_main[fine_name] == main_name
        ]
        if not members:
            raise ValueError(
                f"Main class {main_name!r} has no member fine classes."
            )
        if main_name in main_to_submodel:
            sub_key = main_to_submodel[main_name]
            sub_list = tuple(submodel_classes[sub_key])
            if tuple(members) != sub_list:
                raise ValueError(
                    f"Sub-model {sub_key!r} classes {sub_list} do not match "
                    f"members {tuple(members)} of {main_name!r}."
                )
        elif len(members) != 1 or members[0] != main_name:
            raise ValueError(
                f"Direct main class {main_name!r} without a sub-model must "
                f"map solely to itself; found {members}."
            )


def build_hierarchical_config(
    output_dir=PROJECT_ROOT / "outputs" / "hierarchical",
    splits_path=PROJECT_ROOT / "data" / "processed" / "splits.csv",
    num_channels=13,
    image_size=64,
    seed=42,
):
    """Build a serializable configuration dict for the hierarchical pipeline."""
    validate_hierarchy_definition()
    output_dir = Path(output_dir)
    splits_path = Path(splits_path)

    def _display_path(path):
        try:
            return path.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
        except ValueError:
            return str(path)

    return {
        "schema_version": 1,
        "pipeline": "multispectral",
        "model_name": "SmallCNN",
        "num_channels": int(num_channels),
        "image_size": int(image_size),
        "seed": int(seed),
        "fine_classes": list(FINE_CLASSES),
        "main_classes": list(MAIN_CLASSES),
        "fine_to_main": dict(FINE_TO_MAIN),
        "submodels": {
            "agriculture": {
                "main_category": "Agriculture",
                "classes": list(AGRICULTURE_CLASSES),
                "checkpoint": _display_path(
                    output_dir / "agriculture" / "best_model.pth"
                ),
            },
            "water": {
                "main_category": "Water",
                "classes": list(WATER_CLASSES),
                "checkpoint": _display_path(
                    output_dir / "water" / "best_model.pth"
                ),
            },
        },
        "main_checkpoint": _display_path(
            output_dir / "main" / "best_model.pth"
        ),
        "splits_path": _display_path(splits_path),
    }


def save_hierarchical_config(config, path=DEFAULT_HIERARCHICAL_CONFIG_PATH):
    """Write hierarchical configuration JSON to disk."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        json.dump(config, file, indent=2, ensure_ascii=False)
    return path


def load_hierarchical_config(path=DEFAULT_HIERARCHICAL_CONFIG_PATH):
    """Load and validate a hierarchical configuration JSON file."""
    path = Path(path).expanduser()
    if not path.is_file():
        raise FileNotFoundError(
            f"Hierarchical config file not found: {path}"
        )
    with path.open("r", encoding="utf-8") as file:
        config = json.load(file)

    submodels = config.get("submodels", {})
    if "agriculture" not in submodels or "water" not in submodels:
        raise ValueError(
            "Hierarchical config must define 'agriculture' and 'water' "
            "entries under 'submodels'."
        )

    submodel_classes = {
        key: tuple(spec["classes"]) for key, spec in submodels.items()
    }
    main_to_submodel = {
        spec["main_category"]: key for key, spec in submodels.items()
    }
    validate_hierarchy_definition(
        fine_classes=tuple(config["fine_classes"]),
        main_classes=tuple(config["main_classes"]),
        fine_to_main=dict(config["fine_to_main"]),
        submodel_classes=submodel_classes,
        main_to_submodel=main_to_submodel,
    )
    return config


def resolve_config_path(raw_path, base_dir=PROJECT_ROOT):
    """Resolve a path from hierarchical config relative to project root."""
    path = Path(raw_path).expanduser()
    if path.is_absolute():
        return path
    return (Path(base_dir) / path).resolve()
