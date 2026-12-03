"""Leakage-free dataset and DataLoader builders for hierarchical EuroSAT-MS.

Reuses ``src.dataset_ms`` for image discovery, 13-band GeoTIFF/.npy reading,
reflectance normalization, spatial-only augmentation, and persisted split I/O
so that Level 1 (Main) and Level 2 (Agriculture / Water) models train and
evaluate on the exact same train/validation/test partition.
"""

from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader

from src.dataset_ms import (
    EuroSATMSDataset,
    discover_samples,
    load_splits,
    resolve_data_dir,
    save_splits,
)
from src.hierarchical_config import (
    AGRICULTURE_CLASSES,
    FINE_CLASSES,
    FINE_TO_MAIN,
    MAIN_CLASSES,
    WATER_CLASSES,
)

STAGE_SPECS = {
    "main": {
        "target_classes": list(MAIN_CLASSES),
        "allowed_fine_classes": set(FINE_CLASSES),
        "label_mapper": lambda fine_name: FINE_TO_MAIN[fine_name],
    },
    "agriculture": {
        "target_classes": list(AGRICULTURE_CLASSES),
        "allowed_fine_classes": set(AGRICULTURE_CLASSES),
        "label_mapper": lambda fine_name: fine_name,
    },
    "water": {
        "target_classes": list(WATER_CLASSES),
        "allowed_fine_classes": set(WATER_CLASSES),
        "label_mapper": lambda fine_name: fine_name,
    },
    "fine": {
        "target_classes": list(FINE_CLASSES),
        "allowed_fine_classes": set(FINE_CLASSES),
        "label_mapper": lambda fine_name: fine_name,
    },
}


def resolve_or_create_splits(samples, data_dir, splits_path=None, seed=42):
    """Load persisted 70/15/15 splits or create stratified splits once."""
    if splits_path is not None and Path(splits_path).is_file():
        train_idx, val_idx, test_idx = load_splits(
            samples,
            data_dir,
            splits_path,
        )
    else:
        labels = [label for _, label, _ in samples]
        indices = np.arange(len(samples))
        train_idx, rest_idx = train_test_split(
            indices,
            test_size=0.30,
            random_state=seed,
            stratify=labels,
        )
        rest_labels = [labels[i] for i in rest_idx]
        val_idx, test_idx = train_test_split(
            rest_idx,
            test_size=0.50,
            random_state=seed,
            stratify=rest_labels,
        )
        if splits_path is not None:
            save_splits(
                samples,
                train_idx,
                val_idx,
                test_idx,
                splits_path,
                data_dir=data_dir,
            )

    assert_disjoint_splits(samples, train_idx, val_idx, test_idx)
    return train_idx, val_idx, test_idx


def assert_disjoint_splits(samples, train_idx, val_idx, test_idx):
    """Verify zero index or file-path overlap between train, val, and test."""
    train_set = set(int(i) for i in train_idx)
    val_set = set(int(i) for i in val_idx)
    test_set = set(int(i) for i in test_idx)

    if not train_set or not val_set or not test_set:
        raise ValueError("Train, validation, and test splits must all be non-empty.")

    if not (
        train_set.isdisjoint(val_set)
        and train_set.isdisjoint(test_set)
        and val_set.isdisjoint(test_set)
    ):
        raise ValueError("Data leakage detected: overlapping indices across splits.")

    train_paths = {Path(samples[i][0]).resolve() for i in train_set}
    val_paths = {Path(samples[i][0]).resolve() for i in val_set}
    test_paths = {Path(samples[i][0]).resolve() for i in test_set}
    if not (
        train_paths.isdisjoint(val_paths)
        and train_paths.isdisjoint(test_paths)
        and val_paths.isdisjoint(test_paths)
    ):
        raise ValueError("Data leakage detected: overlapping file paths across splits.")


def build_stage_samples_and_splits(
    samples,
    train_idx,
    val_idx,
    test_idx,
    stage,
):
    """Filter and remap dataset samples for a given hierarchy stage.

    All indices are filtered strictly within their original split so no
    validation or test sample can ever leak into a sub-model's training set.
    """
    if stage not in STAGE_SPECS:
        raise ValueError(
            f"Unknown hierarchy stage {stage!r}; expected one of {sorted(STAGE_SPECS)}"
        )

    spec = STAGE_SPECS[stage]
    allowed_fine = spec["allowed_fine_classes"]
    mapper = spec["label_mapper"]

    present_fine = {class_name for _, _, class_name in samples}
    missing_fine = allowed_fine - present_fine
    if missing_fine:
        raise ValueError(
            f"Stage {stage!r} requires classes {sorted(allowed_fine)}, "
            f"but dataset is missing: {sorted(missing_fine)}"
        )

    target_classes = list(spec["target_classes"])
    class_to_idx = {name: idx for idx, name in enumerate(target_classes)}

    split_lookup = {}
    for split_name, indices in (
        ("train", train_idx),
        ("val", val_idx),
        ("test", test_idx),
    ):
        for idx in indices:
            split_lookup[int(idx)] = split_name

    stage_samples = []
    stage_splits = {"train": [], "val": [], "test": []}

    for orig_idx, (path, _orig_label, fine_name) in enumerate(samples):
        if fine_name not in allowed_fine:
            continue
        target_name = mapper(fine_name)
        target_label = class_to_idx[target_name]
        new_idx = len(stage_samples)
        stage_samples.append((path, target_label, target_name))
        stage_splits[split_lookup[orig_idx]].append(new_idx)

    stage_train = np.asarray(stage_splits["train"], dtype=np.int64)
    stage_val = np.asarray(stage_splits["val"], dtype=np.int64)
    stage_test = np.asarray(stage_splits["test"], dtype=np.int64)
    assert_disjoint_splits(stage_samples, stage_train, stage_val, stage_test)

    return stage_samples, stage_train, stage_val, stage_test, target_classes


def get_hierarchical_loaders(
    stage,
    data_dir=None,
    batch_size=32,
    seed=42,
    num_workers=0,
    num_channels=13,
    splits_path=None,
):
    """Build train/val/test DataLoaders for ``main``, ``agriculture``, ``water``, or ``fine``."""
    resolved_dir = resolve_data_dir(data_dir)
    samples, _ = discover_samples(resolved_dir)
    train_idx, val_idx, test_idx = resolve_or_create_splits(
        samples,
        resolved_dir,
        splits_path=splits_path,
        seed=seed,
    )
    (
        stage_samples,
        stage_train,
        stage_val,
        stage_test,
        target_classes,
    ) = build_stage_samples_and_splits(
        samples,
        train_idx,
        val_idx,
        test_idx,
        stage=stage,
    )

    train_dataset = EuroSATMSDataset(
        stage_samples,
        stage_train,
        num_channels=num_channels,
        augment=True,
    )
    val_dataset = EuroSATMSDataset(
        stage_samples,
        stage_val,
        num_channels=num_channels,
        augment=False,
    )
    test_dataset = EuroSATMSDataset(
        stage_samples,
        stage_test,
        num_channels=num_channels,
        augment=False,
    )

    use_pin_memory = torch.cuda.is_available()
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=use_pin_memory,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=use_pin_memory,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=use_pin_memory,
    )
    return train_loader, val_loader, test_loader, target_classes
