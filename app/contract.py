"""Model contract constants that must not import torch.

A serverless deploy runs the exported ONNX graph with onnxruntime only, so the
band order and the class list live here instead of `src/dataset_ms.py`, which
imports torch. `tests/test_band_influence.py` keeps the two copies in sync.
"""

SENTINEL2_BAND_ORDER = (
    "B01",
    "B02",
    "B03",
    "B04",
    "B05",
    "B06",
    "B07",
    "B08",
    "B09",
    "B10",
    "B11",
    "B12",
    "B8A",
)

CLASS_NAMES = (
    "AnnualCrop",
    "Forest",
    "HerbaceousVegetation",
    "Highway",
    "Industrial",
    "Pasture",
    "PermanentCrop",
    "Residential",
    "River",
    "SeaLake",
)
