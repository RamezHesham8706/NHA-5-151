"""Which bands carried a prediction.

For one tile the model scores normally. Then each band in turn is replaced by
its own per-tile mean, so that band carries no spatial information, and the
tile is scored again. The drop in the probability of the class the model chose
is that band's influence: 0 means the verdict does not depend on it, a large
drop means it does.

This costs 1 + 13 forward passes per tile. No gradients, no retraining, and it
works with whatever checkpoint the API already loads, flat or hierarchical.
"""

from dataclasses import dataclass

import numpy as np

from src.dataset_ms import SENTINEL2_BAND_ORDER


BAND_ORDER = tuple(SENTINEL2_BAND_ORDER)

# Sentinel-2 band centres and native ground sampling distance, matching
# outputs/sentinel2_band_information.csv and the mission specification.
BAND_DETAILS = {
    "B01": ("Coastal aerosol", 443, 60),
    "B02": ("Blue", 490, 10),
    "B03": ("Green", 560, 10),
    "B04": ("Red", 665, 10),
    "B05": ("Red edge 1", 705, 20),
    "B06": ("Red edge 2", 740, 20),
    "B07": ("Red edge 3", 783, 20),
    "B08": ("NIR", 842, 10),
    "B09": ("Water vapour", 945, 60),
    "B10": ("Cirrus", 1375, 60),
    "B11": ("SWIR 1", 1610, 20),
    "B12": ("SWIR 2", 2190, 20),
    "B8A": ("Narrow NIR", 865, 20),
}

METHOD = "mean_occlusion"
METHOD_NOTE = (
    "Each band is replaced with its own mean, the tile is re-scored, and the "
    "drop in the predicted-class probability is that band's influence."
)


@dataclass(frozen=True)
class BandInfluence:
    band: str
    label: str
    wavelength_nm: int
    resolution_m: int
    drop: float


@dataclass(frozen=True)
class BandInfluenceReport:
    predicted_class: str
    confidence: float
    method: str
    forward_passes: int
    bands: tuple


def compute_band_influence(predictor, image_chw):
    """Return the influence of each band on the model's own top class."""
    image = np.asarray(image_chw)
    if image.ndim != 3 or image.shape[0] != len(BAND_ORDER):
        raise ValueError(
            f"Expected a CHW array with {len(BAND_ORDER)} bands; "
            f"got shape {image.shape}."
        )

    baseline = predictor.predict(image_chw)
    predicted_class = baseline.predicted_class
    confidence = float(baseline.confidence)

    working = image.astype(np.float32, copy=True)
    bands = []
    for index, band in enumerate(BAND_ORDER):
        label, wavelength_nm, resolution_m = BAND_DETAILS[band]
        occluded = working.copy()
        occluded[index] = float(occluded[index].mean())
        result = predictor.predict(occluded)
        drop = confidence - float(result.probabilities[predicted_class])
        bands.append(
            BandInfluence(
                band=band,
                label=label,
                wavelength_nm=wavelength_nm,
                resolution_m=resolution_m,
                drop=round(drop, 6),
            )
        )

    return BandInfluenceReport(
        predicted_class=predicted_class,
        confidence=round(confidence, 6),
        method=METHOD,
        forward_passes=1 + len(bands),
        bands=tuple(bands),
    )
