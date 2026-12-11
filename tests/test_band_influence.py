"""Tests for the per-band influence used by the band panel."""

from types import SimpleNamespace

import numpy as np
import pytest

from app.band_influence import BAND_ORDER, compute_band_influence


CLASSES = ("AnnualCrop", "Forest", "River")


class SpreadPredictor:
    """Stand-in model: confidence follows the spread of one band.

    Replacing that band with its own mean flattens the spread, so the stand-in
    collapses to zero confidence exactly when the driver band is occluded.
    """

    def __init__(self, driver="B08", predicted_class="River"):
        self.driver = driver
        self.predicted_class = predicted_class

    def predict(self, image_chw):
        image = np.asarray(image_chw, dtype=np.float32)
        spread = float(image[BAND_ORDER.index(self.driver)].std())
        confidence = spread / (spread + 100.0)
        probabilities = {name: 0.0 for name in CLASSES}
        probabilities[self.predicted_class] = confidence
        return SimpleNamespace(
            predicted_class=self.predicted_class,
            confidence=confidence,
            probabilities=probabilities,
        )


def _tile(seed=0):
    rng = np.random.default_rng(seed)
    return rng.integers(100, 4000, size=(13, 64, 64)).astype(np.float32)


def test_driver_band_carries_the_decision():
    report = compute_band_influence(SpreadPredictor("B08"), _tile())

    assert report.predicted_class == "River"
    assert report.forward_passes == 1 + len(BAND_ORDER)
    drops = {band.band: band.drop for band in report.bands}
    assert max(drops, key=drops.get) == "B08"
    assert drops["B08"] > 0.9 * report.confidence
    for band in BAND_ORDER:
        if band != "B08":
            assert abs(drops[band]) < 1e-6


def test_every_band_is_reported_once_in_file_order():
    report = compute_band_influence(SpreadPredictor("B11"), _tile(1))

    assert tuple(band.band for band in report.bands) == BAND_ORDER
    assert report.bands[-1].band == "B8A"
    assert all(band.wavelength_nm > 0 and band.resolution_m > 0 for band in report.bands)


def test_wrong_band_count_is_rejected():
    with pytest.raises(ValueError):
        compute_band_influence(SpreadPredictor(), np.zeros((12, 64, 64)))


def test_app_contract_matches_the_dataset_module():
    """app/contract.py exists so serverless runs skip torch; keep it in sync."""
    from app.contract import CLASS_NAMES as APP_CLASSES
    from app.contract import SENTINEL2_BAND_ORDER as APP_BANDS
    from src.dataset_ms import CLASS_NAMES, SENTINEL2_BAND_ORDER

    assert APP_BANDS == tuple(SENTINEL2_BAND_ORDER)
    assert APP_CLASSES == tuple(CLASS_NAMES)
