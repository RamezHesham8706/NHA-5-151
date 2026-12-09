import base64
import binascii
from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


class PredictionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    image_base64: str = Field(
        min_length=1,
        description=(
            "Standard base64 encoding of a NumPy .npy numeric array with "
            "shape 13x64x64 (CHW) or 64x64x13 (HWC)."
        ),
    )
    layout: Literal["CHW", "HWC"] = Field(
        default="CHW",
        description="Channel-first or channel-last array layout.",
    )

    @field_validator("image_base64")
    @classmethod
    def validate_base64(cls, value):
        try:
            base64.b64decode(value, validate=True)
        except (binascii.Error, ValueError) as exc:
            raise ValueError("image_base64 must contain valid base64.") from exc
        return value


class PredictionResponse(BaseModel):
    predicted_class: str
    confidence: float
    low_confidence: bool
    probabilities: dict[str, float]
    model_mode: Literal["flat", "hierarchical"] = "flat"
    main_category: str | None = None
    main_confidence: float | None = None
    routed_submodel: str | None = None
    submodel_confidence: float | None = None


class BandInfluenceItem(BaseModel):
    band: str
    label: str
    wavelength_nm: int
    resolution_m: int
    drop: float


class BandInfluenceResponse(BaseModel):
    predicted_class: str
    confidence: float
    method: Literal["mean_occlusion"] = "mean_occlusion"
    forward_passes: int
    bands: list[BandInfluenceItem]


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    model_loaded: bool
    detail: str | None = None
    model_mode: Literal["flat", "hierarchical"] | None = None


class PredictionRecord(BaseModel):
    timestamp: datetime
    predicted_class: str
    confidence: float


class MonitoringAlert(BaseModel):
    code: Literal["low_confidence_rate", "class_dominance"]
    message: str


class MonitorStatusResponse(BaseModel):
    window_size: int
    predictions_in_window: int
    low_confidence_threshold: float
    low_confidence_rate_threshold: float
    low_confidence_count: int
    low_confidence_rate: float
    dominance_threshold: float
    dominant_class: str | None
    dominant_class_rate: float
    latest_predictions: list[PredictionRecord]
    alerts: list[MonitoringAlert]
