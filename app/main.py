import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request

from app.band_influence import compute_band_influence
from app.inference import (
    decode_multispectral_npy,
    load_predictor,
)
from app.monitoring import PredictionMonitor
from app.schemas import (
    BandInfluenceItem,
    BandInfluenceResponse,
    HealthResponse,
    MonitorStatusResponse,
    PredictionRequest,
    PredictionResponse,
)
from src.hierarchical_predict import load_hierarchical_predictor


CHECKPOINT_ENV = "EUROSAT_MS_CHECKPOINT_PATH"
HIERARCHICAL_CONFIG_ENV = "EUROSAT_MS_HIERARCHICAL_CONFIG_PATH"
DEFAULT_CHECKPOINT_PATH = (
    Path(__file__).resolve().parents[1]
    / "notebooks"
    / "outputs"
    / "pca"
    / "phase3"
    / "models"
    / "pca_smallcnn_best.pth"
)
@asynccontextmanager
async def lifespan(application):
    application.state.predictor = None
    application.state.model_error = None
    application.state.model_mode = None
    application.state.monitor = PredictionMonitor.from_environment()

    hierarchical_config = os.getenv(HIERARCHICAL_CONFIG_ENV)
    checkpoint_path = os.getenv(CHECKPOINT_ENV)
    if hierarchical_config:
        application.state.predictor = load_hierarchical_predictor(
            config_path=hierarchical_config
        )
        application.state.model_mode = "hierarchical"
    else:
        application.state.predictor = load_predictor(
            checkpoint_path or DEFAULT_CHECKPOINT_PATH
        )
        application.state.model_mode = "flat"

    yield


def create_app():
    application = FastAPI(
        title="EuroSAT-MS Prediction API",
        description="13-band multispectral land-cover predictions.",
        version="1.0.0",
        lifespan=lifespan,
    )

    @application.get("/health", response_model=HealthResponse)
    def health(request: Request):
        model_loaded = request.app.state.predictor is not None
        return HealthResponse(
            status="ok" if model_loaded else "degraded",
            model_loaded=model_loaded,
            detail=request.app.state.model_error,
            model_mode=request.app.state.model_mode,
        )

    @application.post("/predict", response_model=PredictionResponse)
    def predict(payload: PredictionRequest, request: Request):
        try:
            image = decode_multispectral_npy(
                payload.image_base64,
                payload.layout,
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

        predictor = request.app.state.predictor
        if predictor is None:
            raise HTTPException(
                status_code=503,
                detail=request.app.state.model_error
                or "Prediction model is unavailable.",
            )

        try:
            result = predictor.predict(image)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

        request.app.state.monitor.record(
            result.predicted_class,
            result.confidence,
        )
        return PredictionResponse(
            predicted_class=result.predicted_class,
            confidence=result.confidence,
            low_confidence=(
                result.confidence
                < request.app.state.monitor.low_confidence_threshold
            ),
            probabilities=result.probabilities,
            model_mode=request.app.state.model_mode or "flat",
            main_category=getattr(result, "main_category", None),
            main_confidence=getattr(result, "main_confidence", None),
            routed_submodel=getattr(result, "routed_submodel", None),
            submodel_confidence=getattr(result, "submodel_confidence", None),
        )

    @application.post("/explain", response_model=BandInfluenceResponse)
    def explain(payload: PredictionRequest, request: Request):
        """Per-band influence for one tile: 1 + 13 forward passes, no gradients.

        This does not touch the monitoring window. /predict stays the single
        place a prediction is recorded.
        """
        try:
            image = decode_multispectral_npy(
                payload.image_base64,
                payload.layout,
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

        predictor = request.app.state.predictor
        if predictor is None:
            raise HTTPException(
                status_code=503,
                detail=request.app.state.model_error
                or "Prediction model is unavailable.",
            )

        try:
            report = compute_band_influence(predictor, image)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

        return BandInfluenceResponse(
            predicted_class=report.predicted_class,
            confidence=report.confidence,
            method=report.method,
            forward_passes=report.forward_passes,
            bands=[
                BandInfluenceItem(
                    band=band.band,
                    label=band.label,
                    wavelength_nm=band.wavelength_nm,
                    resolution_m=band.resolution_m,
                    drop=band.drop,
                )
                for band in report.bands
            ],
        )

    @application.get(
        "/monitor/status",
        response_model=MonitorStatusResponse,
    )
    def monitor_status(request: Request):
        return request.app.state.monitor.status()

    return application


app = create_app()
