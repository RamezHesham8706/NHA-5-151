import os
import shutil
import urllib.request
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware

from app.band_influence import compute_band_influence
from app.monitoring import PredictionMonitor
from app.multispectral import decode_multispectral_npy
from app.onnx_inference import (
    DEFAULT_ONNX_PATH,
    ONNX_PATH_ENV,
    load_onnx_predictor,
)
from app.schemas import (
    BandInfluenceItem,
    BandInfluenceResponse,
    HealthResponse,
    MonitorStatusResponse,
    PredictionRequest,
    PredictionResponse,
)


CHECKPOINT_ENV = "EUROSAT_MS_CHECKPOINT_PATH"
CHECKPOINT_URL_ENV = "EUROSAT_MS_CHECKPOINT_URL"
HIERARCHICAL_CONFIG_ENV = "EUROSAT_MS_HIERARCHICAL_CONFIG_PATH"
ALLOWED_ORIGINS_ENV = "EUROSAT_MS_ALLOWED_ORIGINS"
ONNX_NOTE = "onnxruntime: pca_smallcnn.onnx"
DEFAULT_CHECKPOINT_PATH = (
    Path(__file__).resolve().parents[1]
    / "notebooks"
    / "outputs"
    / "pca"
    / "phase3"
    / "models"
    / "pca_smallcnn_best.pth"
)


def _allowed_origins():
    """CORS origins, comma separated. A single "*" allows every browser origin."""
    raw = os.getenv(ALLOWED_ORIGINS_ENV, "*")
    origins = [item.strip() for item in raw.split(",") if item.strip()]
    return origins or ["*"]


def _download_checkpoint(url, destination):
    """Fetch the checkpoint once so a host without the git-ignored file still serves.

    The file is cached at its usual path, so later starts read it from disk.
    """
    destination = Path(destination)
    if destination.is_file():
        return destination

    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + ".part")
    with urllib.request.urlopen(url, timeout=180) as response:
        with temporary.open("wb") as handle:
            shutil.copyfileobj(response, handle)
    temporary.replace(destination)
    return destination


@asynccontextmanager
async def lifespan(application):
    application.state.predictor = None
    application.state.model_error = None
    application.state.model_detail = None
    application.state.model_mode = None
    application.state.monitor = PredictionMonitor.from_environment()

    hierarchical_config = os.getenv(HIERARCHICAL_CONFIG_ENV)
    checkpoint_path = os.getenv(CHECKPOINT_ENV)
    checkpoint_url = os.getenv(CHECKPOINT_URL_ENV)
    onnx_path = os.getenv(ONNX_PATH_ENV)

    if checkpoint_url and not checkpoint_path and not hierarchical_config:
        try:
            checkpoint_path = str(
                _download_checkpoint(checkpoint_url, DEFAULT_CHECKPOINT_PATH)
            )
        except Exception as exc:  # the API stays up and reports the reason
            application.state.model_error = (
                f"Checkpoint download from {CHECKPOINT_URL_ENV} failed: {exc}"
            )

    # The exported ONNX graph is the default: it needs neither torch nor
    # scikit-learn, which keeps a serverless bundle small. An explicit
    # checkpoint or hierarchical config still selects the torch path.
    use_onnx = (
        not hierarchical_config
        and not checkpoint_path
        and not checkpoint_url
        and (onnx_path or DEFAULT_ONNX_PATH.is_file())
    )

    try:
        if hierarchical_config:
            from src.hierarchical_predict import load_hierarchical_predictor

            application.state.predictor = load_hierarchical_predictor(
                config_path=hierarchical_config
            )
            application.state.model_mode = "hierarchical"
        elif use_onnx:
            application.state.predictor = load_onnx_predictor(
                onnx_path or DEFAULT_ONNX_PATH
            )
            application.state.model_mode = "flat"
            application.state.model_detail = ONNX_NOTE
        else:
            from app.inference import load_predictor

            application.state.predictor = load_predictor(
                checkpoint_path or DEFAULT_CHECKPOINT_PATH
            )
            application.state.model_mode = "flat"
    except Exception as exc:
        # A missing or rejected checkpoint must not take the service down:
        # /health reports it, /predict answers 503 with the same message.
        application.state.predictor = None
        application.state.model_error = (
            f"{type(exc).__name__}: {exc}"
        )

    yield


def create_app():
    application = FastAPI(
        title="EuroSAT-MS Prediction API",
        description="13-band multispectral land-cover predictions.",
        version="1.0.0",
        lifespan=lifespan,
    )

    application.add_middleware(
        CORSMiddleware,
        allow_origins=_allowed_origins(),
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["*"],
    )

    @application.get("/")
    def index():
        return {
            "service": "EuroSAT-MS prediction API",
            "model": "PCA SmallCNN (13 bands -> scaler -> 4 PCs)",
            "backend": application.state.model_detail or "unavailable",
            "docs": "/docs",
            "health": "/health",
        }

    @application.get("/health", response_model=HealthResponse)
    def health(request: Request):
        model_loaded = request.app.state.predictor is not None
        return HealthResponse(
            status="ok" if model_loaded else "degraded",
            model_loaded=model_loaded,
            detail=(
                request.app.state.model_error
                if not model_loaded
                else request.app.state.model_detail
            ),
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
