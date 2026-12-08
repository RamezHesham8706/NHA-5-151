import base64
import io
import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.inference import convert_multispectral_tiff_to_npy


DEFAULT_API_URL = os.getenv(
    "EUROSAT_MS_API_URL",
    "http://127.0.0.1:8000",
).rstrip("/")


def _request_json(url, payload=None):
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"} if data else {},
        method="GET" if data is None else "POST",
    )
    with urllib.request.urlopen(request, timeout=10) as response:
        return json.loads(response.read().decode("utf-8"))


def _valid_shape(image, layout):
    if layout == "CHW":
        return image.shape == (13, 64, 64)
    return image.shape == (64, 64, 13)


def _show_monitoring(api_url):
    try:
        status = _request_json(f"{api_url}/monitor/status")
        st.caption(
            f"Monitoring window: {status['predictions_in_window']}/"
            f"{status['window_size']} predictions"
        )
        if status["alerts"]:
            for alert in status["alerts"]:
                st.warning(f"{alert['code']}: {alert['message']}")
        else:
            st.success("No active monitoring alerts.")
    except (
        urllib.error.URLError,
        TimeoutError,
        json.JSONDecodeError,
        KeyError,
    ) as exc:
        st.error(f"Cannot load monitoring status: {exc}")


st.set_page_config(page_title="EuroSAT-MS Predictor")
st.title("EuroSAT-MS Multispectral Prediction")
st.caption(
    "Upload a NumPy .npy array or a 13-band GeoTIFF in the same band order "
    "used for training. RGB images are not accepted or converted."
)

api_url = st.text_input("Prediction API URL", value=DEFAULT_API_URL).rstrip("/")
model_available = False
try:
    health = _request_json(f"{api_url}/health")
    model_available = bool(health.get("model_loaded"))
    if model_available:
        st.success("The 13-band model is available.")
    else:
        st.error(
            "Checkpoint unavailable. The API is running, but predictions "
            "cannot be made until its checkpoint is configured."
        )
        if health.get("detail"):
            st.caption(health["detail"])
except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
    st.error(f"Cannot reach the prediction API: {exc}")

_show_monitoring(api_url)

layout = st.selectbox("Array layout (for .npy uploads)", options=("CHW", "HWC"))
uploaded = st.file_uploader(
    "Upload a 13-band .npy or GeoTIFF file",
    type=("npy", "tif", "tiff"),
)

if (
    st.button("Predict", disabled=not model_available or uploaded is None)
    and uploaded is not None
):
    try:
        input_bytes = uploaded.getvalue()
        input_layout = layout
        if uploaded.name.lower().endswith((".tif", ".tiff")):
            input_bytes = convert_multispectral_tiff_to_npy(input_bytes)
            input_layout = "CHW"

        image = np.load(io.BytesIO(input_bytes), allow_pickle=False)
        if not isinstance(image, np.ndarray):
            raise ValueError("Upload a single NumPy .npy array, not an archive.")
        if image.dtype.kind not in "iuf":
            raise ValueError("The array must contain numeric values.")
        if not _valid_shape(image, input_layout):
            expected = (
                "(13, 64, 64)"
                if input_layout == "CHW"
                else "(64, 64, 13)"
            )
            raise ValueError(f"Expected {input_layout} shape {expected}.")
        if not np.isfinite(image).all():
            raise ValueError("The array contains NaN or infinite values.")
        if image.min() < 0:
            raise ValueError("The array contains negative values.")

        result = _request_json(
            f"{api_url}/predict",
            {
                "image_base64": base64.b64encode(
                    input_bytes
                ).decode("ascii"),
                "layout": input_layout,
            },
        )
        st.subheader(result["predicted_class"])
        st.metric("Confidence", f"{result['confidence']:.1%}")
        if result.get("model_mode") == "hierarchical" and result.get("main_category"):
            route_text = (
                f"Level 1: **{result['main_category']}** "
                f"({result['main_confidence']:.1%})"
            )
            if result.get("routed_submodel"):
                route_text += (
                    f" → Level 2 ({result['routed_submodel']} sub-model): "
                    f"**{result['predicted_class']}** "
                    f"({result['submodel_confidence']:.1%})"
                )
            else:
                route_text += " → Direct Level 1 class (no sub-model routing)"
            st.info(route_text)
        st.bar_chart(
            {
                "class": list(result["probabilities"]),
                "probability": list(result["probabilities"].values()),
            },
            x="class",
            y="probability",
            horizontal=True,
        )
        _show_monitoring(api_url)
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        st.error(f"Prediction request failed ({exc.code}): {detail}")
    except (urllib.error.URLError, TimeoutError, ValueError, OSError) as exc:
        st.error(f"Could not process the uploaded input: {exc}")
