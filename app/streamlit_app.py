"""Verdict page: one tile, one prediction, and the bands behind it.

The page is one screen: the verdict with its confidence, the influence of each
of the 13 bands on that verdict, the ten class scores, the monitoring state,
and a quiet reference strip of the ten training classes at the bottom.
"""

import base64
import io
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import streamlit as st
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.band_influence import BAND_DETAILS, BAND_ORDER
from app.inference import convert_multispectral_tiff_to_npy
from src.dataset_ms import SENTINEL2_BAND_ORDER


DEFAULT_API_URL = "http://127.0.0.1:8000"
API_URL_SECRET_KEY = "API_URL"
ASSET_DIR = Path(__file__).resolve().parent / "assets" / "classes"
TRAINING_CLASSES = (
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

# White to dark green, three stops, interpolated linearly in the influence
# ratio. The same stops draw the swatches and the legend, so they cannot drift.
RAMP = ((0.0, (255, 255, 255)), (0.5, (0x2C, 0x7A, 0x57)), (1.0, (0x0E, 0x3B, 0x2E)))

CSS = """
<style>
html, body, [class*="st-"], .stApp {
  font-family: Inter, -apple-system, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
  -webkit-font-smoothing: antialiased;
}
.stApp, [data-testid="stAppViewContainer"] { background: #FAF8F3 !important; color: #17251F !important; }
.stApp, .stApp * { color-scheme: light; }
.stMarkdown, .stMarkdown p, .stMarkdown li, .stMarkdown h1, .stMarkdown h2,
.stMarkdown span, .stMarkdown div { color: #17251F; }
[data-testid="stWidgetLabel"] p, [data-testid="stWidgetLabel"] label { color: #98A29B !important; }
header[data-testid="stHeader"], #MainMenu, footer { display: none; }
.block-container { padding: 0.3rem 2.6rem 0.4rem; max-width: 1480px; }
[data-testid="stVerticalBlock"] { gap: 1rem !important; }
[data-testid="stHorizontalBlock"] { gap: 1.25rem !important; }
/* Streamlit pulls every markdown block up by 16px; that was closing the gap
   between the cards, so neutralise it here. */
[data-testid="stMarkdownContainer"] { margin-bottom: 0 !important; }
.mono { font-variant-numeric: tabular-nums; }
.card { background: #fff; border: 1px solid #EAE5D9; border-radius: 18px;
  box-shadow: 0 1px 2px rgba(23,37,31,.04), 0 12px 28px -22px rgba(23,37,31,.2); }

/* header */
.hdr { display: flex; align-items: center; gap: 12px; padding: 6px 2px 2px; }
.mark { width: 24px; height: 24px; border-radius: 7px;
  background: linear-gradient(135deg, #FFFFFF, #2C7A57 55%, #0E3B2E);
  box-shadow: 0 0 0 1px rgba(23,37,31,.10); }
.word { font-size: 14.5px; font-weight: 600; letter-spacing: -.01em; }
.sub { font-size: 11.5px; color: #8B948D; }
.hdr .right { margin-left: auto; }
.status { height: 30px; padding: 0 13px; border-radius: 15px; background: #EAF2ED;
  color: #14503F; font-size: 11.5px; font-weight: 600; display: inline-flex;
  align-items: center; gap: 7px; }
.status.warn { background: #FCF3E9; color: #8A5A25; }
.status i { width: 6px; height: 6px; border-radius: 50%; background: #2F9E6B; }
.status.warn i { background: #B9722F; }

/* hero */
.hero { padding: 14px 22px; display: flex; gap: 20px; }
.tilebox { width: 86px; flex: none; }
.tilebox img { width: 86px; height: 86px; border-radius: 12px; display: block;
  image-rendering: pixelated; }
.tilebox .f { font-size: 11px; font-weight: 600; margin-top: 8px; word-break: break-all; }
.tilebox .m { font-size: 9px; color: #8B948D; margin-top: 2px; }
.mid { flex: 1; min-width: 0; }
.eyebrow { font-size: 9.5px; font-weight: 700; letter-spacing: .16em; color: #B9722F; }
.hero h1 { font-size: 28px; font-weight: 600; letter-spacing: -.03em; line-height: 1.05;
  margin: 6px 0 0; }
.line { font-size: 11.5px; color: #5C6A63; margin-top: 6px; }
.line b { color: #17251F; font-weight: 600; }
.meter { margin-top: 11px; }
.segs { display: flex; gap: 3px; position: relative; }
.segs i { flex: 1; height: 11px; border-radius: 2px; background: #EDEAE1; }
.segs i.on { background: #14503F; }
.segs i.on.soft { background: #3E7D68; }
.thr { position: absolute; top: -7px; width: 2px; height: 25px; background: #B9722F;
  border-radius: 1px; }
.thrl { position: absolute; top: 24px; transform: translateX(-50%); font-size: 9.5px;
  color: #B9722F; font-weight: 600; white-space: nowrap; }
.mends { display: flex; justify-content: space-between; font-size: 9.5px; color: #98A29B;
  margin-top: 7px; }
.chips { display: flex; gap: 7px; margin-top: 10px; flex-wrap: wrap; }
.c1 { height: 24px; padding: 0 10px; border-radius: 12px; background: #EAF2ED;
  color: #14503F; font-size: 10.5px; font-weight: 600; display: inline-flex;
  align-items: center; gap: 5px; }
.c1.alert { background: #FCF3E9; color: #8A5A25; }
.c1 i { width: 5px; height: 5px; border-radius: 50%; background: #2F9E6B; }
.c1.alert i { background: #B9722F; }
.c2 { height: 24px; padding: 0 10px; border-radius: 12px; border: 1px solid #E4DFD3;
  color: #5C6A63; font-size: 10.5px; display: inline-flex; align-items: center; }
.stats { width: 208px; flex: none; display: flex; flex-direction: column; gap: 7px; }
.stat { background: #F6F3EA; border-radius: 11px; padding: 9px 13px; }
.stat b { font-size: 16.5px; font-weight: 600; letter-spacing: -.02em; }
.stat span { display: block; font-size: 10px; color: #8B948D; margin-top: 1px; }

/* cards */
.pad { padding: 12px 22px; }
.ch { display: flex; align-items: baseline; margin-bottom: 7px; }
.ch h2 { font-size: 12.5px; font-weight: 600; margin: 0; }
.ch span { margin-left: auto; font-size: 10px; color: #98A29B; }

/* band card */
.bh { display: flex; align-items: baseline; margin-bottom: 2px; }
.bh h2 { font-size: 13px; font-weight: 600; margin: 0; }
.bh .note { margin-left: auto; font-size: 10px; color: #98A29B; }
.bh .note b { color: #5C6A63; font-weight: 600; }
.strip { display: flex; gap: 9px; margin-top: 9px; }
.bcell { flex: 1; min-width: 0; }
.bcell .v { font-size: 11.5px; font-weight: 600; margin-bottom: 5px; }
.bcell .sw { height: 22px; border-radius: 6px; border: 1px solid rgba(23,37,31,.07); }
.bcell .n { font-size: 10.5px; font-weight: 600; margin-top: 6px; }
.bcell .d { font-size: 9px; color: #98A29B; margin-top: 1px; white-space: nowrap; }
.lg { margin-left: auto; display: flex; align-items: center; gap: 8px; font-size: 9.5px;
  color: #8B948D; }
.lg .ramp { width: 88px; height: 6px; border-radius: 3px; }
.legend { display: flex; align-items: center; gap: 10px; margin-top: 7px; font-size: 10px;
  color: #98A29B; }
.legend .ramp { width: 130px; height: 7px; border-radius: 4px; border: 1px solid #EAE5D9; }
.legend .ord { margin-left: auto; }

/* probabilities */
.prow { display: flex; align-items: center; gap: 11px; height: 14px; font-size: 11.5px;
  color: #3D4A43; }
.prow .n { width: 172px; }
.prow .b { flex: 1; height: 6px; background: #F1EEE5; border-radius: 3px; overflow: hidden; }
.prow .b i { display: block; height: 100%; background: #C7D2CB; }
.prow .v { width: 44px; text-align: right; font-size: 11px; color: #6B776F; }
.prow.top { background: #F1F6F2; margin: -2px -10px; padding: 2px 10px; border-radius: 7px; }
.prow.top .n { font-weight: 600; color: #14503F; }
.prow.top .b i { background: #14503F; }
.prow.top .v { color: #14503F; font-weight: 600; }

/* monitoring */
.mrow { display: flex; font-size: 11px; color: #5C6A63; padding: 5px 0;
  border-bottom: 1px solid #F1EDE3; }
.mrow b { margin-left: auto; font-weight: 600; color: #17251F; }
.alert { margin-top: 12px; background: #FCF3E9; border: 1px solid #F0D9BF; border-radius: 10px;
  padding: 8px 11px; display: flex; gap: 9px; align-items: center; }
.alert .tag { background: #B9722F; color: #fff; font-size: 9px; font-weight: 700;
  letter-spacing: .06em; padding: 3px 6px; border-radius: 5px; flex: none; }
.alert .tx { font-size: 10.5px; color: #7A5327; }
.recent { display: flex; align-items: flex-end; gap: 5px; height: 22px; margin-top: 9px; }
.recent i { flex: 1; background: #DCE4DE; border-radius: 1px; }
.recent i.lo { background: #E3B98A; }

/* reference strip */
.rhead { display: flex; align-items: baseline; margin-bottom: 6px; }
.rhead .l { font-size: 10px; font-weight: 600; letter-spacing: .14em; color: #8B948D; }
.rhead .r { margin-left: auto; font-size: 10px; color: #98A29B; }
.rrow { display: flex; justify-content: space-between; gap: 4px; }
.rtile { width: 34px; }
.rtile img { width: 34px; height: 34px; border-radius: 4px; display: block;
  image-rendering: pixelated; border: 1px solid #E7E2D6; opacity: .9; }
.rtile span { display: block; font-size: 7.2px; letter-spacing: -.01em; white-space: nowrap; color: #8B948D; margin-top: 3px;
  line-height: 1.15; }
.rtile.on img { border: 2px solid #14503F; opacity: 1; }
.rtile.on span { color: #14503F; font-weight: 600; }

.foot { text-align: center; font-size: 10.5px; color: #98A29B; padding: 0; }
.foot b { color: #5C6A63; font-weight: 600; }
.empty { padding: 34px 24px; text-align: center; }
.empty h2 { font-size: 15px; font-weight: 600; margin: 0 0 6px; }
.empty p { font-size: 11.5px; color: #8B948D; margin: 0; }

/* empty state */
.placeholder { width: 82px; height: 82px; border-radius: 12px; border: 1px dashed #D8D2C4;
  background: #FBFAF6; display: flex; align-items: center; justify-content: center;
  text-align: center; font-size: 9px; color: #A9B3AC; line-height: 1.3; padding: 8px; }
.dash { color: #BFC8C2; font-weight: 600; }
.sw.blank { background: #FCFBF8; border: 1px dashed #E2DDD1; }
/* widgets */
div[data-testid="stFileUploaderDropzone"] { padding: 5px 10px; border: 1px dashed #D8D2C4;
  border-radius: 12px; background: #FFFFFF !important; min-height: 0; }
[data-testid="stFileUploaderDropzone"]:hover { border-color: #2C7A57; }
[data-testid="stFileUploaderDropzone"] span,
[data-testid="stFileUploaderDropzone"] small,
[data-testid="stFileUploaderDropzone"] p { color: #8B948D !important; }
[data-testid="stFileChip"] { background: #F6F3EA !important; }
[data-testid="stFileChip"] * { color: #17251F !important; }
[data-testid="stFileChip"] svg { fill: #14503F !important; }
/* The add-files control is an icon-only button whose glyph is a Material
   ligature, which renders as the bare word "add" when the icon font is missing.
   The glyph is hidden and the button carries a text label instead, so it stays
   visible and readable in either theme. */
[data-testid="stFileUploaderDropzone"] button[data-testid="stBaseButton-borderlessIcon"] {
  background: #EAF2ED !important; border-radius: 9px; padding: 4px 10px; min-width: 0; }
[data-testid="stFileUploaderDropzone"] button[data-testid="stBaseButton-borderlessIcon"] span[data-testid="stIconMaterial"] {
  display: none; }
[data-testid="stFileUploaderDropzone"] button[data-testid="stBaseButton-borderlessIcon"]::after {
  content: "Replace file"; font-size: 11px; font-weight: 600; color: #14503F; white-space: nowrap; }
[data-testid="stIconMaterial"] { display: none; }
div[data-testid="stFileUploaderDropzone"] span, div[data-testid="stFileUploaderDropzone"] small {
  font-size: 11px; color: #8B948D; }
div[data-testid="stWidgetLabel"] p { font-size: 10px; letter-spacing: .12em;
  color: #98A29B; font-weight: 600; }
[data-testid="stSelectbox"] div[data-baseweb="select"] > div { border-radius: 10px;
  border-color: #E4DFD3; background: #FFFFFF !important; color: #17251F !important;
  font-size: 12px; min-height: 38px; }
[data-testid="stSelectbox"] div[data-baseweb="select"] svg { fill: #5C6A63 !important; }
[data-baseweb="popover"] ul { background: #FFFFFF !important; }
[data-baseweb="popover"] li { color: #17251F !important; }
[data-testid="stExpander"] details { border: 1px solid #E4DFD3; border-radius: 12px;
  background: #fff; }
[data-testid="stExpander"] summary p { font-size: 11.5px; color: #5C6A63; }
[data-testid="stTextInput"] input { border-radius: 10px; font-size: 12px; background: #FFFFFF !important;
  color: #17251F !important; -webkit-text-fill-color: #17251F !important; }
</style>
"""


def _markdown(html):
    """Render HTML with every newline and indent collapsed.

    Streamlit parses markdown before it inserts the HTML, so an indented line
    inside a template would be read as a code block instead of markup.
    """
    st.markdown(re.sub(r"\s+", " ", html).strip(), unsafe_allow_html=True)


def _request_json(url, payload=None, timeout=30):
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"} if data else {},
        method="GET" if data is None else "POST",
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def _probe_health(api_url, timeout):
    """One /health call: (reachable, payload, error text)."""
    try:
        return True, _request_json(f"{api_url}/health", timeout=timeout), None
    except urllib.error.HTTPError as exc:
        return True, None, f"The API answered HTTP {exc.code}."
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError) as exc:
        return False, None, str(exc)


def _secret_api_url():
    """The API address set in Streamlit secrets (Community Cloud: app Secrets)."""
    try:
        value = st.secrets[API_URL_SECRET_KEY]
    except Exception:  # no secrets file locally, or the key is not set
        return None
    value = str(value).strip()
    return value or None


def _resolve_api_url():
    """Secrets first, then environment, then the local default."""
    for candidate in (
        _secret_api_url(),
        os.getenv("API_URL"),
        os.getenv("EUROSAT_MS_API_URL"),
    ):
        if not candidate:
            continue
        candidate = candidate.strip().rstrip("/")
        if not candidate.startswith(("http://", "https://")):
            candidate = "https://" + candidate
        return candidate
    return DEFAULT_API_URL


def _model_label(detail, model_mode):
    """Model name straight from /health, so no card can claim another backend."""
    if detail:
        return detail
    if model_mode == "hierarchical":
        return "Hierarchical SmallCNN"
    return "PCA SmallCNN (ONNX)"


def _connection_notice(title, detail):
    return (
        '<div class="card pad"><div class="ch"><h2>API connection</h2>'
        '<span>setup</span></div>'
        f'<div class="alert"><div class="tag">{title}</div>'
        f'<div class="tx">{detail}</div></div></div>'
    )


def _valid_shape(image, layout):
    if layout == "CHW":
        return image.shape == (13, 64, 64)
    return image.shape == (64, 64, 13)


def _influence_color(ratio):
    ratio = max(0.0, min(1.0, ratio))
    for index in range(len(RAMP) - 1):
        low, low_rgb = RAMP[index]
        high, high_rgb = RAMP[index + 1]
        if ratio <= high or index == len(RAMP) - 2:
            span = high - low
            blend = 0.0 if span <= 0 else (ratio - low) / span
            blend = max(0.0, min(1.0, blend))
            rgb = tuple(
                round(low_rgb[channel] + (high_rgb[channel] - low_rgb[channel]) * blend)
                for channel in range(3)
            )
            return "#%02X%02X%02X" % rgb
    return "#%02X%02X%02X" % RAMP[-1][1]


def _legend_gradient():
    stops = ",".join(_influence_color(value) for value in (0.0, 0.25, 0.5, 0.75, 1.0))
    return "linear-gradient(90deg,%s)" % stops


def _data_uri(path):
    return "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode("ascii")


def _preview_uri(image_chw):
    """False-colour composite: NIR, red, green from the uploaded array."""
    array = np.asarray(image_chw, dtype=np.float32)
    index = {name: position for position, name in enumerate(SENTINEL2_BAND_ORDER)}
    channels = []
    for band in ("B08", "B04", "B03"):
        values = array[index[band]]
        low, high = np.percentile(values, 2), np.percentile(values, 98)
        if high <= low:
            high = low + 1e-6
        channels.append(np.clip((values - low) / (high - low), 0.0, 1.0))
    rgb = (np.dstack(channels) * 255).astype(np.uint8)
    picture = Image.fromarray(rgb, mode="RGB").resize((256, 256), Image.NEAREST)
    buffer = io.BytesIO()
    picture.save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


@st.cache_data(show_spinner=False, max_entries=16)
def _analyse(api_url, file_bytes, layout):
    """One predict call and one explain call per uploaded tile, then cached."""
    payload = {
        "image_base64": base64.b64encode(file_bytes).decode("ascii"),
        "layout": layout,
    }

    started = time.perf_counter()
    prediction = _request_json(f"{api_url}/predict", payload)
    predict_ms = (time.perf_counter() - started) * 1000.0

    explain = None
    explain_ms = None
    explain_error = None
    try:
        started = time.perf_counter()
        explain = _request_json(f"{api_url}/explain", payload)
        explain_ms = (time.perf_counter() - started) * 1000.0
    except urllib.error.HTTPError as exc:
        if exc.code != 404:
            explain_error = f"Band influence unavailable ({exc.code})."
    except (urllib.error.URLError, TimeoutError):
        explain_error = "Band influence unavailable: the API did not answer."

    image = np.load(io.BytesIO(file_bytes), allow_pickle=False)
    if layout == "HWC":
        image = np.transpose(image, (2, 0, 1))

    return {
        "prediction": prediction,
        "explain": explain,
        "explain_error": explain_error,
        "predict_ms": predict_ms,
        "explain_ms": explain_ms,
        "preview": _preview_uri(image),
    }


def _empty_hero_html(band_count, class_count, monitored, window, threshold):
    return f"""
<div class="card hero">
  <div class="tilebox">
    <div class="placeholder">no tile loaded</div>
    <div class="m" style="margin-top:8px">13 bands · 64 × 64</div>
  </div>
  <div class="mid">
    <div class="eyebrow">PREDICTION</div>
    <h1 class="dash">Awaiting a tile</h1>
    <div class="line">Upload a 13-band .npy array or a GeoTIFF above. The page then fills
      in the verdict, the band influence, the class scores and the monitoring state.</div>
    {_meter_html(0.0, threshold)}
    <div class="chips">
      <div class="c2">No prediction yet</div>
      <div class="c2">{class_count} training classes</div>
    </div>
  </div>
  <div class="stats">
    <div class="stat"><b>{band_count}</b><span>bands per tile</span></div>
    <div class="stat"><b>{class_count}</b><span>training classes</span></div>
    <div class="stat"><b class="mono">{monitored} / {window}</b><span>in the monitoring window</span></div>
  </div>
</div>
"""


def _empty_band_html():
    cells = []
    for band in BAND_ORDER:
        label, wavelength_nm, resolution_m = BAND_DETAILS[band]
        cells.append(
            f'<div class="bcell"><div class="v dash mono">–</div>'
            f'<div class="sw blank"></div>'
            f'<div class="n">{band}</div>'
            f'<div class="d">{wavelength_nm} nm · {resolution_m} m</div></div>'
        )
    return f"""
<div class="card pad">
  <div class="bh">
    <h2>Band influence on this prediction</h2>
    <div class="note">appears once a tile is scored</div>
    <div class="lg"><span>no influence</span>
      <span class="ramp" style="background:{_legend_gradient()}"></span>
      <span>strongest</span></div>
  </div>
  <div class="strip">{"".join(cells)}</div>
</div>
"""


def _empty_probabilities_html():
    rows = "".join(
        f'<div class="prow"><div class="n">{name}</div>'
        f'<div class="b"><i style="width:0"></i></div>'
        f'<div class="v dash mono">–</div></div>'
        for name in TRAINING_CLASSES
    )
    return (
        '<div class="card pad"><div class="ch"><h2>Class probabilities</h2>'
        '<span>softmax · 10 classes · sorted</span></div>'
        + rows
        + "</div>"
    )


def _meter_html(confidence, threshold):
    filled = int(round(max(0.0, min(1.0, confidence)) * 20))
    segments = []
    for index in range(20):
        if index < filled:
            segments.append('<i class="on soft"></i>' if confidence < threshold else '<i class="on"></i>')
        else:
            segments.append("<i></i>")
    position = max(0.0, min(1.0, threshold)) * 100.0
    return (
        '<div class="meter"><div class="segs">'
        + "".join(segments)
        + f'<div class="thr" style="left:{position:.1f}%"></div>'
        + f'<div class="thrl" style="left:{position:.1f}%">alert threshold {threshold:.2f}</div>'
        + '</div><div class="mends"><span>0.00</span><span>1.00</span></div></div>'
    )


def _hero_html(prediction, preview, filename, meta, threshold, latency, model_label):
    predicted = prediction["predicted_class"]
    confidence = float(prediction["confidence"])
    above = confidence >= threshold
    chip = (
        '<div class="c1"><i></i>Above threshold</div>'
        if above
        else '<div class="c1 alert"><i></i>Below threshold</div>'
    )
    mode = prediction.get("model_mode", "flat")
    mode_text = model_label
    route = ""
    if mode == "hierarchical" and prediction.get("main_category"):
        route = (
            f'<div class="line">Level 1: <b>{prediction["main_category"]}</b> '
            f'({float(prediction.get("main_confidence") or 0.0):.1%})'
        )
        if prediction.get("routed_submodel"):
            route += (
                f' → {prediction["routed_submodel"]} sub-model: '
                f'<b>{predicted}</b> ({float(prediction.get("submodel_confidence") or 0.0):.1%})'
            )
        else:
            route += " → direct Level 1 class"
        route += "</div>"
    return f"""
<div class="card hero">
  <div class="tilebox">
    <img src="{preview}" alt="false colour tile">
    <div class="f">{filename}</div>
    <div class="m">{meta}</div>
  </div>
  <div class="mid">
    <div class="eyebrow">PREDICTION</div>
    <h1>{predicted}</h1>
    <div class="line">Confidence <b>{confidence:.3f}</b> · one tile, one label,
      ten class scores</div>
    {route}
    {_meter_html(confidence, threshold)}
    <div class="chips">
      {chip}
      <div class="c2">{mode_text}</div>
      <div class="c2">{latency:.0f} ms</div>
    </div>
  </div>
</div>
"""


def _band_card_html(explain):
    bands = explain["bands"]
    strongest = max((float(band["drop"]) for band in bands), default=0.0)
    cells = []
    for band in bands:
        drop = float(band["drop"])
        ratio = drop / strongest if strongest > 0 else 0.0
        cells.append(
            f'<div class="bcell" title="{band["label"]}: {drop:.3f}">'
            f'<div class="v mono">{drop:.2f}</div>'
            f'<div class="sw" style="background:{_influence_color(ratio)}"></div>'
            f'<div class="n">{band["band"]}</div>'
            f'<div class="d">{band["wavelength_nm"]} nm · {band["resolution_m"]} m</div>'
            "</div>"
        )
    return f"""
<div class="card pad">
  <div class="bh">
    <h2>Band influence on this prediction</h2>
    <div class="note">drop in <b>{explain["predicted_class"]}</b> probability ·
      {explain["forward_passes"]} forward passes, no gradients</div>
    <div class="lg"><span>no influence</span>
      <span class="ramp" style="background:{_legend_gradient()}"></span>
      <span>strongest</span></div>
  </div>
  <div class="strip">{"".join(cells)}</div>
</div>
"""


def _probabilities_html(prediction):
    scores = sorted(
        prediction["probabilities"].items(), key=lambda item: item[1], reverse=True
    )
    rows = []
    for position, (name, value) in enumerate(scores):
        css = "prow top" if position == 0 else "prow"
        rows.append(
            f'<div class="{css}"><div class="n">{name}</div>'
            f'<div class="b"><i style="width:{value * 100:.1f}%"></i></div>'
            f'<div class="v mono">{value:.3f}</div></div>'
        )
    return (
        '<div class="card pad"><div class="ch"><h2>Class probabilities</h2>'
        '<span>softmax · 10 classes · sorted</span></div>'
        + "".join(rows)
        + "</div>"
    )


def _monitoring_html(status, model_label):
    alerts = status.get("alerts") or []
    alert_html = ""
    for alert in alerts:
        alert_html += (
            f'<div class="alert"><div class="tag">ALERT</div>'
            f'<div class="tx">{alert.get("message", "")}</div></div>'
        )
    recent = status.get("latest_predictions") or []
    threshold = status.get("low_confidence_threshold", 0.6)
    bars = "".join(
        f'<i class="{"lo" if record["confidence"] < threshold else ""}" '
        f'style="height:{max(4.0, record["confidence"] * 100):.0f}%"></i>'
        for record in recent
    )
    mode_text = model_label
    return f"""
<div class="card pad">
  <div class="ch"><h2>Run and monitoring</h2>
    <span>{status.get("predictions_in_window", 0)} / {status.get("window_size", 0)}</span></div>
  <div class="mrow">Model<b>{mode_text}</b></div>
  <div class="mrow">Low-confidence rate<b class="mono">{status.get("low_confidence_rate", 0):.2f}
    / {status.get("low_confidence_rate_threshold", 0):.2f}</b></div>
  <div class="mrow">Class dominance<b class="mono">{status.get("dominant_class_rate", 0):.2f}
    / {status.get("dominance_threshold", 0):.2f}</b></div>
  <div class="mrow">Dominant class<b>{status.get("dominant_class") or "n/a"}</b></div>
  {alert_html}
  <div class="recent">{bars}</div>
</div>
"""


def _classes_html(predicted_class):
    tiles = []
    for name in TRAINING_CLASSES:
        path = ASSET_DIR / f"{name}.png"
        if not path.is_file():
            continue
        css = "rtile on" if name == predicted_class else "rtile"
        tiles.append(
            f'<div class="{css}"><img src="{_data_uri(path)}" alt="{name}">'
            f"<span>{name}</span></div>"
        )
    if not tiles:
        return ""
    return f"""
<div class="card pad">
  <div class="rhead"><div class="l">TRAINING CLASSES</div>
    <div class="r">one EuroSAT-MS tile per class · the predicted class is outlined</div></div>
  <div class="rrow">{"".join(tiles)}</div>
</div>
"""


def _test_accuracy():
    path = PROJECT_ROOT / "outputs" / "evaluation" / "evaluation_summary.json"
    try:
        summary = json.loads(path.read_text())
    except (OSError, ValueError):
        return None
    percent = summary.get("test_accuracy_percent")
    samples = summary.get("test_samples")
    if percent is None or samples is None:
        return None
    return f"<b>{percent:.2f}%</b> test accuracy on {samples:,} images"


def _footer_html():
    pieces = ["EuroSAT · 27,000 tiles · 10 classes"]
    accuracy = _test_accuracy()
    if accuracy:
        pieces.append(accuracy)
    pieces.append("single seed 42")
    return '<div class="foot">' + " · ".join(pieces) + "</div>"


st.set_page_config(page_title="Land cover", layout="wide")
st.markdown(CSS, unsafe_allow_html=True)

api_url = _resolve_api_url()
configured_api_url = api_url != DEFAULT_API_URL
model_available = False
model_mode = None
api_reachable, health, status_detail = _probe_health(api_url, 8)
if not api_reachable:
    # Free hosts sleep when idle; the first visit has to wait for a cold start.
    with st.spinner("Waiting for the API service to wake up..."):
        api_reachable, health, status_detail = _probe_health(api_url, 60)
if health:
    model_available = bool(health.get("model_loaded"))
    model_mode = health.get("model_mode")
    status_detail = health.get("detail")
model_label = _model_label(status_detail, model_mode)

if model_available:
    pill = '<div class="status"><i></i>API ok · model loaded</div>'
elif api_reachable:
    pill = '<div class="status warn"><i></i>API up · model not loaded</div>'
else:
    pill = '<div class="status warn"><i></i>API unreachable</div>'


_markdown(
    f'<div class="hdr"><div class="mark"></div><div class="word">Land cover</div>'
    f'<div class="sub">EuroSAT-MS · DEPI Round 5 · Project 6</div>'
    f'<div class="right">{pill}</div></div>'
)

if not api_reachable:
    if configured_api_url:
        _markdown(
            _connection_notice(
                "OFFLINE",
                f"Could not reach the prediction API at <b>{api_url}</b>: "
                f"{status_detail}. Start the API service, then check that "
                f"API_URL points at it.",
            )
        )
    else:
        _markdown(
            _connection_notice(
                "NOT SET",
                "No API address is configured, so the page is trying "
                f"<b>{DEFAULT_API_URL}</b>, which only exists on a local "
                "machine. Set <b>API_URL</b> in the app's Secrets "
                "(Streamlit Community Cloud: Settings, then Secrets) to the "
                "deployed API address, for example "
                "<b>https://your-api.onrender.com</b>.",
            )
        )
elif not model_available:
    _markdown(
        _connection_notice(
            "NO MODEL",
            f"The API is running but no model is loaded: {status_detail}. "
            "Set EUROSAT_MS_CHECKPOINT_URL on the API service so the "
            "checkpoint is downloaded at startup.",
        )
    )

upload_column, layout_column, connection_column = st.columns([2.3, 0.7, 1.1])

with upload_column:
    uploaded = st.file_uploader(
        "Tile",
        type=("npy", "tif", "tiff"),
        label_visibility="collapsed",
        help="A 13-band .npy array or GeoTIFF in the training band order.",
    )

with layout_column:
    layout = st.selectbox(
        "Layout",
        options=("CHW", "HWC"),
        help="Array layout for .npy uploads. GeoTIFF files are always CHW.",
    )

with connection_column:
    api_url = st.text_input("API URL", value=api_url).rstrip("/")

analysis = None
error_text = None

if uploaded is not None:
    try:
        file_bytes = uploaded.getvalue()
        if uploaded.name.lower().endswith((".tif", ".tiff")):
            file_bytes = convert_multispectral_tiff_to_npy(file_bytes)
            layout = "CHW"
        image = np.load(io.BytesIO(file_bytes), allow_pickle=False)
        if not isinstance(image, np.ndarray):
            raise ValueError("Upload a single NumPy .npy array, not an archive.")
        if image.dtype.kind not in "iuf":
            raise ValueError("The array must contain numeric values.")
        if not _valid_shape(image, layout):
            expected = "(13, 64, 64)" if layout == "CHW" else "(64, 64, 13)"
            raise ValueError(f"Expected {layout} shape {expected}.")
        if not np.isfinite(image).all():
            raise ValueError("The array contains NaN or infinite values.")
        if image.min() < 0:
            raise ValueError("The array contains negative values.")
        if not model_available:
            raise ValueError(status_detail or "The prediction model is unavailable.")
        analysis = _analyse(api_url, file_bytes, layout)
        analysis["filename"] = uploaded.name
        analysis["meta"] = (
            f"{image.shape[0] if layout == 'CHW' else image.shape[2]} bands · "
            f"{len(file_bytes) / 1024:.0f} KB"
        )
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        error_text = f"Prediction request failed ({exc.code}): {detail}"
    except (urllib.error.URLError, TimeoutError, ValueError, OSError) as exc:
        error_text = f"Could not process the uploaded input: {exc}"

predicted_class = None
if analysis is not None:
    predicted_class = analysis["prediction"]["predicted_class"]

classes_html = _classes_html(predicted_class)

monitor_status = None
monitor_error = None
try:
    monitor_status = _request_json(f"{api_url}/monitor/status", timeout=8)
except (
    urllib.error.URLError,
    TimeoutError,
    json.JSONDecodeError,
    OSError,
) as exc:
    monitor_error = str(exc)

threshold = 0.60
if monitor_status:
    threshold = float(monitor_status.get("low_confidence_threshold", 0.60))


def _monitoring_card():
    if monitor_status:
        _markdown(_monitoring_html(monitor_status, model_label))
    else:
        _markdown(
            f'<div class="card pad"><div class="ch"><h2>Run and monitoring</h2>'
            f'<span>unavailable</span></div>'
            f'<div class="alert"><div class="tag">NOTE</div>'
            f'<div class="tx">Monitoring status unavailable: {monitor_error}</div>'
            f"</div></div>"
        )


def _scores_row(probabilities_html):
    left, right = st.columns([1.45, 1])
    with left:
        _markdown(probabilities_html)
    with right:
        _monitoring_card()


if error_text:
    _markdown(
        f'<div class="card pad"><div class="ch"><h2>Prediction</h2>'
        f'<span>stopped</span></div>'
        f'<div class="alert"><div class="tag">ERROR</div>'
        f'<div class="tx">{error_text}</div></div></div>'
    )
    _markdown(_empty_band_html())
    _scores_row(_empty_probabilities_html())
elif analysis is None:
    _markdown(
        _empty_hero_html(
            len(BAND_ORDER),
            len(TRAINING_CLASSES),
            (monitor_status or {}).get("predictions_in_window", 0),
            (monitor_status or {}).get("window_size", 0),
            threshold,
        )
    )
    _markdown(_empty_band_html())
    _scores_row(_empty_probabilities_html())
else:
    prediction = analysis["prediction"]

    _markdown(
        _hero_html(
            prediction,
            analysis["preview"],
            analysis["filename"],
            analysis["meta"],
            threshold,
            analysis["predict_ms"],
            model_label,
        )
    )

    if analysis["explain"]:
        _markdown(_band_card_html(analysis["explain"]))
    else:
        if analysis["explain_error"]:
            _markdown(
                f'<div class="card pad"><div class="alert"><div class="tag">NOTE</div>'
                f'<div class="tx">{analysis["explain_error"]} Restart the API on the '
                f"current code to get the band panel.</div></div></div>"
            )
        _markdown(_empty_band_html())

    _scores_row(_probabilities_html(prediction))

if classes_html:
    _markdown(classes_html)

_markdown(_footer_html())

