# model loading and input preparation for the prediction API (steps 1 to 3)
# multispectral only: the model takes 13 Sentinel-2 bands, 64 x 64 pixels
#
# how the API uses it:
#   service = ModelService()
#   service.load()                      # once, when the app starts
#   x = service.prepare(file_bytes)     # numpy array (1, 13, 64, 64)
#   not service.ready  -> answer 503
#   InputError         -> answer 422

import io
import os
from pathlib import Path

import cv2
import numpy as np

BANDS = 13
IMAGE_SIZE = 64
SCALE = 10000.0                              # sentinel-2 values are reflectance * 10000
CHECKPOINT_ENV = "MODEL_CHECKPOINT"          # environment variable with the checkpoint path
DEFAULT_CHECKPOINT = "outputs/baseline/best_model.pth"
REQUIRED_KEYS = ("model_state_dict", "classes", "num_channels", "model_name")


class ModelNotReady(Exception):
    """Checkpoint missing or broken -> the API answers 503."""


class InputError(Exception):
    """The uploaded file is not usable -> the API answers 422."""


# ---------- steps 1 and 2: checkpoint and model loading ----------

def load_model(path=None):
    """Build the model from the checkpoint, load the weights and switch to eval()."""
    import torch
    from src.model import build_model

    path = Path(path or os.environ.get(CHECKPOINT_ENV, DEFAULT_CHECKPOINT))
    if not path.exists():
        raise ModelNotReady(f"checkpoint not found: {path}")

    try:
        # our own file, so full loading is fine
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
    except Exception as error:
        raise ModelNotReady(f"could not read the checkpoint: {error}")

    missing = [key for key in REQUIRED_KEYS if key not in ckpt]
    if missing:
        raise ModelNotReady(f"checkpoint is missing: {', '.join(missing)}")
    if ckpt["num_channels"] != BANDS:
        raise ModelNotReady(f"this API needs a {BANDS}-band model, the checkpoint has {ckpt['num_channels']} channels")

    classes = ckpt["classes"]
    if isinstance(classes, dict):                # {"0": "AnnualCrop", ...}
        classes = [classes[key] for key in sorted(classes, key=int)]
    classes = list(classes)

    name = ckpt["model_name"]
    options = {} if name == "cnn" else {"pretrained": False}   # the weights come from the checkpoint
    model = build_model(name, num_classes=len(classes), in_channels=BANDS, **options)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    meta = {"model_name": name, "num_channels": BANDS, "classes": classes}
    return model, meta


class ModelService:
    def __init__(self, checkpoint=None):
        self.checkpoint = checkpoint
        self.model = None
        self.meta = None
        self.error = "model not loaded yet"

    def load(self):
        try:
            self.model, self.meta = load_model(self.checkpoint)
            self.error = None
        except ModelNotReady as error:
            self.model, self.meta, self.error = None, None, str(error)

    @property
    def ready(self):
        return self.model is not None

    def prepare(self, data):
        if not self.ready:
            raise ModelNotReady(self.error)
        return preprocess(data)


# ---------- step 3: preprocessing ----------

def to_hwc(arr):
    """Return the array as (height, width, bands), float32."""
    arr = np.asarray(arr)
    if arr.ndim != 3:
        raise InputError("the image must have 3 dimensions (bands, height, width)")
    if arr.shape[0] <= 20 and arr.shape[0] < arr.shape[1]:   # bands first, like (13, 64, 64)
        arr = np.transpose(arr, (1, 2, 0))
    return arr.astype(np.float32)


def read_upload(data):
    """Decode the uploaded bytes (GeoTIFF or .npy) into an array of shape height x width x bands."""
    if data[:6] == b"\x93NUMPY":                              # .npy file
        try:
            arr = np.load(io.BytesIO(data), allow_pickle=False)
        except Exception:
            raise InputError("could not read the .npy file")
        return to_hwc(arr)

    if data[:4] in (b"II*\x00", b"MM\x00*"):                  # GeoTIFF / TIFF
        import rasterio
        try:
            with rasterio.MemoryFile(data) as memory:
                with memory.open() as f:
                    arr = f.read()                            # (bands, height, width)
        except Exception:
            raise InputError("could not read the TIFF file")
        return to_hwc(arr)

    if data[:8] == b"\x89PNG\r\n\x1a\n" or data[:3] == b"\xff\xd8\xff":
        raise InputError("PNG and JPEG images are not supported, upload a 13-band GeoTIFF or .npy file")

    raise InputError("unsupported file type, upload a 13-band GeoTIFF or .npy file")


def resize(img, size=IMAGE_SIZE):
    if img.shape[0] == size and img.shape[1] == size:
        return img
    method = cv2.INTER_AREA if size < img.shape[0] else cv2.INTER_LINEAR
    bands = [cv2.resize(img[:, :, b], (size, size), interpolation=method) for b in range(img.shape[2])]
    return np.stack(bands, axis=2)


def preprocess(data):
    """Uploaded bytes -> numpy array (1, 13, 64, 64), float32, values 0 to 1."""
    img = read_upload(data)

    if img.shape[2] != BANDS:
        raise InputError(f"the model expects {BANDS} bands but the file has {img.shape[2]}")
    if not np.isfinite(img).all():
        raise InputError("the image contains NaN or infinite values")
    if img.min() < 0:
        raise InputError("the image contains negative values")

    # same scaling as training (src/dataset_ms.py): above 1.0 means raw reflectance
    if img.max() > 1.0:
        img = img / SCALE
    img = np.clip(img, 0, 1)

    img = resize(img, IMAGE_SIZE)
    img = np.transpose(img, (2, 0, 1))                         # (bands, height, width)
    return img[np.newaxis].astype(np.float32)                  # add the batch dimension
