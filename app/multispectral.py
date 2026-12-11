"""Tile decoding and scaling with numpy only.

`app/inference.py` keeps the torch predictor; this module holds the parts that
must work on a host where torch is not installed (the ONNX deploy).
"""

import base64
import binascii
from io import BytesIO

import numpy as np

CHANNELS = 13
IMAGE_HEIGHT = 64
IMAGE_WIDTH = 64


def decode_multispectral_npy(image_base64, layout):
    """Base64 .npy payload -> CHW float array, validated against the contract."""

    try:
        encoded_image = base64.b64decode(
            image_base64,
            validate=True,
        )

    except (binascii.Error, ValueError) as exc:
        raise ValueError(
            "Invalid base64 image."
        ) from exc

    if not encoded_image.startswith(b"\x93NUMPY"):
        raise ValueError(
            "Expected a NumPy .npy file."
        )

    try:
        image = np.load(
            BytesIO(encoded_image),
            allow_pickle=False,
        )

    except (EOFError, OSError, ValueError) as exc:
        raise ValueError(
            "Invalid NumPy file."
        ) from exc

    if not isinstance(image, np.ndarray):
        raise ValueError(
            "The file must contain a NumPy array."
        )

    if image.dtype.kind not in "iuf":
        raise ValueError(
            "Image must contain numeric values."
        )

    if layout == "CHW":

        expected_shape = (
            CHANNELS,
            IMAGE_HEIGHT,
            IMAGE_WIDTH,
        )

        if image.shape != expected_shape:
            raise ValueError(
                f"Expected shape {expected_shape}, "
                f"got {image.shape}."
            )

    elif layout == "HWC":

        expected_shape = (
            IMAGE_HEIGHT,
            IMAGE_WIDTH,
            CHANNELS,
        )

        if image.shape != expected_shape:
            raise ValueError(
                f"Expected shape {expected_shape}, "
                f"got {image.shape}."
            )

        image = np.transpose(
            image,
            (2, 0, 1),
        )

    else:
        raise ValueError(
            "layout must be CHW or HWC."
        )

    return image


def convert_multispectral_tiff_to_npy(tiff_bytes):
    """GeoTIFF bytes -> .npy bytes, so the API keeps one input format."""

    from rasterio.errors import RasterioIOError
    from rasterio.io import MemoryFile

    try:

        with MemoryFile(tiff_bytes) as memory_file:

            with memory_file.open() as dataset:
                image = dataset.read()

    except RasterioIOError as exc:

        raise ValueError(
            "Invalid GeoTIFF file."
        ) from exc

    buffer = BytesIO()

    np.save(
        buffer,
        image,
        allow_pickle=False,
    )

    return buffer.getvalue()


def preprocess_multispectral_array(image, num_channels=CHANNELS):
    """Same value checks and scaling as training, in numpy."""

    image = np.asarray(image, dtype=np.float32)

    if image.ndim != 3:
        raise ValueError(
            f"Expected a 3D multispectral image, got shape {image.shape}"
        )

    if image.shape[0] != num_channels:
        raise ValueError(
            f"Expected {num_channels} channels, got {image.shape[0]}"
        )

    if image.size == 0:
        raise ValueError("Multispectral image cannot be empty.")

    if not np.isfinite(image).all():
        raise ValueError("Image contains NaN or infinite values.")

    if image.min() < 0:
        raise ValueError("Unexpected negative pixel values.")

    if image.max() > 1.0:
        image = image / 10000.0

    return np.clip(image, 0.0, 1.0)
