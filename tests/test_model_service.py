import io

import cv2
import numpy as np
import pytest
import torch

from app.model_service import InputError, ModelNotReady, ModelService, load_model, preprocess

CLASSES = ["AnnualCrop", "Forest", "HerbaceousVegetation", "Highway", "Industrial",
           "Pasture", "PermanentCrop", "Residential", "River", "SeaLake"]


def npy_bytes(arr):
    buffer = io.BytesIO()
    np.save(buffer, arr)
    return buffer.getvalue()


def tif_bytes(arr):
    import rasterio
    with rasterio.MemoryFile() as memory:
        with memory.open(driver="GTiff", height=arr.shape[1], width=arr.shape[2],
                         count=arr.shape[0], dtype=arr.dtype) as f:
            f.write(arr)
        return memory.read()


def fake_scene(bands=13, size=64):
    rng = np.random.default_rng(0)
    return rng.integers(0, 4000, (bands, size, size)).astype("uint16")


@pytest.fixture
def checkpoint(tmp_path):
    from src.model import build_model
    model = build_model("cnn", num_classes=10, in_channels=13)
    path = tmp_path / "best_model.pth"
    torch.save({"model_state_dict": model.state_dict(), "classes": CLASSES,
                "num_channels": 13, "model_name": "cnn"}, path)
    return path


def test_npy_upload_gives_expected_shape_and_range():
    x = preprocess(npy_bytes(fake_scene()))
    assert x.shape == (1, 13, 64, 64)
    assert x.dtype == np.float32
    assert x.min() >= 0 and x.max() <= 1


def test_scaling_divides_by_10000():
    x = preprocess(npy_bytes(np.full((13, 64, 64), 5000, dtype="uint16")))
    assert np.allclose(x, 0.5)


def test_values_already_between_0_and_1_stay_the_same():
    arr = np.full((13, 64, 64), 0.25, dtype="float32")
    assert np.allclose(preprocess(npy_bytes(arr)), 0.25)


def test_height_width_channels_layout_gives_same_result():
    scene = fake_scene()
    first = preprocess(npy_bytes(scene))
    second = preprocess(npy_bytes(np.transpose(scene, (1, 2, 0))))
    assert np.array_equal(first, second)


def test_tif_and_npy_give_same_result():
    scene = fake_scene()
    assert np.array_equal(preprocess(tif_bytes(scene)), preprocess(npy_bytes(scene)))


def test_other_image_size_is_resized_to_64():
    x = preprocess(npy_bytes(fake_scene(size=32)))
    assert x.shape == (1, 13, 64, 64)


def test_png_image_is_rejected():
    png = cv2.imencode(".png", np.zeros((64, 64, 3), dtype=np.uint8))[1].tobytes()
    with pytest.raises(InputError):
        preprocess(png)


def test_wrong_number_of_bands_is_rejected():
    with pytest.raises(InputError):
        preprocess(npy_bytes(fake_scene(bands=3)))


def test_negative_values_are_rejected():
    scene = fake_scene().astype("float32")
    scene[0, 0, 0] = -5
    with pytest.raises(InputError):
        preprocess(npy_bytes(scene))


def test_nan_values_are_rejected():
    scene = fake_scene().astype("float32")
    scene[0, 0, 0] = np.nan
    with pytest.raises(InputError):
        preprocess(npy_bytes(scene))


def test_random_bytes_are_rejected():
    with pytest.raises(InputError):
        preprocess(b"this is not an image")


def test_missing_checkpoint_means_service_not_ready(tmp_path):
    service = ModelService(tmp_path / "nothing.pth")
    service.load()
    assert not service.ready
    with pytest.raises(ModelNotReady):
        service.prepare(npy_bytes(fake_scene()))


def test_checkpoint_with_3_channels_is_not_ready(tmp_path):
    from src.model import build_model
    model = build_model("cnn", num_classes=10, in_channels=3)
    path = tmp_path / "rgb_model.pth"
    torch.save({"model_state_dict": model.state_dict(), "classes": CLASSES,
                "num_channels": 3, "model_name": "cnn"}, path)
    service = ModelService(path)
    service.load()
    assert not service.ready


def test_load_model_reads_everything_from_the_checkpoint(checkpoint):
    model, meta = load_model(checkpoint)
    assert meta["num_channels"] == 13
    assert meta["classes"] == CLASSES
    assert model.training is False


def test_service_prepares_input_and_model_accepts_it(checkpoint):
    service = ModelService(checkpoint)
    service.load()
    assert service.ready
    x = service.prepare(npy_bytes(fake_scene()))
    with torch.no_grad():
        output = service.model(torch.from_numpy(x))
    assert output.shape == (1, 10)
