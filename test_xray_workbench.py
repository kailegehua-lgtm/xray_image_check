import io
import json

import cv2
import numpy as np

from image_processing import (
    DEFAULT_WORKBENCH_PARAMS,
    XrayWorkbenchProcessor,
    clamp_workbench_params,
)
from web_app import app


def encode_test_png():
    image = np.tile(np.arange(0, 64, dtype=np.uint8), (64, 1))
    ok, encoded = cv2.imencode(".png", image)
    assert ok
    return encoded.tobytes()


def test_clamp_workbench_params_normalizes_ranges():
    params = clamp_workbench_params(
        {
            "window_level": 999,
            "window_width": -5,
            "gamma": 5,
            "clahe_grid": 7,
            "denoise_strength": -1,
        }
    )

    assert params["window_level"] <= 255
    assert params["window_width"] >= 1
    assert params["gamma"] <= 3.0
    assert params["clahe_grid"] % 2 == 0
    assert params["denoise_strength"] == 0.0


def test_process_preview_returns_uint8_image_with_same_shape():
    image = np.tile(np.arange(0, 64, dtype=np.uint8), (64, 1))
    processor = XrayWorkbenchProcessor()

    enhanced = processor.process_preview(image, DEFAULT_WORKBENCH_PARAMS)

    assert enhanced.shape == image.shape
    assert enhanced.dtype == np.uint8
    assert np.any(enhanced != image)


def test_preview_endpoint_returns_png():
    client = app.test_client()
    response = client.post(
        "/api/workbench/preview",
        data={
            "params": json.dumps({"gamma": 1.1}),
            "image": (io.BytesIO(encode_test_png()), "sample.png"),
        },
        content_type="multipart/form-data",
    )

    assert response.status_code == 200
    assert response.mimetype == "image/png"


def test_preview_requires_uploaded_image():
    client = app.test_client()
    response = client.post(
        "/api/workbench/preview",
        data={"params": json.dumps({"gamma": 1.0})},
        content_type="multipart/form-data",
    )

    assert response.status_code == 400


def test_preset_roundtrip(tmp_path, monkeypatch):
    monkeypatch.setattr("web_app.WORKBENCH_PRESET_FILE", tmp_path / "presets.json")
    client = app.test_client()
    payload = {"name": "mainboard-v1", "params": {"gamma": 1.1}}

    save_response = client.post("/api/workbench/presets", json=payload)
    list_response = client.get("/api/workbench/presets")

    assert save_response.status_code == 200
    assert list_response.status_code == 200
    assert list_response.get_json()["presets"][0]["name"] == "mainboard-v1"


def test_save_preset_requires_name():
    client = app.test_client()
    response = client.post("/api/workbench/presets", json={"name": "   ", "params": {}})

    assert response.status_code == 400


def test_batch_apply_uses_params_for_multiple_images(tmp_path, monkeypatch):
    monkeypatch.setattr("web_app.WORKBENCH_BATCH_DIR", tmp_path)
    client = app.test_client()
    response = client.post(
        "/api/workbench/batch-apply",
        data={
            "params": json.dumps({"gamma": 1.1}),
            "images": [
                (io.BytesIO(encode_test_png()), "sample-1.png"),
                (io.BytesIO(encode_test_png()), "sample-2.png"),
            ],
        },
        content_type="multipart/form-data",
    )

    payload = response.get_json()

    assert response.status_code == 200
    assert payload["processed"] == 2
    assert len(payload["outputs"]) == 2


def test_index_contains_workbench_controls():
    client = app.test_client()

    response = client.get("/")
    html = response.get_data(as_text=True)

    assert response.status_code == 200
    assert "Xray 人工判读调图台" in html
    assert "撤销" in html
    assert "保存为预设" in html
    assert "高亮保护" in html
    assert "param-help-popover" in html
    assert "增强主预览" not in html
    assert "滑块 + 手输双模式" not in html
