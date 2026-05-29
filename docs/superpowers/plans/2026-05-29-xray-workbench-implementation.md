# Xray Workbench Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a Flask-based Xray image enhancement workbench that supports single-image upload, preview enhancement controls, parameter help, undo/redo, presets, and batch preset reuse groundwork.

**Architecture:** Add a dedicated enhancement pipeline in `image_processing.py`, expose lightweight JSON/image APIs in `web_app.py`, and replace the current landing page with a focused workbench UI that stores client-side parameter history. Keep the enhancement order fixed on the server so previews and future batch reuse stay deterministic.

**Tech Stack:** Python, Flask, OpenCV, NumPy, vanilla HTML/CSS/JavaScript

---

## File Map

- Modify: `C:\Users\kaihua\Documents\trae_projects\xray_image_check\image_processing.py`
  Responsibility: define enhancement parameter schema, validation helpers, and the fixed enhancement pipeline.
- Modify: `C:\Users\kaihua\Documents\trae_projects\xray_image_check\web_app.py`
  Responsibility: serve the new workbench UI and expose upload/preview/preset APIs alongside existing endpoints.
- Create: `C:\Users\kaihua\Documents\trae_projects\xray_image_check\history\workbench_presets.json`
  Responsibility: store saved enhancement presets in a simple JSON file.
- Create: `C:\Users\kaihua\Documents\trae_projects\xray_image_check\test_xray_workbench.py`
  Responsibility: regression tests for parameter validation, enhancement output, preview API, and preset persistence.

## Task 1: Add Test Coverage For The Enhancement Pipeline

**Files:**
- Create: `C:\Users\kaihua\Documents\trae_projects\xray_image_check\test_xray_workbench.py`
- Modify: `C:\Users\kaihua\Documents\trae_projects\xray_image_check\image_processing.py`

- [ ] **Step 1: Write the failing pipeline tests**

```python
import numpy as np

from image_processing import (
    DEFAULT_WORKBENCH_PARAMS,
    XrayWorkbenchProcessor,
    clamp_workbench_params,
)


def test_clamp_workbench_params_normalizes_ranges():
    params = clamp_workbench_params({
        "window_level": 999,
        "window_width": -5,
        "gamma": 5,
        "clahe_grid": 7,
        "denoise_strength": -1,
    })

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
```

- [ ] **Step 2: Run the test to verify it fails**

Run:

```powershell
pytest test_xray_workbench.py -q
```

Expected: FAIL with import errors because workbench parameter helpers and processor do not exist yet.

- [ ] **Step 3: Implement the minimal enhancement pipeline**

Add these symbols in `image_processing.py`:

```python
DEFAULT_WORKBENCH_PARAMS = {
    "window_level": 132.0,
    "window_width": 218.0,
    "gamma": 0.92,
    "clahe_clip": 2.8,
    "clahe_grid": 8,
    "sharpen_amount": 1.4,
    "detail_radius": 1.6,
    "highlight_protect": 0.67,
    "shadow_lift": 0.48,
    "denoise_strength": 0.22,
}


def clamp_workbench_params(overrides=None):
    ...


class XrayWorkbenchProcessor:
    def process_preview(self, image, params):
        ...
```

Implementation rules:
- Merge overrides onto defaults
- Clamp numeric ranges
- Force `clahe_grid` to an even integer >= 2
- Apply fixed order: window -> gamma/shadow -> clahe -> highlight protect -> sharpen -> denoise
- Return `uint8`

- [ ] **Step 4: Run the test to verify it passes**

Run:

```powershell
pytest test_xray_workbench.py -q
```

Expected: PASS for the two new tests.

## Task 2: Add Preset Persistence And Preview API Tests

**Files:**
- Modify: `C:\Users\kaihua\Documents\trae_projects\xray_image_check\test_xray_workbench.py`
- Modify: `C:\Users\kaihua\Documents\trae_projects\xray_image_check\web_app.py`

- [ ] **Step 1: Write failing API and preset tests**

```python
import io
import json
import numpy as np
import cv2

from web_app import app


def encode_test_png():
    image = np.tile(np.arange(0, 64, dtype=np.uint8), (64, 1))
    ok, encoded = cv2.imencode(".png", image)
    assert ok
    return encoded.tobytes()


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


def test_preset_roundtrip(tmp_path, monkeypatch):
    monkeypatch.setattr("web_app.WORKBENCH_PRESET_FILE", tmp_path / "presets.json")
    client = app.test_client()
    payload = {"name": "mainboard-v1", "params": {"gamma": 1.1}}

    save_response = client.post("/api/workbench/presets", json=payload)
    list_response = client.get("/api/workbench/presets")

    assert save_response.status_code == 200
    assert list_response.status_code == 200
    assert list_response.get_json()["presets"][0]["name"] == "mainboard-v1"
```

- [ ] **Step 2: Run the test to verify it fails**

Run:

```powershell
pytest test_xray_workbench.py -q
```

Expected: FAIL because the preview and preset endpoints do not exist yet.

- [ ] **Step 3: Implement preview and preset endpoints**

Add to `web_app.py`:

```python
WORKBENCH_PRESET_FILE = history_dir / "workbench_presets.json"


@app.route("/api/workbench/preview", methods=["POST"])
def workbench_preview():
    ...


@app.route("/api/workbench/presets", methods=["GET", "POST"])
def workbench_presets():
    ...
```

Implementation rules:
- Accept uploaded local image file from multipart form data
- Parse `params` JSON safely
- Load image in grayscale
- Run `XrayWorkbenchProcessor.process_preview`
- Return PNG bytes with `send_file`
- Persist presets as a JSON list with `name`, `params`, and `updated_at`

- [ ] **Step 4: Run the test to verify it passes**

Run:

```powershell
pytest test_xray_workbench.py -q
```

Expected: PASS for preview and preset tests.

## Task 3: Replace The Landing Page With The Workbench UI

**Files:**
- Modify: `C:\Users\kaihua\Documents\trae_projects\xray_image_check\web_app.py`
- Test: `C:\Users\kaihua\Documents\trae_projects\xray_image_check\test_xray_workbench.py`

- [ ] **Step 1: Write the failing UI smoke test**

```python
from web_app import app


def test_index_contains_workbench_controls():
    client = app.test_client()

    response = client.get("/")
    html = response.get_data(as_text=True)

    assert response.status_code == 200
    assert "Xray 人工判读调图台" in html
    assert "撤销" in html
    assert "保存为预设" in html
    assert "高亮保护" in html
```

- [ ] **Step 2: Run the test to verify it fails**

Run:

```powershell
pytest test_xray_workbench.py::test_index_contains_workbench_controls -q
```

Expected: FAIL because `/` still serves the old detection UI.

- [ ] **Step 3: Implement the new single-page workbench UI**

Replace the old `HTML_TEMPLATE` content in `web_app.py` with a page that includes:

```html
<button id="undo-button">撤销</button>
<button id="redo-button">重做</button>
<input id="image-upload" type="file" accept="image/png,image/jpeg,image/jpg,image/bmp">
<section data-param="window_level">...</section>
<section data-param="highlight_protect">...</section>
```

The inline script must support:
- Local image upload
- Slider + number input synchronization
- Parameter `?` help popovers
- Undo/redo with full parameter snapshots
- Preview refresh using `/api/workbench/preview`
- Preset save/load using `/api/workbench/presets`

- [ ] **Step 4: Run the targeted test to verify it passes**

Run:

```powershell
pytest test_xray_workbench.py::test_index_contains_workbench_controls -q
```

Expected: PASS.

## Task 4: Add Validation For Bad Inputs

**Files:**
- Modify: `C:\Users\kaihua\Documents\trae_projects\xray_image_check\test_xray_workbench.py`
- Modify: `C:\Users\kaihua\Documents\trae_projects\xray_image_check\web_app.py`

- [ ] **Step 1: Write failing validation tests**

```python
def test_preview_requires_uploaded_image():
    client = app.test_client()
    response = client.post(
        "/api/workbench/preview",
        data={"params": json.dumps({"gamma": 1.0})},
        content_type="multipart/form-data",
    )

    assert response.status_code == 400


def test_save_preset_requires_name():
    client = app.test_client()
    response = client.post("/api/workbench/presets", json={"name": "   ", "params": {}})

    assert response.status_code == 400
```

- [ ] **Step 2: Run the test to verify it fails**

Run:

```powershell
pytest test_xray_workbench.py -q
```

Expected: FAIL because invalid requests are not rejected consistently yet.

- [ ] **Step 3: Implement request validation**

In `web_app.py`, reject:
- Missing upload file
- Non-JSON or malformed parameter payloads
- Empty preset names

Return structured JSON:

```python
return jsonify({"success": False, "error": "missing image upload"}), 400
```

- [ ] **Step 4: Run the test to verify it passes**

Run:

```powershell
pytest test_xray_workbench.py -q
```

Expected: PASS with the new validation tests.

## Task 5: End-To-End Verification

**Files:**
- Verify: `C:\Users\kaihua\Documents\trae_projects\xray_image_check\web_app.py`
- Verify: `C:\Users\kaihua\Documents\trae_projects\xray_image_check\image_processing.py`
- Verify: `C:\Users\kaihua\Documents\trae_projects\xray_image_check\test_xray_workbench.py`

- [ ] **Step 1: Run the full targeted test file**

Run:

```powershell
pytest test_xray_workbench.py -q
```

Expected: all tests PASS.

- [ ] **Step 2: Start the Flask app and verify the workbench page loads**

Run:

```powershell
python web_app.py
```

Expected: Flask starts on the configured host/port without import errors.

- [ ] **Step 3: Open the page locally and verify the core flow**

Manual checklist:
- Upload a local Xray image
- Change `Gamma` with slider
- Change `CLAHE` with number input
- Open a `?` help popover
- Undo and redo a parameter change
- Save a preset and reload preset list

- [ ] **Step 4: Note repository limitation**

This directory is not a Git repository, so commit steps are intentionally skipped during execution.
