from flask import Flask, jsonify, render_template_string, request, send_file
from flask_cors import CORS
import cv2
from datetime import datetime
import io
import json
import numpy as np
import pandas as pd
from pathlib import Path
import threading

import app_config
from detection_engine import TaskManager
from image_processing import (
    DEFAULT_WORKBENCH_PARAMS,
    WORKBENCH_PARAM_SPECS,
    XrayWorkbenchProcessor,
    clamp_workbench_params,
)

app = Flask(__name__)
CORS(app)

task_manager = TaskManager()
history_dir = Path(app_config.app_config.get("data.history_dir", "history"))
history_dir.mkdir(parents=True, exist_ok=True)
WORKBENCH_PRESET_FILE = history_dir / "workbench_presets.json"
WORKBENCH_BATCH_DIR = Path("outputs") / "workbench_batch"
workbench_processor = XrayWorkbenchProcessor()

HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="zh-CN">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Xray 人工判读调图台</title>
    <style>
        * { box-sizing: border-box; }
        :root {
            --bg: #edf2f5;
            --panel: rgba(255, 255, 255, 0.94);
            --line: #d6dde5;
            --ink: #1d2733;
            --muted: #708090;
            --accent: #0f766e;
            --accent-soft: #def4f0;
            --danger: #c2410c;
        }
        body {
            margin: 0;
            font-family: "Microsoft YaHei", "Segoe UI", sans-serif;
            background: radial-gradient(circle at top left, #f9fcff 0, #edf2f5 45%, #e4eaef 100%);
            min-height: 100vh;
            color: var(--ink);
        }
        .page {
            max-width: 1760px;
            margin: 0 auto;
            padding: 20px 24px 28px;
        }
        .topbar, .panel {
            background: var(--panel);
            border: 1px solid rgba(214, 221, 229, 0.95);
            border-radius: 24px;
            box-shadow: 0 18px 48px rgba(29, 39, 51, 0.08);
        }
        .topbar {
            display: flex;
            justify-content: space-between;
            gap: 18px;
            align-items: center;
            padding: 20px 24px;
            margin-bottom: 18px;
        }
        .title h1 {
            margin: 0;
            font-size: 28px;
            letter-spacing: 0.02em;
        }
        .title p {
            margin: 8px 0 0;
            color: var(--muted);
            font-size: 14px;
        }
        .actions {
            display: flex;
            gap: 10px;
            flex-wrap: wrap;
        }
        .btn {
            padding: 10px 16px;
            border-radius: 999px;
            border: 1px solid var(--line);
            background: #fff;
            color: var(--ink);
            cursor: pointer;
            font-size: 14px;
            font-weight: 700;
        }
        .btn.primary {
            background: var(--accent);
            border-color: var(--accent);
            color: #fff;
        }
        .btn:disabled {
            cursor: not-allowed;
            opacity: 0.5;
        }
        .workspace {
            display: grid;
            grid-template-columns: 300px minmax(0, 1fr);
            gap: 16px;
            align-items: start;
        }
        .panel {
            padding: 18px;
        }
        .section + .section {
            margin-top: 18px;
            padding-top: 18px;
            border-top: 1px solid var(--line);
        }
        .section h2, .viewer-header h2, .side-header h2 {
            margin: 0 0 12px;
            font-size: 16px;
        }
        .param {
            margin-bottom: 14px;
            position: relative;
        }
        .param:last-child {
            margin-bottom: 0;
        }
        .param-head {
            display: flex;
            justify-content: space-between;
            gap: 12px;
            align-items: center;
            margin-bottom: 8px;
        }
        .param-title {
            display: flex;
            align-items: center;
            gap: 8px;
            font-size: 14px;
            font-weight: 700;
        }
        .help-button {
            width: 22px;
            height: 22px;
            border-radius: 999px;
            border: 1px solid #9ec8c1;
            background: var(--accent-soft);
            color: #0d5e58;
            cursor: pointer;
            font-weight: 700;
        }
        .help-button.active {
            background: var(--accent);
            color: #fff;
            border-color: var(--accent);
        }
        .param-controls {
            display: grid;
            grid-template-columns: minmax(0, 1fr) 78px;
            gap: 10px;
            align-items: center;
        }
        .param-help-popover {
            display: none;
            margin: 8px 0 10px;
            padding: 10px 12px;
            border-radius: 14px;
            border: 1px solid #cce6e1;
            background: #f4fbf9;
            color: #0d5e58;
            font-size: 12px;
            line-height: 1.6;
            box-shadow: 0 10px 24px rgba(15, 118, 110, 0.08);
        }
        .param-help-popover.visible {
            display: block;
        }
        input[type="range"] {
            width: 100%;
            accent-color: var(--accent);
        }
        input[type="number"], select {
            width: 100%;
            padding: 8px 10px;
            border-radius: 12px;
            border: 1px solid var(--line);
            background: white;
            font-size: 14px;
        }
        .small-text, .side-header p, .viewer-header p {
            color: var(--muted);
            font-size: 13px;
            line-height: 1.5;
        }
        .preset-actions {
            display: grid;
            grid-template-columns: minmax(0, 1fr) auto;
            gap: 10px;
            margin-bottom: 10px;
        }
        .compare-grid {
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 14px;
        }
        .compare-card {
            border: 1px solid var(--line);
            border-radius: 18px;
            background: #f7fafb;
            padding: 14px;
        }
        .compare-card h3 {
            margin: 0 0 10px;
            font-size: 14px;
        }
        .compare-card img {
            width: 100%;
            border-radius: 12px;
            display: block;
            background: #e6edf2;
            min-height: 980px;
            max-height: 1180px;
            object-fit: contain;
        }
        .status {
            margin-top: 12px;
            min-height: 22px;
            font-size: 13px;
        }
        .status.error {
            color: var(--danger);
        }
        .help-panel {
            margin-top: 12px;
            padding: 12px;
            border-radius: 16px;
            border: 1px solid #d6e9e4;
            background: #f7fbfa;
        }
        .help-panel h3 {
            margin: 0 0 8px;
            font-size: 14px;
        }
        .file-input {
            display: none;
        }
        @media (max-width: 1480px) {
            .workspace { grid-template-columns: 280px minmax(0, 1fr); }
            .compare-card img { min-height: 760px; max-height: 940px; }
        }
        @media (max-width: 1260px) {
            .workspace { grid-template-columns: 1fr; }
            .compare-grid { grid-template-columns: 1fr 1fr; }
            .compare-card img { min-height: 520px; max-height: 700px; }
        }
        @media (max-width: 920px) {
            .compare-grid { grid-template-columns: 1fr; }
            .compare-card img { min-height: 420px; max-height: 620px; }
        }
    </style>
</head>
<body>
    <div class="page">
        <div class="topbar">
            <div class="title">
                <h1>Xray 人工判读调图台</h1>
                <p>单张精调优先，参数可保存并复用于后续批处理。</p>
            </div>
            <div class="actions">
                <button class="btn primary" id="upload-button">上传图片</button>
                <button class="btn" id="undo-button" disabled>撤销</button>
                <button class="btn" id="redo-button" disabled>重做</button>
                <button class="btn" id="reset-button">重置参数</button>
                <button class="btn" id="save-preset-button">保存为预设</button>
            </div>
        </div>

        <input class="file-input" id="image-upload" type="file" accept="image/png,image/jpeg,image/jpg,image/bmp">

        <div class="workspace">
            <aside class="panel">
                <div class="section">
                    <h2>基础灰阶</h2>
                    <div id="param-group-basic"></div>
                </div>
                <div class="section">
                    <h2>局部增强</h2>
                    <div id="param-group-local"></div>
                </div>
                <div class="section">
                    <h2>细节增强</h2>
                    <div id="param-group-detail"></div>
                </div>
                <div class="section">
                    <h2>保护与抑制</h2>
                    <div id="param-group-protect"></div>
                </div>
                <div class="section">
                    <h2>预设</h2>
                    <div class="preset-actions">
                        <select id="preset-select">
                            <option value="">选择已保存预设</option>
                        </select>
                        <button class="btn" id="apply-preset-button">应用</button>
                    </div>
                    <p class="small-text">当前界面先面向单张验证，后续批处理可复用这里保存的参数模板。</p>
                </div>
            </aside>

            <aside class="panel">
                <div class="compare-grid">
                    <div class="compare-card">
                        <h3>原图</h3>
                        <img id="original-image" alt="原图">
                    </div>
                    <div class="compare-card">
                        <h3>增强图</h3>
                        <img id="compare-image" alt="增强图">
                    </div>
                </div>
                <div class="status" id="status-line"></div>
            </aside>
        </div>
    </div>

    <script>
        const PARAM_DEFS = {
            window_level: { label: "窗位", group: "basic", step: 1, description: "作用：决定重点观察灰阶区间的中心。调大时整体更偏亮区，调小时更偏暗区。建议同时观察主板焊点和浅色元器件是否还保持层次。" },
            window_width: { label: "窗宽", group: "basic", step: 1, description: "作用：决定灰阶拉伸范围。调小时反差更强但更容易丢失亮部或暗部层次，调大时更平缓。" },
            gamma: { label: "Gamma", group: "basic", step: 0.01, description: "作用：整体灰阶曲线微调。调小更容易提暗部，调大则更压暗。过度调整可能让图像发灰或过闷。" },
            clahe_clip: { label: "CLAHE 强度", group: "local", step: 0.1, description: "作用：提升局部对比度，最直接影响主板纹理和焊点细节。调太高时浅色元器件可能被洗平。" },
            clahe_grid: { label: "网格大小", group: "local", step: 2, description: "作用：控制局部增强的区域尺度。较小网格更强调局部细节，较大网格更平滑。" },
            sharpen_amount: { label: "锐化强度", group: "detail", step: 0.1, description: "作用：增强边缘和焊点轮廓。调太高会带出伪边缘和脏纹理。" },
            detail_radius: { label: "细节半径", group: "detail", step: 0.1, description: "作用：控制锐化作用尺度。较小半径更偏微细焊点，较大半径会影响更宽的结构边缘。" },
            highlight_protect: { label: "高亮保护", group: "protect", step: 0.01, description: "作用：保护浅色元器件和高透区域纹理，避免发白丢细节。调大时浅色器件更容易保留，调小时暗部对比更强。" },
            shadow_lift: { label: "暗部提升", group: "protect", step: 0.01, description: "作用：提取暗部结构。适合把主板暗部细节拉出来，但调太高会让整体发灰。" },
            denoise_strength: { label: "降噪强度", group: "protect", step: 0.01, description: "作用：压制增强后产生的颗粒和脏纹理。调太高会吃掉焊点和器件边缘。" }
        };

        const DEFAULT_PARAMS = {{ default_params|safe }};
        const PARAM_SPECS = {{ param_specs|safe }};
        let currentParams = structuredClone(DEFAULT_PARAMS);
        let currentFile = null;
        let currentObjectUrl = "";
        let currentPreviewUrl = "";
        let historyStack = [structuredClone(DEFAULT_PARAMS)];
        let historyIndex = 0;
        let previewTimer = null;

        function setStatus(message, isError = false) {
            const statusLine = document.getElementById("status-line");
            statusLine.textContent = message || "";
            statusLine.className = isError ? "status error" : "status";
        }

        function formatValue(key, value) {
            return PARAM_DEFS[key].step < 1 ? Number(value).toFixed(2) : String(Math.round(value));
        }

        function clampValue(key, value) {
            const spec = PARAM_SPECS[key];
            let numeric = Number(value);
            if (Number.isNaN(numeric)) {
                numeric = DEFAULT_PARAMS[key];
            }
            numeric = Math.max(spec.min, Math.min(spec.max, numeric));
            if (key === "clahe_grid") {
                numeric = Math.round(numeric);
                if (numeric % 2 !== 0) {
                    numeric += 1;
                }
            }
            return Number(numeric);
        }

        function pushHistory(snapshot, message) {
            historyStack = historyStack.slice(0, historyIndex + 1);
            historyStack.push(structuredClone(snapshot));
            historyIndex = historyStack.length - 1;
            updateHistoryButtons();
            if (message) {
                setStatus(message);
            }
        }

        function updateHistoryButtons() {
            document.getElementById("undo-button").disabled = historyIndex === 0;
            document.getElementById("redo-button").disabled = historyIndex >= historyStack.length - 1;
        }

        function renderParams() {
            for (const group of ["basic", "local", "detail", "protect"]) {
                const container = document.getElementById(`param-group-${group}`);
                container.innerHTML = "";
                for (const [key, def] of Object.entries(PARAM_DEFS)) {
                    if (def.group !== group) {
                        continue;
                    }
                    const spec = PARAM_SPECS[key];
                    const wrapper = document.createElement("div");
                    wrapper.className = "param";
                    wrapper.innerHTML = `
                        <div class="param-head">
                            <div class="param-title">
                                <span>${def.label}</span>
                                <button class="help-button" type="button" data-help="${key}" aria-expanded="false">?</button>
                            </div>
                        </div>
                        <div class="param-help-popover" data-popover="${key}">${def.description}</div>
                        <div class="param-controls">
                            <input type="range" min="${spec.min}" max="${spec.max}" step="${def.step}" value="${currentParams[key]}" data-range="${key}">
                            <input type="number" min="${spec.min}" max="${spec.max}" step="${def.step}" value="${formatValue(key, currentParams[key])}" data-number="${key}">
                        </div>
                    `;
                    container.appendChild(wrapper);
                }
            }

            document.querySelectorAll("[data-help]").forEach((button) => {
                button.addEventListener("click", () => {
                    const key = button.dataset.help;
                    const popover = document.querySelector(`[data-popover="${key}"]`);
                    const isVisible = popover.classList.contains("visible");

                    document.querySelectorAll(".param-help-popover.visible").forEach((item) => {
                        item.classList.remove("visible");
                    });
                    document.querySelectorAll(".help-button.active").forEach((item) => {
                        item.classList.remove("active");
                        item.setAttribute("aria-expanded", "false");
                    });

                    if (!isVisible) {
                        popover.classList.add("visible");
                        button.classList.add("active");
                        button.setAttribute("aria-expanded", "true");
                    }
                });
            });

            document.querySelectorAll("[data-range]").forEach((input) => {
                input.addEventListener("input", () => syncParamInput(input.dataset.range, input.value, false));
                input.addEventListener("change", () => syncParamInput(input.dataset.range, input.value, true));
            });

            document.querySelectorAll("[data-number]").forEach((input) => {
                input.addEventListener("change", () => syncParamInput(input.dataset.number, input.value, true));
                input.addEventListener("blur", () => syncParamInput(input.dataset.number, input.value, true));
            });
        }

        function syncParamInput(key, value, commit) {
            const normalized = clampValue(key, value);
            currentParams[key] = normalized;
            document.querySelector(`[data-range="${key}"]`).value = normalized;
            document.querySelector(`[data-number="${key}"]`).value = formatValue(key, normalized);
            if (commit) {
                pushHistory(currentParams, `已更新参数：${PARAM_DEFS[key].label} -> ${formatValue(key, normalized)}`);
            }
            schedulePreview();
        }

        function restoreSnapshot(index, label) {
            historyIndex = index;
            currentParams = structuredClone(historyStack[historyIndex]);
            renderParams();
            updateHistoryButtons();
            schedulePreview();
            setStatus(label);
        }

        async function fetchPreview() {
            if (!currentFile) {
                return;
            }

            const formData = new FormData();
            formData.append("image", currentFile);
            formData.append("params", JSON.stringify(currentParams));

            try {
                const response = await fetch("/api/workbench/preview", { method: "POST", body: formData });
                if (!response.ok) {
                    const data = await response.json().catch(() => ({ error: "预览生成失败" }));
                    throw new Error(data.error || "预览生成失败");
                }

                const blob = await response.blob();
                if (currentPreviewUrl) {
                    URL.revokeObjectURL(currentPreviewUrl);
                }
                currentPreviewUrl = URL.createObjectURL(blob);
                document.getElementById("compare-image").src = currentPreviewUrl;
                setStatus("预览已刷新");
            } catch (error) {
                setStatus(error.message, true);
            }
        }

        function schedulePreview() {
            clearTimeout(previewTimer);
            previewTimer = setTimeout(fetchPreview, 250);
        }

        async function loadPresets() {
            const response = await fetch("/api/workbench/presets");
            const data = await response.json();
            const select = document.getElementById("preset-select");
            select.innerHTML = '<option value="">选择已保存预设</option>';
            data.presets.forEach((preset, index) => {
                const option = document.createElement("option");
                option.value = String(index);
                option.textContent = preset.name;
                option.dataset.params = JSON.stringify(preset.params);
                select.appendChild(option);
            });
        }

        async function savePreset() {
            const name = window.prompt("输入预设名称");
            if (!name) {
                return;
            }
            const response = await fetch("/api/workbench/presets", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ name, params: currentParams })
            });
            const data = await response.json();
            if (!response.ok) {
                setStatus(data.error || "保存预设失败", true);
                return;
            }
            await loadPresets();
            setStatus(`预设已保存：${name}`);
        }

        function applySelectedPreset() {
            const select = document.getElementById("preset-select");
            if (!select.value) {
                return;
            }
            const option = select.options[select.selectedIndex];
            currentParams = structuredClone(JSON.parse(option.dataset.params));
            renderParams();
            pushHistory(currentParams, `已应用预设：${option.textContent}`);
            schedulePreview();
        }

        function resetParams() {
            currentParams = structuredClone(DEFAULT_PARAMS);
            renderParams();
            pushHistory(currentParams, "已恢复默认参数");
            schedulePreview();
        }

        document.getElementById("upload-button").addEventListener("click", () => {
            document.getElementById("image-upload").click();
        });

        document.getElementById("image-upload").addEventListener("change", (event) => {
            const [file] = event.target.files;
            if (!file) {
                return;
            }
            currentFile = file;
            if (currentObjectUrl) {
                URL.revokeObjectURL(currentObjectUrl);
            }
            currentObjectUrl = URL.createObjectURL(file);
            document.getElementById("original-image").src = currentObjectUrl;
            setStatus(`已加载图片：${file.name}`);
            schedulePreview();
        });

        document.getElementById("undo-button").addEventListener("click", () => {
            if (historyIndex > 0) {
                restoreSnapshot(historyIndex - 1, "已撤销到上一步参数");
            }
        });

        document.getElementById("redo-button").addEventListener("click", () => {
            if (historyIndex < historyStack.length - 1) {
                restoreSnapshot(historyIndex + 1, "已重做到下一步参数");
            }
        });

        document.getElementById("reset-button").addEventListener("click", resetParams);
        document.getElementById("save-preset-button").addEventListener("click", savePreset);
        document.getElementById("apply-preset-button").addEventListener("click", applySelectedPreset);

        document.addEventListener("keydown", (event) => {
            if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === "z" && !event.shiftKey) {
                event.preventDefault();
                document.getElementById("undo-button").click();
            } else if ((event.ctrlKey || event.metaKey) && (event.key.toLowerCase() === "y" || (event.shiftKey && event.key.toLowerCase() === "z"))) {
                event.preventDefault();
                document.getElementById("redo-button").click();
            }
        });

        renderParams();
        updateHistoryButtons();
        loadPresets();
    </script>
</body>
</html>
"""


def _json_dumps(data):
    return json.dumps(data, ensure_ascii=False)


def _read_presets():
    if not WORKBENCH_PRESET_FILE.exists():
        return []

    with open(WORKBENCH_PRESET_FILE, "r", encoding="utf-8") as file:
        try:
            payload = json.load(file)
        except json.JSONDecodeError:
            return []
    return payload if isinstance(payload, list) else []


def _write_presets(presets):
    WORKBENCH_PRESET_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(WORKBENCH_PRESET_FILE, "w", encoding="utf-8") as file:
        json.dump(presets, file, ensure_ascii=False, indent=2)


def _decode_uploaded_grayscale(file_storage):
    image_bytes = file_storage.read()
    if not image_bytes:
        raise ValueError("empty image upload")

    buffer = np.frombuffer(image_bytes, dtype=np.uint8)
    image = cv2.imdecode(buffer, cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError("cannot decode uploaded image")
    return image


def _build_batch_output_dir():
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = WORKBENCH_BATCH_DIR / timestamp
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


@app.route("/")
def index():
    return render_template_string(
        HTML_TEMPLATE,
        default_params=_json_dumps(DEFAULT_WORKBENCH_PARAMS),
        param_specs=_json_dumps(WORKBENCH_PARAM_SPECS),
    )


@app.route("/api/workbench/preview", methods=["POST"])
def workbench_preview():
    uploaded = request.files.get("image")
    if uploaded is None or not uploaded.filename:
        return jsonify({"success": False, "error": "missing image upload"}), 400

    raw_params = request.form.get("params", "{}")
    try:
        params = json.loads(raw_params)
    except json.JSONDecodeError:
        return jsonify({"success": False, "error": "invalid params json"}), 400

    try:
        image = _decode_uploaded_grayscale(uploaded)
        enhanced = workbench_processor.process_preview(image, params)
    except ValueError as error:
        return jsonify({"success": False, "error": str(error)}), 400

    ok, encoded = cv2.imencode(".png", enhanced)
    if not ok:
        return jsonify({"success": False, "error": "failed to encode preview"}), 500

    return send_file(
        io.BytesIO(encoded.tobytes()),
        mimetype="image/png",
        download_name="preview.png",
    )


@app.route("/api/workbench/presets", methods=["GET", "POST"])
def workbench_presets():
    if request.method == "GET":
        return jsonify({"success": True, "presets": _read_presets()})

    payload = request.get_json(silent=True) or {}
    name = str(payload.get("name", "")).strip()
    if not name:
        return jsonify({"success": False, "error": "preset name is required"}), 400

    params = clamp_workbench_params(payload.get("params", {}))
    presets = _read_presets()
    updated_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    existing = next((item for item in presets if item.get("name") == name), None)
    if existing:
        existing["params"] = params
        existing["updated_at"] = updated_at
    else:
        presets.append({"name": name, "params": params, "updated_at": updated_at})

    presets.sort(key=lambda item: item["updated_at"], reverse=True)
    _write_presets(presets)
    return jsonify({"success": True, "presets": presets})


@app.route("/api/workbench/batch-apply", methods=["POST"])
def workbench_batch_apply():
    uploads = request.files.getlist("images")
    if not uploads:
        return jsonify({"success": False, "error": "missing batch images"}), 400

    raw_params = request.form.get("params", "{}")
    try:
        params = json.loads(raw_params)
    except json.JSONDecodeError:
        return jsonify({"success": False, "error": "invalid params json"}), 400

    output_dir = _build_batch_output_dir()
    outputs = []

    for index, upload in enumerate(uploads, start=1):
        image = _decode_uploaded_grayscale(upload)
        enhanced = workbench_processor.process_preview(image, params)
        name = Path(upload.filename or f"image-{index}.png").stem
        output_path = output_dir / f"{name}_enhanced.png"
        cv2.imwrite(str(output_path), enhanced)
        outputs.append(str(output_path))

    return jsonify(
        {
            "success": True,
            "processed": len(outputs),
            "output_dir": str(output_dir),
            "outputs": outputs,
        }
    )


@app.route("/api/detect", methods=["POST"])
def detect():
    data = request.json or {}
    urls = data.get("urls", [])

    if not urls:
        return jsonify({"success": False, "error": "请提供图片 URL"})

    task_id = task_manager.create_task(urls)

    def run_task():
        task_manager.execute_task(task_id)
        save_to_history(task_id, urls)

    thread = threading.Thread(target=run_task)
    thread.start()

    return jsonify({"success": True, "task_id": task_id})


@app.route("/api/task/<task_id>/status", methods=["GET"])
def get_task_status(task_id):
    try:
        status = task_manager.get_task_status(task_id)
        return jsonify(status)
    except ValueError as error:
        return jsonify({"error": str(error)}), 404


@app.route("/api/task/<task_id>/results", methods=["GET"])
def get_task_results(task_id):
    try:
        results = task_manager.get_task_results(task_id)
        return jsonify({"success": True, "results": results})
    except ValueError as error:
        return jsonify({"error": str(error)}), 404


@app.route("/api/task/<task_id>/export", methods=["GET"])
def export_task_results(task_id):
    try:
        results = task_manager.get_task_results(task_id)

        df_data = []
        for result in results:
            row = {
                "URL": result["url"],
                "下载成功": result["download_success"],
                "检测成功": result["detection_success"],
                "零部件": ", ".join([component["class"] for component in result["components"]]),
                "旋转角度": result["rotation"],
                "方向置信度": result["orientation_confidence"],
            }
            for anomaly_type, score in result["anomaly_scores"].items():
                row[anomaly_type] = score
            df_data.append(row)

        df = pd.DataFrame(df_data)
        output_path = history_dir / f"task_{task_id}_results.csv"
        df.to_csv(output_path, index=False, encoding="utf-8-sig")

        return send_file(output_path, as_attachment=True, download_name=f"detection_results_{task_id}.csv")
    except Exception as error:
        return jsonify({"error": str(error)}), 500


@app.route("/api/history", methods=["GET"])
def get_history():
    history_files = list(history_dir.glob("history_*.json"))

    history = []
    for hist_file in history_files:
        with open(hist_file, "r", encoding="utf-8") as file:
            history.append(json.load(file))

    history.sort(key=lambda item: item["timestamp"], reverse=True)
    return jsonify({"history": history})


@app.route("/api/history/export", methods=["GET"])
def export_history():
    try:
        history_files = list(history_dir.glob("history_*.json"))

        all_data = []
        for hist_file in history_files:
            with open(hist_file, "r", encoding="utf-8") as file:
                all_data.append(json.load(file))

        df = pd.DataFrame(all_data)
        output_path = history_dir / "all_history.csv"
        df.to_csv(output_path, index=False, encoding="utf-8-sig")

        return send_file(output_path, as_attachment=True, download_name="history.csv")
    except Exception as error:
        return jsonify({"error": str(error)}), 500


def save_to_history(task_id, urls):
    try:
        task = task_manager.tasks.get(task_id)
        if not task:
            return

        history_data = {
            "task_id": task_id,
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "image_count": len(urls),
            "status": task["status"],
            "urls": urls,
        }

        history_file = history_dir / f"history_{task_id}.json"
        with open(history_file, "w", encoding="utf-8") as file:
            json.dump(history_data, file, ensure_ascii=False, indent=2)
    except Exception as error:
        print(f"保存历史记录失败: {error}")


if __name__ == "__main__":
    host = app_config.app_config.get("web.host", "0.0.0.0")
    port = app_config.app_config.get("web.port", 5000)
    debug = app_config.app_config.get("web.debug", False)
    app.run(host=host, port=port, debug=debug)
