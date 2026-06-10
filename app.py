"""MNIST 手写数字识别 Web 服务"""

from __future__ import annotations

import io
from pathlib import Path

import torch
from fastapi import FastAPI, File, UploadFile
from fastapi.responses import HTMLResponse
from PIL import Image

from predict import load_model, predict_pil_image

MODEL_PATH = Path("./checkpoints/mnist_cnn.pth")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

app = FastAPI(title="MNIST 手写数字识别")
model = None


@app.on_event("startup")
def load_checkpoint():
    global model
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"模型不存在: {MODEL_PATH.resolve()}\n请先运行: python train.py"
        )
    model = load_model(MODEL_PATH, DEVICE)


@app.get("/", response_class=HTMLResponse)
def index():
    return """<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>MNIST 手写数字识别</title>
  <style>
    * { box-sizing: border-box; }
    body { font-family: system-ui, sans-serif; max-width: 520px; margin: 40px auto; padding: 0 16px; }
    h1 { font-size: 1.4rem; }
    .tabs { display: flex; gap: 4px; margin-top: 16px; }
    .tab {
      flex: 1; padding: 10px 8px; border: 1px solid #ddd; background: #f8fafc;
      border-radius: 8px 8px 0 0; cursor: pointer; font-size: 0.9rem; text-align: center;
    }
    .tab.active { background: #fff; border-bottom-color: #fff; font-weight: 600; color: #2563eb; }
    .card { border: 1px solid #ddd; border-radius: 0 8px 8px 8px; padding: 20px; background: #fff; }
    .panel { display: none; }
    .panel.active { display: block; }
    input[type=file] { width: 100%; margin: 12px 0; }
    button {
      background: #2563eb; color: #fff; border: none; padding: 10px 20px;
      border-radius: 6px; cursor: pointer; font-size: 1rem;
    }
    button:hover { background: #1d4ed8; }
    button.secondary { background: #64748b; }
    button.secondary:hover { background: #475569; }
    button:disabled { background: #94a3b8; cursor: not-allowed; }
    .btn-row { display: flex; gap: 8px; margin-top: 12px; }
    .btn-row button { flex: 1; }
    #preview { max-width: 140px; margin: 12px auto; display: block; image-rendering: pixelated; }
    #camera-video {
      width: 100%; max-height: 280px; background: #000; border-radius: 6px;
      display: none; object-fit: cover;
    }
    #camera-capture { display: none; max-width: 140px; margin: 12px auto; border-radius: 4px; }
    #draw-canvas {
      display: block; width: 280px; height: 280px; margin: 0 auto;
      background: #000; border-radius: 6px; touch-action: none; cursor: crosshair;
    }
    .hint { color: #64748b; font-size: 0.85rem; margin: 0 0 12px; }
    #result { margin-top: 20px; border: 1px solid #ddd; border-radius: 8px; padding: 20px; }
    #result.empty { color: #94a3b8; text-align: center; }
    .digit { font-size: 4rem; font-weight: bold; color: #2563eb; text-align: center; }
    .conf { color: #666; margin-top: 4px; text-align: center; }
    .bars { margin-top: 16px; text-align: left; font-size: 0.85rem; }
    .bar-row { display: flex; align-items: center; gap: 8px; margin: 4px 0; }
    .bar-label { width: 16px; text-align: right; }
    .bar-track { flex: 1; background: #eee; border-radius: 3px; height: 12px; }
    .bar-fill { background: #2563eb; height: 100%; border-radius: 3px; }
    .bar-pct { width: 48px; text-align: right; color: #666; }
    .error { color: #dc2626; text-align: center; }
  </style>
</head>
<body>
  <h1>MNIST 手写数字识别</h1>
  <p>支持上传图片、摄像头拍照、手写画板三种方式，CNN 识别 0–9。</p>

  <div class="tabs">
    <button class="tab active" data-tab="upload">上传图片</button>
    <button class="tab" data-tab="camera">摄像头</button>
    <button class="tab" data-tab="draw">手写画板</button>
  </div>

  <div class="card">
    <div id="panel-upload" class="panel active">
      <p class="hint">选择一张手写数字图片（PNG/JPG）。</p>
      <input type="file" id="file" accept="image/*">
      <img id="preview" alt="" style="display:none">
      <button id="btn-upload-predict" style="width:100%; margin-top:12px">识别</button>
    </div>

    <div id="panel-camera" class="panel">
      <p class="hint">将手写数字对准摄像头，白底黑字或黑底白字均可。</p>
      <video id="camera-video" autoplay playsinline muted></video>
      <img id="camera-capture" alt="截图预览">
      <div class="btn-row">
        <button id="btn-camera-start" class="secondary">打开摄像头</button>
        <button id="btn-camera-capture" disabled>拍照</button>
      </div>
      <button id="btn-camera-predict" style="width:100%; margin-top:8px" disabled>识别</button>
    </div>

    <div id="panel-draw" class="panel">
      <p class="hint">在下方黑色区域用鼠标或手指写一个数字（0–9）。</p>
      <canvas id="draw-canvas" width="280" height="280"></canvas>
      <div class="btn-row">
        <button id="btn-draw-clear" class="secondary">清除</button>
        <button id="btn-draw-predict">识别</button>
      </div>
    </div>
  </div>

  <div id="result" class="empty">识别结果将显示在这里</div>

  <script>
    const resultEl = document.getElementById('result');
    let cameraStream = null;
    let capturedBlob = null;

    function showResult(data, isError) {
      if (isError) {
        resultEl.className = 'error';
        resultEl.innerHTML = data;
        return;
      }
      resultEl.className = '';
      const bars = data.probabilities.map(p =>
        `<div class="bar-row">
          <span class="bar-label">${p.digit}</span>
          <div class="bar-track"><div class="bar-fill" style="width:${(p.prob*100).toFixed(1)}%"></div></div>
          <span class="bar-pct">${(p.prob*100).toFixed(1)}%</span>
        </div>`).join('');
      resultEl.innerHTML =
        `<div class="digit">${data.digit}</div>
         <div class="conf">置信度 ${(data.confidence*100).toFixed(2)}%</div>
         <div class="bars">${bars}</div>`;
    }

    async function predictFromBlob(blob, filename) {
      resultEl.className = '';
      resultEl.innerHTML = '识别中...';
      const fd = new FormData();
      fd.append('file', blob, filename || 'capture.png');
      try {
        const res = await fetch('/predict', { method: 'POST', body: fd });
        const data = await res.json();
        if (!res.ok) {
          showResult(data.detail || '识别失败', true);
          return;
        }
        showResult(data, false);
      } catch (e) {
        showResult('网络错误，请重试', true);
      }
    }

    // --- Tabs ---
    document.querySelectorAll('.tab').forEach(tab => {
      tab.addEventListener('click', () => {
        document.querySelectorAll('.tab').forEach(t => t.classList.remove('active'));
        document.querySelectorAll('.panel').forEach(p => p.classList.remove('active'));
        tab.classList.add('active');
        document.getElementById('panel-' + tab.dataset.tab).classList.add('active');
        if (tab.dataset.tab !== 'camera') stopCamera();
      });
    });

    // --- Upload ---
    const fileInput = document.getElementById('file');
    const preview = document.getElementById('preview');
    fileInput.addEventListener('change', () => {
      const f = fileInput.files[0];
      if (!f) return;
      preview.src = URL.createObjectURL(f);
      preview.style.display = 'block';
    });
    document.getElementById('btn-upload-predict').addEventListener('click', () => {
      const f = fileInput.files[0];
      if (!f) { alert('请先选择图片'); return; }
      predictFromBlob(f, f.name);
    });

    // --- Camera ---
    const video = document.getElementById('camera-video');
    const capturePreview = document.getElementById('camera-capture');
    const btnStart = document.getElementById('btn-camera-start');
    const btnCapture = document.getElementById('btn-camera-capture');
    const btnCameraPredict = document.getElementById('btn-camera-predict');

    async function startCamera() {
      try {
        cameraStream = await navigator.mediaDevices.getUserMedia({
          video: { facingMode: 'environment', width: { ideal: 640 }, height: { ideal: 480 } },
          audio: false
        });
        video.srcObject = cameraStream;
        video.style.display = 'block';
        capturePreview.style.display = 'none';
        capturedBlob = null;
        btnStart.textContent = '关闭摄像头';
        btnCapture.disabled = false;
        btnCameraPredict.disabled = true;
      } catch (e) {
        alert('无法访问摄像头：' + (e.message || '请检查权限'));
      }
    }

    function stopCamera() {
      if (cameraStream) {
        cameraStream.getTracks().forEach(t => t.stop());
        cameraStream = null;
      }
      video.srcObject = null;
      video.style.display = 'none';
      btnStart.textContent = '打开摄像头';
      btnCapture.disabled = true;
    }

    btnStart.addEventListener('click', () => {
      if (cameraStream) stopCamera();
      else startCamera();
    });

    btnCapture.addEventListener('click', () => {
      const c = document.createElement('canvas');
      c.width = video.videoWidth;
      c.height = video.videoHeight;
      c.getContext('2d').drawImage(video, 0, 0);
      c.toBlob(blob => {
        capturedBlob = blob;
        capturePreview.src = URL.createObjectURL(blob);
        capturePreview.style.display = 'block';
        btnCameraPredict.disabled = false;
      }, 'image/png');
    });

    btnCameraPredict.addEventListener('click', () => {
      if (!capturedBlob) { alert('请先拍照'); return; }
      predictFromBlob(capturedBlob, 'camera.png');
    });

    // --- Draw canvas ---
    const canvas = document.getElementById('draw-canvas');
    const ctx = canvas.getContext('2d');
    let drawing = false;

    function clearCanvas() {
      ctx.fillStyle = '#000';
      ctx.fillRect(0, 0, canvas.width, canvas.height);
    }
    clearCanvas();

    function canvasPos(e) {
      const rect = canvas.getBoundingClientRect();
      const scaleX = canvas.width / rect.width;
      const scaleY = canvas.height / rect.height;
      const src = e.touches ? e.touches[0] : e;
      return {
        x: (src.clientX - rect.left) * scaleX,
        y: (src.clientY - rect.top) * scaleY
      };
    }

    function startDraw(e) {
      e.preventDefault();
      drawing = true;
      const p = canvasPos(e);
      ctx.beginPath();
      ctx.moveTo(p.x, p.y);
    }

    function moveDraw(e) {
      if (!drawing) return;
      e.preventDefault();
      const p = canvasPos(e);
      ctx.lineWidth = 22;
      ctx.lineCap = 'round';
      ctx.lineJoin = 'round';
      ctx.strokeStyle = '#fff';
      ctx.lineTo(p.x, p.y);
      ctx.stroke();
      ctx.beginPath();
      ctx.moveTo(p.x, p.y);
    }

    function endDraw(e) {
      if (e) e.preventDefault();
      drawing = false;
    }

    canvas.addEventListener('mousedown', startDraw);
    canvas.addEventListener('mousemove', moveDraw);
    canvas.addEventListener('mouseup', endDraw);
    canvas.addEventListener('mouseleave', endDraw);
    canvas.addEventListener('touchstart', startDraw, { passive: false });
    canvas.addEventListener('touchmove', moveDraw, { passive: false });
    canvas.addEventListener('touchend', endDraw);

    document.getElementById('btn-draw-clear').addEventListener('click', clearCanvas);
    document.getElementById('btn-draw-predict').addEventListener('click', () => {
      canvas.toBlob(blob => predictFromBlob(blob, 'draw.png'), 'image/png');
    });
  </script>
</body>
</html>"""


@app.post("/predict")
async def predict_api(file: UploadFile = File(...)):
    content = await file.read()
    image = Image.open(io.BytesIO(content))

    digit, confidence, all_probs = predict_pil_image(model, image, DEVICE)

    ranked = sorted(all_probs.items(), key=lambda x: x[1], reverse=True)
    return {
        "digit": digit,
        "confidence": confidence,
        "probabilities": [
            {"digit": d, "prob": p} for d, p in ranked
        ],
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=True)
