import base64
from pathlib import Path

import cv2
import numpy as np
from flask import Flask, render_template_string, request
from ultralytics import YOLO


ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "weights" / "best.pt"

app = Flask(__name__)
model = YOLO(str(MODEL_PATH) if MODEL_PATH.exists() else "yolov8n.pt")


HTML = """
<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>YOLOv8 行人检测</title>
  <style>
    * { box-sizing: border-box; }
    body {
      margin: 0;
      min-height: 100vh;
      font-family: "Microsoft YaHei", system-ui, sans-serif;
      background: #111827;
      color: #f9fafb;
      display: flex;
      flex-direction: column;
      align-items: center;
      padding: 40px 20px;
    }
    h1 { margin: 0 0 24px; font-size: 30px; }
    .upload-box {
      width: min(420px, 92vw);
      padding: 36px 24px;
      border: 2px dashed #38bdf8;
      border-radius: 10px;
      background: #1f2937;
      text-align: center;
      cursor: pointer;
    }
    .upload-box input { display: none; }
    .icon { font-size: 42px; margin-bottom: 10px; }
    button {
      margin-top: 18px;
      padding: 11px 32px;
      border: 0;
      border-radius: 6px;
      background: #38bdf8;
      color: #0f172a;
      font-weight: 700;
      cursor: pointer;
    }
    button:disabled { background: #6b7280; cursor: not-allowed; }
    .preview, .result { margin-top: 24px; text-align: center; }
    img { max-width: min(900px, 92vw); border-radius: 8px; }
    .info { margin: 10px 0; color: #38bdf8; font-size: 18px; }
  </style>
</head>
<body>
  <h1>YOLOv8 行人检测</h1>
  <div class="upload-box" onclick="document.getElementById('fileInput').click()">
    <div class="icon">📷</div>
    <p>点击选择图片进行行人检测</p>
    <input type="file" id="fileInput" accept="image/*">
  </div>
  <button id="btn" onclick="upload()" disabled>开始检测</button>
  <div class="preview" id="preview"></div>
  <div class="result" id="result"></div>

  <script>
    const fileInput = document.getElementById("fileInput");
    const button = document.getElementById("btn");
    let selectedFile = null;

    fileInput.onchange = () => {
      selectedFile = fileInput.files[0];
      if (!selectedFile) return;
      button.disabled = false;
      const reader = new FileReader();
      reader.onload = (event) => {
        document.getElementById("preview").innerHTML = `<img src="${event.target.result}">`;
        document.getElementById("result").innerHTML = "";
      };
      reader.readAsDataURL(selectedFile);
    };

    function upload() {
      if (!selectedFile) return;
      button.disabled = true;
      button.textContent = "检测中...";
      const formData = new FormData();
      formData.append("image", selectedFile);
      fetch("/detect", { method: "POST", body: formData })
        .then((response) => response.json())
        .then((data) => {
          button.disabled = false;
          button.textContent = "开始检测";
          if (data.error) {
            document.getElementById("result").innerHTML = `<p class="info">错误：${data.error}</p>`;
            return;
          }
          document.getElementById("result").innerHTML =
            `<p class="info">检测到 ${data.count} 个行人</p><img src="data:image/jpeg;base64,${data.image}">`;
        })
        .catch(() => {
          button.disabled = false;
          button.textContent = "开始检测";
          document.getElementById("result").innerHTML = '<p class="info">检测失败，请重试</p>';
        });
    }
  </script>
</body>
</html>
"""


@app.route("/")
def index():
    return render_template_string(HTML)


@app.route("/detect", methods=["POST"])
def detect():
    file = request.files.get("image")
    if not file:
        return {"error": "No image uploaded"}

    image_bytes = file.read()
    image_array = np.frombuffer(image_bytes, np.uint8)
    image = cv2.imdecode(image_array, cv2.IMREAD_COLOR)
    if image is None:
        return {"error": "Cannot read image"}

    results = model(image, classes=[0], conf=0.5, verbose=False)
    annotated = results[0].plot()
    count = len(results[0].boxes)

    ok, buffer = cv2.imencode(".jpg", annotated)
    if not ok:
        return {"error": "Cannot encode result image"}

    encoded = base64.b64encode(buffer).decode("utf-8")
    return {"count": count, "image": encoded}


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
