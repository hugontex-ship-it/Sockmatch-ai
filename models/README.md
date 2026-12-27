# SockMatch YOLO ONNX Model

Drop a trained single-class YOLOv8n or YOLO11n **sock** detector here as:

```
models/sock-yolo.onnx
```

Once present, SockMatch's **YOLO ONNX (Beta)** mode in the web app loads it automatically using **ONNX Runtime Web** (`js/yolo-onnx.js`) — 100% in-browser, free, no API key, and works offline after the first load.

## Quick steps to create `sock-yolo.onnx` (free Google Colab GPU)

1. Grab a public **sock detection** dataset in YOLOv8/YOLO11 format from [Roboflow Universe](https://universe.roboflow.com/search?q=class%3Asock) (for example, *Sock detection* or *Socks Identification*) and unzip it to `./dataset/`.
2. Install Ultralytics and run:
   ```bash
   pip install ultralytics onnx onnxslim
   python training/train_sock_yolo.py --data ./dataset/data.yaml --epochs 50
   ```
3. Commit `models/sock-yolo.onnx` and push to `main`. GitHub Pages serves it automatically.

Expected model contract:
- Input: `[1, 3, 640, 640]` float32 RGB normalized `0..1` (letterboxed with RGB `114,114,114`)
- Output: `[1, 4 + numClasses, numAnchors]` (standard Ultralytics ONNX export)
