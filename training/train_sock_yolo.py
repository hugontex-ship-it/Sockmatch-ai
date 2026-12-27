"""
Train a lightweight YOLO11n / YOLOv8n single-class sock detector and export to ONNX
for SockMatch's in-browser ONNX Runtime Web engine (js/yolo-onnx.js).

Usage (e.g. Google Colab with free T4 GPU):
  1. Download a sock object-detection dataset in YOLOv8/YOLO11 format
     (e.g. from Roboflow Universe: search "class:sock") and unzip it to ./dataset
     so ./dataset/data.yaml exists.
  2. pip install ultralytics onnx onnxslim
  3. python training/train_sock_yolo.py --data ./dataset/data.yaml --epochs 50
  4. Copy the exported models/sock-yolo.onnx into this repo and push to GitHub Pages.
"""

import argparse
from pathlib import Path
import shutil
from ultralytics import YOLO


def main():
    parser = argparse.ArgumentParser(description="Train & export a sock YOLO detector to ONNX")
    parser.add_argument("--data", required=True, help="Path to dataset data.yaml")
    parser.add_argument("--base", default="yolo11n.pt", help="Base model (yolo11n.pt or yolov8n.pt)")
    parser.add_argument("--epochs", type=int, default=50, help="Training epochs")
    parser.add_argument("--imgsz", type=int, default=640, help="Input image size")
    parser.add_argument("--out", default="models/sock-yolo.onnx", help="Output ONNX path")
    args = parser.parse_args()

    model = YOLO(args.base)
    results = model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        single_cls=True,
        patience=15,
        project="runs/sockmatch",
        name="sock-yolo",
    )

    best_pt = Path(results.save_dir) / "weights" / "best.pt"
    best = YOLO(str(best_pt))
    exported = best.export(format="onnx", imgsz=args.imgsz, simplify=True, opset=12)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(exported, out_path)
    print(f"\nDone! Exported ONNX model saved to: {out_path}")
    print("Commit and push this file to GitHub Pages to enable YOLO auto-detection in SockMatch.")


if __name__ == "__main__":
    main()
