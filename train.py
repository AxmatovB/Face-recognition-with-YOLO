"""Train (or fine-tune) the person detector.

Examples
--------
    python train.py                                   # same settings as runs/detect/train2
    python train.py --epochs 50 --imgsz 640 --device 0
    python train.py --weights runs/detect/train2/weights/best.pt --epochs 10   # fine-tune
"""

import argparse

from ultralytics import YOLO


def main():
    p = argparse.ArgumentParser(description="Train YOLOv8 on the person dataset (data.yaml).")
    p.add_argument("--data", default="data.yaml", help="dataset yaml (default: data.yaml)")
    p.add_argument("--weights", default="yolov8n.pt", help="starting weights (default: yolov8n.pt)")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--imgsz", type=int, default=416)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--device", default="cpu", help="'cpu' or GPU index like '0'")
    p.add_argument("--name", default="train", help="run name under runs/detect/")
    args = p.parse_args()

    model = YOLO(args.weights)
    model.train(data=args.data, epochs=args.epochs, imgsz=args.imgsz, batch=args.batch,
                device=args.device, name=args.name)
    metrics = model.val()
    print(f"mAP50: {metrics.box.map50:.3f}   mAP50-95: {metrics.box.map:.3f}")


if __name__ == "__main__":
    main()
