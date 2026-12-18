<div align="center">

# 🧍 Real-Time Person Detection with YOLOv8 + Edge Analysis

**Detect people from a webcam, video or image with a custom-trained YOLOv8n model, then compare Canny and Sobel edge maps of the detected person using SSIM.**

[![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Ultralytics YOLOv8](https://img.shields.io/badge/Ultralytics-YOLOv8n-111F68)](https://docs.ultralytics.com/)
[![OpenCV](https://img.shields.io/badge/OpenCV-4.x-5C3EE8?logo=opencv&logoColor=white)](https://opencv.org/)
[![scikit-image](https://img.shields.io/badge/scikit--image-SSIM-F7931E)](https://scikit-image.org/)
[![mAP@0.5](https://img.shields.io/badge/mAP%400.5-0.538-success)](#-model-accuracy)
[![Precision](https://img.shields.io/badge/Precision-0.633-blue)](#-model-accuracy)
[![Recall](https://img.shields.io/badge/Recall-0.495-blue)](#-model-accuracy)

<img src="assets/demo_detection.jpg" width="42%" alt="Person detection demo">&nbsp;
<img src="assets/demo_edges.jpg" width="56%" alt="Canny vs Sobel comparison">

</div>

> **Note:** despite the repository name, the model detects **whole persons** (class `person`). It does not identify faces or tell people apart.

---

## 📑 Contents

- [Features](#-features)
- [How it works](#-how-it-works)
- [Model accuracy](#-model-accuracy)
- [Installation](#-installation)
- [Usage](#-usage)
- [Output](#%EF%B8%8F-output)
- [Training your own model](#%EF%B8%8F-training-your-own-model)
- [Project structure](#-project-structure)
- [O'zbekcha qisqacha](#-ozbekcha-qisqacha)

---

## ✨ Features

| | |
|---|---|
| 🎥 **Any source** | Webcam (`0`, `1`, ...), video file or a single image |
| 🧍 **Person detection** | Custom YOLOv8n model trained on the `person` class (`best.pt` included) |
| 🎚️ **Adjustable threshold** | `--conf` confidence threshold, `--imgsz` inference size, `--device cpu/0` |
| ⚡ **Live HUD** | Smoothed FPS counter and number of detected persons on screen |
| 🏷️ **Confidence labels** | Every box shows a score such as `person 0.84` |
| 🔍 **Edge analysis** | Canny vs Sobel on the most confident person, compared with **SSIM** |
| 💾 **Saving** | Edge results once, every N seconds, or on the **S** key; annotated video with `--save-video` |
| 🖥️ **Headless mode** | `--no-show` for servers or SSH without a display |
| 🏋️ **Training script** | `train.py` with the same settings as the included model |

<div align="center">
<img src="assets/demo_video_frame.jpg" width="60%" alt="Video mode with FPS counter">
<br><sub>Video mode: confidence label on the box, FPS and person count in the corner.</sub>
</div>

---

## 🔧 How it works

```mermaid
flowchart LR
    A[Webcam / video / image] --> B[YOLOv8n<br/>best.pt]
    B --> C{person<br/>found?}
    C -- yes --> D[Draw box + score<br/>FPS overlay]
    C -- yes --> E[Crop most confident person]
    E --> F[Grayscale + Gaussian blur]
    F --> G[Canny edges]
    F --> H[Sobel magnitude<br/>normalized 0-255]
    G --> I[SSIM similarity]
    H --> I
    I --> J[(natija/ folder)]
    D --> K[Window / saved video]
```

1. Each frame goes through the YOLOv8n model (input size 416, the size it was trained at).
2. Only `person` boxes above the confidence threshold are kept and clipped to the frame.
3. Boxes, scores, FPS and the person count are drawn on a copy of the frame.
4. The most confident person is cropped from the **clean** frame, so the green box is not part of the edge image.
5. The crop is converted to grayscale and blurred, then **Canny** and **Sobel** edges are computed from the same input.
6. Both edge maps are compared with **SSIM** (Structural Similarity Index) and the score is written on the comparison image.

---

## 📊 Model accuracy

All numbers below come from the repository's own training log [`runs/detect/train2/results.csv`](runs/detect/train2/results.csv) and were measured on the **validation split** of the training dataset (the dataset itself is not in the repo). The last epoch (20) is also the best one, so `best.pt` matches these values.

| Metric | Value | Meaning |
|---|:---:|---|
| **mAP@0.5** | **0.538** (53.8 %) | Mean average precision at IoU 0.5, the main detection score |
| **mAP@0.5:0.95** | **0.297** (29.7 %) | Average precision over IoU 0.5 to 0.95 (stricter box fit) |
| **Precision** | **0.633** (63.3 %) | Share of predicted boxes that are real persons |
| **Recall** | **0.495** (49.5 %) | Share of real persons that the model finds |
| **F1 score** | 0.555 | Harmonic mean of the precision and recall above |

**Training setup** (from [`runs/detect/train2/args.yaml`](runs/detect/train2/args.yaml)):

| Parameter | Value |
|---|---|
| Base model | `yolov8n.pt` (pretrained) |
| Classes | 1 (`person`) |
| Epochs | 20 |
| Image size | 416 |
| Batch size | 8 |
| Device | CPU |
| Total training time | about 7.2 hours (26,032 s) |
| Model file size | 6.2 MB |

**Progress over training** (epoch 1 → epoch 20):

| Metric | Epoch 1 | Epoch 20 | Change |
|---|:---:|:---:|:---:|
| mAP@0.5 | 0.379 | 0.538 | +0.159 |
| mAP@0.5:0.95 | 0.179 | 0.297 | +0.118 |
| Precision | 0.495 | 0.633 | +0.138 |
| Recall | 0.395 | 0.495 | +0.100 |
| Val box loss | 1.789 | 1.490 | −0.299 |
| Val class loss | 1.837 | 1.207 | −0.630 |

<div align="center">
<img src="assets/metrics.png" width="95%" alt="Training metrics">
</div>

<details>
<summary><b>More training plots (click to open)</b></summary>

| Precision-Recall curve | Normalized confusion matrix |
|---|---|
| ![PR curve](runs/detect/train2/BoxPR_curve.png) | ![Confusion matrix](runs/detect/train2/confusion_matrix_normalized.png) |

| F1-confidence curve | Ultralytics summary |
|---|---|
| ![F1 curve](runs/detect/train2/BoxF1_curve.png) | ![Results](runs/detect/train2/results.png) |

**Validation batch, ground truth vs prediction:**

| Labels | Predictions |
|---|---|
| ![val labels](runs/detect/train2/val_batch0_labels.jpg) | ![val pred](runs/detect/train2/val_batch0_pred.jpg) |

</details>

> The loss curves were still going down at epoch 20, so more epochs (or `yolov8s` with `imgsz 640` on a GPU) should raise these scores.

---

## 📦 Installation

```bash
git clone https://github.com/AxmatovB/Face-recognition-with-YOLO.git
cd Face-recognition-with-YOLO

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

pip install -r requirements.txt
```

The trained model is already in the repo at `runs/detect/train2/weights/best.pt`, and `detecter.py` finds it automatically from any folder. A GPU is optional.

---

## 🚀 Usage

```bash
# Default webcam, results saved to natija/
python detecter.py

# Another camera, higher confidence threshold
python detecter.py --source 1 --conf 0.5

# Video file, save the annotated video, edge comparison every 3 seconds
python detecter.py --source street.mp4 --save-video --edges always --interval 3

# Single image without a window (works on a server)
python detecter.py --source photo.jpg --no-show

# Your own weights, on GPU
python detecter.py --model path/to/best.pt --device 0
```

**All options**

| Option | Default | Description |
|---|---|---|
| `--source` | `0` | Webcam index, video file or image file |
| `--model` | `runs/detect/train2/weights/best.pt` | Path to YOLO weights |
| `--conf` | `0.25` | Confidence threshold (0 to 1) |
| `--imgsz` | `416` | Inference image size |
| `--device` | auto | `cpu`, `0`, `1`, ... |
| `--output` | `natija` | Folder for all results |
| `--edges` | `once` | `once` (first detection), `always` (every `--interval` s) or `off` |
| `--interval` | `5` | Seconds between edge saves with `--edges always` |
| `--save-video` | off | Save the annotated stream as `.mp4` |
| `--no-show` | off | Do not open a window |

**Keyboard** (window mode)

| Key | Action |
|---|---|
| `Q` / `Esc` | Quit |
| `S` | Save a new edge comparison for the current frame |
| `P` | Pause / resume |

---

## 🖼️ Output

Everything goes to the `natija/` folder (or the folder given with `--output`):

| File | Content |
|---|---|
| `person.jpg` | Cropped detected person |
| `canny.jpg` | Canny edge map |
| `sobel.jpg` | Sobel gradient magnitude |
| `comparison.jpg` | Canny and Sobel side by side with the SSIM score |
| `<name>_detected.jpg` | Annotated image (image mode) |
| `detect_<time>.mp4` | Annotated video (`--save-video`) |

Files saved with `--edges always` or the **S** key get a timestamp, for example `canny_20261218_094925.jpg`.

---

## 🏋️ Training your own model

1. Put your dataset in YOLO format:

```
datasets/person/
├── images/train/   *.jpg
├── images/val/     *.jpg
├── labels/train/   *.txt
└── labels/val/     *.txt
```

2. Check the paths in `data.yaml` (they are relative to `path:`).
3. Train:

```bash
python train.py                                         # same settings as train2
python train.py --epochs 50 --imgsz 640 --device 0      # longer, on GPU
python train.py --weights runs/detect/train2/weights/best.pt --epochs 10   # fine-tune
```

The new run appears in `runs/detect/<name>/`. Use it with `python detecter.py --model runs/detect/<name>/weights/best.pt`.

---

## 📁 Project structure

```
.
├── detecter.py              # Detection + edge analysis (CLI)
├── train.py                 # Training script
├── data.yaml                # Dataset config (relative paths)
├── requirements.txt
├── .gitignore               # Ignores natija/, datasets/ and base weights
├── assets/                  # Images used in this README
├── runs/detect/
│   ├── train/               # Earlier yolov8s experiment (no weights saved)
│   └── train2/              # Run used by the project
│       ├── weights/best.pt  # ← model used by detecter.py
│       ├── weights/last.pt
│       ├── results.csv      # Per-epoch metrics
│       └── *.png / *.jpg    # Curves and sample batches
└── natija/                  # Output (created automatically, git-ignored)
```

---

## 🇺🇿 O'zbekcha qisqacha

Bu loyiha veb-kamera, video yoki rasmdan **odamni (person)** YOLOv8n modeli bilan aniqlaydi, so'ng topilgan odam rasmida **Canny** va **Sobel** chegaralarini topib, ularni **SSIM** bilan solishtiradi.

```bash
pip install -r requirements.txt
python detecter.py                       # veb-kamera
python detecter.py --source video.mp4    # video
python detecter.py --source rasm.jpg     # rasm
```

Modelning validatsiya natijalari: **mAP@0.5 = 53.8 %**, **mAP@0.5:0.95 = 29.7 %**, **aniqlik (precision) = 63.3 %**, **to'liqlik (recall) = 49.5 %**. Natijalar `natija/` papkasiga saqlanadi. Chiqish uchun **Q**, qo'shimcha saqlash uchun **S**, pauza uchun **P** tugmasi.

---

## 🛠️ Technologies

Python · [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics) · OpenCV · NumPy · scikit-image

## 🙏 Credits

- Demo photo: astronaut Eileen Collins, NASA (public domain), as shipped with scikit-image (`skimage.data.astronaut`).
- Training plots: generated by Ultralytics during training run `train2`.

## 📄 License

No license file is included yet. The project is shared for **educational and experimental purposes**.
