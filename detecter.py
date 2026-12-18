"""Real-time person detection with YOLOv8 + Canny/Sobel edge comparison (SSIM).

Examples
--------
    python detecter.py                              # default webcam (0)
    python detecter.py --source 1                   # second webcam
    python detecter.py --source video.mp4 --save-video
    python detecter.py --source photo.jpg --no-show
    python detecter.py --conf 0.5 --edges off

Keys (when the window is shown):
    q / Esc  - quit
    s        - save a new edge comparison for the current frame
    p        - pause / resume
"""

from __future__ import annotations

import argparse
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from skimage.metrics import structural_similarity as ssim

ROOT = Path(__file__).resolve().parent
DEFAULT_MODEL = ROOT / "runs" / "detect" / "train2" / "weights" / "best.pt"
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
MIN_CROP = 16  # SSIM needs at least a 7x7 window; tiny crops give meaningless edges

GREEN = (0, 200, 0)
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)


# ----------------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------------
def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Person detection with YOLOv8 and Canny/Sobel edge comparison (SSIM).")
    p.add_argument("--source", default="0",
                   help="webcam index (0, 1, ...), video file or image file (default: 0)")
    p.add_argument("--model", default=str(DEFAULT_MODEL),
                   help="path to YOLO weights (default: runs/detect/train2/weights/best.pt)")
    p.add_argument("--conf", type=float, default=0.25, help="confidence threshold (default: 0.25)")
    p.add_argument("--imgsz", type=int, default=416, help="inference image size (model trained at 416)")
    p.add_argument("--device", default=None, help="'cpu', '0' (GPU) ... (default: auto)")
    p.add_argument("--output", default="natija", help="folder for results (default: natija)")
    p.add_argument("--edges", choices=["once", "always", "off"], default="once",
                   help="edge comparison: once = first detection only (default), "
                        "always = every --interval seconds, off = disabled")
    p.add_argument("--interval", type=float, default=5.0,
                   help="seconds between saves when --edges always (default: 5)")
    p.add_argument("--save-video", action="store_true",
                   help="save the annotated video to the output folder")
    p.add_argument("--no-show", action="store_true", help="do not open a window (headless)")
    args = p.parse_args(argv)
    if not 0 < args.conf <= 1:
        p.error("--conf must be between 0 and 1")
    if args.interval <= 0:
        p.error("--interval must be positive")
    return args


# ----------------------------------------------------------------------------
# Drawing helpers
# ----------------------------------------------------------------------------
def put_label(img, text, org, color=GREEN, scale=0.6, thickness=2):
    """Text on a filled background that always stays inside the image."""
    (w, h), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
    x, y = org
    x = max(0, min(x, img.shape[1] - w - 4))
    y = max(h + 4, y)
    cv2.rectangle(img, (x, y - h - 4), (x + w + 4, y + base - 2), color, -1)
    cv2.putText(img, text, (x + 2, y - 2), cv2.FONT_HERSHEY_SIMPLEX, scale, WHITE, thickness,
                cv2.LINE_AA)


def draw_hud(img, fps, count):
    # bottom-left corner, so it never covers the box labels drawn at the top
    put_label(img, f"FPS: {fps:5.1f}   Persons: {count}", (8, img.shape[0] - 12),
              color=BLACK, scale=0.7)


# ----------------------------------------------------------------------------
# Detection
# ----------------------------------------------------------------------------
def detect_people(model, frame, args):
    """Return [(x1, y1, x2, y2, conf), ...] for the 'person' class, clamped to the frame."""
    h, w = frame.shape[:2]
    result = model(frame, conf=args.conf, imgsz=args.imgsz, device=args.device, verbose=False)[0]
    people = []
    for box in result.boxes:
        if model.names[int(box.cls[0])].lower() != "person":
            continue
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)
        if x2 > x1 and y2 > y1:
            people.append((x1, y1, x2, y2, float(box.conf[0])))
    return people


def annotate(frame, people):
    for x1, y1, x2, y2, conf in people:
        cv2.rectangle(frame, (x1, y1), (x2, y2), GREEN, 2)
        put_label(frame, f"person {conf:.2f}", (x1, y1 - 6))


# ----------------------------------------------------------------------------
# Edge analysis
# ----------------------------------------------------------------------------
def edge_comparison(crop):
    """Canny vs Sobel on a BGR crop. Returns (canny, sobel, ssim_percent, comparison_img)."""
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (3, 3), 0)  # same input for both detectors

    canny = cv2.Canny(blurred, 30, 100)

    sx = cv2.Sobel(blurred, cv2.CV_64F, 1, 0, ksize=3)
    sy = cv2.Sobel(blurred, cv2.CV_64F, 0, 1, ksize=3)
    mag = cv2.magnitude(sx, sy)
    # Scale to 0..255. A plain np.uint8() cast wraps values above 255 around.
    sobel = cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

    score = ssim(canny, sobel, data_range=255) * 100

    pair = cv2.cvtColor(np.hstack((canny, sobel)), cv2.COLOR_GRAY2BGR)
    header = np.zeros((40, pair.shape[1], 3), dtype=np.uint8)
    cv2.putText(header, f"Canny | Sobel  SSIM: {score:.2f}%", (8, 27),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2, cv2.LINE_AA)
    return canny, sobel, score, np.vstack((header, pair))


def save_edges(clean_frame, people, out_dir: Path, stamp=True):
    """Run the edge comparison on the most confident person and save the images."""
    candidates = [p for p in people if p[2] - p[0] >= MIN_CROP and p[3] - p[1] >= MIN_CROP]
    if not candidates:
        return None
    x1, y1, x2, y2, _ = max(candidates, key=lambda p: p[4])
    crop = clean_frame[y1:y2, x1:x2]  # from the un-annotated frame: no green box in the crop
    canny, sobel, score, comparison = edge_comparison(crop)

    suffix = datetime.now().strftime("_%Y%m%d_%H%M%S") if stamp else ""
    files = {
        f"person{suffix}.jpg": crop,
        f"canny{suffix}.jpg": canny,
        f"sobel{suffix}.jpg": sobel,
        f"comparison{suffix}.jpg": comparison,
    }
    for name, img in files.items():
        cv2.imwrite(str(out_dir / name), img)
    print(f"[edges] SSIM {score:.2f}%  ->  " + ", ".join(str(out_dir / n) for n in files))
    return score


# ----------------------------------------------------------------------------
# Main loops
# ----------------------------------------------------------------------------
def load_model(path: str):
    from ultralytics import YOLO  # imported here so --help works without torch installed

    if not Path(path).is_file():
        sys.exit(f"Model not found: {path}\nUse --model path/to/best.pt")
    return YOLO(path)


def run_image(model, args, out_dir: Path):
    frame = cv2.imread(args.source)
    if frame is None:
        sys.exit(f"Could not read image: {args.source}")
    people = detect_people(model, frame, args)
    if args.edges != "off" and save_edges(frame, people, out_dir, stamp=False) is None:
        print("[edges] no person large enough for edge comparison")
    annotated = frame.copy()
    annotate(annotated, people)
    out_path = out_dir / f"{Path(args.source).stem}_detected.jpg"
    cv2.imwrite(str(out_path), annotated)
    print(f"{len(people)} person(s) found -> {out_path}")
    if not args.no_show:
        cv2.imshow("Detection", annotated)
        cv2.waitKey(0)
        cv2.destroyAllWindows()


def run_stream(model, args, out_dir: Path):
    source = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        sys.exit(f"Could not open source: {args.source} (check the camera index or file path)")

    writer = None
    edges_saved = False
    last_save = float("-inf")
    fps, prev = 0.0, time.perf_counter()
    paused = False
    frame = annotated = None
    people = []

    try:
        while True:
            if not paused:
                ok, frame = cap.read()
                if not ok:
                    break
                people = detect_people(model, frame, args)

                now = time.perf_counter()
                dt, prev = now - prev, now
                if dt > 0:
                    fps = 1 / dt if fps == 0 else 0.9 * fps + 0.1 / dt  # smoothed FPS

                if args.edges == "once" and not edges_saved:
                    edges_saved = save_edges(frame, people, out_dir, stamp=False) is not None
                elif args.edges == "always" and now - last_save >= args.interval:
                    if save_edges(frame, people, out_dir) is not None:
                        last_save = now

                annotated = frame.copy()
                annotate(annotated, people)
                draw_hud(annotated, fps, len(people))

                if args.save_video:
                    if writer is None:
                        src_fps = cap.get(cv2.CAP_PROP_FPS)
                        src_fps = src_fps if 1 <= src_fps <= 120 else 20
                        h, w = annotated.shape[:2]
                        path = out_dir / f"detect_{datetime.now():%Y%m%d_%H%M%S}.mp4"
                        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"),
                                                 src_fps, (w, h))
                        print(f"[video] recording -> {path}")
                    writer.write(annotated)

            if args.no_show:
                continue
            cv2.imshow("Detection", annotated)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("s") and frame is not None:
                if save_edges(frame, people, out_dir) is None:
                    print("[edges] no person large enough in this frame")
            if key == ord("p"):
                paused = not paused
    except KeyboardInterrupt:
        pass
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        cv2.destroyAllWindows()


def main(argv=None):
    args = parse_args(argv)
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    model = load_model(args.model)

    if Path(args.source).suffix.lower() in IMAGE_EXTS:
        run_image(model, args, out_dir)
    else:
        run_stream(model, args, out_dir)


if __name__ == "__main__":
    main()
