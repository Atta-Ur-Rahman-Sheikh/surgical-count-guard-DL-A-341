"""Negative-control test on a folder of images that contain NO target instruments.

Needs only artifacts/study/yolo11s.onnx and frozen/protocol.json. Usage:
    python tools/ood_folder.py path/to/negatives

Uses the same small FP32 ONNX model, raw threshold and calibrated rejection rule
as the report. Every box on these images is a false alarm by construction.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # project root
import cv2

from guard.ort_study import OUT, session
from guard.predictions import predict
from guard.scoring import MIN_SCORE, REJECT, THRESHOLD, calibrate


def main(folder):
    # The frozen protocol holds the same fitted calibration as calibration.json.
    params = json.loads((OUT / "frozen/protocol.json").read_text())["calibration"]
    net = session("yolo11s")
    images = sorted(p for p in Path(folder).iterdir()
                    if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"})
    if not images:
        raise SystemExit("No images found in " + folder)
    raw_total = accepted_total = images_with_accept = 0
    for p in images:
        im = cv2.imread(str(p))
        if im is None:
            print("skip (unreadable):", p.name)
            continue
        boxes = predict(net, im)
        raw = sum(b[1] >= THRESHOLD for b in boxes)
        accepted = sum(float(calibrate(b[1], params)) >= REJECT for b in boxes if b[1] >= MIN_SCORE)
        raw_total += raw
        accepted_total += accepted
        images_with_accept += accepted > 0
        print(f"{p.name}: raw {raw}, accepted {accepted}")
    n = len(images)
    print(f"\n{n} images | raw false boxes/image {raw_total/n:.2f} | "
          f"accepted false boxes/image {accepted_total/n:.2f} | "
          f"images with any accepted box {images_with_accept}/{n}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "data/negatives")
