"""Generate synthetic negative images (no instruments) with OpenCV.

    python tools/make_negatives.py data/negatives 40

Kinds: plain cloth, lit cloth, cloth with skin-coloured "hands", cloth with
pens/rods, random shapes, text, checkerboard and pure noise. These are synthetic
controls, weaker evidence than real photos, and must be described as such.
"""
import sys
from pathlib import Path

import cv2
import numpy as np

CLOTH = [(120, 60, 110), (150, 90, 60), (70, 110, 40), (235, 235, 235), (60, 60, 60)]  # BGR
KINDS = ["plain", "lit", "hands", "rods", "shapes", "text", "checker", "noise"]


def cloth(rng, h=720, w=1280):
    base = np.array(CLOTH[rng.integers(len(CLOTH))], np.float32)
    img = np.ones((h, w, 3), np.float32) * base
    img += rng.normal(0, 6, (h, w, 1))  # weave noise
    return img


def make(kind, rng):
    h, w = 720, 1280
    img = cloth(rng)
    if kind == "lit":
        gx = np.linspace(0.6, 1.4, w)[None, :, None]
        img *= gx
        cv2.circle(img, (int(rng.integers(w)), int(rng.integers(h))), 120, (255, 255, 255), -1)
        img = cv2.GaussianBlur(img, (0, 0), 25)
    elif kind == "hands":
        for _ in range(rng.integers(1, 3)):
            c = (int(rng.integers(200, 1080)), int(rng.integers(150, 570)))
            cv2.ellipse(img, c, (110, 70), float(rng.integers(180)), 0, 360, (140, 170, 215), -1)
            for k in range(4):  # fingers
                cv2.ellipse(img, (c[0] + 90, c[1] - 45 + 30 * k), (55, 13), 0, 0, 360, (140, 170, 215), -1)
        img = cv2.GaussianBlur(img, (0, 0), 2)
    elif kind == "rods":
        for _ in range(rng.integers(2, 6)):
            p = rng.integers([0, 0], [w, h])
            q = p + rng.integers(-300, 300, 2)
            col = tuple(int(x) for x in rng.integers(0, 255, 3))
            cv2.line(img, tuple(map(int, p)), tuple(map(int, q)), col, int(rng.integers(6, 18)))
    elif kind == "shapes":
        for _ in range(rng.integers(3, 8)):
            col = tuple(int(x) for x in rng.integers(0, 255, 3))
            c = tuple(int(x) for x in rng.integers([0, 0], [w, h]))
            if rng.random() < .5:
                cv2.circle(img, c, int(rng.integers(20, 120)), col, -1)
            else:
                cv2.rectangle(img, c, (c[0] + int(rng.integers(30, 200)), c[1] + int(rng.integers(30, 200))), col, -1)
    elif kind == "text":
        img = np.clip(img, 0, 255).astype(np.uint8)
        for i in range(6):
            cv2.putText(img, "COUNT GUARD NEGATIVE %d" % i, (60, 110 + 100 * i), cv2.FONT_HERSHEY_SIMPLEX,
                        1.8, (20, 20, 20), 4)
    elif kind == "checker":
        s = int(rng.integers(30, 90))
        yy, xx = np.mgrid[:h, :w]
        img = (((yy // s + xx // s) % 2)[..., None] * 200 + 30).repeat(3, 2).astype(np.float32)
    elif kind == "noise":
        img = rng.uniform(0, 255, (h, w, 3)).astype(np.float32)
    return np.clip(img, 0, 255).astype(np.uint8)


def main(folder, n):
    out = Path(folder)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(341)
    for i in range(n):
        kind = KINDS[i % len(KINDS)]
        cv2.imwrite(str(out / f"syn_{i:02d}_{kind}.jpg"), make(kind, rng))
    print(f"wrote {n} images to {out}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "data/negatives", int(sys.argv[2]) if len(sys.argv) > 2 else 40)
