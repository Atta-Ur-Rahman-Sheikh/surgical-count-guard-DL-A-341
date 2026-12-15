"""Benchmark local file decoding through the dashboard overlay, excluding browser I/O."""
import hashlib
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import psutil
import torch

from guard.session import Video

MODEL = Path("artifacts/models/yolo11s-v2-seed17-mixed-best.pt")
ROI = (.055, .055, .94, .95)
WARMUP = 10


def measure(path):
    source = Video(str(path), MODEL)
    times = []
    process = psutil.Process()
    peak = 0
    try:
        expected = int(source.capture.get(cv2.CAP_PROP_FRAME_COUNT))
        while True:
            start = perf_counter()
            result = source.read(ROI)
            elapsed = 1000 * (perf_counter() - start)
            if result is None:
                break
            times.append(elapsed)
            peak = max(peak, process.memory_info().rss)
            frame, tracks, review = result
        if len(times) != expected or len(times) <= WARMUP:
            raise ValueError(f"Incomplete recording {len(times)} / {expected}")
        samples = times[WARMUP:]
        return dict(source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                    frames=len(times), source_fps=source.fps, resolution=list(frame.shape[:2]),
                    ms=[round(t, 3) for t in times], p50_ms=float(np.median(samples)),
                    p95_ms=float(np.percentile(samples, 95)), fps=1000 / float(np.mean(samples)),
                    peak_sampled_rss_mb=peak / 1e6, baseline_frame=review.baseline_frame,
                    initial=review.initial, final=review.current, events=review.history,
                    differences=review.differences)
    finally:
        source.close()


def main():
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    if torch.cuda.is_available():
        raise RuntimeError("Use CPU PyTorch for this reference measurement")
    output = Path("artifacts/study/video-latency.json")
    files = sorted(Path("my dataset").glob("*.mp4"))
    if not files:
        raise FileNotFoundError("No development MP4s")
    data = dict(device="CPU", torch_version=torch.__version__, cv_version=cv2.__version__,
                threads=torch.get_num_threads(), warmup_per_clip=WARMUP, roi=ROI,
                model_sha256=hashlib.sha256(MODEL.read_bytes()).hexdigest(), clips={})
    for i, path in enumerate(files, 1):
        clip = measure(path)
        data["clips"][str(i)] = clip
        print(i, clip["frames"], clip["p95_ms"], clip["fps"], clip["differences"], flush=True)
    output.parent.mkdir(exist_ok=True, parents=True)
    output.write_text(json.dumps(data, indent=2))


if __name__ == "__main__":
    main()
