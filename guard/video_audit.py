"""Replay saved stable tracks. Optionally score independently reviewed inventories."""
import argparse
import json
from pathlib import Path

from guard.data import NAMES
from guard.inventory import Accountability


def score(reviews, truth):
    """truth maps clip IDs to exhaustive initial and final class counts."""
    if not truth or set(truth) != set(reviews):
        raise ValueError("Provide labels for every clip")
    positive = flagged = alarms = correct = 0
    for key, labels in truth.items():
        for stage in ('initial', 'final'):
            counts = labels[stage]
            if set(counts) != set(NAMES) or any(type(v) is not int or v < 0 for v in counts.values()):
                raise ValueError(f"Check all family counts for {key} {stage}")
        review = reviews[key]
        if not review['initial']:
            raise ValueError(f"No locked baseline in {key}")
        deficit = labels['initial'] != labels['final']
        alert = review['initial'] != review['final']
        positive += deficit
        flagged += deficit and alert
        alarms += alert and not deficit
        correct += review['final'] == labels['final']
    return dict(clips=len(truth), exact_final=correct / len(truth), positives=positive,
                detected=flagged, false_alarms=alarms, recall=flagged / positive if positive else None)


def replay(source, fps):
    engine = Accountability(fps)
    conflict_frames = 0
    if fps <= 0 or not source:
        raise ValueError("Need a positive frame rate and nonempty sequence")
    for i, line in enumerate(source):
        sample = json.loads(line)
        if sample["frame"] != i:
            raise ValueError("Missing or out-of-order frame")
        review = engine.update(i+1, sample["items"])
        conflict_frames += int(review.conflicts > 0)
    return dict(frames=len(source), fps=fps, baseline_frame=review.baseline_frame,
                initial=review.initial, final=review.current, differences=review.differences,
                events=review.history, conflict_frames=conflict_frames,
                final_warning=review.warning, pending=review.pending, uncertain=review.uncertain)


def main():
    import cv2
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--truth", type=Path)
    args = parser.parse_args()
    root = Path("artifacts/video-v2-stable")
    reports = {}
    for i, path in enumerate(sorted(Path('my dataset').glob('*.mp4')), 1):
        stream = cv2.VideoCapture(str(path))
        fps = stream.get(cv2.CAP_PROP_FPS)
        length = int(stream.get(cv2.CAP_PROP_FRAME_COUNT))
        stream.release()
        lines = (root / f"stable-{i}.jsonl").read_text().splitlines()
        if len(lines) != length:
            raise ValueError(f"Video length mismatch for clip {i}")
        reports[str(i)] = replay(lines, fps)
    if not reports:
        raise FileNotFoundError("No development videos found")
    out = Path("artifacts/study")
    out.mkdir(exist_ok=True, parents=True)
    (out / "video-review.json").write_text(json.dumps(reports, indent=2))
    blank = {k: {stage: dict.fromkeys(NAMES) for stage in ('initial','final')} for k in reports}
    (out / "video-template.json").write_text(json.dumps(blank, indent=2))
    for key, r in reports.items():
        print(key, sum(r['initial'].values()), sum(r['final'].values()), r['differences'], r['conflict_frames'])
    if args.truth:
        result = score(reports, json.loads(args.truth.read_text()))
        print(result)
        (out / "video-scores.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
