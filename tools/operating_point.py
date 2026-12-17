"""Validation-only threshold sweep for the report's operating-point table.

Run from the project root in the full private workspace (needs artifacts/study).
Reads saved validation predictions only. It never re-scores the locked ID or
shifted test sets, so the report-once rule for the shift set is respected.
Prints LaTeX rows for the "Validation threshold sweep" table.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # project root
import numpy as np

from guard.scoring import evaluate, read

# Sharps with test support. Keep in sync with the high-cost set in the report.
SHARPS = ("scalpel_family", "scissors")
THRESHOLDS = (.10, .15, .20, .25, .30, .40, .50)


def main():
    pred = read("yolo11s-clean")  # small FP32 on the 177 validation images
    for t in THRESHOLDS:
        m = evaluate(pred, t)
        sharps = [m["per_class"][k]["recall"] for k in SHARPS if k in m["per_class"]]
        label = f"{t:.2f}" + (" (locked)" if t == .25 else "")
        print(f"{label} & {100*m['macro_recall']:.2f} & {100*m['macro_f1']:.2f} & "
              f"{100*np.mean(sharps):.2f} & {m['fp']} \\\\")


if __name__ == "__main__":
    main()
