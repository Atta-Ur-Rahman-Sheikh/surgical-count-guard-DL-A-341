# Count Guard

AI341 simulation project scaffold for overhead surgical instrument tracking. No clinical use. All decisions require human verification.

Read [the rubric plan](docs/PLAN.md), [data register](docs/DATA.md) and [AI disclosure](docs/DISCLOSURE.md) first. The course restricts AI coding help to disclosed boilerplate. The team must implement and defend the assessed methods.

## Dashboard

**Photo count** compares manual entries for before and after photographs. Add photos with the file picker, drop zone or mobile camera. Replacing a photo clears its column. Review every row before filling blanks with zero. Matching totals never establish clinical clearance. Photos remain in the browser and are lost on refresh.

**Video monitor** accepts uploaded MP4, MOV or AVI files and camera 0 on the Streamlit host. Select a detector, adjust the green table boundary and press Start. YOLO11s V2 is preferred when installed. Keep the view still until the initial inventory locks. Stop to export inventory and movement CSVs. Changing source, weights or settings, clearing the session or restarting clears the video review. Manual entries are independent.

## Run from the repository root

Use a virtual environment, preferably Python 3.11 or 3.12. For the manual preview alone install Streamlit, Pillow and OpenCV. For GPU jobs use a Colab or Kaggle GPU runtime with its matched PyTorch and torchvision. Rebuild data paths on that runtime. Keep private material local unless authorized.

```sh
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m guard.data annotations/local.csv --preview artifacts/review
python -m guard.jobs
python -m streamlit run app.py --server.address localhost
```

Use only trusted fine-tuned checkpoints in `artifacts/models/` with the exact [class order](annotations/classes.json). Preview only disables automatic counts. With weights selected, the dashboard uses the same detector and stabilization as the offline videos. IDs are scoped to a single run. Instrument centers must be inside the ROI. Dashed boxes carry the last estimated location through gaps for about 1.35 seconds. Yellow boxes are weak observations. A question mark flags uncertainty or a pending change.

Inventory starts after at least three seconds and a steady 0.7-second window with repeated observations of every active ID. The first accepted count can be wrong, especially if playback starts mid-movement. Each active ID keeps its inventory class and conflicting predictions are flagged. A changed class count must persist for about 0.8 seconds after tracking stabilizes. Decreases are estimated removals, increases that close a deficit are returns and other increases are extras. Loss of all strong observations with three or more counted items freezes the inventory and raises a warning. Timing is frame-based, using file FPS or a webcam startup estimate with a 5 FPS minimum. Slow hardware may increase delays. Holding tracks reduces flicker but can delay true removals. A long occlusion or class error can still create a false movement. Check unresolved states, missing items and extras manually. Matching totals do not demonstrate clinical safety.

## Training in Colab

1. Open [Google Colab](https://colab.research.google.com/), select File > Upload notebook and choose [00_train_colab.ipynb](notebooks/00_train_colab.ipynb).
2. Choose a GPU runtime. Run all and select the local [private development package](artifacts/countguard-colab.zip) when prompted. This file is excluded from Git. Use only if authorized to upload private photographs.
3. The defaults run YOLO11n and YOLO11s sequentially, 30 epochs at 512 px, batch 4, seed 17. Allow both output downloads or save them from /content/countguard-runs. Use fresh sessions with SEEDS set to [42] and [73] for replicates. Edit JOBS to run just one model when needed. Browser storage and the Colab runtime are temporary.
4. Each job produces a ZIP with best and last checkpoints, validation logs and settings. Copy the trusted best.pt into artifacts/models under a unique name for dashboard testing.

See [release details](docs/RELEASE.md) for coverage, reconstruction, agreement checks and limits. The notebook includes the standard training calls only. The test partitions and recordings stay local. For a local GPU job use python -m guard.jobs baseline-17 after preparing data/merged. The installed Windows environment has CPU PyTorch.

## Evidence still needed

The [study](configs/study.json) proposes nano vs small, 512 vs 640, mosaic on/off and classification gain. The last changes a coefficient, not the loss family. Implement a separate objective comparison and temporal comparison independently. Record per-class precision and recall, macro F1, mAP50 and mAP50â€“95, counting and discrepancy metrics, latency, parameters and bytes. Do not compare F1 at different test-selected thresholds.

The notebooks are prompts for the team's analysis. Automatic ROI accounting, occlusion handling, calibration and rejection, stress tests, Grad-CAM, quantization, benchmarking and Pareto analysis remain student work. No performance measurements are included. Complete the [IEEE template](docs/report.tex) with verified results and a model card.
