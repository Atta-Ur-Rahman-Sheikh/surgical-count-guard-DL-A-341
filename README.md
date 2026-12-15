<img align="right" src="frontend/scissors.svg" width="29%" alt="Count Guard surgical scissors" />

# Surigical Count Guard

**Uncertainty-aware surgical instrument detection, tracking and inventory review**

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-923F20?style=for-the-badge&labelColor=29130F&logo=python&logoColor=white)](requirements.txt)
[![PyTorch · YOLO11](https://img.shields.io/badge/PyTorch-YOLO11-B65128?style=for-the-badge&labelColor=29130F&logo=pytorch&logoColor=white)](notebooks/05_kaggle_v2.ipynb)
[![Tracking · ByteTrack](https://img.shields.io/badge/Tracking-ByteTrack-924424?style=for-the-badge&labelColor=29130F)](guard/session.py)
[![Streamlit · Open app](https://img.shields.io/badge/Streamlit-Open_app-AD4826?style=for-the-badge&labelColor=29130F&logo=streamlit&logoColor=white)](https://surgical-count-guard.streamlit.app/)

A hand covers a clamp for half a second. Has the clamp left the table? Count Guard keeps the last position visible, waits for more evidence and records a change only when the count settles.

**[Try the live demo ↗](https://surgical-count-guard.streamlit.app/)** · [IEEE report](docs/report-v2.pdf) · [Model card](docs/MODEL_CARD.md) · [Video audit](docs/VIDEO.md) · [Run locally](#run-locally)

<br clear="right" />

> **AI341 classroom prototype.** A person must verify the opening count and every discrepancy. The system has no clinical validation. Use only authorized, non-identifying media.

## ✂ Explore the dashboard

Open **Video monitor → Demos → 01** to see two ring clamps leave the table. Try **02** to see two placements during setup, then **03** for a table with no net change. The last two examples show the earlier pipeline on unfamiliar footage.

| Task | Where to start | What to check |
| --- | --- | --- |
| Compare two photos | **Photo count** | Review the YOLO11s suggestions, correct each family and export the verified CSV. |
| Follow a recording | **Video monitor → Upload** | Set the table boundary and inspect the opening inventory. Select an event to replay the seconds before confirmation. |
| Inspect a doubtful box | **Confidence check** | Compare the raw and calibrated scores. Check for missed objects even if every visible box passes. |
| Monitor a camera | **Local webcam** | Run on the computer connected to the camera. Keep the view still until the count locks. |

## ✂ How a frame becomes an inventory

<p align="center">
  <img src="frontend/count-flow.svg" width="100%" alt="YOLO11s detects tools, ByteTrack associates observations, TableTracker and Scene stabilize IDs, and Accountability confirms changes. Clip 01 goes from 22 to 21 to 20 tools." />
</p>

The diagram uses **one-based display frames** from the first recording. The initial inventory locks at frame 115. The next two changes are confirmed at frames 221 and 449. Confirmation can lag physical movement.

[Video input](guard/session.py) → [ID matching](guard/table_tracks.py) → [Scene cues](guard/scene.py) → [Inventory rules](guard/inventory.py) → [Replay](guard/recording.py)

**Why count by family?** If a pair of scissors leaves and a clamp arrives, the total stays the same. The family comparison shows both a shortage and an extra. A return closes a same-family deficit without proving the identity of the individual tool.

<details>
<summary><strong>Camera setup, box colors, review controls and exports</strong></summary>

Open **Video monitor → Demos** for three team recordings and two external stress tests. [Video audit and demo guide](docs/VIDEO.md). After processing an upload, verify and correct the estimates by family and export a reviewed CSV.

**Photo count** sends a resized preview of each selected photo to the Streamlit host. YOLO11s V2 estimates quantities across the whole image using the frozen FP32 model or the V2 checkpoint. It uses raw detections at 0.25 confidence, independent of the single-image calibration experiment. Enlarge the image and toggle boxes to check the original. Inspect every class including zeros. Type corrected counts or use plus and minus. Edited cells are highlighted. On inference failure the affected column stays blank for manual entry. Replacing a photo resets just that column.

Choose **Verify counts** and check the summary before confirming. The CSV preserves both model estimates and reviewed counts. Any later edit requires a fresh review. Differences are after minus before, and a shortage in one class never cancels an extra in another. Refresh clears this review.

**Video monitor** accepts uploaded MP4, MOV or AVI files and camera 0 on the Streamlit host. Select a detector, adjust the green table boundary and press Start. YOLO11s V2 is preferred when installed. Keep the view still until the initial inventory locks. Removed and returned are cumulative quantities. Missing and extra compare the current counts to the initial counts. A shortage timestamp marks confirmation of the current continuous class deficit, which can occur after an item physically moved.

**Replay and export** runs with a detector on uploaded files only. Let the file finish for a complete silent H.264 MP4. Stop saves a partial recording. Timeline marks show changes, and the event selector opens the replay about two seconds before confirmation. The video side panel follows playback while dashboard totals remain at the last processed frame. Files of 180 MiB or more are download-only. Timing uses the reported frame rate, so variable-rate footage may drift. Webcam sessions are live-only. Download the MP4 and any available inventory and movement CSVs before changing sources, weights or settings, clearing or restarting. Manual observations stay separate from automatic estimates.

**Confidence check** is under Video monitor. Upload a still to the Streamlit host to inspect FP32 ONNX predictions and abstentions. Only three families have calibration support. This check stays separate from manual entries and video state.

Use only trusted fine-tuned checkpoints in `artifacts/models/` with the exact [class order](annotations/classes.json). Preview only disables automatic counts. With weights selected, the dashboard uses the same detector and stabilization as the offline videos. IDs are scoped to a single run. Instrument centers must be inside the ROI. Dashed boxes carry the last estimated location through gaps for about 1.35 seconds. Yellow boxes are weak observations. A question mark flags uncertainty or a pending change.

Inventory starts after at least three seconds and a steady 0.7-second window with repeated observations of every active ID. The first accepted count can be wrong, especially if playback starts mid-movement. Each active ID keeps its inventory class and conflicting predictions are flagged. A changed count must persist for about 0.8 seconds after stabilization. Partial detections and tentative replacements can extend the delay to 1.8 seconds. Decreases are estimated removals, increases that close a deficit are returns and other increases are extras. Loss of all strong observations with three or more counted items freezes the inventory and raises a warning. Timing is frame-based, using file FPS or a webcam startup estimate with a 5 FPS minimum. Slow hardware may increase delays. Holding tracks reduces flicker but can delay true removals. A long occlusion or class error can still create a false movement. Check unresolved states, missing items and extras manually. Matching totals do not demonstrate clinical safety.

</details>

## ✂ What the experiments showed

**21 training runs** across seven settings and three seeds compared model scale, resolution, mosaic, classification loss and training data. Small beat mixed nano on all three seeds. At 640 pixels, nano produced the highest single validation peak and also the largest run-to-run variation.

| Evaluation | YOLO11n | YOLO11s |
| --- | ---: | ---: |
| Peak validation mAP50–95 · mean ± sample SD | 83.56 ± 0.60% | **85.99 ± 0.83%** |
| Tray macro F1 · frozen FP32 | 77.90% | **82.65%** |
| Tray macro recall · frozen FP32 | **90.53%** | 88.56% |
| Exact family counts · tray images | 75.57% | **84.48%** |
| CPU p95 · ONNX forward pass | **68.24 ms** | 131.87 ms |

The frozen seed-17 test covers **three of eleven families**. Small reduced false positives on trays from 117 to 59 but missed two more objects. It fell short of the 90% macro recall and 100 ms latency targets. Full video processing reached 4.61–5.49 FPS on the measured CPU.

**How reliable is the count?** On three development videos, total agreement after initialization rose from 802/949 to **891/949 frames**. The revised rules matched four movements within three seconds, including two placements confirmed at startup. These recordings informed the rules and their visual annotations are provisional. [Review the evaluation protocol](docs/VIDEO.md).

**Where does it fail?** Central occlusion reduced validation macro F1 from 88.30% to 8.32%. Scaling reduced calibration error from 0.156 to 0.066 on the check subset. A high-confidence error can still pass, and calibration cannot recover a missed tool.

| Study | Open the notebook |
| --- | --- |
| Splits, frozen detection tests and scripted sequences | [07 · Data and evaluation](notebooks/07_data_and_evaluation.ipynb) |
| Seed comparisons, INT8 and Pareto analysis | [08 · Training and efficiency](notebooks/08_ablation_efficiency.ipynb) |
| Reliability diagrams, rejection, Grad-CAM and failures | [09 · Trust and failures](notebooks/09_trust_and_failures.ipynb) |

## Run locally

The [hosted app](https://surgical-count-guard.streamlit.app/) includes trained models and recordings. A source checkout excludes the weights, training datasets and saved study outputs. Use the combined package for local inference or select **Preview only** to explore the interface.

Extract Count-Guard-AI341.zip into one folder. If using the separate evidence and model archives, extract both into the same directory. Keep these packages private. Bring your own simulated table photos or video for the demo. The existing workspace already has the models. Use Python 3.11 or newer with a matched torch and torchvision build.

```sh
python -m pip install -r requirements.txt
python -m unittest discover -s tests
python -m streamlit run app.py --server.address localhost
```

On Windows with the project environment installed, run `.\preview.ps1` from PowerShell and visit [localhost:8501](http://localhost:8501). Only launch one server. Run `python -m guard.verify_release` in the full private workspace to check the archives, labels, manifests, split distances and frozen code and model hashes without repeating test inference.

<details>
<summary><strong>Project structure and local files</strong></summary>

| Location | Purpose |
|---|---|
| [app.py](app.py), [frontend](frontend), [guard](guard) | Streamlit entry point, presentation assets, detection, tracking and evaluation |
| [docs](docs) | Current report, model card, viva preparation, sources and data notes. The old report skeleton lives in docs/legacy. |
| [notebooks](notebooks) | V2 training and analysis. V1 material is under notebooks/legacy. |
| [configs](configs), [annotations](annotations) | Controlled training settings, model pins, class order and local annotations |
| my dataset, data/v2 | Original private media and derived data manifests. Keep their current paths. |
| artifacts/kaggle/v1 and artifacts/kaggle/v2 | Private Kaggle training ZIPs organized by release |
| artifacts/models, artifacts/study | Dashboard weights, ONNX models, saved results and frozen evaluation |
| artifacts/video-v2-stable | Three annotated videos, tracks and comparison CSV |
| [tests](tests), [tools](tools), tmp/logs | Tests, packaging and export helpers, local runtime logs |

</details>

<details>
<summary><strong>Run notebook checks and frontend tests</strong></summary>

The optional photo tally test runs outside Streamlit with simulated image decoding. With Node 22 or newer, run `npm install --prefix tmp/layout-test --ignore-scripts --no-save jsdom@26.1.0` and `node --test tests/photo_count.mjs`. Node is only needed for this test.

Open these notebooks from the root or notebooks folder using Jupyter with the project environment. They read saved results without running inference on the holdout.

- [07 Data and evaluation](notebooks/07_data_and_evaluation.ipynb) covers split audit, frozen metrics and scripted tracking.
- [08 Training and efficiency](notebooks/08_ablation_efficiency.ipynb) separates the 18 two-epoch head-adaptation jobs from the 21 full 30-epoch Kaggle runs.
- [09 Trust and failures](notebooks/09_trust_and_failures.ipynb) includes validation stress tests, rejection, Grad-CAM and five examples.

</details>

<details>
<summary><strong>Kaggle training and experiment records</strong></summary>

All seven configurations completed seeds 17, 42 and 73. The two private notebooks below added 19 runs to the two original seed-17 runs. See the paired summary (`artifacts/study/kaggle-validation.csv`), run manifest (`artifacts/study/training-manifest.csv`) and epoch records (`artifacts/study/training-epochs.csv`).

YOLO11s averaged 85.99% peak validation mAP50–95 against 83.56% for nano. It improved on nano in every seed. Real-only nano reached 85.96% with fewer training images. The 0.03 point gap between those two averages is too small to justify ranking them confidently. Validation covers three of eleven families. The locked seed-17 evaluation remains separate.

To reproduce the analysis from the extracted package, install the extra notebook dependencies and run the following from the root.

```sh
python -m pip install -r requirements-analysis.txt
python tools/run_notebooks.py
```

The runner executes 07 through 09 only. The original Kaggle notebooks remain training launchers.

| Run | Contents | Local source |
|---|---|---|
| [A](https://www.kaggle.com/code/attaurrahmansheikh/notebook07d78d7503) | Baseline and architecture for seeds 42 and 73, plus mosaic-off and class gain for all three seeds | [Ten jobs](notebooks/CountGuard-Overnight-A.ipynb) |
| [B](https://www.kaggle.com/code/attaurrahmansheikh/notebookdc76767428) | 640 px, focal classification and real-only for all three seeds | [Nine jobs](notebooks/CountGuard-Overnight-B.ipynb) |

To rebuild from raw archives in the private workspace, keep individual run ZIPs in `artifacts/kaggle/v2/` and the held-out data offline. Run `python -m guard.collect_runs` then `python -m guard.full_study` and `python tools/run_notebooks.py`. Rebuild the report with `tectonic --outdir docs docs/report-v2.tex` before running `python tools/package_study.py`.

To retrain individual jobs use [06](notebooks/06_kaggle_remaining_v2.ipynb) with the matching BATCH and ONLY_SEED and the original private countguard-v2.zip. [05](notebooks/05_kaggle_v2.ipynb) reproduces the two original V2 runs.

</details>

<details>
<summary><strong>Rebuild development analyses in a separate working copy</strong></summary>

Use a separate working copy with the original V2 data, weights and raw run archives. Some commands replace development results. The evidence package alone supports analysis and the demo with the model ZIP, without redistributing training images. See artifacts/study/environment.txt for the local environment. Timing varies across hosts.

```sh
python tools/export_v2.py
python -m guard.ort_study
python -m guard.predictions
python -m guard.scoring
python -m guard.figures
python -m guard.explain
python -m guard.temporal_study
python -m guard.benchmark_video
python -m guard.pilot
python -m guard.pilot_summary
```

Start the pilot with an empty artifacts/study/pilot folder in that separate copy. Existing run JSON files signal completed jobs. For V1 and V2 audit inputs use the [rebuild instructions](docs/RELEASE-V2.md). The one-time test lives under artifacts/study/frozen. Keep that directory intact and never tune on its output. The paper can be compiled from the root with `tectonic --outdir docs docs/report-v2.tex`. Update the pilot interpretation if the results change.

Reproduce the video evaluation with python -m guard.video_reference. See [the annotation protocol](docs/VIDEO.md) for assumptions, independent verification and external media attribution.

</details>

## ✂ Data and team

The training set combines 3,097 real images and 2,000 composite scenes. Only training cutouts feed the generator. The evaluation settings use blue cloth for validation, white cloth for the in-distribution proxy and trays for the shifted proxy.

[Dataset preparation](docs/RELEASE-V2.md) · [Sources and licenses](docs/SOURCES-V2.md) · [Class order](annotations/classes.json) · [Model limitations](docs/MODEL_CARD.md)

<table align="center">
<tr>
  <td align="center" width="210"><a href="https://github.com/Atta-Ur-Rahman-Sheikh"><img src="https://github.com/Atta-Ur-Rahman-Sheikh.png" width="68" alt="Atta Ur Rahman" /><br/><strong>Atta Ur Rahman</strong></a><br/><sub>2024122</sub></td>
  <td align="center" width="210"><a href="https://github.com/maimoonasaboorr"><img src="https://github.com/maimoonasaboorr.png" width="68" alt="Maimoona Saboor" /><br/><strong>Maimoona Saboor</strong></a><br/><sub>2024270</sub></td>
  <td align="center" width="210"><a href="https://github.com/Bibz-a"><img src="https://github.com/Bibz-a.png" width="68" alt="Labiba Ahmed" /><br/><strong>Labiba Ahmed</strong></a><br/><sub>2024260</sub></td>
</tr>
</table>

<p align="center"><sub>GIKI · AI341 Deep Neural Networks · Fall 2026</sub></p>
