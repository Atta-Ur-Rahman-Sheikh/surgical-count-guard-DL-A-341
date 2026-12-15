# Count Guard V2

An overhead instrument counting and tracking prototype for AI341 classroom simulations. Human verification is required. No clinical use.

[Public demo](https://surgical-count-guard.streamlit.app/) | [Submission checklist](docs/SUBMISSION.md)

Use the hosted app for uploads and recorded examples. Run locally for webcam capture.

[IEEE report](docs/report-v2.pdf) | [Model card](docs/MODEL_CARD.md) | [Demo and viva](docs/VIVA.md) | [V2 data](docs/RELEASE-V2.md) | [Contribution log](docs/DISCLOSURE.md)

## Workspace map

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

## Start here

Extract Count-Guard-AI341.zip into one folder. If using the separate evidence and model archives, extract both into the same directory. Keep these packages private. Bring your own simulated table photos or video for the demo. The existing workspace already has the models. Use Python 3.11 or newer with a matched torch and torchvision build.

```sh
python -m pip install -r requirements.txt
python -m unittest discover -s tests
python -m streamlit run app.py --server.address localhost
```

On Windows with the project environment installed, run `.\preview.ps1` from PowerShell and visit [localhost:8501](http://localhost:8501). Only launch one server. Run `python -m guard.verify_release` in the full private workspace to check the archives, labels, manifests, split distances and frozen code and model hashes without repeating test inference.

## Revised video results

All three recordings were processed again with YOLO11s V2. [Revised scores](artifacts/study/video-reference.json) and [original scores](artifacts/study/video-original.json) use the same provisional visual annotations. Check [the protocol](docs/VIDEO.md) for timing, thresholds and limitations. The first three Demos show revised processing. External stress tests show earlier results. In setup, first-seen timestamps identify possible placements. Confirmations occur when the initial count locks.

## Dashboard

Open **Video monitor → Demos** for three private comparisons and two external stress tests. [Video audit and demo guide](docs/VIDEO.md). After processing an upload, verify and correct the estimates by family and export a reviewed CSV.

**Photo count** sends a resized preview of each selected photo to the Streamlit host. YOLO11s V2 estimates quantities across the whole image using the frozen FP32 model or the V2 checkpoint. It uses raw detections at 0.25 confidence, independent of the single-image calibration experiment. Enlarge the image and toggle boxes to check the original. Inspect every class including zeros. Type corrected counts or use plus and minus. Edited cells are highlighted. On inference failure the affected column stays blank for manual entry. Replacing a photo resets just that column.

Choose **Verify counts** and check the summary before confirming. The CSV preserves both model estimates and reviewed counts. Any later edit requires a fresh review. Differences are after minus before, and a shortage in one class never cancels an extra in another. Refresh clears this review.

**Video monitor** accepts uploaded MP4, MOV or AVI files and camera 0 on the Streamlit host. Select a detector, adjust the green table boundary and press Start. YOLO11s V2 is preferred when installed. Keep the view still until the initial inventory locks. Removed and returned are cumulative quantities. Missing and extra compare the current counts to the initial counts. A shortage timestamp marks confirmation of the current continuous class deficit, not the precise instant an item physically moved.

**Replay and export** runs with a detector on uploaded files only. Let the file finish for a complete silent H.264 MP4. Stop saves a partial recording. Timeline marks show changes, and the event selector opens the replay about two seconds before confirmation. The video side panel follows playback while dashboard totals remain at the last processed frame. Files of 180 MiB or more are download-only. Timing uses the reported frame rate, so variable-rate footage may drift. Webcam sessions are live-only. Download the MP4 and any available inventory and movement CSVs before changing sources, weights or settings, clearing or restarting. Manual observations stay separate from automatic estimates.

**Confidence check** is under Video monitor. Upload a still to the Streamlit host to inspect FP32 ONNX predictions and abstentions. Only three families have calibration support. This check stays separate from manual entries and video state.

Use only trusted fine-tuned checkpoints in `artifacts/models/` with the exact [class order](annotations/classes.json). Preview only disables automatic counts. With weights selected, the dashboard uses the same detector and stabilization as the offline videos. IDs are scoped to a single run. Instrument centers must be inside the ROI. Dashed boxes carry the last estimated location through gaps for about 1.35 seconds. Yellow boxes are weak observations. A question mark flags uncertainty or a pending change.

Inventory starts after at least three seconds and a steady 0.7-second window with repeated observations of every active ID. The first accepted count can be wrong, especially if playback starts mid-movement. Each active ID keeps its inventory class and conflicting predictions are flagged. A changed count must persist for about 0.8 seconds after stabilization. Partial detections and tentative replacements can extend the delay to 1.8 seconds. Decreases are estimated removals, increases that close a deficit are returns and other increases are extras. Loss of all strong observations with three or more counted items freezes the inventory and raises a warning. Timing is frame-based, using file FPS or a webcam startup estimate with a 5 FPS minimum. Slow hardware may increase delays. Holding tracks reduces flicker but can delay true removals. A long occlusion or class error can still create a false movement. Check unresolved states, missing items and extras manually. Matching totals do not demonstrate clinical safety.

## Inspect the measurements

The optional photo tally test runs outside Streamlit with simulated image decoding. With Node 22 or newer, run `npm install --prefix tmp/layout-test --ignore-scripts --no-save jsdom@26.1.0` and `node --test tests/photo_count.mjs`. Node is only needed for this test.

Open these notebooks from the root or notebooks folder using Jupyter with the project environment. They read saved results without running inference on the holdout.

- [07 Data and evaluation](notebooks/07_data_and_evaluation.ipynb) covers split audit, frozen metrics and scripted tracking.
- [08 Training and efficiency](notebooks/08_ablation_efficiency.ipynb) separates the 18 two-epoch head-adaptation jobs from the 21 full 30-epoch Kaggle runs.
- [09 Trust and failures](notebooks/09_trust_and_failures.ipynb) includes validation stress tests, rejection, Grad-CAM and five examples.

## Completed Kaggle experiments

All seven configurations completed seeds 17, 42 and 73. The two private notebooks below added 19 runs to the two original seed-17 runs. See the [paired summary](artifacts/study/kaggle-validation.csv), [run manifest](artifacts/study/training-manifest.csv) and [epoch records](artifacts/study/training-epochs.csv).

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

## Reproduce development analyses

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
