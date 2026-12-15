# Count Guard V2

An overhead instrument counting and tracking prototype for AI341 classroom simulations. Human verification is required. No clinical use.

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

From a package, extract the evidence and model ZIPs into the same directory, keeping their folder layout. The existing workspace already has the models. Use Python 3.11 or newer with a matched torch and torchvision build.

```sh
python -m pip install -r requirements.txt
python -m unittest discover -s tests
python -m streamlit run app.py --server.address localhost
```

On Windows with the project environment installed, run `.\preview.ps1` from PowerShell and visit [localhost:8501](http://localhost:8501). Only launch one server. Run `python -m guard.verify_release` in the full private workspace to check the archives, labels, manifests, split distances and frozen code and model hashes without repeating test inference.

## Dashboard

**Photo count** compares manual entries for before and after photographs. Add photos with the file picker, drop zone or mobile camera. Replacing a photo clears its column. Click the progress steps to navigate. Use plus and minus or type a count. Minus on an empty count sets zero. Review every row before filling blanks with zero. The change column shows after minus before. Missing and extra items appear separately even when the total stays the same. Export the CSV when all rows are complete. Matching totals never establish clinical clearance. Photos remain in the browser and are lost on refresh.

**Video monitor** accepts uploaded MP4, MOV or AVI files and camera 0 on the Streamlit host. Select a detector, adjust the green table boundary and press Start. YOLO11s V2 is preferred when installed. Keep the view still until the initial inventory locks. Stop to export inventory and movement CSVs. Changing source, weights or settings, clearing the session or restarting clears the video review. Manual entries are independent.

**Confidence check** is under Video monitor. Upload a still to the Streamlit host to inspect FP32 ONNX predictions and abstentions. Only three families have calibration support. This check stays separate from manual entries and video state.

Use only trusted fine-tuned checkpoints in `artifacts/models/` with the exact [class order](annotations/classes.json). Preview only disables automatic counts. With weights selected, the dashboard uses the same detector and stabilization as the offline videos. IDs are scoped to a single run. Instrument centers must be inside the ROI. Dashed boxes carry the last estimated location through gaps for about 1.35 seconds. Yellow boxes are weak observations. A question mark flags uncertainty or a pending change.

Inventory starts after at least three seconds and a steady 0.7-second window with repeated observations of every active ID. The first accepted count can be wrong, especially if playback starts mid-movement. Each active ID keeps its inventory class and conflicting predictions are flagged. A changed class count must persist for about 0.8 seconds after tracking stabilizes. Decreases are estimated removals, increases that close a deficit are returns and other increases are extras. Loss of all strong observations with three or more counted items freezes the inventory and raises a warning. Timing is frame-based, using file FPS or a webcam startup estimate with a 5 FPS minimum. Slow hardware may increase delays. Holding tracks reduces flicker but can delay true removals. A long occlusion or class error can still create a false movement. Check unresolved states, missing items and extras manually. Matching totals do not demonstrate clinical safety.

## Inspect the measurements

The optional photo tally test runs outside Streamlit with simulated image decoding. With Node 22 or newer, run `npm install --prefix tmp/layout-test --ignore-scripts --no-save jsdom@26.1.0` and `node --test tests/photo_count.mjs`. Node is only needed for this test.

Open these notebooks from the root or notebooks folder using Jupyter with the project environment. They read saved results without running inference on the holdout.

- [07 Data and evaluation](notebooks/07_data_and_evaluation.ipynb) covers split audit, frozen metrics and scripted tracking.
- [08 Training and efficiency](notebooks/08_ablation_efficiency.ipynb) separates the 18 two-epoch head-adaptation jobs from the two full 30-epoch Kaggle runs.
- [09 Trust and failures](notebooks/09_trust_and_failures.ipynb) includes validation stress tests, rejection, Grad-CAM and five examples.

## Collect overnight training results

Two saved private Kaggle runs cover the 19 additional jobs. Check the latest version logs before rerunning anything. A running notebook alone does not establish any completed experiments.

| Run | Contents | Local source |
|---|---|---|
| [A](https://www.kaggle.com/code/attaurrahmansheikh/notebook07d78d7503) | Baseline and architecture for seeds 42 and 73, plus mosaic-off and class gain for all three seeds | [Ten jobs](notebooks/CountGuard-Overnight-A.ipynb) |
| [B](https://www.kaggle.com/code/attaurrahmansheikh/notebookdc76767428) | 640 px, focal classification and real-only for all three seeds | [Nine jobs](notebooks/CountGuard-Overnight-B.ipynb) |

1. Download the individual v2-*.zip outputs into `artifacts/kaggle/v2/`. If Kaggle supplies a single combined download, unpack only its outer layer. Keep the individual ZIPs intact. Keep the seed-17 archives and the held-out data offline.
2. Run `python -m guard.collect_runs` in the full workspace. The collector also reads the old root location and rejects conflicting copies. Check `artifacts/study/ablations.json` for missing jobs. Statistics require all three paired seeds.
3. Refresh notebook 08, update the report with verified full runs separately from the short pilot, and rebuild with `tectonic --outdir docs docs/report-v2.tex`. Run `python tools/package_study.py` to update both private deliverables. Preserve the frozen test.
4. Only for missing jobs use [06](notebooks/06_kaggle_remaining_v2.ipynb) with the matching BATCH and ONLY_SEED and the original private countguard-v2.zip. [05](notebooks/05_kaggle_v2.ipynb) reproduces the two original V2 runs.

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

For development video replay, `python -m guard.video_audit` reads the original MP4s and saved stable tracks in the same filename order. Copy artifacts/study/video-template.json to a different filename before filling all initial and final counts independently. The template is regenerated each run. Use `python -m guard.video_audit --truth reviewed.json` to measure exact final counts and binary discrepancy recall. Results on these clips remain development evidence. Event-level accuracy needs separate time labels.
