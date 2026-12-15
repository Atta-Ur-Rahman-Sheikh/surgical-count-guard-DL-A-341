# Count Guard V2

Use [the V2 notebook](../notebooks/05_kaggle_v2.ipynb) and countguard-v2.zip as a private Kaggle input. Keep countguard-v2-heldout.zip offline. Neither archive contains the team's videos. Review [attribution and class changes](SOURCES-V2.md) and [the disclosure](DISCLOSURE.md) before assessed use.

|Training source|Images|Boxes|
|---|---:|---:|
|V1 real images including 19 team photos|1,452|1,527|
|Multiview TOP|625|625|
|RSI v6|1,015|3,069|
|SITI v1|5|81|
|Synthetic|2,000|15,285|
|Total|5,097|20,587|

The remaining 177 validation, 151 ID proxy and 348 shift proxy images retain V1 assignments. All three sets cover only three families. The minimum cross-partition 64-bit DCT hash distance was 8. Group and hash checks cannot establish independent physical instruments or capture sessions. The number of synthetic boxes is much larger than the real count. The [real-only control](../artifacts/study/kaggle-validation.csv) beat mixed nano on peak validation mAP50–95 in all three seeds. Equal epochs imply fewer updates for real-only. An equal-update study on broader classes would help isolate the effect of compositing.

## Rebuild

Start with the frozen V1 data, annotations, and official weights from [the V1 release](RELEASE.md). Keep the exact YOLOv8 ZIPs in data/candidates/rsi.zip and data/candidates/siti.zip. All archive pins refer to local downloads. Re-exports can differ. Review any changes before updating pins or SITI coordinates. Run from the project root in the project environment.

```powershell
python -m guard.fetch_multiview
python -m guard.synthetic_v2
python -m guard.release_v2
python -m guard.pin_notebook_v2
```

The last command updates notebook hashes for a trusted rebuild. V2 was built with Python 3.14, NumPy 2.5.5 and OpenCV 5.1.0.95. Use the generated manifests in data/v2, since intermediate image folders can include rejected candidates. See audit.json and excluded.json for counts and exclusions. The ZIPs contain only accepted images, matching labels and supporting files. All additions come from training data. The project does not use the Roboflow validation or test images.

Of 1,343 RSI training candidates, 34 failed the inventory or crop checks and 294 were visually redundant by the hash rule. Of 103 SITI training candidates, only the five explicitly reannotated scenes were selected. Of 672 Multiview candidates, 46 were redundant and one was too close to an evaluation image. No performance results are implied.
