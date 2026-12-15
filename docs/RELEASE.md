# Count Guard data release 1

The [source notices](SOURCES.md) document the license discrepancy. The raw Kaggle version 1 archive is 544,980,791 bytes. All 35,926 ZIP entries passed CRC verification. The pinned [SHA-256](../configs/ur5e.sha256) was calculated locally, not supplied by the publisher. Only the November 2024 axis-aligned YOLOv8 directory is used. Its 8,980 grayscale images have a duplicate export for oriented boxes. Never pool both exports. The original Roboflow splits are discarded because the same filename series span splits.

|Partition|Images|Boxes|Definition|
|---|---:|---:|---|
|Training|1,452|1,527|1,433 public and 19 private stills|
|Validation|177|178|Blue cloth series|
|ID proxy|151|151|White cloth series from the same source|
|Shift proxy|348|349|Explicit charola tray series, held out|

The partitions are disjoint by declared setup group, original filename ID, file SHA-256, decoded grayscale pixel hash and the chosen near-duplicate screen. They cannot prove independent recording sessions, camera hardware, physical instruments or novel backgrounds. Angular training scenes also include metal surfaces. The tray subset tests a particular capture series. It is not evidence of cross-hospital generalization. Freeze all decisions before the one final evaluation. Keep the three WhatsApp videos as separate same-setup functional tests. No video frames or answer key are in the bundle.

## Review and selection

- The [reviewed manifest](../annotations/local-reviewed.csv) retains 19 photos and 66 boxes. Open artifacts/reviewed/index.html locally. Indices in this gallery follow the filtered manifest. Original label filenames keep the original indices. Excluded 01 and 02 as near-copies of 00, 07 as a repeat of 05 and 11 in favor of 17. Added the partly clipped scissors in 03. Labels describe broad visual families, including provisional ring-clamp and angled tool assignments. This was an AI visual pass, not expert validation. The complete source annotations contain 116 boxes across 23 photos.
- The public audit checked series samples, not every box manually. Segmentation polygons were enclosed in axis-aligned rectangles. Public bisturi maps to scalpel_family (handle or assembled), pinzas to thumb_forceps and both scissors variants to scissors. Hand and no-object polygons are outside the inventory. The class index order must match annotations/classes.json. No fully negative scenes are included in this release.
- Excluded 6,622 public records outside selected series, including stock imagery, possible third-party collections and mixed scenes with visible missed boxes. Dropped another 87 with missing or contradictory target classes. A 32-pixel grayscale DCT perceptual hash excluded 72 cross-partition candidates within six bits and 90 redundant training examples within two bits. Similar backgrounds can cause false matches. Transformed duplicates can escape this check. The exclusion ledger is data/excluded.csv.
- Training is highly imbalanced. Only scissors, scalpel_family and thumb_forceps have validation and test support. The other eight families have 2–28 training boxes each. Report those families as unevaluated and obtain independent examples before making eleven-class claims. A matched class count cannot establish that the same individual items returned.

## Reproduction

Run from the repository root with Python 3.11+ and the project dependencies. The current workspace already contains the release. In a clean checkout restore the original private photographs at their manifest paths, download [the version 1 archive](https://api.kaggle.com/v1/datasets/download/jphajp/ur5e-srube-nurse-surgical-instruments?datasetVersionNumber=1) to data/raw/ur5e.zip, and save the [nano](https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt) and [small](https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11s.pt) initial weights under artifacts/. Verify against configs/weights.json.

```sh
python -m guard.prepare
python -m guard.bundle
python -m unittest discover -s tests -v
```

Use a fresh destination for rebuilding. The data directory contains split manifests, audit.json, the YOLO tree under merged/ and the reserved shift manifest and files under sealed/. Sealing means logical separation from the trainer, not encryption. Preserve all manifests and do not modify a frozen release in place. The notebook pins the development ZIP hash. If rebuilding on another platform changes the hash, verify member checksums, source hashes, splits and counts before updating that pin.

The bundle contains only training and validation images, their labels, settings, source notes, initial COCO weights and checksums. Both training calls were smoke-tested locally on CPU with modified settings of one epoch, four training and four validation images, batch two, 128 px and no AMP. Both runs saved best.pt and last.pt. These checks have no experimental significance. The Colab GPU environment and full runs remain untested.
