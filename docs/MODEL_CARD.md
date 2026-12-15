# Count Guard V2 model card

**Decision** — Prompt a human to recount instrument families on a simulated training table. The operator must verify initial and final counts, even when all numbers match. Never use this prototype to clear a procedure, certify a tray or assess a patient.

## Model and evidence

YOLO11s V2 mixed, seed 17, best epoch 29 of 30. The video monitor uses PyTorch, ByteTrack and a table-specific temporal filter. The confidence check uses the SHA-256 pinned FP32 ONNX detector at 512 px and the sigmoid calibrator in [protocol.json](../artifacts/study/frozen/protocol.json). INT8 experiments need their own probability calibration. Video scores are raw.

The [three-seed comparison](../artifacts/study/kaggle-validation.csv) found a mean gain of 2.42 percentage points in peak validation mAP50–95 for small over mixed nano. The real-only nano control came within 0.03 points of small. The additional runs have validation results only. The deployed checkpoint and calibration remain unchanged.

The [training release](RELEASE-V2.md) combines 3,097 real images and 2,000 composites with eleven broad families. Source licenses, mappings and limitations are in [V1](SOURCES.md) and [V2](SOURCES-V2.md). Training data, recordings, checkpoints and evidence archives are private.

| Evaluation | Macro F1 | Macro recall | mAP50–95 | Exact family counts |
|---|---:|---:|---:|---:|
| White cloth, 151 images | 97.08% | 97.99% | 84.61% | 95.36% |
| Tray, 348 images | 82.65% | 88.56% | 74.57% | 84.48% |

These are fixed-threshold and AP results for the three supported families of scalpel, scissors and thumb forceps. They cannot establish performance on the other eight classes or on dense video. See the [report](report-v2.pdf) for the baseline and separate abstention study. CPU forward p95 was 131.87 ms on an i7-1165G7. The separate PyTorch file pipeline processed 4.61 to 5.49 frames per second in the repeat benchmark, including overlays and excluding browser rendering. No end-to-end frame rate is guaranteed.

## Safe demonstration

Keep the overhead view fixed. Start with a completely visible table. Check the baseline against a manual inventory. A dashed box can be stale. A conflict, extra, missing item or uncertain detection needs inspection. If the camera moves or the opening count is wrong, stop and restart after a manual recount. Never interpret a rejected proposal as an absent instrument.

Central occlusion, overlap, glare and compression can destroy recall. Similar instruments can be swapped silently. A shifted field of view or a hand can cause false movement. Unrelated inputs sometimes receive confident instrument labels. Sampled family labels and synthetic masks are provisional. New sessions with independent double annotation, including empty tables and unfamiliar tools, are required for further validation. Do not record identifiable people or share private uploads and exports.
In the [development video audit](VIDEO.md), the revised video pipeline matched the provisional family inventory on 891/949 locked frames and all three endings. It confirmed all four movements within three seconds. Two placements were inferred retrospectively at lock. The rules use these clips for development, so independent performance remains unknown. The detector weights and still-image results did not change.
