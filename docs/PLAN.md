# Count Guard | AI341 Fall 2026

Deadline 18 December. Simulation only. The brief permits AI coding assistance for disclosed boilerplate only. This is a planning and integration aid. Team members must own the assessed choices, algorithms, interpretations and final writing. Record actual contributions, including draft annotation assistance, in the disclosure. Check with the instructor before adopting AI-assisted material beyond boilerplate.

## Proposed priority order for the team to review

|Rank|Stakeholder and question|Provisional acceptance test|Conflict|
|---|---|---|---|
|1|Scrub staff — could a missing item be missed?|Macro recall ≥90% for agreed high-cost classes at IoU .50. Also measure fraction of truly discrepant final checks flagged.|Lower thresholds increase nuisance alerts.|
|2|Simulation lead — does it generalize?|Macro F1 ≥75% on the single locked shift evaluation.|More resolution increases latency.|
|3|Reviewer — when should a human intervene?|Detection ECE ≤0.10, report coverage and error among accepted predictions.|Abstention can conceal missed items.|
|4|Operator — can the stream keep up?|Batch-one p95 ≤100 ms on a named device. Separately time capture through overlay.|Smoothing delays events.|
|5|Deployment maintainer — can it run locally?|≤25M parameters, record actual file bytes and memory.|Compression may change scores.|

Choose high-cost classes with the stakeholder before looking at outcomes. Require support per target class, expose absent classes and report raw denominators. Never count abstentions as successful detections. Require manual reconciliation even after matching totals.

## Implementation sequence and evidence checklist

1. **Requirements 10 / data and baseline 15.** Confirm taxonomy, provenance, duplicate groups and review labels. Freeze manifests, class histogram, box areas, overlaps and example audits. Reserve independent validation, ID test and shifted test. Train transfer baseline, save weights, software, GPU, seeds, arguments and training curves. Compare ID vs shift only during the final run.
2. **Design 20.** Pre-register single-factor comparisons in configs. Use the same full batches, budget, optimizer, regularization, split and seeds. Record actual changes to augmentation and loss weights. Run one job per GPU session. Aggregate paired results on validation with mean and sample standard deviation over three seeds. Explain failures and variability.
3. **Efficiency 10.** Compare nano vs small and FP32 vs static INT8 ONNX using training images only for quantizer calibration. Verify graph operators, output semantics and parity on validation. Same device/provider, threads, input and batch, warm up then time repeated runs. Plot validation recall vs p95 and size. A point is dominated if another is at least as good on every chosen axis and strictly better on one. Explain each trade-off and lock selection before testing.
4. **Trust 20.** Use separate validation groups for score fitting and threshold selection. Match class-correct boxes one-to-one, record duplicates and misses. Plot reliability and rejection coverage vs risk before/after calibration. Record ECE binning. Compare paired clean and perturbed validation inputs for blur, low/high illumination, glare, JPEG and occlusion. Annotate real overlapping scenes separately. Use unrelated negative scenes to measure accepted false alarms per frame. Inspect Grad-CAM for a specified box score and layer, compare background changes. Document five genuine failures with IDs, evidence, competing causes, mitigation and retest.
5. **Prototype and card 10.** Camera/file → YOLO11 → ByteTrack → student ROI and temporal logic → class ledger → Streamlit. Keep per-session state. Validate stable baseline, lost tracks vs observed exits, returns with new IDs, duplicates, extra tools, startup occlusion, borderline scores and stream interruption. Compare frame-only vs temporal on independently labeled sequences using the same detections. Score exact class-vector accuracy, per-class MAE, event recall with predefined timing tolerance, final discrepancy recall and false alarms. Missing evidence must leave the count unresolved.
6. **Report and viva 15.** Freeze the baseline and selected model, thresholds, manifests and environment. Evaluate both together once on the locked shift set without feedback. Archive raw outputs. Complete notebooks and IEEE report including model card, contribution statement and demo. Everyone should explain all stages and defend one rejected alternative with measurements.

## Module boundaries

- annotations/ and guard/data.py hold reviewable YOLO labels and manifest I/O.
- configs/ and guard/jobs.py describe reproducible library calls. No test split is exposed to training.
- guard/session.py supplies detector/tracker adapters and the interface for team logic. app.py presents frames and review state.
- notebooks/ separates data, model comparison and trust evidence. docs/ holds submission checklists. Keep media, weights, logs and private manifests local.
