# Data register

For the current dataset see [V2 release](RELEASE-V2.md) and [V2 source register](SOURCES-V2.md). The following notes document the original V1 selection.

See [the prepared UR5 release](RELEASE.md) and [source notices](SOURCES.md) for the actual dataset. The alternatives below were screened but excluded.

**Original candidate (API key required)** — [UIUWorkspace, Different Surgical Tools, Roboflow Universe, May 2024](https://universe.roboflow.com/uiuworkspace/different-surgical-tools), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Publisher lists 7,450 images and 12 classes. Strong overlap with Mayo scissors, sponge forceps, needle holders and artery forceps. The overview lacks capture provenance. Request original unaugmented YOLO images and source groups, record export version, attribution, modifications and checksum. Inspect sample overlays per class and check whether scalpel includes a blade. Review names against the export before mapping. Do not infer session independence from random filenames.

**Alternative** — [Sravan Reddy, SURGICAL TOOLS v1](https://data.mendeley.com/datasets/cyghvmjrt3/1), CC BY-ND 4.0. Publisher reports 5,000 captured and 1,000 online images, nine classes and overlapping layouts. Keep out of the default merge because online provenance and sharing modified labels need clarification. These are source-page checks only. Neither archive has passed file-level QA.

**Private media** — sorted WhatsApp photographs, zero-based. Reference key excluded from all splits. Broad draft families reflect visible shape and key uncertainty. Review every box, especially ring instruments, #10 angled tool, #21, and the occluded bowl area in #4. Ignore small edge fragments. Keep the full burst in train only, preferably retain just #0 of #0–2. Each new source needs a visual audit for unannotated target classes and negatives. Never train on videos, frames extracted from them or their derivatives. The three recordings are a same-setup functional test only. Annotate initial counts, timed visibility/occlusion and movements, final manual counts independently of model predictions. Seek permission before any upload.

## Split contract

- Group before any augmentation by original capture session, physical setup, clip and augmentation lineage. Merge connected duplicates across sources including resized/cropped versions. Audit nearest visual neighbors across partitions. Exact decoded pixel checks alone cannot prove independence.
- Split independent public groups by class coverage, aiming for 70/15/15 train/validation/ID test by image count. If lineage is unknown, quarantine or use reviewed material for training only and collect independent groups. Never split the private burst to fill gaps.
- Reserve a new camera, background and capture session as shift. A custodian should check labels and duplicate overlap, then seal it. Keep the shift manifest and images outside the development tree. Score once after configuration freeze. Report unresolved classes or collect more data. No claim of leakage-free evaluation until provenance checks pass.
- Proposed public mapping requires human approval. Merge Metzenbaum and Mayo variants into scissors. Map sponge forceps separately. Group verified ring-handled clamps and needle holders into ring_clamp. Review scalpel vs bare handle. Avoid silently dropping objects. Local-only classes require new independent evaluation examples.
