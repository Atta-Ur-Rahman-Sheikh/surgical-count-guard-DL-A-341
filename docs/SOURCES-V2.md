# Count Guard V2 · Private simulation data

Keep both archives private. The team must approve cloud processing. See SOURCES.md for UR5, team photographs and Ultralytics terms.

## Additional source

[joonhaim, Surgical Tool Recognition Full Multiview](https://huggingface.co/datasets/joonhaim/surgical-tool-recognition-full-multiview/tree/d6cc9a5a4fb4b976acb1950648dbcd4150e338f3), revision d6cc9a5a4fb4b976acb1950648dbcd4150e338f3. The dataset card declares [MIT](https://opensource.org/license/mit). The pinned root has no separate LICENSE file at that path. See the included source card. Confirm permissions and required copyright notices before any redistribution.

Only the publisher's 672 TOP training candidates were considered. Each download is verified against the corresponding Hugging Face LFS SHA-256. The close and oblique views and publisher evaluation images stay out. Controlled capture setups repeat across publisher splits, so the source is exclusively for training here. Images are resized to 768 px width. Single absolute top-left xywh boxes become normalized YOLO center xywh. The provisional family map groups clamp and needle_holder under ring_clamp. Scalpel maps to scalpel_family, shear to scissors and tweezer to thumb_forceps. Separate clinical tool identities cannot be reconciled within a merged family. Human review is still required.

## Roboflow training subsets

[s Workspace, surgical-instruments-rsi v6](https://universe.roboflow.com/s-workspace-wmaw6/surgical-instruments-rsi/dataset/6) and [Surgical Instrument Tracker and Identifier SITI, Identify Surgical Instruments v1](https://universe.roboflow.com/surgical-instrument-tracker-and-identifier-siti/identify-surgical-instruments/dataset/1) both declare [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) in their exports. Changes are described below. Neither creator endorses this work. Only publisher training images were candidates. The publisher test and validation images stay outside this release.

RSI uses thumb_forceps for Adson, scissors for Mayo, kidney_tray for kidney dish and ring_clamp for artery forceps, towel clamps and needle holders. The last category is deliberately broad. We corrected 44 tray class IDs after visual review, cropped single-tool side margins, excluded inconsistent group inventories and recomputed normalized boxes.

SITI has 32 source classes and repeated image stems. Several sample annotations omitted handles. Five distinct training frames received new, AI-assisted full-instrument boxes for target families. Other tools remain background. The rest were excluded. Review the provisional annotations before relying on them. Index entries retain source filenames. Source archive hashes and correction coordinates are pinned in guard/roboflow_v2.py.

## Synthetic data

2,000 deterministic cut-and-paste composites use 21 cutouts from reviewed team training photos, with sampled cloth texture, cast shadows, orientation, scale and illumination. The generator also varies density, overlap and motion blur. The masks are approximate. Labels enclose the transformed foreground before occlusion and blur. Visibility is measured from foreground mask pixels. It does not measure clinical recognizability.

Each syn_ image has a matching record in scenes.jsonl. Instance parent is the original photo SHA-256 and row is the zero-based annotation line. Strip IDs 0–7 index the left and right cloth samples from annotations 05, 13, 14 and 21 in that order. These are correlated augmentations of existing examples. Use the real-only option as a control and collect independent real scenes for all 11 families.

## Split limits

V1 partitions stay fixed. The train-only additions share no declared group, decoded grayscale hash or 64-bit DCT perceptual hash at distance 6 or less with evaluation partitions. Near-duplicate screening can miss crops, rotations or shared physical tools. Capture sessions cannot be independently verified. Validation, ID proxy and shift proxy cover only scalpel_family, scissors and thumb_forceps. Keep the evaluation archive separate until settings are frozen. Team videos remain separate functional tests. AI-assisted preparation and annotations require disclosure. No clinical use.
