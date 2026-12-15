# Video audit and live demonstration

Start Streamlit from the project root. Choose **Video monitor → Demos**. The first three replays show recorded predictions. Green IDs are observed, amber outlines are weak or held. The comparison table follows the video. REF is the provisional AI visual count. GAP is the model estimate minus REF. Frame numbers shown in the app start at one.

|Clip|Review cue|Reference|Reconstructed opening → end|
|---|---|---|---|
|01|Bent ring clamp leaves around 6 s. Middle clamp leaves around 14.35 s. The previous false forceps alert is suppressed.|22 → 20|22 → 20|
|02|A straight clamp is in hand at the beginning. It and the bent clamp are placed by the time the starting count locks.|20 → 22|20 → 22|
|03|Steady inventory. Inspect family assignments even when the total holds.|22 → 22|22 → 22|

The visual reviewer examined the original video frames, sampled at 15-frame intervals plus intermediate views around transitions. Model overlays were excluded from the visual annotation views. Prior project work included the predictions. The review was neither blinded nor independently performed by a human. Family names follow the project's broad taxonomy. Exact subtype and occluded geometry can be ambiguous. Clip 2 is scored from the visible opening inventory, without carrying state between clips.

## Files and conventions

- [Reference annotations](../annotations/video.json) hold clip and saved-track hashes, frame rates, initial IDs, events, ten sets of approximate boxes and the ID-to-family map. Zero-based frames use an 854 × 480 coordinate grid. Clip 2 is rescaled from 1920 × 1080. Each box lists left, top, right and bottom. IDs are local to a clip.
- [Timeline](../artifacts/study/video-timeline.csv) reconstructs all 1,285 inventories from four changes. A departing item counts until clear of the table. An arriving item counts upon visible placement. The sampled transition frames are approximate. Repositioning or temporary obstruction preserves presence. Blank estimates precede baseline lock.
- [Scores](../artifacts/study/video-reference.json) include family counts, per-frame aggregate errors, IoU matches, identity matches and event delays. Saved movement history uses one-based display frames. Lock and reference frame indices use zero-based frames.
- Run `python -m guard.video_reference` to recompute from saved tracks. Run `python -m guard.audit_replay` with the originals in `my dataset` to render the private comparisons. The private project ZIP includes rendered comparisons. The smaller evidence package omits them.

## Revised pipeline

Regenerate from the private originals with `python -m guard.revised_video --detect`, then run `python -m guard.audit_replay`. For the packaged replay, `python -m guard.video_reference` reads the saved revised tracks and verifies their hashes. The original results remain in [video-original.json](../artifacts/study/video-original.json) and [video-original.csv](../artifacts/study/video-original.csv). The historical clip hashes in the annotation file refer to the original tracks. Revised hashes are in [hashes.json](../artifacts/video-revised/hashes.json).

The detector weights, ROI, reference annotations and ID assignment are unchanged. For upright tools with a tray and bowl, the scene module compares dimensions and shaft brightness with ranges informed by training photos 00 and 04. Repeated family votes and a short settling period suppress early class mistakes. Thresholds were tuned on the three clips. This may fail on other trays, camera angles and lighting. The detector confidence is for the original prediction, not a calibrated probability for the revised family.

The opening baseline now distinguishes late placements over initially bare cloth from objects uncovered by hands. Setup + denotes a positive change without proof that a particular object returned. The first-seen field gives a replay cue. Confirmation was at frame 136 for both placements. A movement hidden throughout setup or an early exit before a track forms can still be missed. Partial evidence can extend a possible removal by up to one second. Review all pending changes at the end.

One-to-one spatial matches use IoU ≥ 0.5. Sampled IDF1 includes startup and held tracks. At the ten keyframes 193/216 reference objects were matched and all 193 matched inventory labels agreed. This leaves 23 misses and one unmatched predicted box. Matching all family counts rose from 0 to 891 of 949 locked frames. The remaining 58 errors are confirmation delays in clip 1. At one, two and three seconds, respectively, two, three and four signed changes matched. The revised results describe these clips only. The external examples below retain the original pipeline.

Use **Upload** to process a new recording. After processing, open **Correct starting and ending counts** and review each family against the original. Press **Confirm review** to download a CSV retaining the original estimates and corrected columns. The manual observation form accepts frame numbers starting at one. A count match cannot certify that every tool is present.

## External examples

[CIM Basic Surgical Instruments](https://commons.wikimedia.org/wiki/File:CIM_Basic_Surgical_Instruments.webm) by oxcell Lacuna, Cebu Institute of Medicine, [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/). Changes include excerpting, removing audio, conversion to 12 fps H.264 and separate versions with model overlays. Keep this credit with the clips. The original is available from the file page. Save it as `tmp/cim.webm` and run `python tools/external_demo.py` to regenerate both examples.

- **04** uses seconds 7–18. An apparently static, dense green table produced 36 items at lock and 40 at the end. This is a failure demonstration.
- **05** uses seconds 83–92. A moving close-up violates the overhead-table assumption. It is useful for explaining viewpoint changes.

Each external replay offers a source excerpt for reproduction through Upload. Neither source segment has inventory ground truth. Both derive from a single recording. Neither entered training. Further preview candidates by cottonbro studio include [Medical Tools in Operating Room](https://www.pexels.com/video/medical-tools-in-operating-room-7585005/) and [A Surgeon Preparing Surgical Instrument](https://www.pexels.com/video/a-surgeon-preparing-surgical-instrument-7584636/). These links are for preview only. No Pexels footage was downloaded or tested.

## Independent validation

Keep this development audit intact. For human review, copy the annotation file and inspect source frames without model outputs. Record disputed identities and uncertainty in transition times. For generalization claims, film a different setup, separate from all training views. Have two reviewers independently mark object identities and changes before comparing with predictions.
