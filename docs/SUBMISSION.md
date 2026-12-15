# AI341 submission checklist

The brief gives **18 December 2026** as the deadline. This package is a draft until the team resolves the following items.

1. **Resolve authorship first.** The brief permits disclosed boilerplate only. Show the instructor the [assistance log](DISCLOSURE.md), including the assessed code, analysis and writing. Ask what is admissible. Independently redo or exclude disallowed material and update the evidence and disclosure accordingly.
2. **Verify contributions.** Each member should specify personal work and supporting evidence. Replace all examples and TBD fields in the log and the contribution paragraph in [the report source](report-v2.tex). Include an accurate disclosure with the submission.
3. **Check the claims.** Keep the three recordings labeled as development examples. The team can check [the provisional references](../annotations/video.json) against the originals and document corrections. Independent performance claims require new, unseen recordings. Preserve the frozen shifted evaluation. Explain the recall and latency shortfalls.
4. **Rebuild from the project root** after edits, using the project environment with Tectonic installed. If assessed code changes, regenerate affected results under an instructor-approved evaluation plan first.

   ```sh
   python tools/run_notebooks.py
   tectonic --outdir docs docs/report-v2.tex
   python tools/package_study.py
   ```

5. **Open the rebuilt archive** at `artifacts/Count-Guard-AI341.zip`. Check [report-v2.pdf](report-v2.pdf) for correct names, genuine contributions, legible tables and a maximum of 12 pages. Use this PDF throughout. Ignore any older differently named PDF in the workspace.
6. **Provide access and submit.** Supply the code, report, notebooks, [model card](MODEL_CARD.md) and [public demo](https://surgical-count-guard.streamlit.app/) through the course channel. Grant the examiner access if sharing the private repository. The ZIP includes models and saved evidence. Raw training datasets and original Kaggle archives are separate. See [data notes](RELEASE-V2.md).
7. **Rehearse individually.** Follow [VIVA.md](VIVA.md). Each person should be able to explain every stage, show a failure and explain why a person must verify the count.

## Where to find the evidence

| Assessment | Evidence |
|---|---|
| Stakeholders, priorities, trade-offs and limitations | IEEE report and appendix, model card |
| Splits, transfer baseline, evaluation | [07](../notebooks/07_data_and_evaluation.ipynb), [data audit](../data/v2/audit.json) |
| Training, controls and efficiency | [05](../notebooks/05_kaggle_v2.ipynb), [06](../notebooks/06_kaggle_remaining_v2.ipynb), [08](../notebooks/08_ablation_efficiency.ipynb), [seed comparisons](../artifacts/study/kaggle-validation.csv) |
| Stress tests, calibration, rejection, Grad-CAM and failures | [09](../notebooks/09_trust_and_failures.ipynb) |
| Interactive prototype | [Local launch instructions](../README.md), public demo, recorded examples |
