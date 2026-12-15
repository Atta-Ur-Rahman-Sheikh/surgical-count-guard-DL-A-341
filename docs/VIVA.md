# Demo and viva preparation

## Three-minute walkthrough

1. Run the dashboard locally from the repository root. In Video monitor select Confidence check and choose a validation photograph such as `data/public/bisturi-tela-azul_18_jpg.jpg`. Explain raw versus calibrated scores, supported classes and the 0.80 decision threshold. Use the failure figure in the report to show how a confident error can survive rejection.
2. Select Upload with YOLO11s V2 and the first original clip in filename order. Keep the original table region. Start and wait for baseline lock. Inspect the class history and ending deficits. In the recorded replay the baseline locked at frame 115, two estimated ring-clamp decreases occurred at frames 221 and 449. The original false thumb-forceps movement was suppressed. These are predictions. Compare to the original view manually.
3. Let the recording finish, replay a change and export the annotated MP4 and both CSVs. In Photo count, check the proposed counts, correct a row and verify the result. Explain why matching totals can conceal a substitution. Show the latency plot and distinguish dashboard speed from ONNX timing.

## Questions to rehearse

- Why is a random frame split misleading? Explain repeated captures, composite parents, hash filtering and what near-duplicate screening cannot prove.
- Why does small improve F1 while losing macro recall? Use the shifted false positives, missed objects and scissors prevalence.
- What is frozen in the pilot? Explain why starting from one seed-17 checkpoint per scale limits generalization. Distinguish a classification coefficient from focal modulation.
- How can INT8 dominate on size, tail latency and recall but lose on AP? Discuss threshold dependence and quantization error.
- Why can ECE improve while an inventory becomes less complete? Describe missing detections and rejected true positives.
- What is the trade-off in holding a track? Show the difference between short gaps and true departures. Explain why lower ID churn cannot establish correct identity.

## Explaining the completed runs

Open [08](../notebooks/08_ablation_efficiency.ipynb) and show the seed pairs. At 640 px the best individual run reached 88.11%, yet seed 42 fell 2.85 points below its own baseline. Small improved in all three pairs. Explain why three runs provide limited evidence about generalization and why choosing the best epoch favors noisy curves.

Show the real-only control alongside mixed nano. Distinguish the number of distinct source objects from the number of synthetic boxes. Then compare the 90% macro recall and 100 ms p95 targets with small FP32 on the tray split and the CPU benchmark. Explain why the demo still requires a manual count.

## Remaining evidence

Use [the contribution log](DISCLOSURE.md) to record each person's actual code, labels, experiments, review and supporting files. Do not infer authorship from project ownership. Check the report title block and contribution appendix before submission. For the next study obtain independent capture sessions across all families with blind event times, confirmed identity changes and start/end inventories. The existing clips remain development examples.
For the five ready-to-play examples, see [Video audit and demonstration](VIDEO.md). Start with clip 01, then show both placements confirmed at frame 136 in clip 02. Use 04 to demonstrate failure under a change of background.
