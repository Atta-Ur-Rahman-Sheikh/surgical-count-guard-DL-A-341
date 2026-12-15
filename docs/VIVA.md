# Demo and viva preparation

## Three-minute walkthrough

1. Run the dashboard locally from the repository root. In Video monitor select Confidence check and choose a validation photograph such as `data/public/bisturi-tela-azul_18_jpg.jpg`. Explain raw versus calibrated scores, supported classes and the 0.80 decision threshold. Use the failure figure in the report to show how a confident error can survive rejection.
2. Select Upload with YOLO11s V2 and the first original clip in filename order. Keep the original table region. Start and wait for baseline lock. Inspect the class history and ending deficits. In the recorded replay the baseline locked at frame 115, two estimated ring-clamp decreases occurred at frames 270 and 449, and a thumb-forceps change reversed at frame 329. These are predictions. Compare to the original view manually.
3. Stop and export both CSVs. Show the independent manual photo comparison. Explain why matching totals can conceal a substitution. Show the latency plot and distinguish dashboard speed from ONNX timing.

## Questions to rehearse

- Why is a random frame split misleading? Explain repeated captures, composite parents, hash filtering and what near-duplicate screening cannot prove.
- Why does small improve F1 while losing macro recall? Use the shifted false positives, missed objects and scissors prevalence.
- What is frozen in the pilot? Explain why starting from one seed-17 checkpoint per scale limits generalization. Distinguish a classification coefficient from focal modulation.
- How can INT8 dominate on size, tail latency and recall but lose on AP? Discuss threshold dependence and quantization error.
- Why can ECE improve while an inventory becomes less complete? Describe missing detections and rejected true positives.
- What is the trade-off in holding a track? Show the difference between short gaps and true departures. Explain why lower ID churn cannot establish correct identity.

## Remaining evidence

Use [the contribution log](DISCLOSURE.md) to record each person's actual code, labels, experiments, review and supporting files. Do not infer authorship from project ownership. Check the report title block and contribution appendix before submission. For the next study obtain independent capture sessions across all families with blind event times, confirmed identity changes and start/end inventories. The existing clips remain development examples.
