# Corrections the Paper Draft Needs

The draft (`Reason-Graph — Journal Paper Draft`, 24 Nov 2026, 16 pages) lives outside this
repository. These are the errors and overstatements found while freezing the pilot (Phase 9).
Fix them in the draft now; Phase 19 rewrites the paper around the final results anyway, so do not
polish wording beyond these points.

| Where | Draft says | Change to | Source |
|---|---|---|---|
| Abstract | "the surrogate removes 63% of confidence calls with no loss in AUROC" | "in a retrospective test, replacing all 508 child confidences (63% of calls) did not lower AUROC (0.741 → 0.757, within noise)" | 05-results §3e |
| Abstract | "A cluster bootstrap shows the AUC-PR gain over raw confidence is positive in 95% of resamples" | "the AP gain over raw confidence is +0.146 (95% interval −0.021 to +0.275); no comparison is statistically established" | D39 |
| §1.4 item 3 | "replaces 63% of LLM confidence calls with no loss in AUROC" | as in the abstract | 05-results §3e |
| §2, "Gap" | "No prior method lets the sentences of one answer act as evidence for each other inside a probabilistic model, and none reduces the per-node confidence cost of tree-based reasoning." | Remove. State the specific mechanism: per-sentence BTProp belief trees joined into one factor graph, with calibrated LLM confidences as noisy observations and NLI cross-links between sentences. Cite FreeGuard (claim-graph risk propagation from semantic–verbal uncertainty) and Enhancing Uncertainty Modeling with Semantic Graph (arXiv 2501.02020) as related cross-claim propagation | D40, plan P7 |
| §2 related work | Four families only | Add graph-based detection (FreeGuard; arXiv 2501.02020; GraphCheck), supervised probes, cheap uncertainty estimators (semantic entropy probes) | plan P7 |
| §4.5 / §5 | Implies the method needs no labels | State that emission models are fitted on human labels of the fit half; the surrogate learns from Llama scores only | plan P12 |
| §4.6 / results | "32 answer graphs had real loops" (all links) | 16 answers (32 runs over two calibrations) | D39 |
| §6 convergence | "10 graphs had loops" (no-contradiction) | 5 answers (10 runs) | D39 |
| §6 significance table | Bootstrap mean differences (+0.131, +0.068, +0.029, +0.023, +0.063) and "% of resamples > 0" as the result | Full-data differences with 95% intervals: graph − raw AP +0.146 (−0.021, +0.275); graph − tree AP +0.072 (−0.044, +0.196); tree − raw AP +0.074 (−0.038, +0.186); graph − tree AUROC +0.032 (−0.014, +0.075); graph − raw AUROC +0.028 (−0.047, +0.092) | `scripts/compare_variants.py --frozen pilot-2026-12` |
| §5.3 baselines | External baselines listed beside ours | Say explicitly that they are copied from Hou et al. (2025) Table 3, computed on a different (unreleased, hand-cleaned) test set with a test-optimised F1 threshold, and are context only | 05-results "Comparison with the paper" |
| Metric names | "AUC-PR" | "AP (average precision)"; it is sklearn's step-wise average precision | D39 |
| Throughout | Main gain described as "loopy BP" | Note that 26 of the 31 linked test answers are acyclic, where BP is exact; the gain comes from linking sentences, not from the loopy approximation | D37 |
| Data availability | — | Point to `results/frozen/pilot-2026-12/` and its manifest | D38 |
