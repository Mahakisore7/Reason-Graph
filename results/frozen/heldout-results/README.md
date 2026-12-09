# Held-out results — confirmatory (Phase 18)

Output of `python scripts/score_protocol.py --mode confirmatory`, run on 2026-12-09 after every
run of the protocol grid had its intake record (`results/frozen/heldout/`). `manifest.json`
pins the code commit, the checksums of every input run's `index.json`, the calibrations and the
split files.

- `comparisons.json`: per-cell metrics for every method, the four pooled comparisons C1–C4 with
  Holm-adjusted p-values, and the same comparisons per cell (S1).
- `scores.json`: per-sentence scores of every method in every cell (labels, answer IDs, and the
  50 shuffled-link score vectors), for figures and secondary analyses.

Cells: {FELM-wk, Factcheck-Bench} × {Llama-3-8B, Qwen2.5-7B}. Scored: 177 + 90 answers
(487 + 269 sentences); 0 answers removed by the missing-data rule. Summary and reading:
`docs/project-log/05-results.md` §4, decision D60.
