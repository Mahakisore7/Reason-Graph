# Held-out runs — intake records (Phase 15)

Run summaries (`summary.json`), run identity (`run.json`), shard checksums (`index.json`) and the
generating git commit (`session-*.txt`) for each held-out run of `docs/protocol.md`. The shards
themselves are in the private Hugging Face dataset and, locally, in `results/shards/`
(gitignored). **These files contain counts and timings only. No held-out metric is computed until
every stage is complete (protocol §10).**

## Stage 1 (`STAGE = "llama"`), received 2026-12-07

Generated at commit `d0cb34c` (after the protocol lock, PR #41). Checked on intake: shard
checksums, answer IDs against `results/protocol/splits/`, failures, missing or truncated trees.

| Run | Answers | Protocol answers missing | Sentences | Nodes / sentence | Failures | Missing trees | Truncated | GPU-hours |
|---|---|---|---|---|---|---|---|---|
| `h1-felm-wk-llama-d1` | 178 (177 + 1 excluded) | 0 | 489 | 3.53 | 0 | 0 | 0 | 3.98 |
| `h2-factcheck-bench-llama-d1` | 92 (90 + 2 excluded) | 0 | 277 | 3.96 | 0 | 0 | 0 | 2.33 |
| `s6-felm-wk-llama-d1-seed1` | 20 | 0 | 56 | 3.38 | 0 | 0 | 0 | 0.44 |
| `s6-felm-wk-llama-d1-seed2` | 20 | 0 | 56 | 3.39 | 0 | 0 | 0 | 0.44 |

`felm_wk_standalone_meta-llama-3-8b-instruct.json`: FELM-wk stand-alone rewrites (H0), used by
both verifiers. 489 segments; 286 rewritten; 119 proposed rewrites rejected by the NLI entailment
check (original kept). Factcheck-Bench uses the dataset's human `decontext` text (144 of 277
sentences differ from the original).

## Stage 2 (`STAGE = "llama-baselines"`), received 2026-12-08

Generated at commit `9935960`. Baseline samples for SelfCheckGPT-NLI and semantic entropy
(10 responses per question, 1 claim question × 10 answers per sentence, temperature 1.0).
Checked on intake: shard checksums, answer coverage, **sentence-by-sentence identity with the
main run's statements**, sample counts, empty outputs, failures. Baseline runs have no
`summary.json`; `run.json`, `index.json` and the session file are kept.

| Run | Aligned with | Answers | Sentences | Sentences differing from main run | Sentences with no claim question | Empty outputs | Failures | GPU-hours |
|---|---|---|---|---|---|---|---|---|
| `b1-felm-science-llama` | `r2-felm-science-d2` | 123 | 595 | 0 | 0 | 0 | 0 | 3.18 |
| `b1-felm-wk-llama` | `h1-felm-wk-llama-d1` | 178 | 489 | 0 | 0 | 0 | 0 | 2.37 |
| `b1-factcheck-bench-llama` | `h2-factcheck-bench-llama-d1` | 92 | 277 | 0 | 0 | 0 | 0 | 1.45 |
