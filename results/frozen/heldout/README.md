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

## Stage 3 (`STAGE = "qwen"`), received 2026-12-08

Generated at commit `7fe3d72` by one uninterrupted Kaggle session (one session file per run).
Checked on intake: shard checksums, answer coverage, statements and labels identical to the Llama
runs, failures, missing or truncated trees.

| Run | Answers | Expected answers missing | Sentences | Statements differing from Llama run | Nodes / sentence | Sentences with no children | Failures | GPU-hours |
|---|---|---|---|---|---|---|---|---|
| `h3-felm-science-qwen-d1` | 123 | 0 | 595 | 0 | 2.45 | 244 (41%) | 0 | 1.48 |
| `h4-felm-wk-qwen-d1` | 178 (177 + 1 excluded) | 0 | 489 | 0 | 2.58 | 206 (42%) | 0 | 1.53 |
| `h5-factcheck-bench-qwen-d1` | 92 (90 + 2 excluded) | 0 | 277 | 0 | 3.01 | 92 (33%) | 0 | 0.95 |

- `verifier_parity_qwen2.5-7b-instruct.json`: parity check passed (AUROC 0.998 on 50 fixed
  statements; all ten True/False token variants found).
- `emission_model_felm_science_qwen2.5-7b-instruct-standalone.json`: Qwen's calibration, fitted
  by `fit_calibration_from_shards.py` on the 62 fit-half answers of `h3` (291 sentences, 53
  false), per protocol §4.
- **Qwen expands fewer sentences than Llama** (Llama: 16–17% of FELM sentences and 9% of
  Factcheck-Bench sentences have no children). Inspection of FELM-Science (development data)
  shows well-formed outputs: Qwen more often answers "No check-worthy claims available" or
  returns corrections identical to the statement. This is verifier behaviour under BTProp's own
  rules, not a parsing failure; nothing was changed.
- **Deviation (D58):** the Hugging Face copies of `h3` and `h4` fail their checksums. The copy
  recorded here does not; it is the authoritative one.

## Stage 4 (`STAGE = "qwen-baselines"`), received 2026-12-09

SelfCheckGPT samples (10 responses, temperature 1.0; no semantic entropy for Qwen). The first
session stopped at the weekly quota after 90 FELM-Science answers; a later session (commit
`57c9e90`) completed the rest from the saved shards. Checked on intake: shard checksums, answer
coverage, sentence-by-sentence identity with the main Qwen runs, sample counts, empty outputs,
failures.

| Run | Aligned with | Answers | Sentences | Sentences differing from main run | Empty outputs | Failures | GPU-hours |
|---|---|---|---|---|---|---|---|
| `b2-felm-science-qwen` | `h3-felm-science-qwen-d1` | 123 | 595 | 0 | 0 | 0 | 1.44 |
| `b2-felm-wk-qwen` | `h4-felm-wk-qwen-d1` | 178 | 489 | 0 | 0 | 0 | 1.10 |
| `b2-factcheck-bench-qwen` | `h5-factcheck-bench-qwen-d1` | 92 | 277 | 0 | 0 | 0 | 0.74 |

- `b2-felm-wk-qwen` and `b2-factcheck-bench-qwen` (the held-out runs) passed every checksum as
  downloaded.
- **Deviation (D59):** in `b2-felm-science-qwen` (development data), shards 0–5 did not match
  their index checksums. Their contents were verified to be the first session's output (summed
  per-answer seconds equal that session's logged timings, e.g. 581 s vs 580.6 s for answers 1–10)
  and were complete (10 records each, 10 responses each, no failures). The index entries were
  rebuilt from the files; the committed `index.json` is the rebuilt one.

**All four stages are complete. Every run of the protocol grid has an intake record.**
