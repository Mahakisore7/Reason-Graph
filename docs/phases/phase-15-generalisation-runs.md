# Phase 15 — Lock the Protocol, Then Run Datasets × Models

> **Locked as `docs/protocol.md` (D56), path A (D57).** Where this plan and the protocol differ (depth 1, pooled confirmatory tests, transferred calibration, run list H0–H5/B1–B2/S6 in journal-plan §8), the protocol wins.

Part of the [journal plan](journal-plan.md). Needs: Phases 12, 13 (gate recorded) and 14 merged;
N6 (venue sign-off). Uses most of the GPU budget. Closes P1, P2, P5.

## Overview

Everything chosen so far was chosen on FELM-Science, whose test half we have already looked at
several times. Final claims therefore need data we have **never** looked at, scored by a
configuration that was **frozen before** we looked. This phase writes that configuration down,
merges it, and only then runs the grid.

## Branches and PRs

| Branch | PR contents |
|---|---|
| `phase-15/protocol` | `docs/protocol.md` (locked), dataset loaders and split files, D56 |
| `phase-15/factcheck-bench` | Loader, segment/claim mapping, label mapping, tests |
| `phase-15/felm-other-domains` | FELM world-knowledge loader (held out), tests |
| `phase-15/second-verifier` | Qwen2.5-7B-Instruct True/False probability extraction, parity tests |
| `phase-15/runs` | Run logs, shard revisions, results summary (no test numbers in the PR body until all runs finish) |

## Step by step

### 15.1 Datasets and roles

| Dataset | Role | Notes |
|---|---|---|
| FELM-Science | Development + like-for-like comparison with BTProp | Test half already seen; every number from it carries that disclosure |
| FELM world knowledge (`wk`) | Held-out, same benchmark family | Check answer count and false-segment count before committing; same preprocessing as Science (D26, D30) |
| Factcheck-Bench (Wang et al., 2024) | Held-out, external; BTProp's "FactCheckGPT" | Check label semantics (claim vs sentence level), answer grouping and size; score at its native granularity |
| WikiBio-GPT3 (optional) | Third domain / sensitivity | Where BTProp lost to SelfCheckGPT; labels are accurate / minor / major inaccurate — mapping decided in the protocol |

FELM is CC BY-NC-SA 4.0: non-commercial, share-alike, attribution. Check each other dataset's
licence and record it.

### 15.2 Splits

- Group by answer, and by question where one question has several answers.
- Each held-out dataset: development half (calibration, thresholds) and test half (scored once),
  stratified by "answer contains an error", seed fixed in the protocol.
- **Out-of-distribution check**: calibrate on FELM-Science development data, apply unchanged to
  each held-out test half, beside the in-domain calibrated result.

### 15.3 Verifier models

- Llama-3-8B-Instruct (continuity; same mirror and revision as the pilot).
- Qwen2.5-7B-Instruct: verify the True/False token set and chat template, and run the same
  parity checks as `tests/test_hf_client.py` on 50 statements before the run.
- Keep the answer generator (ChatGPT for FELM and Factcheck-Bench) distinct from the verifier in
  every table.

### 15.4 The protocol document (`docs/protocol.md`) — merged before any held-out test result

Must state, with no blanks:

1. Locked method variant(s) from D49 / D52, including every hyperparameter and λ.
2. Datasets, preprocessing, exclusions, label mapping, granularity, split seeds and split files
   (answer IDs committed).
3. Primary metric: AP for the false class, with prevalence reported. Secondary: AUROC,
   cross-fitted F1, Brier, log loss, risk–coverage (AURAC).
4. Confirmatory comparisons (at most 4): locked method vs depth-2 BTProp, vs raw P(True), vs
   SelfCheckGPT, vs semantic entropy. Holm correction across them, per dataset; pooled analysis
   secondary.
5. Statistics: paired cluster bootstrap (Phase 9), 2,000 resamples, percentile 95% intervals;
   rule for class-empty resamples.
6. Power: required number of answers estimated from pilot between-answer variance for an AP
   difference of 0.05; if a held-out set is smaller, say so in advance.
7. Missing data: any answer that fails generation for any method is excluded from **all**
   methods, and the count is reported.
8. Seed variability: 20 answers per dataset re-generated with 3 seeds; variability reported
   separately from bootstrap uncertainty.
9. What we will do if a run fails midway (resume from shards; no reselection).
10. Pre-specified secondary analyses: adaptive routing (Phase 16) and claim-level links
    (Phase 17), each tuned on development data only and reported as secondary, whatever the result.
    Anything not listed here is labelled exploratory in the paper.

### 15.5 Run order

R2 and R3 (FELM-Science depth 2 and baseline samples, Llama) are already done in Phase 14; if
SE passed its gate, add the full-coverage SE samples (Phase 13.4) to every run below.
R4 (Factcheck-Bench, Llama) →
R5 (FELM-Science, Qwen) → R6 (Factcheck-Bench, Qwen) → FELM-wk → optional R7. Each run: shards
pushed live, run summary committed, nothing scored on a test half until the run is complete.

## Definition of Done

- [ ] `docs/protocol.md` merged before any held-out test score was computed (git history shows it)
- [ ] Loaders and split files for every dataset, with tests
- [ ] Qwen2.5-7B parity checks pass
- [ ] All grid runs complete with shards in the store and summaries committed
- [ ] Seed-variability subset done
- [ ] D56 (protocol lock) and one decision per deviation, if any
- [ ] Tag `phase-15-complete`

## Common pitfalls

- "Just checking" a held-out test number before the protocol merges. That invalidates the table.
- Pooling FELM domains before checking that label semantics match.
- Treating Factcheck-Bench claims and FELM segments as the same unit. Report each at its native
  granularity.
