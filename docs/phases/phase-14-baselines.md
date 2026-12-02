# Phase 14 — Baselines on Our Own Splits

Part of the [journal plan](journal-plan.md). Needs: Phase 10 merged. GPU. Can start in parallel
with Phases 11–13. Closes P4 and, with Phase 15, P1.

## Overview

The draft compares our numbers with numbers printed in the BTProp paper, computed on a different,
unreleased test set with a more favourable F1 protocol. A reviewer will not accept that. Every
baseline must be run by us, on the same sentences, with the same verifier model, the same split
and the same metric code.

## Baselines

| Baseline | What we run | Notes |
|---|---|---|
| P(True), raw and calibrated | Existing | Already in the pilot |
| BTProp, depth 1 | Existing reimplementation | Pilot |
| BTProp, depth 2 | Our reimplementation at depth 2 (Phase 10) | Matches the paper's depth |
| BTProp, official code | `UCSB-NLP-Chang/BTProp` on our split, if it runs with Llama-3-8B within a reasonable effort (time-box: 2 days) | Confirms our reimplementation; if it cannot run, say why |
| SelfCheckGPT (NLI variant) | 10 sampled responses to the original FELM question from the verifier model; each sentence scored by DeBERTa contradiction probability against each sample | The strongest AUROC baseline in BTProp's own table |
| SelfCheckGPT (prompt variant) | Same samples; the verifier asked "Is the sentence supported by the context?" | Optional if budget allows |
| Semantic entropy, matched | Per sentence: generate questions about the claim, 10 samples per question at T = 1.0, bidirectional-entailment clustering, entropy; following the Nature paper's long-form setup | Name any deviation from their protocol explicitly |
| FactSelfCheck | If code is available and runs on our data | Fact-level sampling baseline |
| Closest graph method | FreeGuard's detection stage if code and a matched setup exist; otherwise discuss only, with the reason | Keep retrieval-based results separate (different evidence access) |

## Branches and PRs

| Branch | PR contents |
|---|---|
| `phase-14/selfcheck` | `src/baselines/selfcheck.py`, sampling via shards, tests with fakes |
| `phase-14/semantic-entropy-baseline` | `src/baselines/semantic_entropy.py` (reuses Phase 13 clustering) |
| `phase-14/btprop-depth2` | Depth-2 run results; official-code attempt log |
| `phase-14/results` | Baseline table on FELM-Science, D53–D55 |

## Step by step

1. **Interfaces.** Each baseline is a function from an `AnswerRecord` (Phase 10 shard) to P(true)
   per sentence, so the evaluation code is shared with our method. Sampling happens in the
   generation run and is stored in shards; scoring is CPU.
2. **Samples are generated once** per (dataset, model) and shared: SelfCheckGPT and semantic
   entropy both read them. Record which baseline used which samples.
3. **Calibration fairness.** Baselines whose score is not a probability are compared on ranking
   metrics (AP, AUROC) directly; for F1 they get the same cross-fitted threshold procedure as us.
   Any calibration fitted for a baseline uses the fit half only, like ours.
4. **Cost.** Log calls, tokens, seconds for every baseline (Phase 10 timing fields). Phase 18
   reports cost next to accuracy.
5. **Sanity checks.** On FELM-Science, our SelfCheckGPT and semantic entropy should land in the
   same region as BTProp's printed values (77.8 and 52.5 AUROC). A large gap is investigated and
   explained before moving on.
6. **F1 protocols.** Report our cross-fitted F1 for everything. Separately, in a clearly labelled
   historical table, report the oracle-threshold F1 (threshold chosen on the test data, as in
   BTProp) so readers can compare with the printed numbers.

## Tests

- SelfCheckGPT scorer on fake samples with hand-set NLI probabilities gives the hand-computed mean.
- Semantic entropy baseline on fake clusters equals Phase 13's unit values.
- Every baseline returns one score per sentence, in sentence order, and never reads labels.

## Definition of Done

- [ ] Depth-2 BTProp on FELM-Science (our split)
- [ ] Official BTProp code run, or a documented reason it was not
- [ ] SelfCheckGPT and matched semantic entropy on FELM-Science, with cost logs
- [ ] FactSelfCheck / FreeGuard: run or documented as not feasible
- [ ] Baseline table with paired intervals vs our locked variant (pilot data)
- [ ] D53 (baseline protocols), D54 (deviations), D55 (official-code outcome)
- [ ] Tag `phase-14-complete`

## Common pitfalls

- Giving our method a tuned threshold and baselines a default one. Same procedure for all.
- Different sentence sets across methods because one baseline failed on some answers. Failures
  are recorded and the comparison uses the intersection, with the count reported.
- Using the BTProp printed numbers in the main table. They go in a separate, labelled context
  table only.
