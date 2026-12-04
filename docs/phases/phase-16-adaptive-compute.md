# Phase 16 — Adaptive Computation (Optional Efficiency Claim)

> **Dropped (D57).** The team chose the analysis paper (path A); this phase is not run. Kept for the record.

Part of the [journal plan](journal-plan.md). Needs: Phase 15 locked method. GPU (run R8).
Closes P8. **Dropped from the paper if its gate fails.**

## Overview

The pilot surrogate result was retrospective: we replaced already-computed child confidences with
surrogate guesses and AUROC did not drop. Its error (MAE 0.247) is barely better than predicting
the mean (0.258), so the honest reading is that depth-1 child confidences carry little extra
information, not that the surrogate is a good model. A journal efficiency claim needs a live
system that actually skips calls, compared with simple routing baselines under the same budget,
measured end to end on the same hardware.

## Branches and PRs

| Branch | PR contents |
|---|---|
| `phase-16/live-routing` | Confidence acquisition split from tree construction; routing policies; tests |
| `phase-16/results` | Budget curves, wall-clock table, D57–D58 |

## Step by step

1. **Split acquisition from construction.** In `src/tree/builder.py`, the point where a node's
   confidence is requested becomes a call to an `Acquirer` that may return a teacher (LLM) score or
   a surrogate estimate, and logs which.
2. **Surrogate with uncertainty.** Fit the surrogate on development answers; fit a residual model
   (out-of-fold absolute error vs features such as node depth, strategy, length) to estimate where
   the surrogate is unreliable. Consider a stronger surrogate (sentence embeddings + ridge) only if
   it measurably beats hashing on development data; record the comparison.
3. **Policies, each at budgets of 25 / 50 / 75 / 100% teacher calls:**
   - teacher everywhere (upper cost bound)
   - random acquisition
   - always score roots, surrogate for children
   - surrogate-uncertainty (call the teacher where predicted error is largest)
   - graph-aware: estimate how much a node's teacher score could change root posteriors, using
     plausible teacher scores drawn from out-of-fold residuals; call the teacher where the expected
     change is largest
   A full value-of-information policy needs an explicit loss and action costs; describe the
   graph-aware policy as an approximation unless that is done and validated.
4. **Early stopping of expansion:** skip expanding a subtree when the root posterior's maximum
   possible change is below a threshold set on development data.
5. **Measure:** realised LLM forwards, generated tokens, NLI calls, wall time (cold and warm
   cache), peak memory, and AP / risk–coverage. Same hardware for every policy.

## Decision gate

D58: the efficiency claim is made only if a policy reaches a stated saving (e.g. ≥ 40% of verifier
calls) while staying within a non-inferiority margin of 0.02 AP of teacher-everywhere, with the
interval for the difference above −0.02. Otherwise the paper reports the retrospective result as a
limitation and makes no efficiency claim.

## Definition of Done

- [ ] Live acquisition with logged teacher/surrogate decisions; tests with fakes
- [ ] All five policies at four budgets on FELM-Science (and one held-out dataset if budget allows)
- [ ] End-to-end cost table
- [ ] D57 (policies), D58 (gate) written
- [ ] Tag `phase-16-complete` (or `phase-16-skipped` with D58 explaining why)

## Common pitfalls

- Counting only confidence calls. Premise and correction generation also cost LLM calls.
- Comparing a cached-warm run with a cold run.
- Training the surrogate on test answers. Development answers only.
