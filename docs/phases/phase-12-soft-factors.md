# Phase 12 — Reliability-Aware, Order-Invariant Link Factors

Part of the [journal plan](journal-plan.md). Needs: Phase 11 merged and its gate recorded (D44).
CPU only (pilot shards). Closes P6. This is the main candidate **method contribution**.

## Overview

Today a cross link is a hard NLI label turned into a parent-conditioned table, softened to
[0.05, 0.95]. Three problems:

1. **Hard labels.** A 0.51 contradiction counts as much as a 0.99 one. We fixed that by deleting
   all contradictions, which also deletes the real ones.
2. **Order dependence.** A conditional table P(child | parent) depends on which sentence is
   called the parent. Swapping them changes the answer.
3. **Unary bias.** A conditional table shifts an uninformative endpoint on its own (0.5 → 0.275
   for entailment), which is not what "A entails B" means.

The fix is to model each link as a **compatibility potential** that only penalises assignments
the relation forbids, mixed by a calibrated probability over relations, with a few strengths
learned on development data.

## Branches and PRs

| Branch | PR contents |
|---|---|
| `phase-12/compatibility-factors` | `src/inference/link_factors.py`, tests (order invariance, neutral identity, exact values) |
| `phase-12/soft-links` | Relation distribution from NLI probabilities, calibration on audited pairs, `pipeline.py` wiring |
| `phase-12/fit-strengths` | `scripts/fit_link_strengths.py`, grouped CV, comparison table, D47–D49 |

## Step by step

### 12.1 Compatibility potentials (`src/inference/link_factors.py`)

For sentences i, j with truth values z_i, z_j ∈ {F, T}:

| Relation | Penalised assignment(s) | ψ(z_i, z_j) |
|---|---|---|
| neutral | none | 1 everywhere |
| i ⇒ j | (T, F) | exp(−λ_ent) there, 1 elsewhere |
| j ⇒ i | (F, T) | exp(−λ_ent) there, 1 elsewhere |
| equivalence | (T, F) and (F, T) | exp(−λ_eq) there, 1 elsewhere |
| contradiction | (T, T) | exp(−λ_con) there, 1 elsewhere |

Mixed factor: ψ(z_i, z_j) = Σ_r q_r · ψ_r(z_i, z_j), with q the relation distribution for the pair.

```python
class Relation(Enum): NEUTRAL, I_ENTAILS_J, J_ENTAILS_I, EQUIVALENCE, CONTRADICTION

@dataclass(frozen=True)
class LinkStrengths:
    entail: float; equivalence: float; contradiction: float   # all >= 0

def compatibility_factor(i: str, j: str, q: Mapping[Relation, float],
                         strengths: LinkStrengths) -> Factor: ...
```

Contradiction says both cannot be true; it never says either is true. Within-tree BTProp
transitions are **unchanged** — only cross-sentence links use this.

Tests (hand-computed where stated):
- Neutral-only factor leaves every marginal unchanged (identity).
- Swapping i and j while swapping I_ENTAILS_J ↔ J_ENTAILS_I transposes the table; all marginals
  identical.
- Two uninformative nodes (0.5 / 0.5) with a pure i ⇒ j link: weights (F,F) = (F,T) = (T,T) = 1,
  (T,F) = e^{−λ}, so P(i=T) = (1 + e^{−λ}) / (3 + e^{−λ}) and P(j=T) = 2 / (3 + e^{−λ}). At λ = 3
  that is 0.3442 and 0.6558. Checked against `exact_marginals`. Note the potential still shifts
  unaries; that is expected and is why 12.4 keeps a `unary_only` control.
- λ = 0 for every relation equals no link.

### 12.2 Relation distribution from NLI probabilities

Inputs: forward f = (e_f, n_f, c_f) for (i, j) and backward b = (e_b, n_b, c_b) for (j, i).

Documented mapping (D47), before calibration:
- contradiction mass c = 1 − (1 − c_f)(1 − c_b)
- remaining mass (1 − c) split over equivalence ∝ e_f·e_b, i ⇒ j ∝ e_f·(1 − e_b),
  j ⇒ i ∝ (1 − e_f)·e_b, neutral ∝ (1 − e_f)(1 − e_b)

Calibration: fit a temperature (and optionally per-class bias) on audited pairs **from the pilot
fit half only** (Phase 11 audit), minimising log loss against the human relation. Report
per-relation precision and reliability diagrams before and after. Until validated, raw softmax is
described as a heuristic confidence.

### 12.3 Fit strengths (`scripts/fit_link_strengths.py`)

- Every FELM sentence has a human label, so on development answers the roots are fully observed.
  Objective: exact conditional log-likelihood of the root labels given all observations, computed
  by enumeration on root-collapsed answer graphs (Phase 11).
- 3 parameters (λ_ent, λ_eq, λ_con) ≥ 0, L2 penalty toward 0 (weak propagation) with weight
  chosen by grouped 5-fold CV over answers in the fit half.
- Optional fourth parameter: the correction-node evidence (fixed 0.8 / 0.2 today), only if CV
  supports it.
- Report learned values with bootstrap intervals over fit answers. Their size is a result: a small
  λ_con quantifies how much NLI contradictions can be trusted.
- General EM over loopy graphs is **out of scope** (D48): little benefit for 3 parameters, and
  approximate E-steps complicate it.

### 12.4 Comparison (fit-half CV first; pilot test half once, as diagnostic)

| Variant | Links | Factor | Strengths |
|---|---|---|---|
| trees | none | — | — |
| hard-all | all | current tables | hand-set |
| hard-no-contradiction | no contradiction | current tables | hand-set |
| oi-hard | all, argmax relation | compatibility | hand-set (λ = 3) |
| oi-soft | all, calibrated q | compatibility | hand-set (λ = 3) |
| oi-soft-fitted | all, calibrated q | compatibility | fitted |
| oi-soft-fitted, unary_only | as above, coupling removed | — | — |
| independent fusion | none; logistic regression on root confidence + link-derived features | — | fitted |

The last row is the "equally informed independent scorer": if a flat classifier with the same
inputs matches the graph, the graph adds nothing. It must be in the table.

## Decision gate

D49: does `oi-soft-fitted` beat `hard-no-contradiction` and `independent fusion` on fit-half CV
AP with a paired interval excluding 0, and do contradiction links now help or at least not hurt?
If yes, it is the locked method for Phase 15. If not, lock the best simple variant and record the
failure analysis.

## Definition of Done

- [ ] Compatibility factors with all four tests above
- [ ] Relation distribution mapping and calibration; reliability before/after reported
- [ ] Strengths fitted with grouped CV; values and intervals reported
- [ ] Full comparison table incl. independent-fusion and unary-only controls
- [ ] D47–D49 written; `02-what-we-built.md`, `05-results.md` updated
- [ ] Tag `phase-12-complete`

## Common pitfalls

- Using audited pairs from the test half to calibrate NLI. Fit half only.
- Tuning λ until the test half looks good. The test half is opened once, after the choice.
- Forgetting that a mixture of potentials still shifts unaries once marginalised; that is why the
  `unary_only` control stays in the table.
