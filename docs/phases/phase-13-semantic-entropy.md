# Phase 13 — Semantic Uncertainty as a Second Observation

Part of the [journal plan](journal-plan.md). Needs: Phase 10 merged. The pilot (13.1–13.3) is CPU
only on cached samples; full coverage (13.4) is a GPU run folded into Phase 15. Can run in
parallel with Phase 12.

## Overview

P(True) measures what the model says about a claim. Semantic entropy (Farquhar et al., 2024)
measures whether the model's answers to a question about the claim scatter across meanings. They
are expected to catch different errors: entropy catches arbitrary errors (confabulations), the
graph and P(True) can catch some consistent errors. This phase tests whether that holds here, and
whether entropy adds anything beyond P(True) and the graph. It is promoted to a headline only if
the gate passes.

## Branches and PRs

| Branch | PR contents |
|---|---|
| `phase-13/semantic-entropy` | `src/uncertainty/semantic_entropy.py`, clustering, tests, pilot coverage report |
| `phase-13/fusion` | Fusion scorers, graph integration, ablation, error-type analysis, D50–D52 |

## Step by step

### 13.1 Map cached samples (pilot, no GPU)

- Correction generation sampled 5 answers to a generated question, but only on the correction
  path, so samples exist for a **selected subset** of sentences. List that subset from the cache:
  for each sentence, the question, the 5 samples, prompt version and model.
- Report coverage by label (true/false), by split, and by tree position. A missing sample list
  stays missing; it is never imputed.
- Check question fidelity on 30 examples: does the generated question leak the claimed answer?
  Leaky questions are flagged and reported.

### 13.2 Discrete semantic entropy (`src/uncertainty/semantic_entropy.py`)

```python
def cluster_by_bidirectional_entailment(
    question: str, answers: list[str], nli: DirectionalNLI, *, threshold: float = 0.5
) -> list[int]:
    """Cluster id per answer. Two answers join a cluster when each entails the other,
    conditioned on the question (premise = question + answer). Deterministic: answers are
    compared to the first member of each existing cluster, in order."""

def discrete_semantic_entropy(cluster_ids: list[int]) -> float:
    """-sum p_c log p_c with p_c = share of samples in cluster c."""
```

- Call it **discrete semantic entropy**: count-based, 5 samples, a low-resolution estimate.
- Record cluster memberships, sample count, and any contradictory pairwise judgements.
- Sensitivity: entropy with 3, 4, 5 samples (subsets) on the pilot subset.
- Tests: identical answers → 0; five distinct meanings → log 5; known 3/2 split →
  −(0.6 ln 0.6 + 0.4 ln 0.4) = 0.6730; clustering is order-deterministic.

### 13.3 Fusion on the matched subset (fit-half CV)

Same sentences for every row; grouped CV by answer.

| Scorer | Inputs |
|---|---|
| P(True) | calibrated confidence |
| SE | discrete entropy |
| logistic(P(True), SE) | both, regularised |
| graph | Phase 12 locked variant |
| graph + SE emission | entropy as a second observation per root: p(S, H | Z) = p(S | Z)·p(H | Z) |
| graph on logistic(P(True), SE) | the joint scorer's output as the root evidence |
| reuse control | graph + SE with correction children removed (entropy and corrections share the same samples) |

The product form p(S | Z)·p(H | Z) assumes conditional independence; it is an ablation, and the
joint logistic scorer is the alternative that does not assume it.

### 13.4 Full coverage (GPU, inside Phase 15)

If the pilot is promising, generate samples for **every** eligible sentence with a fixed
question-construction policy: one question per claim, 10 samples at temperature 1.0 (the Nature
paper's setting), saved in shards. Price it separately: extra calls, tokens and seconds per
answer.

### 13.5 Error types (needs N4)

- Rubric written before labelling: each false sentence is *sample-stable incorrect* (all samples
  agree, and agree with the wrong claim), *variable* (samples scatter), or *uncertain*.
- Two annotators; kappa reported.
- Report which scorer ranks each type better. These are stratified diagnostics, not causal
  claims about mechanisms.

## Decision gate

D52: on the matched subset, does adding SE improve fit-half CV AP over P(True) alone **and** over
graph-only, with a paired interval excluding 0? Yes → SE joins the locked method and 13.4 runs in
Phase 15. No → SE is reported as a negative ablation and dropped from the method.

## Definition of Done

- [ ] Coverage report of cached samples, by label and split; question-leak check
- [ ] Clustering and entropy implemented and tested (values above)
- [ ] Fusion ablation incl. reuse control, on matched sentences
- [ ] Error-type rubric, two-annotator labels, kappa, per-type results
- [ ] D50 (definition and estimator), D51 (fusion form), D52 (gate) written
- [ ] Tag `phase-13-complete`

## Common pitfalls

- Comparing SE on its subset to other methods on all sentences. Always the same sentences.
- Calling this "semantic entropy as in Farquhar et al." without matching their sampling. That
  matched baseline is Phase 14.
- Claiming that entropy "explains" consistent vs arbitrary errors. The analysis is stratified,
  not causal.
