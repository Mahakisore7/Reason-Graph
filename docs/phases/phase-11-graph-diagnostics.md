# Phase 11 — Graph Diagnostics: What Explains the Pilot Gain?

Part of the [journal plan](journal-plan.md). Needs: Phase 9 merged; Phase 10's NLI-probability
change (10.1) merged, to replay pilot NLI with probabilities. Runs on CPU or one short Kaggle NLI
session. Closes P3 (partly) and P11. Uses **pilot data only; the fit half decides, the pilot test
half is reported as diagnostics**.

## Overview

The pilot graph beats the tree by +0.029 AUROC / +0.063 AP, within noise. Before building a new
method on it we must know *why* it moves scores. Three explanations compete:

1. **Real propagation** — linked sentences share evidence usefully.
2. **Edge-induced unary bias** — a single pairwise factor shifts a node even when the other node
   is uninformative. With the current conditional tables, an entailment link with
   P(child T | parent T) = 0.5 and P(child T | parent F) = 0.05 (after softening) pulls an
   uninformative child to 0.275 on its own. The shift then depends on which sentence was called
   "child" — the later one, by naming convention in `label_cross_links`.
3. **Chance** — any extra edges would do the same.

Controls separate these. If (2) or (3) explains the gain, the paper's hypothesis changes before we
spend GPU time scaling it.

## Branches and PRs

| Branch | PR contents |
|---|---|
| `phase-11/exact-inference` | `src/inference/exact.py`, tests, exact-vs-loopy report on real graphs |
| `phase-11/controls` | `scripts/graph_controls.py`, control variants, results |
| `phase-11/audit` | Annotation guidelines, sampling script, annotated CSVs, agreement script, D44–D46 |

## Step by step

### 11.1 Replay pilot NLI with probabilities

Rebuild the pilot trees offline from `llm_cache/` and rerun DeBERTa with the Phase 10 NLI
interface on every tree edge and every within-answer root pair. Save as a pilot shard set.
Check: argmax labels equal the pilot's labels on every pair (any mismatch is recorded).

### 11.2 Exact inference (`src/inference/exact.py`)

```python
def exact_marginals(graph: FactorGraph, *, max_variables: int = 22) -> dict[str, float]:
    """P(var = True) by enumerating all assignments. Raises if the graph is too large."""

def collapse_tree_to_unary(tree: HiddenMarkovTree) -> tuple[float, float]:
    """Root likelihoods (p(evidence | root F), p(evidence | root T)) from the exact upward pass,
    so an answer graph becomes a small graph over sentence roots only."""
```

- Root-only collapse is exact for root-only links: each tree hangs off its root alone.
- Tests: equals `hmt.posterior_root_true` on a single tree; equals brute force on the 4-node
  cyclic graph already in `tests/test_loopy.py`; collapsed graph equals the full graph's root
  marginals on a tree-linked example.
- Report on every real pilot answer with a cycle (16 under all links, 5 under no-contradiction):
  max and mean |loopy − exact|, and whether any sentence's rank changes.

### 11.3 Controls (`scripts/graph_controls.py`)

All on the same trees and calibration; fit half for choices, test half reported.

| Variant | What it tests |
|---|---|
| `none` | Trees only (BTProp) |
| `real` | Current links (all; no-contradiction) |
| `shuffled` | Same number of links per answer and same label mix, endpoints rewired at random within the answer; 50 seeds | Is it the specific links or any links? |
| `unary_only` | Each pairwise factor replaced by its two marginal unary effects (other endpoint summed out under a uniform prior); no joint coupling | Edge-induced bias vs propagation |
| `reversed` | Parent/child swapped on every directional link | Order dependence of the current tables |
| `forest` | Remove the fewest links to make every answer acyclic | Contribution of cycles |
| `exact` | Root-collapsed exact inference | Loopy approximation error in the pipeline |

Stress tests (synthetic, on real answers):

- **Duplicate injection**: add k = 1, 2, 4 paraphrased copies of a sentence linked by
  equivalence; measure posterior drift of the original. Measures double-counting.
- **Link noise**: flip p = 10, 20, 40% of link labels; plot AP against p.

Report per variant: AP, AUROC, F1 (cross-fitted), mean |Δ posterior| vs trees, and paired
intervals against `none` (Phase 9 bootstrap).

### 11.4 Human audit (needs N4)

Guidelines in `docs/annotation-guidelines.md` (written in this PR, before anyone labels).

| Audit | Sample | Labels |
|---|---|---|
| Cross links | All 168 within-answer links from the all-links run, plus 60 random NLI-neutral pairs | True relation: equivalence / entails → / entails ← / contradiction / compatible-different / unrelated |
| Rewrites | 60 accepted and 40 rejected rewrites, stratified by label | Label preserved? content added? content omitted? |
| Helps/hurts | 10 sentences where the graph moved the score most in the right direction, 10 in the wrong direction | Free-text cause |

- Two annotators label independently; report Cohen's kappa; disagreements resolved by discussion
  and the resolved label stored separately.
- Output: NLI precision per relation (this is the evidence for "NLI over-calls contradiction"),
  rewrite label-change rate, and a calibration set of labelled pairs for Phase 12.
- Annotated CSVs are committed under `results/annotation/` (they are our data, small, and the
  paper depends on them). FELM text is CC BY-NC-SA 4.0; keep attribution in the folder README.

## Decision gate

Write D44 with the outcome:

- `real` beats `shuffled` and `unary_only` on the fit half → propagation is real; Phase 12 proceeds
  as a method paper.
- `unary_only` ≈ `real` → the gain is edge-induced bias; Phase 12's order-invariant factors are
  then the fix, and the paper becomes "why naive cross-claim factors mislead".
- `shuffled` ≈ `real` → no evidence links matter; switch to the analysis fallback (plan §7).

## Definition of Done

- [ ] Pilot NLI replayed with probabilities; labels match or mismatches recorded
- [ ] Exact inference implemented and tested; exact-vs-loopy reported on every real cyclic answer
- [ ] All control variants and stress tests run, with intervals
- [ ] Guidelines written; audits done by two annotators; kappa reported
- [ ] D44 (gate outcome), D45 (NLI precision), D46 (rewrite audit) written
- [ ] `05-results.md` section added
- [ ] Tag `phase-11-complete`

## Common pitfalls

- Picking the control that "looks best" on the test half. Controls are defined here, in advance.
- Annotators seeing the model's label before deciding. Hide NLI labels and scores in the sheet.
- Reading 5 cyclic answers as evidence about loopy BP. Phase 17 is where loops become common.
