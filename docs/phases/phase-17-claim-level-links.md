# Phase 17 — Sparse Claim-Level Links (Conditional)

> **Dropped (D57).** The team chose the analysis paper (path A); this phase is not run. Kept for the record.

Part of the [journal plan](journal-plan.md). Needs: Phase 12 gate passed **and** Phase 11 link
precision acceptable (D45). Runs on saved shards (NLI only). Closes the rest of P3. **Skipped if
its preconditions fail** — record the skip as a decision.

## Overview

Today only sentence roots are linked across an answer. Premises and decomposed claims of different
sentences never interact, even when they state the same fact, and only 5 pilot answers end up with
a cycle. Linking selected claim nodes across trees makes graphs denser and loops common, which is
where loopy BP's approximation actually matters — and where it can fail (Phase 11 / D37 shows
error growing with cycles). This phase tests whether that helps, at matched compute.

## Branches and PRs

| Branch | PR contents |
|---|---|
| `phase-17/candidate-pairs` | Candidate retrieval (lexical/entity overlap, embedding similarity), bounded per node; recall audit |
| `phase-17/claim-links` | Claim-level factors, duplicate grouping, inference with exact fallback; results; D59–D60 |

## Step by step

1. **Keep IDs.** Every node keeps answer ID, sentence index, original span, rewrite and claim ID
   (Phase 10 shards already store them).
2. **Candidates.** For each node, nominate at most k = 3 cross-tree partners by lexical/entity
   overlap or embedding similarity. Unrestricted pairing for a 40-node answer is 780 unordered
   pairs (1,560 directional NLI calls) before removing within-tree pairs; the cap keeps cost linear.
3. **Verify** candidates with bidirectional NLI probabilities; build Phase 12 compatibility factors.
4. **Duplicates.** Group near-identical claims (equivalence probability above a development-chosen
   threshold) so one fact repeated five times cannot add five times the evidence.
5. **Auxiliary claims.** Generated premises and corrections are unlabelled; they are auxiliary
   nodes and are never scored as if they had ground truth.
6. **Inference.** Loopy BP; exact (variable elimination) where induced width allows, as a check;
   report non-convergence and approximation error on every graph where exact is feasible.
7. **Audit.** Candidate recall on 50 hand-checked answers (did retrieval miss obvious same-fact
   pairs?), link precision, component sizes, cycle counts.

## Comparison (matched NLI budget)

Root-only links vs sparse claim-level links vs claim-level with duplicate grouping off, all with
the Phase 12 locked factors. Development data decides; held-out test once.

## Definition of Done

- [ ] Candidate retrieval with recall audit
- [ ] Claim-level graphs with duplicate grouping and exact check
- [ ] Cycle statistics and loopy-vs-exact error on real dense graphs
- [ ] D59 (candidate policy), D60 (outcome)
- [ ] Tag `phase-17-complete` (or `phase-17-skipped`)

## Common pitfalls

- Evaluating at claim level against sentence labels. Report at the dataset's native unit.
- Letting repeated restatements dominate a posterior (that is what duplicate grouping prevents).
