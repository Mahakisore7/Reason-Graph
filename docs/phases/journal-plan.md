# Journal Plan — From Course Project to Journal Paper (Phases 9–19)

Phases 0–8 built and evaluated a BTProp reproduction with two extensions. This plan takes that
work to a journal submission. It continues the same numbering, the same tools (uv, ruff,
mypy --strict, pytest, pre-commit, CI), the same git workflow ([git-workflow.md](git-workflow.md))
and the same decision log ([03-decisions.md](../project-log/03-decisions.md), continuing at D38).

Each phase has its own doc in this folder. **Do not start a phase until the previous phase's gate
is met.** A failed gate is a result: record it as a decision and follow the branch named in the
gate, never quietly continue.

Written 2 December 2026, against commit `1359a1a`.

---

## 1. Where we stand (verified on 2 December 2026)

| Item | State |
|---|---|
| Code | `main` at `1359a1a`. `uv sync && uv run pytest`: 77 passed on a clean Windows checkout |
| LLM cache | 8,254 files in `llm_cache/` (Llama-3-8B Kaggle run plus earlier Groq runs) |
| Results | `results/` restored; `report_metrics.py` reproduces every number in the draft exactly |
| Headline (test half, 304 sentences, 49 false, 61 answers) | Graph, no-contradiction links, logistic curve: AUROC 0.773, AP 0.475, F1 0.438. Raw: 0.745 / 0.329 / 0.371. BTProp tree (depth 1): 0.741 / 0.403 / 0.439 |
| Cycles | All links: 16 of 61 test answers contain a cycle (32 runs = 16 × 2 calibrations). No-contradiction: 5 answers (10 runs). The draft's "32 answer graphs had real loops" counts runs, not graphs, and must be corrected |
| Significance | Only graph − raw on AUC-PR approaches 95%, and its interval still includes 0 |
| Draft | `Improvements/Reason-Graph — Journal Paper Draft.pdf` (16 pages, 24 Nov 2026) |
| Repo access | `Mahakisore7/Reason-Graph`, public. The account `Yashwanth1617` currently has **read** access only |

### Problems a reviewer will raise (each is closed by a named phase)

| # | Problem | Closed in |
|---|---|---|
| P1 | Does not beat BTProp; the comparison uses a different, unreleased test set | 14, 15, 18 |
| P2 | 49 false sentences; gains are within noise | 15, 18 |
| P3 | Loopy BP is barely exercised (5 cyclic answers) | 11, 17 |
| P4 | Baselines copied from the BTProp paper, not run on our split | 14 |
| P5 | One dataset, one domain, one model, depth 1 | 15 |
| P6 | Hand-set transition numbers; contradiction links dropped instead of weighted | 12 |
| P7 | Novelty overstated: FreeGuard (2026) and semantic-graph uncertainty (arXiv 2501.02020) propagate across claims | 9 (wording), 19 (related work) |
| P8 | Surrogate is weak as a model (MAE 0.247 vs 0.258 for the mean) | 16 (reframed as an efficiency finding) |
| P9 | NLI probabilities, sampled answers, token counts and timings were never saved | 10 |
| P10 | BTProp prompts copied from a repository with no licence file | 9 (ask), 19 (resolve) |
| P11 | Stand-alone rewrites never audited for label changes | 11 |
| P12 | Supervision not disclosed: emissions are fitted on human labels | 9, 19 |

---

## 2. The research claim we are testing

**Primary question.** For an answer whose claims are noisy and partly redundant, can
reliability-weighted, order-invariant logical factors between claims improve factuality ranking
over (a) a depth-matched BTProp tree and (b) an independent scorer given the same observations?
Under which measured link-error and redundancy conditions does propagation hurt?

**Secondary question.** Does a semantic-uncertainty observation add information beyond P(True)
and the graph, and on which error types?

**Efficiency question (separate).** How many verifier calls can be skipped, chosen by the graph,
at a stated non-inferiority margin, measured end to end?

Working title if the results support it: *When Cross-Claim Belief Propagation Helps Closed-Book
Factuality Detection*. The final title and framing are chosen in Phase 19 from the frozen results,
not before.

---

## 3. Phase map

| Phase | Doc | Branch(es) | Needs GPU | Output |
|---|---|---|---|---|
| 9 | [Pilot freeze & reproducibility](phase-9-pilot-freeze.md) | `phase-9/journal-plan`, `phase-9/manifest`, `phase-9/paired-bootstrap`, `phase-9/docs-corrections` | Optional (replay check) | Frozen pilot, paired CIs, corrected docs |
| 10 | [Artifact pipeline v2](phase-10-artifact-pipeline.md) | `phase-10/nli-probabilities`, `phase-10/sample-capture`, `phase-10/shards`, `phase-10/depth-2`, `phase-10/kaggle-v2` | Yes (one timing run) | Resumable, sharded, complete generation |
| 11 | [Graph diagnostics](phase-11-graph-diagnostics.md) | `phase-11/exact-inference`, `phase-11/controls`, `phase-11/audit` | Replay NLI only | Which controls explain the pilot gain |
| 12 | [Reliability-aware factors](phase-12-soft-factors.md) | `phase-12/compatibility-factors`, `phase-12/soft-links`, `phase-12/fit-strengths` | No | Order-invariant soft factors, fitted strengths |
| 13 | [Semantic uncertainty signal](phase-13-semantic-entropy.md) | `phase-13/semantic-entropy`, `phase-13/fusion` | Pilot no; full yes | Entropy signal, fusion ablation |
| 14 | [Baselines on our splits](phase-14-baselines.md) | `phase-14/selfcheck`, `phase-14/semantic-entropy-baseline`, `phase-14/btprop-depth2` | Yes | Like-for-like baselines |
| 15 | [Protocol lock & generalisation runs](phase-15-generalisation-runs.md) | `phase-15/protocol`, `phase-15/factcheck-bench`, `phase-15/second-verifier` | Yes (most of the budget) | Locked protocol; 2+ datasets × 2 models |
| 16 | [Adaptive computation](phase-16-adaptive-compute.md) | `phase-16/live-routing` | Yes | Efficiency claim, or its omission |
| 17 | [Sparse claim-level links (conditional)](phase-17-claim-level-links.md) | `phase-17/claim-links` | Replay NLI | Denser graphs, if Phase 11/12 justify it |
| 18 | [Final evaluation](phase-18-final-evaluation.md) | `phase-18/final-tables`, `phase-18/figures`, `phase-18/freeze` | No | Frozen results, all tables and figures |
| 19 | [Manuscript & submission](phase-19-manuscript-submission.md) | `phase-19/paper` | No | Submitted paper, released artifacts |

Phases 12 and 13 can run in parallel. Phase 14 can start as soon as Phase 10 is merged, in
parallel with 11–13, because its GPU runs do not depend on our method. Phases 16 and 17 are
optional and are dropped if their gates fail.

```mermaid
flowchart LR
    P9["9 Freeze"] --> P10["10 Artifacts v2"]
    P9 --> P11["11 Diagnostics"]
    P10 --> P11
    P11 --> P12["12 Soft factors"]
    P10 --> P13["13 Entropy"]
    P10 --> P14["14 Baselines"]
    P12 --> P15["15 Lock + runs"]
    P13 --> P15
    P14 --> P15
    P15 --> P16["16 Adaptive (opt.)"]
    P15 --> P17["17 Claim links (opt.)"]
    P15 --> P18["18 Final eval"]
    P16 --> P18
    P17 --> P18
    P18 --> P19["19 Paper"]
```

---

## 4. Decision gates

| After | Gate | If it fails |
|---|---|---|
| 9 | A second person regenerates every pilot table from the artifact bundle with one documented command | Fix reproducibility before any new work |
| 10 | A 5-answer Kaggle run produces complete shards (samples, NLI probabilities, tokens, timings) and resumes correctly after a forced kill; measured throughput gives a GPU-hour estimate for Phase 15 | Shrink the Phase 15 grid to what the measured budget allows |
| 11 | We know which controls explain the pilot gain (real links vs shuffled vs unary-only), and the exact-vs-loopy error on real graphs | If the gain is explained by shuffled or unary-only links, the hypothesis changes to an analysis paper (see §7) before scaling |
| 12 | Soft factors or fitted strengths give a reproducible improvement over hard links on the **fit half** (grouped cross-validation), or a repeatable, explained failure | Keep hard links; the paper becomes the failure analysis |
| 13 | Entropy adds value over P(True) alone and over graph-only on the matched subset (fit-half CV) | Report entropy as a negative ablation; do not make it a headline |
| 14 | Every baseline reproduces a sane number on our FELM-Science split | Debug before the full grid |
| 15 | Protocol document merged **before** the first final-run result is opened | No exceptions: an unlocked protocol invalidates the main table |
| 16 | Measured end-to-end saving at a stated non-inferiority margin | Drop the efficiency claim from the paper |
| 18 | Every headline claim maps to a frozen file and a script | Do not write the claim |

---

## 5. Working rules (same as Phases 0–8, made explicit)

**Branches and PRs.** One branch per unit of work, named `phase-N/<topic>`. Branch from up-to-date
`main`. Merge only by pull request, with CI green. PR description links the phase doc and lists
which checklist items it closes. One reviewer from the team approves before merge.

**Commits.** Conventional Commits (`feat`, `fix`, `test`, `docs`, `refactor`, `chore`), with the
*why* in the body. Small commits; never mix a refactor with a behaviour change.

**Before every PR.** `uv run ruff check .`, `uv run ruff format --check .`, `uv run mypy`,
`uv run pytest` all clean. New `src/inference` code has at least one hand-computed or
brute-force expected value in its tests.

**Tags.** `phase-N-complete` on the merge commit that closes each phase's Definition of Done.

**Decisions.** Every non-obvious choice gets a numbered entry in `03-decisions.md` (D38 onward):
what, why, what it costs. Every gate outcome is a decision entry, pass or fail.

**Results.** Regenerable outputs stay out of git. Numbers that back a claim are frozen into
`results/frozen/` with a manifest (Phase 9, Phase 18) and committed deliberately.

**Leakage.** Every choice (calibration, link rule, strengths, thresholds, fusion weights,
exclusions) is made on development data only. The test split of each dataset is opened once per
locked configuration. Any second look is disclosed in the paper, as D28 already does.

**Honesty.** Every variant run is reported. Single-run numbers are labelled as such.

**Docs.** Each phase updates `docs/project-log/02-what-we-built.md` and `05-results.md` in the
same PR that adds the code or result, not later.

---

## 6. What we need from the team

| # | Item | Needed by | Why |
|---|---|---|---|
| N1 | Write access for `Yashwanth1617` on `Mahakisore7/Reason-Graph` (Settings → Collaborators), or agreement to work from a fork with PRs to upstream | Phase 9 | Branches and PRs cannot be pushed with read access |
| N2 | A private Hugging Face dataset (or Kaggle dataset) for artifacts, and an `HF_TOKEN` Kaggle secret with write scope | Phase 9 | Cache and shards must live somewhere that survives laptops and Kaggle sessions |
| N3 | Kaggle GPU quota: about 30 h/week is assumed; Phase 10 measures the real need | Phase 10 | All new generation |
| N4 | Two annotators, about 6–8 hours each | Phase 11, 13 | Edge audit, rewrite audit, error-type labels; two people are needed to report agreement |
| N5 | An email to the BTProp authors asking permission to reuse their prompts (template in Phase 9) | Phase 9 (send early) | Their repository has no licence file |
| N6 | Mentor sign-off on the target venue and authorship order | Phase 15 | Venue affects page limits and the shape of the main table |
| N7 | The submission deadline, if any | Now | Decides whether Phases 16–17 fit |

---

## 7. Fallback paths

| Outcome | Paper |
|---|---|
| Soft factors and/or entropy win significantly across 2 datasets × 2 models | Method paper. Expert Systems with Applications, Neural Computing & Applications, or Information Fusion if fusion is the main result |
| Graph gain holds only under specific link conditions, explained by Phase 11–12 diagnostics | Analysis paper: when propagation helps and when it amplifies errors. Knowledge-Based Systems, IEEE Access |
| No method gain, but a reproducible reproduction with audited rewrites and controls | Reproducibility paper. ML Reproducibility Challenge or a reproducibility track |

The decision is made in Phase 19 from frozen results.

---

## 8. Compute budget (estimate; Phase 10 replaces it with measurements)

| Run | Model | Dataset | Purpose |
|---|---|---|---|
| R1 | Llama-3-8B | FELM-Science, depth 1, 5 answers | Phase 10 timing and resume test |
| R2 | Llama-3-8B | FELM-Science, depth 2, all | Depth-matched BTProp; new artifacts |
| R3 | Llama-3-8B | FELM-Science | SelfCheckGPT and semantic-entropy baselines |
| R4 | Llama-3-8B | Factcheck-Bench | External dataset, method + baselines |
| R5 | Qwen2.5-7B-Instruct | FELM-Science | Second verifier |
| R6 | Qwen2.5-7B-Instruct | Factcheck-Bench | Second verifier, external dataset |
| R7 (optional) | Llama-3-8B | FELM other domains or WikiBio-GPT3 | Third domain or sensitivity check |
| R8 (optional) | Llama-3-8B | FELM-Science | Live adaptive routing (Phase 16) |

Minimum viable grid if quota runs short: R2, R3, R4, R5.

**Path A grid (D57, replaces R3–R8; locked in `docs/protocol.md`).** All depth 1, held-out sets
scored whole, estimates from D41:

| Run | Model | Dataset | Purpose | GPU-hours |
|---|---|---|---|---|
| H0 | Llama-3-8B | FELM-wk | Stand-alone rewrites (shared by both verifiers) | ≈ 0.5 |
| H1 | Llama-3-8B | FELM-wk, all | Held-out, method | ≈ 4 |
| H2 | Llama-3-8B | Factcheck-Bench, all | Held-out, method | ≈ 2 |
| H3 | Qwen2.5-7B | FELM-Science, all | Second verifier: calibration (fit half) + development | ≈ 5 |
| H4 | Qwen2.5-7B | FELM-wk, all | Held-out, second verifier | ≈ 4 |
| H5 | Qwen2.5-7B | Factcheck-Bench, all | Held-out, second verifier | ≈ 2 |
| B1 | Llama-3-8B | all three datasets | SelfCheckGPT + semantic-entropy samples | ≈ 9 |
| B2 | Qwen2.5-7B | all three datasets | SelfCheckGPT samples only | ≈ 3.5 |
| S6 | Llama-3-8B | 20 FELM-wk answers × 2 | Seed variability | ≈ 1 |


---

## 9. Master checklist

Each item lives in its phase doc; this is the roll-up. Tick here only when the phase PR merges.

- [ ] Phase 9 — pilot frozen, paired CIs, docs and draft corrected, licence email sent
- [ ] Phase 10 — NLI probabilities, samples, tokens, timings persisted; sharded, resumable; depth 2
- [ ] Phase 11 — exact inference, controls, edge and rewrite audit
- [ ] Phase 12 — order-invariant soft factors; fitted strengths; contradiction links re-evaluated
- [ ] Phase 13 — semantic entropy per node; fusion ablation; error-type analysis
- [ ] Phase 14 — SelfCheckGPT, semantic entropy, P(True), depth-2 BTProp on our splits
- [ ] Phase 15 — protocol locked; Factcheck-Bench; Qwen2.5-7B; depth 2 everywhere
- [ ] Phase 16 — adaptive routing measured, or claim dropped (recorded)
- [ ] Phase 17 — claim-level links run, or skipped with reason (recorded)
- [ ] Phase 18 — final tables, figures, statistics, frozen results
- [ ] Phase 19 — manuscript rewritten, artifacts released, submitted
