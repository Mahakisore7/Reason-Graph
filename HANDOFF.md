# Handoff — Reason-Graph

Last updated: 2026-12-09. **Confirmatory results are in (D60):** the graph gain does not replicate on held-out data.
Open tasks are in [TODO.md](TODO.md). This file explains where the project is and how to carry on.

## 1. In one paragraph

Reason-Graph reproduces BTProp (Hou et al., 2025), a hallucination detector that builds a belief
tree per sentence, and extends it by joining the sentences of an answer into one graph with NLI
links. On our development data the graph looked better than the trees, but controls showed the
gain does not come from the NLI links. The team chose to write an **analysis paper** (path A,
D57): does answer-level belief propagation help, and is any gain due to the links? The evaluation
rules are locked in [docs/protocol.md](docs/protocol.md). Held-out GPU runs are in progress on
Kaggle. **No held-out score has been computed, and none may be until every run is finished.**

## 2. Where things stand

| Phase | Content | Status |
|---|---|---|
| 0–8 | Reproduction, graph, surrogate scorer, first evaluation, first draft | Done |
| 9 | Pilot frozen, draft numbers corrected, journal plan | Done |
| 10 | "Generate once, score many": shards, replay, Kaggle v2 | Done |
| 11 | Graph controls (shuffled links, reversed, unary-only, exact inference) | Done; human audit open |
| 12 | Order-invariant link factors, fitted strengths | Done; gate not passed (D49) |
| 13 | Semantic entropy | Done; gate not passed (D52) |
| 14 | Baselines (SelfCheckGPT-NLI, semantic entropy) | Code done; GPU samples pending |
| 15 | Protocol locked, split files, held-out tooling | Done; **GPU runs in progress** |
| 16, 17 | Adaptive compute, claim-level links | Dropped (D57) |
| 18 | Final scoring, tables, figures | Confirmatory results done (D60); secondary analyses and figures next |
| 19 | Manuscript and submission | Not started |

## 3. Results so far (FELM-Science, development data only)

AP = average precision for the false class, test half (304 sentences, 49 false). Full tables:
[docs/project-log/05-results.md](docs/project-log/05-results.md) §3h (depth 1) and §3i (depth 2).

| Variant | Depth 1 (pilot) | Depth 2 (R2) |
|---|---|---|
| Raw Llama P(True) | 0.329 | 0.329 |
| BTProp trees | 0.403 | 0.384 |
| Graph, no-contradiction rule | 0.475 | 0.413 |
| Same links shuffled (50 seeds) | 0.476 ± 0.012 | 0.424 ± 0.008 |
| Order-invariant graph, fitted strengths | 0.386 | 0.376 |
| Answer-level pooling (no graph) | 0.415 | 0.412 |

- Graph − trees: +0.072 (95% −0.044 to +0.196) at depth 1; +0.030 (−0.047 to +0.117) at depth 2.
- Fitted contradiction strength is 0 in both fits.
- Reversing all links lowers AP (interval excludes 0).
- Loopy BP is accurate (largest error vs exact 0.058); duplicating a sentence moves its score a
  lot (up to 0.90 at depth 2).

These are development diagnostics. The paper's claims come from the held-out runs.

## 4. The locked protocol, briefly

- **Held-out data:** FELM world knowledge (177 answers) and Factcheck-Bench (90 answers), after
  removing 1 and 2 answers whose question also appears in FELM-Science. Split files with answer
  IDs: `results/protocol/splits/`.
- **Verifiers:** Llama-3-8B-Instruct and Qwen2.5-7B-Instruct. Four cells = 2 datasets × 2 verifiers.
- **Settings:** depth 1, at most 30 nodes, curve calibration fitted on the FELM-Science fit half
  and transferred unchanged.
- **Four confirmatory comparisons**, each the mean AP difference over the four cells:
  Graph − Trees, Graph − Shuffled graph, Graph − Answer pooling, Trees − SelfCheckGPT-NLI.
  Pooled paired cluster bootstrap (`src/eval/bootstrap.py`), 2,000 resamples, Holm correction.
- **Power:** the pooled test can detect an AP difference of about 0.09. A comparison that does
  not hold is reported as inconclusive, never as "no difference".
- Any change to the protocol is a deviation: new decision entry, reported in the paper.

## 5. GPU runs (Kaggle, `notebooks/kaggle_heldout.ipynb`)

How to run: [docs/project-log/07-running-on-kaggle.md](docs/project-log/07-running-on-kaggle.md),
held-out section. One Kaggle session per stage; set `STAGE`, then Save & Run All (Commit).
A stopped session resumes from the shards already uploaded to the Hugging Face dataset.

| Order | `STAGE` | Runs | About | Status |
|---|---|---|---|---|
| 1 | `"llama"` | FELM-wk rewrites; `h1-felm-wk-llama-d1`; `h2-factcheck-bench-llama-d1`; `s6-felm-wk-llama-d1-seed1/2` | 8 h | **Done** 2026-12-07: all answers, 0 failures (`results/frozen/heldout/README.md`) |
| 2 | `"llama-baselines"` | `b1-<dataset>-llama` × 3 | 9 h | **Done** 2026-12-08: all answers, sentences identical to the main runs, 0 failures |
| 3 | `"qwen"` | Parity check; `h3-felm-science-qwen-d1`; `h4-felm-wk-qwen-d1`; `h5-factcheck-bench-qwen-d1` | 11 h | **Done** 2026-12-08 (about 4 h): parity passed, 0 failures; HF copies of `h3`/`h4` are inconsistent, use the local copy (D58) |
| 4 | `"qwen-baselines"` | `b2-<dataset>-qwen` × 3 | 3.5 h | **Done** 2026-12-09 (two sessions, quota cut); 0 failures; index rebuilt for the FELM-Science run (D59) |

Stage 1 must finish before the others. Each stage writes `heldout_<STAGE>.zip` in the Kaggle
Output tab; unzip into `results/shards/` (gitignored).

Stages 1-3 ran on Kaggle (about 7.2, 7.0 and 4.0 GPU-hours). **Run one session at a time:**
two sessions writing the same run corrupt the Hugging Face copy (D58).

## 6. When a stage's zip arrives

1. Unzip so each run sits at `results/shards/<run-id>/`.
2. `python scripts/run_summary.py results/shards/<run-id>` for tree runs; commit `summary.json`
   copies under `results/frozen/heldout/<run-id>/` with failures and counts.
3. Stage 1 also returns `results/felm_wk_standalone_meta-llama-3-8b-instruct.json` (commit it
   under `results/frozen/heldout/`); stage 3 returns the Qwen parity report (commit it).
4. After stage 3, fit Qwen's calibration:
   ```bash
   python scripts/split_run.py results/shards/h3-felm-science-qwen-d1
   python scripts/fit_calibration_from_shards.py \
       --run results/shards/h3-felm-science-qwen-d1-fit --name qwen2.5-7b-instruct-standalone
   ```
5. **Do not** run `replay_from_shards.py`, `graph_controls.py`, `compare_link_factors.py` or
   `score_baselines.py` on any `h1`, `h2`, `h4`, `h5`, `b*-felm-wk-*` or `b*-factcheck-bench-*`
   run until all four stages are complete (protocol §10).

## 7. How to work in this repo

- Environment: `uv sync`; on Windows, if `uv` locks, use `.venv/Scripts/python.exe` with
  `PYTHONPATH=.`.
- Checks before every PR: `ruff check .`, `ruff format --check src scripts tests`,
  `mypy --strict src`, `pytest`. CI job name: `test`.
- Git: branch per piece of work (`phase-N/topic`), Conventional Commits, PR, merge commit after
  CI is green. See [docs/phases/git-workflow.md](docs/phases/git-workflow.md). If CI does not
  start on a PR, close and reopen it.
- Decisions go in [docs/project-log/03-decisions.md](docs/project-log/03-decisions.md); the
  latest are D56 (protocol lock), D57 (path A) and D58 and D59 (deviations: inconsistent HF copies).
- Never commit `llm_cache/`, `nli_cache/`, `results/shards/`, `.env` or tokens. Files under
  `results/frozen/` are byte-exact (`.gitattributes`); do not reformat them.

## 8. Map of the repo

| Need | Where |
|---|---|
| Plain-language overview (no background needed) | `docs/project-explained.md` |
| Plan and gates | `docs/phases/journal-plan.md`, `docs/phases/phase-*.md` |
| Locked protocol | `docs/protocol.md` |
| Results and decisions | `docs/project-log/05-results.md`, `03-decisions.md` |
| Datasets and baselines | `docs/datasets.md`, `docs/baselines.md` |
| Corrections to the first draft | `docs/project-log/08-draft-corrections.md` |
| Generation | `scripts/generate_artifacts.py`, `scripts/generate_baseline_samples.py` |
| Scoring from shards | `scripts/replay_from_shards.py`, `graph_controls.py`, `compare_link_factors.py`, `score_baselines.py` |
| Statistics | `src/eval/bootstrap.py`, `src/eval/metrics.py`, `scripts/compare_variants.py` |
| Frozen evidence | `results/frozen/pilot-2026-12/`, `results/frozen/r2-felm-science-d2/` |

## 9. Known gaps and risks

- **Power is low.** The pilot's gain (+0.07) is below what the held-out study can reliably detect.
- **Human audits not done:** rewrite faithfulness and NLI link labels (protocol S8) need two
  annotators; sheets are not yet generated.
- **Licence:** FELM is CC BY-NC-SA 4.0. The email to the BTProp authors about reusing their
  prompts has not been recorded as sent (D40 open item).
- **Phase 18 code is not written:** the script that builds the four cells, applies the
  missing-data rule (protocol §9) and runs the pooled bootstrap; the paper figures.
- **Surrogate scorer** (Phase 4) is outside the locked protocol; if it appears in the paper it is
  a secondary, development-data section.
- **First draft** (`Improvements/`, outside the repo) argues the method paper and must be
  rewritten for path A.
- Local leftovers: old `phase-*` branches, sibling worktrees in `../rg-wt/`, and an untracked
  `results/annotation/question_leak.csv` whose origin should be checked before it is committed
  or deleted.
