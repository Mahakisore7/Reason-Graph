# Handoff — Reason-Graph

Last updated: 2026-12-14. **All GPU runs are done, the confirmatory results are frozen (D60) and
the secondary analyses are frozen (D61), except S8 (needs annotators).** A first
IEEE-format manuscript draft exists; it is kept outside this public repo. Open tasks
are in [TODO.md](TODO.md). This file explains where the project is and how to carry on.

## 1. In one paragraph

Reason-Graph reproduces BTProp (Hou et al., 2025), a hallucination detector that builds a belief
tree per sentence, and extends it by joining the sentences of an answer into one graph with NLI
links. On the development data the graph looked better than the trees (+0.072 AP).
The team chose an **analysis paper** (path A, D57): does answer-level belief propagation help, and is any gain due to the links? The rules
were locked in [docs/protocol.md](docs/protocol.md) before any held-out score was computed. On
the held-out data the graph gives no reliable gain: Graph − Trees +0.004 AP (−0.007, +0.013), for
two datasets and two verifiers. Whether the links matter is open: the planned shuffled control
could change only 8 of 68 linked answers (D62), and with a better control real − random is +0.003
(−0.006, +0.010). Plain-language version: [docs/project-explained.md](docs/project-explained.md).

## 2. Where things stand

| Phase | Content | Status |
|---|---|---|
| 0–8 | Reproduction, graph, surrogate scorer, first evaluation, first draft | Done |
| 9 | Pilot frozen, draft numbers corrected, journal plan | Done |
| 10 | "Generate once, score many": shards, replay, Kaggle v2 | Done |
| 11 | Graph controls (shuffled links, reversed, unary-only, exact inference) | Done; human audit open |
| 12 | Order-invariant link factors, fitted strengths | Done; gate not passed (D49) |
| 13 | Semantic entropy | Done; gate not passed (D52) |
| 14 | Baselines (SelfCheckGPT-NLI, semantic entropy) | Done; SE on held-out data done (S5) |
| 15 | Protocol locked, split files, held-out GPU runs | Done (D58, D59 deviations recorded) |
| 16, 17 | Adaptive compute, claim-level links | Dropped (D57) |
| 18 | Confirmatory scoring, secondary analyses, figures | Done except S8 (D60, D61) |
| 19 | Manuscript and submission | First draft written; open items in TODO |

## 3. Results

Full tables: [docs/project-log/05-results.md](docs/project-log/05-results.md) §4
(confirmatory) and §5 (secondary). AP = average precision for the false class.

**Confirmatory** (pooled over FELM-wk and Factcheck-Bench × Llama-3-8B and Qwen2.5-7B, Holm):

| | Comparison | Difference | 95% interval | Holds |
|---|---|---|---|---|
| C1 | Graph − Trees | +0.004 | −0.007, +0.013 | No |
| C2 | Graph − Shuffled graph | −0.003 | −0.008, +0.001 | No; nearly uninformative (D62) |
| C3 | Graph − Answer pooling | +0.060 | +0.028, +0.089 | Yes, but pooling is a weak control |
| C4 | Trees − SelfCheckGPT-NLI | −0.006 | −0.063, +0.050 | No |

**Secondary, in brief:** in-domain calibration gives the same answers (S2). Unary-only,
reversed and cycle-free links match the real graph; fitted link strengths go to almost zero (S3).
Loopy BP is accurate on the graphs used; duplicated sentences are double-counted; 40% link-label
noise moves AP by ≤ 0.007 (S4). Regenerating the trees moves Graph − Trees by about ±0.013 (S6).
The shuffled control rarely changes a graph, so it is not evidence about the links (D62).

**Figures:** `docs/figures/paper/` (`python scripts/make_paper_figures.py`).

## 4. The locked protocol, briefly

- **Held-out data:** FELM world knowledge (177 answers) and Factcheck-Bench (90 answers), after
  removing 1 and 2 answers whose question also appears in FELM-Science. Split files with answer
  IDs: `results/protocol/splits/`.
- **Verifiers:** Llama-3-8B-Instruct and Qwen2.5-7B-Instruct. Four cells = 2 datasets × 2 verifiers.
- **Settings:** depth 1, at most 30 nodes, curve calibration fitted on the FELM-Science fit half
  and transferred unchanged.
- **Statistics:** pooled paired cluster bootstrap (`src/eval/bootstrap.py`), 2,000 resamples,
  Holm across C1–C4. The pooled test can detect about 0.09 AP. A comparison that does not hold
  is inconclusive, never "no difference".
- Any change is a deviation: new decision entry, reported in the paper.

## 5. Reproducing the numbers (no GPU)

Shards are not in git: they are in the team's Hugging Face dataset and in the Kaggle output zips
(`heldout_<STAGE>.zip`); unzip so each run sits at `results/shards/<run-id>/`. Then:

```bash
python scripts/score_protocol.py --mode confirmatory   # refuses unless shards match results/frozen/heldout/
python scripts/score_protocol.py --mode indomain       # S2
python scripts/score_protocol.py --mode development    # S7
python scripts/seed_variability.py                     # S6
python scripts/graph_controls.py --run results/shards/<run> --calibration <folder> \
    [--name qwen2.5-7b-instruct-standalone] --split-file results/protocol/splits/<dataset>.json
python scripts/make_paper_figures.py
```

Commands for S3 fitted strengths and the checksums of every input and output are in
`results/frozen/heldout-secondary/manifest.json`. Llama's calibration is in
`results/frozen/pilot-2026-12/`, Qwen's in `results/frozen/heldout/`.

**S5 (frozen in `heldout-secondary/s5_semantic_entropy/`, with its own manifest):**
```bash
python scripts/score_baselines.py --baselines results/shards/b1-<dataset>-llama \
    --main results/shards/<h1 or h2 run> --semantic-entropy \
    --out results/protocol/secondary/baselines_se_<dataset>-llama.json
python scripts/score_semantic_entropy.py
```
It runs the DeBERTa NLI model on CPU (several hours); results are cached in `nli_cache/`.

## 6. How to work in this repo

- Environment: `uv sync`; on Windows, if `uv` locks, use `.venv/Scripts/python.exe` with
  `PYTHONPATH=.`.
- Checks before every PR: `ruff check .`, `ruff format --check src scripts tests`,
  `mypy --strict src`, `pytest`. CI job name: `test`.
- Git: branch per piece of work (`phase-N/topic`), Conventional Commits, PR, merge commit after
  CI is green. See [docs/phases/git-workflow.md](docs/phases/git-workflow.md). If CI does not
  start on a PR, close and reopen it.
- Decisions go in [docs/project-log/03-decisions.md](docs/project-log/03-decisions.md); the
  latest are D56 (protocol lock), D57 (path A), D58 and D59 (data deviations), D60
  (confirmatory outcome) and D61 (secondary analyses).
- Never commit `llm_cache/`, `nli_cache/`, `results/shards/`, `.env` or tokens. Files under
  `results/frozen/` are byte-exact (`.gitattributes`); do not reformat them.
- Kaggle (if more GPU work is ever needed): one session at a time (D58);
  [docs/project-log/07-running-on-kaggle.md](docs/project-log/07-running-on-kaggle.md).

## 7. Map of the repo

| Need | Where |
|---|---|
| Plain-language overview (no background needed) | `docs/project-explained.md` |
| Locked protocol | `docs/protocol.md` |
| Results and decisions | `docs/project-log/05-results.md`, `03-decisions.md` |
| Base paper notes and what is comparable | `docs/phases/04-research-notes-btprop.md` (corrections section) |
| Datasets and baselines | `docs/datasets.md`, `docs/baselines.md` |
| Corrections to the first draft | `docs/project-log/08-draft-corrections.md` |
| Generation | `scripts/generate_artifacts.py`, `scripts/generate_baseline_samples.py` |
| Protocol scoring | `scripts/score_protocol.py`, `seed_variability.py`, `score_semantic_entropy.py` |
| Controls from shards | `scripts/graph_controls.py`, `compare_link_factors.py`, `fit_link_strengths.py` |
| Statistics | `src/eval/bootstrap.py`, `src/eval/metrics.py` |
| Frozen evidence | `results/frozen/heldout/` (runs), `heldout-results/` (C1–C4), `heldout-secondary/` (S2–S7), `pilot-2026-12/` |
| Paper figures | `scripts/make_paper_figures.py` → `docs/figures/paper/` |

## 8. Known gaps and risks

- **Power is low.** The pooled test detects about 0.09 AP; the per-cell effects (±0.02) are the
  size of regeneration noise. The paper must not claim equivalence.
- **Human audits not done** (S8): two annotators needed; sheets not yet generated.
- **Licence:** FELM is CC BY-NC-SA 4.0. The email to the BTProp authors about reusing their
  prompts was sent 2026-12-13 (D40; awaiting a reply). Their labelled FELM-Science file is not public (only
  unlabelled tree logs are in their repo), so an exact-data comparison needs it from them.
- **Comparability with the paper:** only FELM-Science Prior and BTProp depth 2 with Llama are
  directly comparable. On Factcheck-Bench BTProp scores claims and we score sentences.
- **SelfCheckGPT** is the NLI variant with 10 samples, not the paper's prompt variant with 20.
- **First draft** (`Improvements/`, outside the repo) argues the method paper and must be
  rewritten for path A.
- Local leftovers: old `phase-*` branches, sibling worktrees in `../rg-wt/`, and an untracked
  `results/annotation/question_leak.csv` whose origin should be checked before it is committed
  or deleted.
