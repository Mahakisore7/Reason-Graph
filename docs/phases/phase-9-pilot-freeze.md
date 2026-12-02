# Phase 9 — Freeze the Pilot & Make It Reproducible

Part of the [journal plan](journal-plan.md). Needs: nothing new on GPU (the replay check is
optional). Closes problems P7 (wording), P10 (ask), P12 (disclosure) and the reproducibility gap.

## Overview

The FELM-Science / Llama-3-8B run is now our **exploratory pilot**. Everything later is compared
against it, so it must be frozen: exact files, hashes, code commit, and one command that
regenerates every table. This phase also fixes the statistics (paired confidence intervals instead
of "% of resamples above zero") and the factual errors in the docs and draft.

## Branches and PRs

| Branch | PR contents |
|---|---|
| `phase-9/journal-plan` | This plan, the phase docs, `.gitignore` update, `notebooks/kaggle_offline_replay.ipynb` |
| `phase-9/manifest` | `scripts/freeze_artifacts.py`, `results/frozen/pilot-2026-12/manifest.json`, tests |
| `phase-9/paired-bootstrap` | `src/eval/bootstrap.py`, `scripts/compare_variants.py`, tests |
| `phase-9/docs-corrections` | README, `05-results.md`, D37 wording, D38–D40 entries |

## Step by step

### 9.1 Artifact store (needs N2)

1. Create a private Hugging Face dataset, e.g. `reason-graph-artifacts`.
2. Upload `llm_cache/` (as one archive) and the contents of `results/` under
   `pilot-2026-12/`.
3. Record the dataset revision hash in the manifest (9.2). From now on, every Kaggle run pushes
   to this store as it goes (Phase 10).

### 9.2 Manifest

`scripts/freeze_artifacts.py --name pilot-2026-12` writes `results/frozen/pilot-2026-12/manifest.json`:

```python
@dataclass(frozen=True)
class ArtifactEntry:
    path: str              # relative to repo root
    sha256: str
    bytes: int

@dataclass(frozen=True)
class Manifest:
    name: str
    created: str           # ISO date
    git_commit: str
    llm: str               # "NousResearch/Meta-Llama-3-8B-Instruct"
    nli: str               # "cross-encoder/nli-deberta-v3-large"
    dataset: str           # "hkust-nlp/felm" + config + revision
    split_seed: int        # 42
    fit_answer_ids: list[str]
    test_answer_ids: list[str]
    cache_files: int       # 8254
    cache_sha256: str      # hash of the sorted list of (name, sha256)
    results: list[ArtifactEntry]
    known_gaps: list[str]  # e.g. "NLI probabilities not saved", "samples not exported"
```

Also commit the small metrics JSON and the per-sentence predictions
(`felm_science_auroc_…json`, both graph JSONs, link-rule choice, surrogate, metrics) into
`results/frozen/pilot-2026-12/`. They are under 1 MB in total and are the evidence for every
pilot number.

Tests: hashing is stable; a changed file changes the manifest; answer IDs in fit and test are
disjoint and together cover all 123 answers.

### 9.3 Paired cluster bootstrap with intervals

`src/eval/bootstrap.py`:

```python
def paired_cluster_bootstrap(
    groups: Sequence[str],          # answer id per sentence
    labels: Sequence[bool],
    scores_a: Sequence[float],      # P(true), method A
    scores_b: Sequence[float],      # P(true), method B, same sentences
    metric: Callable[[Sequence[bool], Sequence[float]], float],
    *, n_resamples: int = 2000, seed: int = 0,
) -> BootstrapResult: ...
# BootstrapResult: diff (point), ci_low, ci_high (percentile 95%), n_valid, n_skipped
```

- Resample answers with replacement; both methods use the same resample (paired).
- A resample with no false sentence is skipped and counted (`n_skipped`), never silently filled.
- Report the interval. "Share of resamples above 0" may appear only as a secondary column.
- Add the BCa interval as an option and check it agrees with the percentile interval on the pilot.

`scripts/compare_variants.py` prints the pilot comparison table (graph − tree, graph − raw,
tree − raw) for AP, AUROC and F1, and writes it to `results/frozen/pilot-2026-12/comparisons.json`.

Tests: identical score vectors give diff 0 with interval [0, 0]; a hand-built 3-answer example
with a known resample set; the class-empty case is skipped and counted.

### 9.4 Metric labelling

`auc_pr_false` is average precision (sklearn `average_precision_score`), not trapezoidal PR area.
Rename it in prose and tables to **AP**. Keep the function name; add a one-line docstring note.
Add Brier score and log loss to `all_metrics` for when outputs are read as probabilities.

### 9.5 Document corrections (one PR)

| Where | Fix |
|---|---|
| `05-results.md` §3d | "32 answer graphs had real loops" → 16 answers (32 runs over 2 calibrations) |
| `05-results.md` §3f | "10 graphs had loops" → 5 answers (10 runs) |
| `05-results.md`, README | Add 95% intervals from 9.3 next to every comparison; keep "% above 0" only as secondary |
| README, draft §1.4 | "replaces 63% of confidence calls with no loss" → "in retrospective substitution on depth-1 trees, replacing all 508 child confidences did not lower AUROC (0.741 → 0.757, within noise)" |
| Draft §2 "Gap" | Remove "No prior method lets the sentences of one answer act as evidence for each other". Replace with the specific mechanism: per-sentence BTProp belief trees joined into one factor graph, with calibrated LLM confidences as noisy observations |
| Draft §5.3 | State that external baselines are copied from Hou et al. and use a different test set |
| Draft, README | State the supervision: emission models are fitted on human labels of the fit half; the surrogate learns from Llama scores only |
| D37 | Clarify answers vs runs |

New decisions: **D38** pilot frozen as exploratory; **D39** AP is the primary metric, intervals
from paired cluster bootstrap; **D40** journal plan adopted.

### 9.6 Prompt licence (needs N5)

Email the BTProp corresponding author asking permission to redistribute the adapted prompts in
`src/llm/prompts.py` under our licence, and whether they can share
`felm_science_preprocess_v4.json`. Record the request date in D40. If there is no answer by
Phase 19, Phase 19 rewrites the prompts and re-runs a check (see there).

### 9.7 Optional replay check

Run `notebooks/kaggle_offline_replay.ipynb` (cache uploaded as a dataset). It rebuilds all of
`results/` from the cache with only NLI running. Compare against the frozen files: predictions
must match to 1e-9. A mismatch means NLI or library drift, which must be recorded as a known gap.

## Definition of Done

- [ ] `.gitignore`, plan and replay notebook merged (`phase-9/journal-plan`)
- [ ] Artifacts uploaded to the private store; revision recorded
- [ ] `results/frozen/pilot-2026-12/` committed with manifest and per-sentence predictions
- [ ] `compare_variants.py` reproduces every comparison with 95% intervals
- [ ] All corrections in 9.5 merged; D38–D40 written
- [ ] Licence email sent; date recorded
- [ ] A teammate on a fresh clone runs `uv sync`, `uv run pytest`, and
      `uv run python scripts/compare_variants.py --frozen pilot-2026-12` and gets the same tables
- [ ] Tag `phase-9-complete`

## Common pitfalls

- Committing `llm_cache/`: it stays out of git. The store holds it.
- Recomputing a number by hand for the docs. Every number comes from a script output.
- Calling the pilot a "result" in the paper. It is the development set from now on; the final
  claims come from Phase 15 runs on locked protocol.
