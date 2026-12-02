# Phase 10 — Artifact Pipeline v2 (Generate Once, Score Many Times)

Part of the [journal plan](journal-plan.md). Needs: Phase 9 merged, N2 (artifact store), N3
(Kaggle quota). Closes P9 and prepares every GPU run in Phases 13–16.

## Overview

The pilot saved only what the pilot needed. Later phases need things that were thrown away:
NLI class probabilities (Phase 12), every sampled answer (Phase 13, 14), token counts and timings
(Phase 16, 18), and depth-2 trees (Phase 14, 15). This phase changes the pipeline so that one GPU
run per (dataset, model) saves **everything**, in checksummed shards pushed to the artifact store
during the run, resumable after any Kaggle timeout. All later scoring runs on CPU from shards.

## Branches and PRs

| Branch | PR contents |
|---|---|
| `phase-10/nli-probabilities` | NLI returns probabilities; labels derived from them; cache for NLI |
| `phase-10/sample-capture` | Sampled answers and prompts attached to tree nodes |
| `phase-10/shards` | `src/artifacts/` schema, writer, reader, resume logic |
| `phase-10/depth-2` | Depth-2 trees verified end to end; budget caps |
| `phase-10/kaggle-v2` | `notebooks/kaggle_generate_v2.ipynb`, timing run R1, D41–D43 |

## Step by step

### 10.1 NLI probabilities (`src/tree/nli_labeler.py`)

- Add `probabilities(premise, hypothesis) -> dict[str, float]` to `DirectionalNLI` (softmax over
  the model's three classes, label order read from the model config as today).
- `label_direction` becomes `argmax(probabilities(...))`, so existing labels are unchanged.
  Regression test: on the frozen pilot pairs (Phase 11 replays them), labels match the old run.
- Batch NLI calls (`predict` on a list) — this is where CPU replay time goes.
- Add an NLI cache keyed by (model, premise, hypothesis), stored like `llm_cache/` under
  `nli_cache/` (gitignored), so replays never recompute.
- `FakeDirectionalNLI` gains canned probabilities for tests.

### 10.2 Keep sampled answers (`src/tree/strategies.py`, `builder.py`)

- `premises_strategy` and `correction_strategy` already call `complete_samples`. Return, beside
  the children, a `SampleRecord(prompt, question, samples, temperature, n)`.
- `RawNode` gains `samples: list[SampleRecord]` (empty when no sampling happened).
- The cache already stores the samples; this change only stops discarding them in results.
  Test with `FakeLLMClient`: samples survive into the exported tree.

### 10.3 Token counts and timings

- `HuggingFaceClient` records prompt tokens, completion tokens and wall time per call.
- `CachingLLMClient` stores them in the cache entry (new fields; old entries read as `None`).
- A run summary aggregates calls, tokens, seconds and peak GPU memory per stage.

### 10.4 Shards (`src/artifacts/`)

```python
@dataclass(frozen=True)
class RunMeta:
    run_id: str; dataset: str; dataset_revision: str; split: str
    llm: str; llm_revision: str; nli: str; precision: str
    prompt_version: str; schema_version: int; seed: int; max_depth: int
    git_commit: str; started: str

@dataclass(frozen=True)
class AnswerRecord:          # one shard line per answer
    answer_id: str
    sentences: list[SentenceRecord]   # original, rewrite, rewrite_accepted, rewrite_nli_probs, label
    trees: list[TreeRecord]           # nodes, parent edges, strategy, confidence, samples,
                                      # NLI probs both directions, token/timing per call
    cross_pairs: list[PairRecord]     # every root pair: NLI probs both directions
    failures: list[str]               # recorded, never dropped
```

- Shards are JSONL, about 10 answers each, written atomically (write temp, then rename), each with
  a SHA-256 in a shard index.
- On start, a run reads the index from the store and skips completed answers. Kill-and-resume
  test: a run killed after shard 2 finishes with identical output to an uninterrupted run.
- After each shard: push to the HF dataset (`huggingface_hub.upload_file`). A lost Kaggle session
  loses at most one shard.
- `scripts/replay_from_shards.py` rebuilds the existing results JSONs from shards, so every
  current script keeps working.

### 10.5 Depth 2

- `build_belief_tree(..., max_depth=2)` already exists; verify on a real 5-answer sample that
  depth-2 trees build, NLI-label and score.
- Add a per-tree node cap (e.g. 30 nodes) and record when it binds; BTProp's own depth-2 cost is
  the reference.

### 10.6 Throughput (decides the Phase 15 grid)

- Time R1 (5 FELM answers, depth 1 and depth 2) with the current Hugging Face `generate` path on
  Kaggle 2× T4. Record tokens/s, seconds per answer, peak memory, NLI pairs/s.
- Batch generation across sentences within an answer with the HF path first.
- Try vLLM only if (a) the Kaggle image's GPU, CUDA and PyTorch versions are supported by the
  installed vLLM version, and (b) a parity test passes: same chat template, same TRUE/FALSE
  probabilities to 1e-3 on 50 statements, same stop rules. Otherwise stay on HF. Record which in D43.
- Write the measured GPU-hour estimate for every run in the plan's §8 table.

## Tests to add

- NLI: argmax of probabilities equals the old label; probabilities sum to 1; order read from config.
- Samples: present on nodes that sampled, absent elsewhere; survive export.
- Shards: atomic write; checksum mismatch detected; resume skips completed answers; replay
  reproduces the old results format.
- Old cache entries without token fields still load.

## Definition of Done

- [ ] NLI probabilities, samples, tokens and timings saved for every node and pair
- [ ] Shards written, checksummed, pushed during the run; kill-and-resume test passes on Kaggle
- [ ] `replay_from_shards.py` reproduces the pilot result format
- [ ] Depth 2 runs end to end with a node cap
- [ ] R1 timing recorded; Phase 15 grid sized from it (D41–D43)
- [ ] Tag `phase-10-complete`

## Common pitfalls

- Changing a prompt without bumping `PIPELINE_VERSION` in `scripts/backends.py`: old cached
  answers would be silently reused under the new method (D31).
- Saving shards only at the end of a run. Push after each shard.
- Letting a failed answer disappear. Failures are records; Phase 18 reports them.
