# Running the Reproduction on Kaggle

**Why Kaggle:** the paper's confidence method needs the model's internal True/False
probabilities. Free APIs don't give them, and the model (Llama-3-8B-Instruct, 16 GB) doesn't fit
reliably on a 6 GB laptop GPU. Kaggle gives free GPUs (2 × 16 GB T4, ~30 h/week), and runs keep
going after you close the laptop.

**What runs:** `notebooks/kaggle_felm_llama3.ipynb` — downloads our code from GitHub, rewrites
every sentence to stand alone (D30), builds the calibration on the fit half, evaluates on the
test half with the paper's own tree-building method (D29), and packages the results.

## One-time setup

### 1. Kaggle account
1. Sign up at kaggle.com.
2. *Settings → Phone verification.* Required for GPU and internet access.

### 2. GitHub token (so Kaggle can read our private repo)
1. GitHub → *Settings → Developer settings → Personal access tokens → Fine-grained tokens →
   Generate new token*.
2. Name: `kaggle-reason-graph`. Expiration: 30 days.
3. *Repository access → Only select repositories →* `Reason-Graph`.
4. *Permissions → Repository permissions → Contents: Read-only.* Nothing else.
5. Generate, copy the token (starts with `github_pat_`).

It can only **read** this one repo, and it expires. Never paste it into a notebook cell or chat.

### 3. Put the token in Kaggle Secrets
1. Kaggle → *Create → New Notebook*.
2. *File → Import Notebook →* upload `notebooks/kaggle_felm_llama3.ipynb` from the repo.
3. Right panel → *Add-ons → Secrets → Add Secret*. Label: `GITHUB_TOKEN`, value: the token.
   Tick the box to attach it to this notebook.

## Each run

1. **Push the branch first.** Kaggle downloads whatever is on GitHub, not your laptop:
   `git push origin phase-2/tree-construction`
2. In the notebook's right panel:
   - *Session options → Accelerator →* **GPU T4 x2**
   - *Session options → Internet →* **On**
3. *(Optional, recommended once)* Quick check before the long run: in an interactive session,
   run cells 1–5, then run
   `!python -u scripts/evaluate_felm.py --backend hf --model {MODEL} --limit 3` — confirms
   everything loads, in a few minutes.
4. **Save Version → Save & Run All (Commit).** This runs on Kaggle's servers. You can close the
   tab and the laptop.
5. When it finishes (~5–7 h expected), open the version → **Output** tab → download
   `reason_graph_results.zip`.
6. Unzip it into the repo root on your laptop. You get `results/*.json` (numbers + per-statement
   scores) and `llm_cache/` (every model answer, so re-analysis needs no GPU).

## If something goes wrong

| Symptom | Cause / fix |
|---|---|
| `kaggle_secrets` error / 401 on clone | Secret not attached to this notebook, or token expired |
| `Could not resolve host` | Internet is off, or phone not verified |
| CUDA out of memory | Accelerator is P100 or single T4 — choose **GPU T4 x2** |
| Run stopped at 12 h | Kaggle's limit. Re-run: everything cached in that version's output is not carried over automatically — upload the previous `reason_graph_results.zip` as a Kaggle Dataset and unzip it into the repo before running, then it resumes |

## Cost of the run (all free)

- Stand-alone rewrites: 595 short generations (~40 min).
- Fit half: 291 forward passes (minutes).
- Test half: 304 belief trees. Each: decomposition, strategy choice, then premises (2 samples) and/or
  corrections (1 question, 5 sampled answers, 5 revisions), plus confidences and the NLI model.
  Several hours on 2 × T4; samples run in parallel on the GPU.
- Kaggle stops a session at 12 h. If that happens, see the table above.

## What to check in the output

- Step 5 prints how many segments were rewritten, how many rewrites the safety check rejected, and
  15 examples. Skim them: each rewrite should say the same thing as the original, only clearer.

## Generation v2 — complete artifacts, uploaded as you go (Phase 10)

`notebooks/kaggle_generate_v2.ipynb` replaces the old run for all new generation. It saves
trees, every LLM call (with sampled answers, tokens and seconds) and NLI class probabilities as
checksummed shards (`scripts/generate_artifacts.py`), and uploads each shard to a private
Hugging Face dataset as soon as it is written. If a session dies, run the notebook again: it
downloads the finished shards and continues.

1. Create a Hugging Face access token with write scope; add it as the Kaggle secret `HF_TOKEN`.
2. Set `HF_REPO` in the first cell to `<your-username>/reason-graph-artifacts`.
3. Optional: attach the pilot `llm_cache.zip` as a dataset so depth-1 calls replay from cache.
4. GPU T4 ×2, Internet on, *Run All* with `RUN_FULL = False` (R1: 5 answers at depth 1 and 2,
   about 30–60 minutes). Send back `r1_summary.txt`; it sizes the full grid (D41–D43).
5. Then `RUN_FULL = True` for R2 (all FELM-Science answers at depth 2). Rerun after any timeout.

On a laptop, `python scripts/run_summary.py results/shards/<run_id>` prints the same cost summary.

## Held-out runs (Phase 15, path A) — `notebooks/kaggle_heldout.ipynb`

Runs the grid locked in `docs/protocol.md` (journal-plan §8: H0–H5, B1–B2, S6). Same setup as
v2: GPU T4 ×2, Internet on, secret `HF_TOKEN`, and `HF_REPO` set to the same private dataset.

One Kaggle session per stage. Set `STAGE` in the first code cell, then **Save Version → Save &
Run All (Commit)**. If a session stops at the 12-hour limit, commit again with the same `STAGE`:
finished shards are downloaded from Hugging Face and skipped.

| Order | `STAGE` | What runs | About |
|---|---|---|---|
| 1 | `"llama"` | FELM-wk rewrites (uploaded to `files/` in the HF dataset), Llama on FELM-wk and Factcheck-Bench, seed subset | 8 h |
| 2 | `"llama-baselines"` | SelfCheckGPT and semantic-entropy samples, Llama, 3 datasets | 9 h |
| 3 | `"qwen"` | Qwen parity check (stops if AUROC < 0.7 or no True/False tokens), Qwen on FELM-Science, FELM-wk, Factcheck-Bench | 11 h |
| 4 | `"qwen-baselines"` | SelfCheckGPT samples, Qwen, 3 datasets | 3.5 h |

**Run one session at a time.** Before starting or restarting a stage, check Kaggle's active
events and stop any session of this notebook that is still running; two sessions writing the
same run leave mismatched shards in the Hugging Face dataset (D58).

Stage 1 must finish first (the others read its FELM-wk rewrites). After it, stages 2–4 can run
in any order. At the end of each stage, download `heldout_<STAGE>.zip` from the Output tab.

Back on a laptop, per run: commit `summary.json` (`run_summary.py`), the FELM-wk rewrites file
and the Qwen parity report. Qwen's calibration comes from its FELM-Science fit half:

```bash
python scripts/split_run.py results/shards/h3-felm-science-qwen-d1
python scripts/fit_calibration_from_shards.py \
    --run results/shards/h3-felm-science-qwen-d1-fit --name qwen2.5-7b-instruct-standalone
```

Per the protocol (§10), no held-out metric is computed until every stage has finished.

## Our trees on the BTProp authors' sentences (D67) — `notebooks/kaggle_btprop_sentences.ipynb`

One run, about 11-12 hours, so probably two sessions.

1. Kaggle → *Create → New Dataset*. Upload `felm_science_preprocess.json` (from the authors).
   Visibility **Private**. Never make it public: it was shared with us privately.
2. Import the notebook. In the right panel: *Add Input →* the dataset from step 1;
   *Accelerator →* GPU T4 x2; *Internet →* On; *Secrets →* `HF_TOKEN` attached.
3. In the first code cell set `HF_REPO` (the same private dataset as before).
4. Optional: `QUICK_TEST = True`, *Run All* in an interactive session (a few minutes), then set it
   back to `False`.
5. *Save Version → Save & Run All (Commit)*. If it stops at 12 hours, commit again; it resumes.
6. Download `btprop_sentences.zip`, unzip it into the repo root, and run
   `python scripts/check_authors_trees.py --repo <BTProp clone>`.
