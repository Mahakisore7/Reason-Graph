# Evaluation Protocol — Held-out Runs (locked)

Status: **locked** (D56). Merged before any held-out generation run started, so before any
held-out score existed; git history is the evidence. Any later change is a deviation: it gets its
own decision entry and is reported in the paper.

Paper path: **A, the analysis paper** (D57): *when does answer-level belief propagation help a
BTProp-style verifier, and is the gain due to the NLI links?* FELM-Science is development data and
has been looked at many times. Every confirmatory claim below is made on held-out data only.

---

## 1. Methods (locked)

All methods score the same stand-alone statements with the same verifier, and all use the
**curve** calibration (Platt scaling of logit P(True), `LogisticEmission`).

| Name | What it is | Code |
|---|---|---|
| **Raw P(True)** | Verifier's P(True) of the statement, no tree | `replay_from_shards.py` (`raw`) |
| **Trees** | BTProp: depth-1 belief tree per sentence, exact HMT inference | `replay_from_shards.py` (`curve_tree`) |
| **Graph** | Trees joined into one answer graph by NLI links between sentences, `no_contradiction` rule (D35), the original order-dependent link tables, loopy BP | `replay_from_shards.py` (`curve_graph`, rule `no_contradiction`) |
| **Shuffled graph** | Graph with the same links rewired at random within each answer, seeds 0–49 | `src/inference/controls.py`, `graph_controls.py` |
| **Answer pooling** | No graph: logistic regression on each sentence's tree logit and the mean and minimum tree logit of the other sentences in the answer, plus answer length; cross-fitted over 5 answer folds | `compare_link_factors.py` (`answer_pooling`) |
| **SelfCheckGPT-NLI** | 10 verifier responses at temperature 1.0, DeBERTa contradiction share | `docs/baselines.md` |
| **Semantic entropy** | Long-form SE, 1 claim question × 10 answers, discrete entropy | `docs/baselines.md` (Llama only) |

Fixed settings (unchanged from the pilot):

- Tree: depth **1**, at most 30 nodes, 3 premises, 5 corrections, official BTProp prompts
  (`PIPELINE_VERSION = "btprop"`). Depth 1 because depth 2 did not help on FELM-Science (R2,
  AP 0.403 → 0.384, 05-results §3i) and costs about three times as much.
- Correction emission {True: 0.8, False: 0.2}; link ε = 0.05.
- Loopy BP: damping 0.5, tolerance 1e-6, at most 200 iterations.
- NLI: `cross-encoder/nli-deberta-v3-large`, both directions, argmax label for the link rule.
- Shuffled links: `random.Random(seed)` for seeds 0–49; the comparator's metric is the mean over
  the 50 seeds.

## 2. Data

| Dataset | Role | Answers scored | Segments | False | False rate |
|---|---|---|---|---|---|
| FELM world knowledge (`felm-wk`) | held-out | 177 | 487 | 139 | 29% |
| Factcheck-Bench | held-out, external | 90 | 269 | 123 | 46% |
| FELM-Science | development only (disclosed) | 123 | 595 | 102 | 17% |

- Loaders, cleaning and label mapping: `docs/datasets.md`. Unit: FELM segment / Factcheck-Bench
  check-worthy sentence with a True/False label.
- **Exclusions:** answers whose question also appears in FELM-Science are removed from every
  held-out analysis (1 in FELM-wk, 2 in Factcheck-Bench). IDs are in the split files.
- **Split files** (committed, answer IDs): `results/protocol/splits/felm-wk.json` and
  `results/protocol/splits/factcheck-bench.json`, made by `scripts/make_protocol_splits.py`
  (`split_answers_by_id`, fit fraction 0.5, seed 42). Each file stores a hash of all answer IDs.
  The halves are used only by secondary analysis S2 and for fitting the λ in S3.
- **Stand-alone statements:** FELM-wk uses LLM rewrites made once by Llama-3-8B with the pilot's
  prompt and NLI guard (D30, `decontextualize_felm.py --dataset felm-wk`); Factcheck-Bench uses the
  annotators' human `decontext` text. Both verifiers score the same statements.

## 3. Verifiers

- Llama-3-8B-Instruct (`NousResearch/Meta-Llama-3-8B-Instruct`, as in the pilot).
- Qwen2.5-7B-Instruct (`Qwen/Qwen2.5-7B-Instruct`). Before its first run,
  `scripts/verifier_parity.py --model Qwen/Qwen2.5-7B-Instruct` must pass; the output is committed.
- The answers were written by ChatGPT (both datasets); the verifier is never the answer writer.

Four **cells**: {FELM-wk, Factcheck-Bench} × {Llama, Qwen}.

## 4. Calibration (primary: transferred)

The calibration curve for each verifier is fitted **once, on the FELM-Science fit half**, and
applied unchanged to the held-out datasets: Llama uses the frozen pilot fit
(`results/frozen/pilot-2026-12/emission_model_felm_science_*`); Qwen's is fitted on the root
confidences of its FELM-Science fit-half run (`scripts/fit_calibration_from_shards.py`). This
lets every held-out answer be scored (no half is spent on calibration) and is the realistic
deployment setting.

## 5. Metrics

- **Primary: average precision for the false class (AP)**, `src.eval.metrics.auc_pr_false`,
  always reported with the false rate.
- Secondary: AUROC, cross-fitted F1 (5 answer folds, D36), Brier score, log loss. Brier and log
  loss are not reported for answer pooling or semantic entropy (scores are not calibrated
  probabilities in the same sense).

## 6. Confirmatory comparisons (exactly four)

Each is the **mean over the four cells** of AP(B) − AP(A), cells weighted equally.

| | B − A | Question |
|---|---|---|
| C1 | Graph − Trees | Does the graph gain replicate on unseen data? |
| C2 | Graph − Shuffled graph | Do the actual NLI links matter? |
| C3 | Graph − Answer pooling | Does the graph beat a simple use of the rest of the answer? |
| C4 | Trees − SelfCheckGPT-NLI | Does BTProp beat the standard sampling baseline? |

**Statistics.** `src.eval.bootstrap.pooled_paired_cluster_bootstrap`: answers resampled with
replacement within each dataset, the same resample shared by both verifiers' cells; 2,000
resamples, seed 0; percentile 95% interval. A resample in which any cell has no false or no true
statement is skipped and counted. Two-sided p = 2 · min(share > 0, share ≤ 0)
(`bootstrap_p_value`); **Holm correction across C1–C4** (`holm_adjust`), α = 0.05.

**Reading the results (fixed now):**
- A comparison "holds" when its Holm-adjusted p < 0.05; its direction is the sign of the
  difference.
- A comparison that does not hold is **not** evidence of no difference. We report its interval
  next to the minimum detectable difference (§8) and do not claim equivalence.
- C2 and C3 are the paper's central tests. If C1 holds but C2 does not, we will not attribute
  the gain to NLI links.

## 7. Secondary analyses (pre-specified; reported whatever the result)

- **S1.** C1–C4 per cell, with the paired cluster bootstrap (no multiplicity correction).
- **S2.** In-domain calibration: curve fitted on each held-out dataset's fit half, results on
  its test half.
- **S3.** Further controls per cell: raw P(True); unary-only (links' one-sided effects, no
  coupling); all links reversed; order-invariant soft factors with λ fitted on the held-out fit
  half (`fit_link_strengths.py`), scored on the test half; independent fusion.
- **S4.** Mechanism checks: loopy vs exact inference on cyclic answers; score drift when a
  sentence is duplicated 1, 2 or 4 times; link-label noise at 10, 20 and 40%.
- **S5.** Semantic entropy (Llama only), alone and against Trees.
- **S6.** Seed variability: the first 20 FELM-wk test-half answers (split-file order), Llama,
  generated twice more under fresh cache stages (`felm-eval-seed1`, `felm-eval-seed2`). The
  per-sentence score SD and AP range across the three generations are reported separately from
  bootstrap intervals.
- **S7.** FELM-Science (development; every number marked as such): both verifiers at depth 1,
  Llama also at depth 2 (R2), all methods.
- **S8.** Human audits (`docs/annotation-guidelines.md`): rewrite faithfulness and NLI link
  labels, two annotators, agreement reported.

Not planned, so labelled **exploratory** if reported: Factcheck-Bench claim-level scoring,
LLM rewrites for Factcheck-Bench, any method or setting not named in this document. Phases 16
(adaptive compute) and 17 (claim-level links) are dropped (D57).

## 8. Power (stated in advance)

From the pilot, the paired bootstrap SE of the Graph − Trees AP difference is about 0.061 at 61
answers (95% interval width 0.24). Scaling by √n gives rough 80%-power minimum detectable
differences (two-sided α = 0.05):

| Analysis | Answers | Minimum detectable AP difference |
|---|---|---|
| Per cell, FELM-wk | 177 | ≈ 0.10 |
| Per cell, Factcheck-Bench | 90 | ≈ 0.14 |
| Pooled over 4 cells (verifiers treated as fully correlated) | 267 | ≈ 0.09 |

So the study can detect a gain the size of the pilot's (+0.07) only weakly, even pooled. This is
why the confirmatory tests are pooled and limited to four, and why §6 forbids equivalence claims.

## 9. Missing data and failures

- An answer with a failed call or a missing tree in **any** cell's run, or with no SelfCheckGPT
  score, is removed from **all** methods and **both** verifiers' cells for that dataset (pairing
  is kept). Counts are reported per dataset.
- Semantic entropy is not confirmatory; its missing sentences (no parseable question) are
  dropped only from S5 and counted.
- A run that stops midway resumes from its shards (`ShardWriter` resume). No answer is
  re-selected, re-generated for a better result, or dropped for any other reason.

## 10. Order of work

1. This protocol and the split files merge (D56).
2. GPU runs (`docs/project-log/07-running-on-kaggle.md`, held-out section): FELM-wk rewrites;
   Llama on FELM-wk and Factcheck-Bench; Qwen parity, then Qwen on FELM-Science, FELM-wk and
   Factcheck-Bench; baseline samples; seed subset.
3. Each run's summary (`run_summary.py`) is committed when the run finishes. No held-out metric
   is computed until **every** run in step 2 is complete.
4. Scoring and the C1–C4 table (Phase 18), then the manuscript (Phase 19).
