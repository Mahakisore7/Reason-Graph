# Results So Far

Sections 1–3 use **Groq** (`qwen/qwen3.8-27b`) with typed-out confidence. They are
**provisional** — not the paper's confidence method. See decision D6 in
[03-decisions.md](03-decisions.md).

## 1. Calibration table — how much can we trust the LLM's confidence?

We asked the LLM for its confidence on every fit-half segment, sorted the answers into 5
buckets, and counted how many in each bucket were really true or false.

**Fit half (300 segments: 247 true, 53 false)** — this is the table actually used for testing:

| LLM confidence | % of true segments here | % of false segments here |
|---|---|---|
| 0 – 0.19 (very unsure) | 17% | 40% |
| 0.19 – 0.39 | 4% | 2% |
| 0.39 – 0.69 | 7% | 8% |
| 0.69 – 0.89 | 4% | 11% |
| 0.89 – 1.0 (very sure) | 68% | 40% |

**How to read it:**
- False segments land in "very unsure" more than twice as often as true ones → low confidence
  is a real warning sign.
- But **40% of the false segments got "very sure" scores.** The LLM is often confidently
  wrong — exactly the problem the paper targets.
- The middle buckets are nearly empty: the model mostly answers ~0 or ~1, rarely in between.
  That's a side effect of typed-out confidence (D6).

*Earlier version, fit on all 684 segments (superseded by D18):* very sure = 66% of true vs.
46% of false; very unsure = 21% vs. 36%. Same story.

## 2. Accuracy — does the tree help?

**Measure: AUROC.** Pick one true and one false segment at random. AUROC is how often the
method gives the true one the higher score. 0.5 = coin flip, 1.0 = perfect.

| Run | Test data | Raw LLM confidence | After belief tree |
|---|---|---|---|
| First run *(flawed — see below)* | 60 random segments (7 false) | 0.64 | 0.68 |
| Held-out run | 310-segment test half (49 false) | in progress (243 of 310 done) | — |

**Why the first run doesn't count:** its calibration table was built from data that included
its own test sentences (fixed in D18), and 7 false examples is far too few for a stable
AUROC. It's kept here as history, not as a result.

## 3. What we saw in individual cases (first run)

| Actual | Raw confidence | After tree | Effect |
|---|---|---|---|
| False | 0.90 | 0.47 | Helped — confidently wrong answer pulled down |
| True | 0.20 | 0.40 | Helped — wrongly doubted answer pulled up |
| False | 0.90 | 0.55 | Helped |
| True | 0.80 | 0.25 | **Hurt** — a correct answer pushed the wrong way |
| False | 0.90 | 0.78 | Barely moved — still confidently wrong |

The tree is not a uniform improvement. Some trees contain misleading children, and the
hand-set transition numbers (D12) may be too strong or too weak.

## 3b. Llama-3-8B on Kaggle — the paper's confidence method

Run on Kaggle's free GPUs with **Llama-3-8B-Instruct** (one of the paper's two models), reading
real True/False token probabilities. Calibration fit on the fit half, tested once on the test
half (304 segments, 49 false, after removing list openers — D26). Every variant is scored on the
same sentences and all are reported (D28).

| What's scored | AUROC |
|---|---|
| Llama's raw confidence | **0.670** |
| 5-bucket table only | 0.420 |
| 5-bucket table + tree | 0.499 |
| Smooth curve only (D27) | 0.670 — same as raw; a monotone curve never reorders |
| **Smooth curve + tree** | **0.588** |

**Headline: in our setup, the belief tree lowers accuracy (0.670 → 0.588).** This is not yet a
faithful reproduction; three reasons below, all found by inspecting the data and comparing with
the paper's own published code and trees.

### Why — what the investigation found

**1. The 5-bucket table broke on small data.** With 53 false examples over 5 buckets, it learned
that *very low* confidence means *true* (bucket 0: 18 true vs 3 false). Cause: non-claims
(list openers — now removed) and sentences that need context. The smooth curve fixes this part.

**2. Sentences that need context can't be judged alone.** 84 test sentences start with
"This / They / It / However…" ("They are typically located on the wings…").

| | Sentences | Raw AUROC | Curve + tree AUROC |
|---|---|---|---|
| Needs context | 84 (12 false) | 0.399 — worse than a coin flip | 0.361 |
| Stands alone | 220 (37 false) | **0.745** | 0.667 |

**3. Llama over-decomposes, and decomposition uses the strictest rule.** Llama split **297 of
304** sentences into ~3.5 "sub-facts" each, true and false alike. Decomposition says *the parent is
true only if every sub-fact is true*, so one noisy sub-fact score drags the sentence down. Sub-facts
are often meaningless or invented:

> "The question is, who shaves the barber?" → "There is a question." / "There exists a barber."
>
> "As of now, OpenAI has not released GPT-4 yet." → adds "OpenAI has released GPT-3" — not in the
> original sentence.

Keeping only some children (curve calibration): decomposition children only 0.601; premise
children only 0.641; full tree 0.588. The NLI labels were *not* the problem — they agreed with
Llama's intent (all 17 "contradicting" premises labelled contradiction).

### Comparison with the paper's own code and trees

From the official repo (`UCSB-NLP-Chang/BTProp`):

| | Paper (FELM trees, ChatGPT) | Ours (Llama) |
|---|---|---|
| Decomposition | 390 expansions (26%) | 297 (98%) |
| Premises ("logical relation") | 679 (46%) | ~7 |
| Correction ("perturbation") | 411 (28%) | ~7 |

- **Decomposition prompt:** theirs is long, with worked examples — including one sentence that
  stays a single claim and one with no checkable claim — and demands full names, no pronouns, no
  overlapping claims. Ours was one loose instruction with no examples.
- **Strategy choice:** they ask the LLM whether to use premises, correction, or both. We run both
  (D8) — but decomposition almost always fired first, so this rarely mattered.
- **Data:** they evaluate on a **human-preprocessed** FELM-Science file
  (`felm_science_preprocess_v4.json`, not public) whose statements are already rewritten to stand
  alone (e.g. "If you … swallow a few watermelon seeds …, there is no need to worry." → "Swallowing
  a few watermelon seeds while eating the fruit … does not require any worry."). We use raw FELM
  segments.

**So our trees are not the paper's trees yet.** Next step: adopt their prompts and make sentences
stand alone before building trees.


## 3c. Llama-3-8B, the paper's own method + stand-alone sentences (D29, D30)

Second Kaggle run: the paper's prompts and tree rules, every sentence first rewritten to stand
alone. Same split: calibration fit on 291 sentences, tested once on 304 (49 false).

**Stand-alone rewriting:** 385 of 594 sentences rewritten; 122 proposed rewrites rejected by the
safety check (original kept). Examples:
- kept: "No, WiFi generally has a longer range than Bluetooth." → "WiFi generally has a longer
  range than Bluetooth."
- kept: "The distance between the slits is…" → "The distance between Young's two slits is…"
- rejected, correctly: "Yes, there can be an explosion without fire." → a different sentence
  about causes of explosions.
- rejected, too strictly: "They code for traits…" → "Genes code for traits…". The check is
  conservative: when unsure, it keeps the original.

| What's scored | First run (3b) | This run | 95% range (bootstrap) |
|---|---|---|---|
| Llama's raw confidence | 0.670 | **0.745** | 0.67–0.81 |
| 5-bucket table only | 0.420 | 0.635 | 0.54–0.73 |
| 5-bucket table + tree | 0.499 | 0.678 | 0.58–0.77 |
| Smooth curve only | 0.670 | 0.745 | (same as raw) |
| **Smooth curve + tree** | 0.588 | **0.741** | 0.65–0.82 |

**What this shows:**
- Stand-alone sentences were the biggest single fix: raw AUROC 0.670 → 0.745.
- The tree no longer hurts (was −0.08), but does not clearly help: curve + tree minus raw is
  −0.004, with a bootstrap range of −0.05 to +0.04 (2,000 resamples of the test sentences) — no
  real difference. With the table, the tree adds +0.04 (range −0.04 to +0.13), also not
  significant.
- 50 sentences got no children (nothing checkable to expand); 254 got a tree.
- Against the paper's own Llama-3 numbers (table in "Comparison with the paper" at the end of
  this file), the *pattern* reproduces: AUROC about flat, AUC-PR and F1 clearly up. Remaining
  absolute gap: depth 1 (D16), automatic instead of hand-cleaned data, a stricter cross-fitted F1,
  and one test set of 49 false sentences, so differences under ~0.05 cannot be told apart from
  chance.

## 3d. Our extension 1 — one graph per answer, loopy BP (D32, D33)

Same 304 test sentences, same trees and calibration as 3c; only the links between sentences of
the same answer are new. Run on the laptop GPU (RTX 4050) from the saved Llama answers.

- 61 answers, **168 links** between sentences: 96 contradiction, 53 entailment, 15 reverse
  entailment, 4 equivalence. 16 of the 61 answer graphs had real loops (32 runs: 16 answers ×
  2 calibrations).
- **Convergence: 122 of 122 runs converged** (all 32 runs on looped graphs too), at most 76
  rounds.

| What's scored | Tree (paper) | Graph (ours) |
|---|---|---|
| 5-bucket table | 0.678 | **0.696** |
| Smooth curve | **0.741** | 0.727 |

Only answers that got at least one link (231 sentences, 33 false): table 0.675 → 0.718, curve
0.783 → 0.772.

**What this shows:** no clear gain. Graph minus tree with the curve is −0.014 (bootstrap range
−0.07 to +0.04); with the table it is +0.02. Neither is beyond chance. The likely culprit is the
links themselves: 96 of 168 are "contradiction", far more than two sentences of one ChatGPT
answer really contradict each other. The NLI model tends to call two different facts about one
topic a contradiction (known weakness 4). Loopy BP itself behaved well: it always settled, and
on trees it matches the exact math. **Next step if time allows:** keep a contradiction link only
when NLI is confident, or only entailment links, decided on the fit half — not the test half.

## 3e. Our extension 2 — cheap surrogate confidence scores (D34)

812 LLM-scored nodes (304 sentences + 508 premises/claims). Each node's score predicted by a
surrogate that never saw its answer.

**How close to Llama (mean absolute error):** surrogate 0.247 vs. always guessing the average
0.258. It learned only a little — hashed words carry little of what Llama knows.

| Llama scores replaced | Any node: curve AUROC | Children only: curve AUROC | Calls saved (children only) |
|---|---|---|---|
| 0% | 0.741 | 0.741 | 0 of 812 |
| 25% | 0.727 ± 0.005 | 0.744 ± 0.006 | 127 |
| 50% | 0.700 ± 0.016 | 0.748 ± 0.010 | 254 |
| 75% | 0.677 ± 0.023 | 0.751 ± 0.012 | 381 |
| 100% | 0.627 | **0.757** | 508 (63%) |

(With the 5-bucket table, every replacement lowers AUROC: 0.678 → 0.553 any node, → 0.609
children only.)

**What this shows:**
- Replacing a sentence's *own* score hurts steadily — that score is the main evidence.
- Replacing only the children's scores (63% of the confidence calls) **did not lower AUROC** in
  this retrospective test with the curve (0.741 → 0.757, within chance). No call was actually
  skipped at run time; a live test is Phase 16. Honest reading: the surrogate's guesses sit
  near the average, so children then carry little evidence — which tells us the children's real
  Llama scores were adding little anyway (matches 3c: tree ≈ raw).
- Only confidence calls are saved; generating premises and corrections still costs LLM calls.

## 3f. All metrics, and the graph with better links (D35, D36)

304 test sentences, 49 false, 61 answers. Positive class = false. Random guessing gives
AUC-PR 0.161.

| Variant | AUROC | AUC-PR | F1 |
|---|---|---|---|
| Llama raw confidence | 0.745 | 0.329 | 0.371 |
| Paper's tree (curve) | 0.741 | 0.403 | 0.439 |
| Graph, all links (curve) | 0.727 | 0.429 | 0.420 |
| **Graph, no contradiction links (curve)** | **0.773** | **0.475** | 0.438 |
| Paper's tree (table) | 0.678 | 0.362 | 0.393 |
| Graph, no contradiction links (table) | 0.744 | 0.413 | **0.483** |

The rule was chosen on the fit half (D35); 72 links on the test half, all 122 loopy-BP runs
converged (5 answers had loops: 10 runs over the 2 calibrations).

**How sure (paired cluster bootstrap, 2,000 resamples of whole answers, D39):**

| Comparison | Difference | 95% interval | Share of resamples above 0 |
|---|---|---|---|
| Graph vs tree, AUROC | +0.032 | −0.014 to +0.075 | 89% |
| Graph vs raw, AUROC | +0.028 | −0.047 to +0.092 | 74% |
| Graph vs tree, AUC-PR | +0.072 | −0.044 to +0.196 | 81% |
| Graph vs raw, AUC-PR | +0.146 | −0.021 to +0.275 | 95% |
| Tree vs raw, AUC-PR | +0.074 | −0.038 to +0.186 | 89% |

*Corrected in Phase 9:* this table previously gave the bootstrap mean difference (e.g. +0.131)
instead of the difference on the full data (+0.146). Reproduce with
`uv run python scripts/compare_variants.py --frozen pilot-2026-12`.

**What this shows:** with contradiction links removed, our answer-level graph is the best
variant on every metric with the curve calibration. The gains point the same way throughout
but **every 95% interval includes zero**, so none is statistically established; "graph vs raw,
AUC-PR" comes closest. 49 false sentences is a small test. Honest summary: *a consistent
direction, suggestive but not established on this one dataset.* This run is now the exploratory
pilot of the journal plan (D38).

## 3g. Loopy BP versus exact inference as loops increase (D37)

Synthetic study, 200 random 10-node graphs per setting, exact answer by brute force over all
1,024 assignments. Cycles = extra edges beyond a spanning tree.

| Cycles | Mean error, mixed links | Mean error, strong links | Converged (no damping) |
|---|---|---|---|
| 0 (tree) | 0.000 | 0.000 | 100% |
| 1 | 0.023 | 0.096 | 100% |
| 3 | 0.094 | 0.159 | 99.5% / 100% |
| 6 | 0.125 | 0.171 | 100% |
| 10 | 0.148 | 0.193 | 100% |

**What this shows:** loopy BP is exact on trees and its error grows steadily with the number of
loops; the worst single marginal was off by 0.85. Convergence was never the problem (at least
99.5% undamped; damping 0.5 was no better, at least 97%, and took about twice as many rounds).
On our real data, 26 of the 31 linked test answers are loop-free (exact) and 5 have cycles, so
the answer-graph gain in 3f comes mostly from linking sentences; the loopy part is needed for
the minority with cycles and its approximation error would matter on denser graphs.

## 4. Known weaknesses of these numbers

1. **Typed-out confidence, not logprobs.** Fixed by the Llama-3-8B run on Kaggle (D22).
2. **Transition numbers are guesses** (D12), not learned.
3. **Shallow trees** — depth 1, one correction sample (D16).
4. **NLI quirk** — unrelated pairs sometimes labelled "contradiction" (D10), which can add
   false evidence against a claim.
5. **One small dataset** — FELM-Science only; the paper also uses WikiBio-GPT3 and FactCheckGPT.

## Comparison with the paper

| FELM-Science, Llama-3-8B-Instruct | AUROC | AUC-PR | F1 |
|---|---|---|---|
| **Paper** (Table 3): Prior confidence | 76.1 | 38.2 | 44.0 |
| Paper: SelfCheckGPT (best baseline on AUROC) | 77.8 | 39.5 | 49.1 |
| Paper: **BTProp** (depth 2) | **77.8** | **48.2** | **51.3** |
| **Ours**: raw confidence | 74.5 | 32.9 | 37.1 |
| Ours: BTProp reproduction (depth 1) | 74.1 | 40.3 | 43.9 |
| Ours: answer graph (extension 1) | 77.3 | 47.5 | 43.8 |

| Gain over plain confidence | AUROC | AUC-PR | F1 |
|---|---|---|---|
| Paper: BTProp | +1.7 | +10.0 | +7.3 |
| Ours: BTProp reproduction | −0.4 | +7.4 | +6.8 |
| Ours: answer graph | +2.8 | +14.6 | +6.7 |

The *pattern* of the paper's gain reproduces: BTProp barely moves AUROC (+1.7 in the paper, −0.4
here) but clearly improves AUC-PR and F1 (+10.0 / +7.3 in the paper; +7.4 / +6.8 here). Absolute
numbers are not directly comparable: the paper uses its full hand-cleaned FELM-Science file and
depth-2 trees; we use our cleaned version's 304-sentence test half, depth 1, and a cross-fitted F1
cut-off (the paper searches for the F1-optimal threshold on the same data, which is more
favourable). Our answer graph reaches AUROC and AUC-PR within about one point of the paper's
BTProp, but that is a different test set, not a like-for-like win. The "3–9% over the best
baseline" in the paper is an average over datasets and backbones; on Llama-3 and FELM-Science its
AUROC equals SelfCheckGPT's (77.8).

## 3h. Pilot analyses — what explains the graph gain? (Phases 11–13, D44, D49, D52)

All on the pilot test half (304 sentences, 49 false, 61 answers), replayed from shards that
reproduce the frozen pilot exactly; strengths fitted on the fit half. Curve calibration. Files:
`results/frozen/pilot-2026-12/analyses/`. These are development diagnostics, not final claims.

**Controls (Phase 11).** AP; interval = paired 95% vs trees.

| Variant | AP | vs trees |
|---|---|---|
| Trees (BTProp) | 0.403 | — |
| Real links, no contradiction | 0.475 | +0.072 (−0.044, +0.196) |
| Same links shuffled within the answer (50 seeds) | 0.476 ± 0.012 | 58% of seeds ≥ real |
| Links' one-sided effects only, no coupling | 0.403 | +0.001 (−0.046, +0.040) |
| Links reversed (parent ↔ child) | 0.363 | −0.040 (−0.106, +0.037) |
| All links, reversed | 0.301 | −0.102 (−0.169, −0.025) |
| Exact inference instead of loopy BP | 0.461 | +0.058 (−0.044, +0.166) |

Loopy vs exact on the 16 / 5 cyclic answers: largest error 0.058 / 0.024 (curve; 0.255 with the
5-bucket table), 4 / 0 ranking changes. Duplicating a sentence 1, 2, 4 times moves its score by
0.07, 0.11, 0.14 on average (up to 0.52). Flipping 10 / 20 / 40% of link labels: AP 0.466 /
0.444 / 0.433.

**Link factors (Phase 12).** Strengths fitted on the fit half by exact likelihood:
entailment λ = 4.99 (4.51–5.40), equivalence 1.81 (0–4.65), **contradiction 0 (0–0)**.

| Variant | AP | vs trees |
|---|---|---|
| Old tables, no contradiction | 0.475 | +0.072 (−0.044, +0.196) |
| Order-invariant, hard labels, λ = 3 | 0.356 | −0.047 (−0.125, +0.025) |
| Order-invariant, soft labels, λ = 3 | 0.359 | −0.044 (−0.117, +0.016) |
| Order-invariant, soft, fitted λ | 0.386 | −0.017 (−0.065, +0.026) |
| … same with coupling removed | 0.387 | −0.016 (−0.049, +0.012) |
| Independent fusion (no graph) | 0.399 | −0.004 (−0.124, +0.109) |
| Answer-level pooling (no graph) | 0.415 | +0.012 (−0.116, +0.145) |

**Semantic entropy (Phase 13).** 74 sentences have 5 correction samples (12 false). Entropy
alone: AP 0.173 (chance 0.162), AUROC 0.478. P(True) 0.361; their fusion 0.259; graph 0.475;
graph + entropy 0.502 (12 false sentences: not interpretable).

**What this shows:** the pilot's graph gain does not come from NLI identifying which sentences
support each other. Random links of the same kind do as well (a weak check: see §6); the gain needs the coupling but
vanishes when the link factor no longer depends on which sentence is called "parent", and an
order-invariant graph with fitted strengths is no better than its own no-coupling control. NLI
contradictions carry no usable evidence (fitted λ = 0). Five-sample entropy carries no signal
here. Loopy BP itself is accurate on these graphs.

## 3i. Depth 2 (R2) — the BTProp depth, with fit-half trees (D49 confirmed)

R2: all 123 FELM-Science answers at depth 2 on Kaggle (Llama-3-8B-Instruct, 2× T4): 5,361 nodes
(9.0 per sentence), 12,270 LLM calls, 22,472 NLI pairs, 0 failures, 0 trees at the 30-node cap,
about 11.1 GPU-hours. Split into fit / test by the frozen answer IDs. Strengths fitted on fit-half
trees; everything else on the test half (304 sentences, 49 false). Curve calibration. Files:
`results/frozen/r2-felm-science-d2/`.

| | Depth 1 (pilot) | Depth 2 (R2) |
|---|---|---|
| Raw Llama confidence, AP / AUROC | 0.329 / 0.745 | 0.329 / 0.745 |
| BTProp tree | 0.403 / 0.741 | 0.384 / 0.725 |
| Graph, no contradiction (old tables) | 0.475 / 0.773 | 0.413 / 0.763 |
| Graph − tree, AP (95%) | +0.072 (−0.044, +0.196) | +0.030 (−0.047, +0.117) |

Strengths fitted on fit-half trees: entailment λ = 3.14 (2.64–3.57), equivalence 1.06 (0–2.82),
**contradiction 0 (0–0)**.

| Variant (depth 2) | AP | vs trees |
|---|---|---|
| Trees | 0.384 | — |
| Old tables, no contradiction | 0.413 | +0.030 (−0.047, +0.117) |
| Same links shuffled (50 seeds) | 0.424 ± 0.008 | 92% of seeds ≥ real |
| One-sided effects only | 0.384 | −0.000 (−0.028, +0.031) |
| All links reversed | 0.302 | −0.082 (−0.147, −0.015) |
| Order-invariant, soft, fitted | 0.376 | −0.008 (−0.053, +0.031) |
| … same, coupling removed | 0.375 | −0.009 |
| Answer-level pooling (no graph) | 0.412 | +0.028 (−0.131, +0.194) |

Loopy vs exact: largest error 0.055 (all links) / 0.014 (no contradiction), at most one ranking
change. Duplicating a sentence 1 / 2 / 4 times moves its score by 0.06 / 0.09 / 0.12 on average,
up to 0.90. Link noise 10 / 20 / 40%: AP 0.410 / 0.402 / 0.398.

**What this shows:** depth 2 does not improve BTProp here (AP 0.403 → 0.384), and every pilot
finding holds with proper development data: random links do as well as NLI's, the gain needs
order-dependent tables, an order-invariant graph with fitted strengths equals its own
no-coupling control, plain answer pooling matches the graph, and NLI contradictions get zero
weight. Loopy BP is accurate; double counting of repeated claims is large.

## 4. Held-out results — the locked protocol (confirmatory, D56, D60)

Scored once, by `scripts/score_protocol.py --mode confirmatory`, after all four Kaggle stages
were recorded. Files: `results/frozen/heldout-results/`. Depth-1 trees, curve calibration
transferred from FELM-Science, no answers removed (177 FELM-wk, 90 Factcheck-Bench).

**Confirmatory comparisons** — mean AP difference over the four cells, pooled paired cluster
bootstrap (2,000 resamples), Holm across C1–C4:

| | Comparison | Difference | 95% interval | p (Holm) | Holds |
|---|---|---|---|---|---|
| C1 | Graph − Trees | +0.004 | −0.007, +0.013 | 1.000 | No |
| C2 | Graph − Shuffled graph | −0.003 | −0.008, +0.001 | 1.000 | No |
| C3 | Graph − Answer pooling | +0.060 | +0.028, +0.089 | < 0.001 | Yes |
| C4 | Trees − SelfCheckGPT-NLI | −0.006 | −0.063, +0.050 | 1.000 | No |

**Per method and cell** (AP / AUROC; random AP = false rate):

| Method | FELM-wk, Llama | FELM-wk, Qwen | Factcheck-Bench, Llama | Factcheck-Bench, Qwen |
|---|---|---|---|---|
| False rate | 0.29 | 0.29 | 0.46 | 0.46 |
| Raw P(True) | 0.332 / 0.557 | 0.429 / 0.626 | 0.642 / 0.680 | 0.638 / 0.704 |
| Trees | 0.354 / 0.593 | 0.426 / 0.613 | 0.659 / 0.696 | 0.613 / 0.705 |
| Graph | 0.349 / 0.589 | 0.410 / 0.601 | 0.676 / 0.709 | 0.632 / 0.710 |
| Shuffled graph (mean of 50) | 0.349 / 0.589 | 0.421 / 0.603 | 0.676 / 0.708 | 0.631 / 0.709 |
| Answer pooling | 0.275 / 0.476 | 0.356 / 0.547 | 0.607 / 0.659 | 0.586 / 0.695 |
| SelfCheckGPT-NLI | 0.424 / 0.646 | 0.486 / 0.681 | 0.577 / 0.652 | 0.588 / 0.638 |

**Per cell (S1, secondary, uncorrected)** — AP difference and 95% interval:

| | FELM-wk, Llama | FELM-wk, Qwen | Factcheck-Bench, Llama | Factcheck-Bench, Qwen |
|---|---|---|---|---|
| C1 Graph − Trees | −0.005 (−0.024, +0.009) | −0.016 (−0.031, +0.000) | +0.017 (+0.003, +0.034) | +0.018 (+0.002, +0.031) |
| C2 Graph − Shuffled | −0.000 (−0.004, +0.002) | −0.011 (−0.029, +0.002) | +0.000 (−0.000, +0.001) | +0.000 (+0.000, +0.001) |
| C3 Graph − Pooling | +0.073 (+0.026, +0.126) | +0.054 (−0.004, +0.111) | +0.069 (+0.033, +0.106) | +0.045 (+0.002, +0.073) |
| C4 Trees − SelfCheckGPT | −0.070 (−0.155, +0.011) | −0.060 (−0.168, +0.037) | +0.082 (−0.011, +0.172) | +0.025 (−0.065, +0.127) |

**Reading, by the protocol's rules (§6):**
- **C1 does not hold.** The development gain (+0.072) does not replicate; the pooled interval
  is narrow (−0.007 to +0.013), well below the 0.09 the study was powered to detect. Per cell
  the sign differs by dataset: slightly negative on FELM-wk, slightly positive on Factcheck-Bench.
- **C2 does not hold.** Real NLI links and randomly rewired links give the same AP in every
  cell (largest difference 0.011). As C2 holds no more than C1, no gain is attributed to the links.
  **Correction (D62, 2026-12-14):** this agreement is not evidence that the links are useless. The
  shuffle keeps each sentence's number of links, so it can change only 8 of the 68 linked held-out
  answers. See §6.
- **C3 holds, but the comparator is weak.** Answer pooling scores below raw P(True) in every
  cell (AUROC 0.476 on FELM-wk / Llama). Since the graph equals the trees (C1), C3 shows that
  this pooling control underperforms its own input, not that the graph adds value.
  *Exploratory diagnosis (after the results):* the fitted coefficients have the expected signs;
  35% of FELM-wk answers have one sentence, for which the "other sentences" features are set to
  0 (logit of 0.5), and the answer-length feature shifts whole answers. Both add answer-level
  noise to a sentence ranking.
- **C4 does not hold.** BTProp's trees and SelfCheckGPT-NLI are level overall: SelfCheckGPT
  ahead on FELM-wk, trees ahead on Factcheck-Bench. Our SelfCheckGPT is the NLI variant with 10
  samples, not the prompt variant with 20 that BTProp compared against.
- **Descriptive (not tested):** trees − raw P(True) is +0.022, −0.003, +0.017, −0.025 AP across
  the four cells; BTProp's own gain over the verifier's confidence is small and inconsistent on
  held-out data.

## 5. Held-out results — secondary analyses (protocol §7, D61)

Pre-specified, reported whatever the result, none confirmatory. Files:
`results/frozen/heldout-secondary/` (inputs identical to §4 by checksum). S8 (human
audits) needs two annotators.

**S2 — in-domain calibration.** The curve refitted on each held-out dataset's fit half (per
verifier), C1–C4 on the 88 + 45 test-half answers:

| | Difference | 95% interval | p (Holm) |
|---|---|---|---|
| C1 Graph − Trees | +0.008 | −0.015, +0.026 | 1.000 |
| C2 Graph − Shuffled | −0.002 | −0.008, +0.002 | 1.000 |
| C3 Graph − Pooling | +0.138 | +0.065, +0.191 | < 0.001 |
| C4 Trees − SelfCheckGPT-NLI | +0.016 | −0.057, +0.088 | 1.000 |

Same reading as §4. Pooling is worse here (AUROC 0.32 and 0.36 on FELM-wk: below chance), and
trees fall below raw P(True) in three of four cells when the curve is fitted on 45–88 answers.

**S3 — further controls** (all confirmatory answers, curve, no-contradiction links, AP):

| Cell | Trees | Graph | Unary-only | Reversed | Forest | Shuffled seeds ≥ real |
|---|---|---|---|---|---|---|
| FELM-wk, Llama | 0.354 | 0.349 | 0.356 | 0.349 | 0.349 | 62% |
| FELM-wk, Qwen | 0.426 | 0.410 | 0.420 | 0.418 | 0.410 | 84% |
| Factcheck-Bench, Llama | 0.659 | 0.676 | 0.662 | 0.674 | 0.676 | 66% |
| Factcheck-Bench, Qwen | 0.613 | 0.632 | 0.619 | 0.630 | 0.633 | 52% |

Order-invariant soft links with **strengths fitted on the fit half**, scored on the test half
(AP vs Trees): −0.001, +0.025, +0.019, +0.005 (FELM-wk Llama, FCB Llama, FELM-wk Qwen, FCB
Qwen); their unary-only version −0.000, +0.005, +0.016, +0.005. Fitted entailment strength
≤ 0.13 on three fit halves and 12.6 on Factcheck-Bench · Llama. Independent fusion (−0.08 to
−0.18) and answer pooling (−0.07 to −0.19) fall below the trees on every test half.

*Reading:* where the graph moves AP at all (Factcheck-Bench, +0.02), shuffled, reversed and
cycle-free versions move it just as much, and with fitted strengths the one-sided effects
account for most of it. Nothing here ties the effect to which sentences the NLI model links, but
the shuffled column says little: that control rarely changes a graph (D62, §6).

**S4 — mechanism checks.**
- *Loopy vs exact:* with no-contradiction links each cell has 1–2 cyclic answers; loopy BP is
  within 0.046 of exact and changes no ranking. With every NLI label (`any`), 8–19 cyclic
  answers, errors up to 0.25, rankings change in up to 5 answers.
- *Duplicates:* copying a sentence 1, 2, 4 times moves its score by 0.08, 0.12, 0.15 on average
  (max 0.72). The graph treats copies as independent evidence: a known weakness of the model.
- *Link-label noise:* flipping 10, 20, 40% of the labels changes AP by at most 0.007, which is
  further evidence that AP does not depend on which links are present.

**S6 — seed variability** (first 20 FELM-wk test answers, Llama, three generations; 56
sentences, 33 false). Raw P(True) is identical across generations (the confidence prompt is
deterministic). Per-sentence SD: trees 0.053, graph 0.059 (max 0.27–0.28). AP range across
generations: 0.013 for both. Graph − Trees per generation: +0.014, −0.011, +0.005. On this
subset the per-cell C1 effects (−0.016 to +0.018) are the size of regeneration noise.

**S7 — development data** (FELM-Science test half, 61 answers, false rate 16%; development
numbers, never claims):

| Method (AP / AUROC) | Llama d1 | Qwen d1 | Llama d2 |
|---|---|---|---|
| Raw P(True) | 0.329 / 0.745 | 0.360 / 0.750 | 0.329 / 0.745 |
| Trees | 0.403 / 0.741 | 0.438 / 0.728 | 0.384 / 0.725 |
| Graph | 0.475 / 0.773 | 0.492 / 0.749 | 0.413 / 0.763 |
| Shuffled graph | 0.476 / 0.779 | 0.501 / 0.755 | 0.424 / 0.769 |
| Answer pooling | 0.415 / 0.710 | 0.447 / 0.739 | 0.412 / 0.701 |
| SelfCheckGPT-NLI | 0.249 / 0.622 | 0.220 / 0.505 | 0.249 / 0.622 |

Graph − Trees: +0.072, +0.053, +0.030 (all intervals include 0). Graph − Shuffled: −0.001,
−0.009, −0.010. Even on the development data, where the graph gain was found, shuffled links
did as well as real ones for both verifiers and both depths. (The shuffle can change only 10 of
the 31 linked answers here; §6.)
*SelfCheckGPT with Qwen at chance:* checked before use. Every answer has 10 non-empty samples.
The weak answers are the ones in the six shards rebuilt under D59 (AUROC 0.435 there, 0.720
elsewhere), but Llama's independent samples score the same answers at chance too (0.503 vs
0.870), and both verifiers' raw P(True) is normal on them (0.72–0.75). These answers are hard
for sampling consistency; the data is not at fault.

**S5 — semantic entropy** (per sentence: Llama writes one question about the sentence's key
fact and answers it 10 times; the answers are clustered by two-way entailment with DeBERTa-v3-large
NLI; 0 sentences missing):

| Cell | Semantic entropy AP / AUROC | Trees AP / AUROC | Trees − SE (AP) |
|---|---|---|---|
| FELM-wk · Llama (487 sentences) | 0.297 / 0.492 | 0.354 / 0.593 | +0.056 (−0.009, +0.140), p = 0.087 |
| Factcheck-Bench · Llama (269 sentences) | 0.553 / 0.586 | 0.659 / 0.696 | +0.106 (+0.002, +0.213), p = 0.044 |

Semantic entropy is at chance on FELM-wk (AUROC 0.49) and weak on Factcheck-Bench. Trees beat
it in both cells (one interval just excludes 0; unadjusted, secondary). We have not tested
why. Our version uses one generated question per sentence and a small verifier, so this is not a
verdict on the original method. Outputs: `results/frozen/heldout-secondary/s5_semantic_entropy/`.

**Figures** (`scripts/make_paper_figures.py` → `docs/figures/paper/`): `confirmatory_forest`,
`method_ap_by_cell`, `shuffled_vs_real`, `dev_vs_heldout`.

## 6. Random-placement control (exploratory, D62)

Added on 2026-12-14, after all held-out scores were known. Not in the protocol; never
confirmatory. Script: `scripts/random_placement_control.py`. Outputs:
`results/frozen/heldout-secondary/x1_random_placement/`.

**Why.** The planned shuffle (C2) keeps every sentence's number of links. An answer with one link
therefore always gets the same graph back, and most linked answers have one link. The *reach* of a
control is the number of linked answers whose graph it can change. *Random placement* puts the same
number of links, with the same labels, on sentence pairs drawn uniformly (50 seeds).

| Data | Linked answers | With one link | Shuffle can change | Random placement can change |
|---|---|---|---|---|
| FELM-wk | 49 of 177 | 37 | 6 | 41 |
| Factcheck-Bench | 19 of 90 | 13 | 2 | 15 |
| FELM-Science test half | 31 of 61 | — | 10 | 30 |

**Result** (AP; curve, no-contradiction links):

| Cell | Trees | Real links | Random placement (mean) | Real − random | Seeds ≥ real |
|---|---|---|---|---|---|
| FELM-wk, Llama | 0.354 | 0.349 | 0.345 | +0.004 | 28% |
| FELM-wk, Qwen | 0.426 | 0.410 | 0.418 | −0.008 | 74% |
| Factcheck-Bench, Llama | 0.659 | 0.676 | 0.666 | +0.010 | 4% |
| Factcheck-Bench, Qwen | 0.613 | 0.632 | 0.626 | +0.005 | 20% |

| Pooled | Real − random | Random − Trees |
|---|---|---|
| Held-out, four cells | +0.003 (−0.006, +0.010) | +0.001 (−0.007, +0.009) |
| Development, Llama d1 and Qwen d1 | +0.027 (−0.018, +0.059) | +0.035 (−0.043, +0.132) |

**Reading.** C1 is unaffected: the graph gives no reliable gain over the trees. Whether the NLI
links carry information is **open**. With a control that works, real links are still not reliably
better than random ones, but the statement "random links do as well" is also not shown: the real
graph is ahead in three of four cells. Any advantage on Factcheck-Bench needs new data to confirm.

## 7. Check on the BTProp authors' own trees (exploratory, D65)

Development data; not in the protocol. The authors' labelled FELM-Science file (D63) with the
GPT-3.5 confidences and depth-2 trees published in their repository: 125 answers, 618 sentences,
98 false. Their emission table, nothing fitted. Script: `scripts/check_authors_trees.py`. Output:
`results/frozen/heldout-secondary/x2_authors_trees/`.

| AUROC / AP | Paper, Table 3 | Recomputed here |
|---|---|---|
| GPT-3.5 confidence | 75.5 / 37.2 | 75.6 / 37.2 |
| GPT-3.5 BTProp, code as released | 79.1 / 52.3 | 78.3 / 43.1 |
| GPT-3.5 BTProp, correction evidence 0.8 / 0.2 | 79.1 / 52.3 | 78.8 / 51.3 |

- **Same inference.** Trees built and scored by our code and by the authors' `HMMTreeNode` class
  give the same probability for every sentence (largest difference 7e-12).
- **Correction evidence.** The authors' configuration holds separate values for corrections
  (0.8 if true, 0.2 if false), but the released code never reads them. With them, which is what
  our pipeline has always used, the result is close to the paper's. The first author confirmed by
  e-mail (17 Dec 2026) that the paper used them (its appendix, p. 12) and that the released code has
  a bug from refactoring, which they plan to fix (D66).
- **Trees minus confidence, AP:** +0.141 (+0.014, +0.257) with the correction evidence; +0.059
  (−0.034, +0.151) as released.

**Our Llama depth-2 trees with the same table** (all 123 answers, 595 sentences, 102 false):
confidence 73.4 / 37.0, trees 73.8 / 38.8, AP gain +0.017 (−0.066, +0.092). The paper reports
76.1 / 38.2 and 77.8 / 48.2 for Llama.

**Reading.** Our inference is not the reason our BTProp scores are lower. Our confidence AP is close
to the paper's, but our Llama trees add much less. The remaining candidates are the sentences (our
rewrites against theirs) and tree generation. Running our generator on their 618 sentences would
tell the two apart. Until then, C1 is a result about *our* trees.
