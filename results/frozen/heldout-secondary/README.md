# Held-out results — secondary analyses (Phase 19)

Pre-specified secondary analyses of `docs/protocol.md` §7, run on 2026-12-09 after the
confirmatory results were frozen (`results/frozen/heldout-results/`, D60). `manifest.json` pins
the code commit, the commands, the checksum of every output, and the checksum of every input
run's `index.json`. The input checksums equal the confirmatory ones. Nothing here is
confirmatory. Reading: `docs/project-log/05-results.md` §5, decision D61.

| Folder / file | Analysis | Data |
|---|---|---|
| `s2_indomain/` | S2: curve fitted on each held-out dataset's fit half (per verifier), C1–C4 on the test half | 88 FELM-wk + 45 Factcheck-Bench test answers |
| `s3s4_controls/` | S3 controls (unary-only, reversed, forest) and S4 mechanism checks (exact vs loopy, duplicates, link noise) | all 177 + 90 confirmatory answers |
| `s3_link_factors/` | S3: order-invariant soft links with strengths fitted on the fit half, scored on the test half; independent fusion; answer pooling | fit/test halves of the split files |
| `s6_seed_variability.json` | S6: first 20 FELM-wk test answers, Llama, three generations | 56 sentences |
| `development/` | S7: FELM-Science test half (development data); Llama d1, Qwen d1 pooled; Llama d2 per cell | 61 answers |
| `s5_semantic_entropy/` | S5: semantic entropy vs Trees, Llama cells (own `manifest.json`, added 2026-12-11) | 177 + 90 answers |
| `x1_random_placement/` | Exploratory, **not pre-specified** (D62): links placed on random sentence pairs, and how many graphs each control can change (own `manifest.json`, added 2026-12-14) | 177 + 90 answers; FELM-Science test half |
| `x2_authors_trees/` | Exploratory, **development data** (D65): the BTProp authors' GPT-3.5 trees scored with our code; aggregates only (own `manifest.json`) | 125 answers |

S8 (human audits) needs two annotators.

**Read the "Shuffled" numbers below with D62:** that control can change only 8 of the 68 linked
held-out answers, so agreement with the real graph is not evidence about the links.

## Headline numbers

**S2, in-domain calibration (pooled, test halves):** Graph − Trees +0.008 (−0.015, +0.026);
Graph − Shuffled −0.002 (−0.008, +0.002); Graph − Pooling +0.138 (+0.065, +0.191); Trees −
SelfCheckGPT-NLI +0.016 (−0.057, +0.088). Same conclusions as with the transferred calibration.

**S3, controls (curve, no-contradiction links, AP):**

| Cell | Trees | Graph | Unary-only | Reversed | Forest | Shuffled ≥ real |
|---|---|---|---|---|---|---|
| FELM-wk · Llama | 0.354 | 0.349 | 0.356 | 0.349 | 0.349 | 62% of seeds |
| FELM-wk · Qwen | 0.426 | 0.410 | 0.420 | 0.418 | 0.410 | 84% |
| Factcheck-Bench · Llama | 0.659 | 0.676 | 0.662 | 0.674 | 0.676 | 66% |
| Factcheck-Bench · Qwen | 0.613 | 0.632 | 0.619 | 0.630 | 0.633 | 52% |

**S3, fitted link strengths (test halves, AP vs Trees):** soft links with fitted strengths
−0.001 / +0.025 / +0.019 / +0.005 (FELM-wk Llama, FCB Llama, FELM-wk Qwen, FCB Qwen); the
unary-only version −0.000 / +0.005 / +0.016 / +0.005. The fitted entailment strength is ≤ 0.13
on three fit halves (the data sets the links to almost nothing) and 12.6 on Factcheck-Bench ·
Llama. Independent fusion −0.08 to −0.18 and answer pooling −0.07 to −0.19 vs Trees.

**S4, mechanism:** with no-contradiction links, 1–2 cyclic answers per cell, loopy BP within
0.046 of exact, no ranking changes. With every NLI link (`any`), 8–19 cyclic answers, error up
to 0.25, up to 5 answers with ranking changes. Duplicating a sentence 1, 2, 4 times moves its
score by 0.08, 0.12, 0.15 on average (max 0.72): the graph double-counts copies. Flipping 10,
20, 40% of link labels moves AP by at most 0.007.

**S5, semantic entropy (Llama):** AP 0.297 (AUROC 0.492) on FELM-wk and 0.553 (0.586) on
Factcheck-Bench; Trees − SE +0.056 (−0.009, +0.140) and +0.106 (+0.002, +0.213).

**S6, seeds:** raw P(True) identical across generations (deterministic). Per-sentence SD 0.053
(trees) and 0.059 (graph); AP range 0.013 for both; Graph − Trees per generation +0.014,
−0.011, +0.005.

**S7, development (FELM-Science test half):** Graph − Trees +0.072 (Llama d1), +0.053 (Qwen d1),
+0.030 (Llama d2), all intervals including 0; Graph − Shuffled −0.001, −0.009, −0.010.
SelfCheckGPT-NLI with Qwen is at chance (AUROC 0.505). Not a data fault: Llama's independent
samples score the same answers at chance too (AUROC 0.503 on the answers in the six shards
rebuilt under D59, 0.870 on the rest), while both verifiers' raw P(True) is normal on them.
