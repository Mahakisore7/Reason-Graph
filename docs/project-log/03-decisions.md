# Decision Log

Every real choice we made, the alternatives, and the reason. Newest at the bottom of each
section. When you make a new decision, add it here.

## Project setup

**D1. Write our own implementation; don't copy the official code or our teammate's.**
- *Options:* run the official BTProp repo; reuse teammate's `BT-Prop` code; write our own.
- *Chosen:* write our own, phase by phase. Use the official repo only as a reference for facts
  (which NLI model, which bin edges, which datasets).
- *Why:* we need to understand and explain every part. Our novelty (DAG, surrogate scorer)
  also needs code we fully control.

**D2. Keep the package flat as `src/`.**
- *Why:* the repo is already named Reason-Graph; an extra nested package name adds nothing.

**D3. Every LLM sits behind one common interface, with a fake version for tests.**
- *Why:* tree-building logic can be tested for free and deterministically, and switching
  Groq ↔ OpenAI is a one-line change.

**D4. Cache every LLM answer on disk.**
- *Why:* never pay twice for the same question; interrupted runs resume for free.

## Which LLM

**D5. OpenAI (`gpt-3.5-turbo-0125`) for the final numbers.**
- *Why:* it's one of the two models the paper itself used, and it exposes **logprobs** — the
  model's internal probability for the words "True" and "False". That's the paper's
  confidence method.

**D6. Groq for development and provisional results.**
- *Why:* OpenAI account has no credit; Groq is free.
- *Catch:* Groq rejected logprobs on **every model we tried** (tested live, not assumed).
  So on Groq we ask the model to type a number 0–1. This is weaker: models tend to answer
  round numbers like 0.9 or 1.0. **Groq numbers are always labelled provisional.**

**D7. Groq model: `qwen/qwen3.8-27b`.**
- `llama-3.3-70b-versatile` no longer exists on Groq (404).
- `openai/gpt-oss-20b` is a "reasoning" model: it spent its token budget thinking and
  returned an empty answer.
- `qwen/qwen3.8-27b` answers directly.

## Building the tree

**D8. When a claim doesn't decompose, run Premises *and* Correction (not one or the other).**
- *Options:* (a) ask the LLM which strategy to use, as the paper does; (b) run both.
- *Chosen:* (b). Simpler, more thorough; costs more LLM calls per node.

**D9. Always label a link as `label(child, parent)` and run NLI in both directions.**
- A one-direction NLI model only says "entails / contradicts / neutral". Running both
  directions tells us *which way* the implication goes:
  - both entail → equivalence
  - child ⇒ parent only → entailment
  - parent ⇒ child only → reverse entailment
  - either contradicts → contradiction
  - neither → neutral (child dropped)

**D10. NLI model: `cross-encoder/nli-deberta-v3-large`.**
- *Why:* same as the official repo. We read the label order from the model itself instead of
  assuming it.
- *Known quirk:* on two completely unrelated sentences it sometimes says "contradiction"
  instead of "neutral".

**D11. Correction children: confidence fixed at 1.0, not NLI-labelled, treated as neutral
evidence about the parent.**
- *Why:* they are rewritten alternatives of the claim, not separate facts, so a
  support/contradict label doesn't fit them. The 1.0 rule comes from the plan.

**D12. Starting transition numbers (how strongly a child's truth follows its parent's).**

| Link | P(child true \| parent true) | P(child true \| parent false) | Reasoning |
|---|---|---|---|
| Equivalence | 0.95 | 0.05 | Same truth value almost always |
| Entailment (child ⇒ parent) | 0.65 | 0.05 | If parent is false, child must be false (contrapositive). Parent true says little |
| Reverse entailment (parent ⇒ child) | 0.95 | 0.35 | If parent is true, child must be true. Parent false says little |
| Contradiction | 0.05 | 0.95 | Opposite truth values almost always |

- **These are reasoned guesses, not learned from data.** Fitting them is an open item.

## Data and evaluation

**D13. Dataset: FELM-Science.** One of the paper's three benchmarks, openly licensed, small
enough to afford. Details in [04-dataset-felm-science.md](04-dataset-felm-science.md).

**D14. Load the raw `all.jsonl` file directly from HuggingFace.**
- *Why:* the dataset's official loader is a script that the current `datasets` library no
  longer runs.

**D15. Calibration buckets: same 5 as the official repo (edges 0.19, 0.39, 0.69, 0.89).**
- *Why:* keeps our table comparable with theirs, even though we fit it ourselves.

**D16. Tree depth 1, one correction sample, during evaluation.**
- *Why:* cost. Depth 2 multiplies LLM calls per sentence many times over on a free tier.
- *Effect:* our trees are smaller than the paper's — expect weaker gains.

**D17. Tree → math conversion lives in `scripts/`, not `src/`.**
- *Why:* it's a quick bridge to get a Phase 2 number. The clean, reusable version is planned for
  Phase 5, once the DAG and surrogate scorer exist.

**D18. Build the calibration table and test on separate halves of the data.** *(fix)*
- *Mistake found:* the first version built the table from all 684 sentences, then tested on 60
  of those same sentences — like seeing the exam answers before the exam.
- *Now:* split whole answers 50/50. One half builds the table, the other is only used for
  testing.
- *Split by answer, not by sentence:* sentences from the same answer share topic and wording,
  so a sentence-level split would still leak.
- *Stratified:* answers with at least one error are split separately from error-free answers.
  A plain shuffle gave 28 false examples to one half and 74 to the other.
- *Seed fixed at 42:* we did not try several seeds and keep the one that looked best.

**D19. Remove non-claims and duplicates, found by reading the data.**
- 64 segments under 4 words, e.g. `"2."`, `"Sure!"`, `"Regenerate response"`, `"Mud."`. All
  are labelled true, so they would make any method look better. Real claims start around 5
  words, so the cutoff is 4.
- 2 answers appear twice, word for word. One copy kept.

**D20. Test on the whole test half (310 sentences), not a 60-sentence sample.**
- *Why:* the 60-sentence sample had only 7 false examples — too few for a stable AUROC.

## Moving to open-source models

**D21. Free, open-source models only. No paid APIs.**
- *Why:* no budget. This replaces D5: OpenAI is no longer the path to the final numbers.
- *Bonus:* running an open model ourselves gives the real True/False token probabilities — the
  paper's method — which Groq never could. So this is both free *and* more faithful.

**D22. Final reproduction model: Llama-3-8B-Instruct, run on Kaggle's free GPUs.**
- *Why this model:* it's one of the two models the paper itself evaluates, and it's open-source.
- *Why Kaggle:* the model is 16 GB; the laptop GPU has 6 GB and would run out of memory. Kaggle
  gives 2 × 16 GB T4 GPUs free (~30 h/week), and runs continue with the laptop closed.
- *Which copy:* `NousResearch/Meta-Llama-3-8B-Instruct` — the same weights as Meta's official
  copy (same 16.1 GB, same Llama 3 licence), but downloadable without waiting for Meta's manual
  approval.
- *How:* `src/llm/hf_client.py` loads the model with `transformers`, in float16 (T4s don't
  support bfloat16), split across both GPUs.

**D23. One Groq account only — no rotating several accounts' keys.**
- *Considered:* using 6 Gmail accounts' keys to get 6× the daily limit.
- *Rejected:* Groq's Services Agreement §6.3(d)(iii) forbids use "in a manner intended to avoid
  incurring Fees", and §7 allows suspension without notice. Risk of losing access mid-project.
- *Instead:* the Groq run continues within one account's limit (1,000 requests/day), resuming
  from cache each day.

**D24. Stricter True/False prompt.**
- *Before:* `True or False? {statement}`. *Now:* "Is the following statement true or false?
  Answer with exactly one word: True or False."
- *Why:* we read the model's *first* word. Chat models otherwise open with "The statement is…",
  hiding the answer. (Groq uses its own prompt, so Groq results are unaffected.)

**D25. Decomposition keeps numbered lines only.**
- *Found by:* testing with a small open model, which wrote an intro sentence before its list
  and a remark after it — both would have become fake claims in the tree.
- *Checked:* none of Groq's 138 decomposition answers had extra lines, so earlier Groq results
  are unaffected.

## After the first Llama-3-8B run (calibration fix)

**D26. Also remove list openers.**
- *Found by:* reading the sentences Llama rated near 0 but labelled true.
- *What:* segments like "Sure, here are some papers on summarization:\n\n1." — an intro plus the
  first list number. 16 in the raw data, all labelled true. A line break before the number is
  required, so "The ratio is 3:1." is kept.

**D27. Smooth calibration curve alongside the 5-bucket table.**
- *Problem:* with 53 false examples, the table flipped direction between buckets (very low
  confidence counted as evidence of *true*), dropping AUROC from 0.66 to 0.42 before any tree.
- *Chosen:* logistic regression of the label on logit(confidence) (Platt scaling), fit on the fit
  half. Two numbers instead of ten, and a higher confidence can never count as weaker evidence.
- *Deviation from the paper:* the paper uses a binned table, fit on more data. We keep the table
  and report both.

**D28. Report every variant; disclose the second look at the test half.**
- *Why:* the Llama results were the first look at the test half; the fixes above were the second.
  Both fixes target problems visible in the **fit half** (the flipped table, the list openers),
  not test-half scores. To avoid quietly picking the best-looking option, every variant (raw,
  table, curve, with and without the tree) is scored on the same sentences and all are reported.

## Adopting the paper's own method (Step B)

**D29. Build trees exactly as the official BTProp code does.**
- *Why:* our trees were 98% decomposition; the paper's FELM trees are 26% (05-results §3b). Our
  prompts were my own wording. A reproduction should use the paper's method, so any difference in
  results is about the method, not my prompt writing.
- *What changed:*
  - **Prompts copied word for word** from the official repo (`src/prompts.py`, Llama versions):
    confidence, decomposition, strategy choice, supportive premises, key-question correction.
    Verified identical by script. The repo has no licence file; the texts are reproduced with
    attribution for research reproduction. (Changes D1: we now use their prompts, still our own
    code.)
  - **Strategy choice by the LLM** (premises / correction / both), as in the paper. Replaces D8.
  - **Premises: supportive only**, 2 samples, at most 3 kept after the NLI filter. The official
    code has a contradicting-premise branch, but a `for/else` there always empties it, so their
    trees have supportive premises only — we follow what the code does.
  - **Corrections are evidence now:** 5 sampled answers, statement revised to match each, every
    revision NLI-labelled against the original; a revision that contradicts the original counts
    against it. Confidence fixed at 1.0 with the paper's own correction emission (0.8 if true vs
    0.2 if false). Replaces D11, which had switched this evidence off.
  - **Link probabilities from the official code** (src/hmm.py): equivalence 1.0/0.0; parent ⇒ child
    1.0/0.5; child ⇒ parent 0.5/0.0; contradiction 0.0/0.5. Replaces my guesses (D12), which had a
    logic error: "parent false" is no evidence about a contradicting child (0.5), not 0.95.
  - **Every child NLI-filtered**, decomposition claims included; only the root may be decomposed.
  - **Sampling done properly:** new `complete_samples(prompt, n)`; repeated `complete()` calls
    would have replayed one cached answer n times.
- *Small deviations, on purpose:*
  - Few-shot examples are sent in one message; the official Llama code splits them into chat turns.
  - Two official parsing slips fixed: `line.strip("Question: ")` strips *characters* (can eat the
    end of a question); fixed-width slicing breaks from "Claim 10:" on.
  - A root with "no check-worthy claims" keeps its own confidence; the official code scores such
    statements 1.0 (definitely true).
  - Tree depth stays 1 (paper: 2) — D16.

**D30. Make each segment stand alone before checking it.**
- *Why:* the paper used a hand-cleaned FELM-Science file (not public) where sentences already stand
  alone, and its confidence prompt says to treat statements needing context as false. On our raw
  segments, "This/They/It…" sentences scored AUROC 0.40 even before any tree.
- *How:* Llama rewrites each segment using its question and full answer as context, told not to
  add or correct anything. Labels never change.
- *Safety check:* a rewrite is kept only if the NLI model says it **entails the original** (still
  says everything the original said). Found necessary in testing: a small model dropped the clause
  "which is hot enough to melt lead" — possibly the false part — and swapped one sentence for
  another; both were rejected and the originals kept.

**D31. Version every cache entry by method.**
- *Found:* cached confidence scores are keyed by statement text, not by prompt, so after a prompt
  change old scores would be silently reused.
- *Now:* every cache tag ends in a method version (`btprop`). Earlier runs are untouched, under
  their old tags.
- *Consequence:* the unfinished Groq held-out run (243 of 310, our old prompts) is superseded and
  won't be continued; the Llama run with the official method replaces it.

## Phase 3 — graph instead of tree (our novelty, extension 1)

**D32. Loopy BP on a factor graph with joint factors, not pairwise edges only.**
- *Why:* the Phase 3 plan allowed pairwise links only, which cannot express the paper's
  decomposition rule ("parent true only if *all* its claims are true" is a rule over the whole
  group at once). With factors that can cover any number of claims, every paper tree carries over
  unchanged, so the graph result is *exactly* the tree result whenever no extra links are added.
- *Checked:* on the Phase 0 tree the graph code gives 0.8209483368719038, matching to 12 decimals
  (independent-children and decomposition trees both); on a looped "diamond" it is within 0.05
  of a brute-force answer from all 16 true/false combinations, and — as expected on a real loop —
  not exact.
- *Choices written down:* synchronous ("flooding") updates; damping 0.5; tolerance 1e-6; at most
  200 rounds. Convergence is reported per run, never assumed (0 rounds ⇒ "not converged").

**D33. Where the graph comes from: one graph per FELM answer.**
- *Idea:* the paper checks every sentence of an answer in isolation. But sentences of one answer
  are about the same thing and can support or contradict each other. We join the trees of all
  sentences in an answer, adding a link wherever NLI says two sentences are related (same four
  relationships and probabilities as tree links). A sentence linked to two others has two
  "parents", so loops appear and loopy BP replaces the exact tree recursion.
- *Softened links:* cross-sentence link probabilities are kept within [0.05, 0.95], so one NLI
  mistake can make two sentences unlikely together but never impossible. The value 0.05 was fixed
  before seeing any test result and is not tuned.
- *Fair comparison:* same test sentences, same trees (same LLM cache), same calibration; only the
  links differ. Both "tree" and "graph" AUROC are reported for both calibrations.
- *Limit:* links are between sentence roots only (not premises of different sentences), to keep
  the number of NLI calls small; a possible follow-up.

## Phase 4 — cheaper confidence scores (our novelty, extension 2)

**D34. How the surrogate is trained and tested.**
- *What it is:* hashed words and word pairs (4096 slots, no vocabulary, nothing downloaded) →
  ridge regression → clipped to [0, 1]. It predicts the **LLM's confidence**, never the human
  truth label, so it can stand in for an LLM call.
- *4096 slots, not the plan's 256:* with word pairs, 256 slots would make many unrelated words
  collide.
- *No leakage:* test answers are split into 5 groups; each group's nodes are predicted by a
  surrogate trained on the other 4 groups plus the fit-half sentences (whose Llama scores already
  exist from fitting the calibration). A node is never predicted by a model that saw its answer.
- *Honest baseline:* its error is reported next to "always predict the average confidence"; it
  has to beat that to count as having learned anything.
- *The curve:* 0, 25, 50, 75, 100% of LLM-scored nodes replaced (random, 5 repeats, mean ± std),
  tree AUROC recomputed each time. Two schemes: any node, or child nodes only (root keeps its
  real score). Corrections are not counted — their confidence is fixed at 1.0 and never costs a
  call.
- *Limit, stated plainly:* only the confidence calls are saved. Generating premises and
  corrections still needs the LLM, so the saving is a share of confidence calls, not of all calls.

## Phase 7 — evaluation

**D35. Which links between sentences to keep — chosen on the fit half.**
- *Problem found (results 3d):* 96 of 168 cross links were "contradiction", mostly two different
  facts about one topic. They pushed true sentences down.
- *Three rules:* `any` (the paper's labeller), `strict` (contradiction only if NLI says so in
  both directions), `no_contradiction` (drop contradiction links, keep entailment-type links).
- *Chosen without the test half:* each rule scored on the fit half (one node per sentence with
  its Llama confidence, linked under the rule; no new LLM calls). Fit-half AUROC: none 0.724,
  any 0.699, strict 0.727, **no_contradiction 0.736** → chosen, then run once on the test half.
- *Cost of the choice:* contradictions between sentences are no longer used at all; a real one
  ("…in Berlin" / "…in Paris") is now missed. A better contradiction detector could bring them back.

**D36. AUC-PR and F1, as the paper reports.**
- Positive class = false statement (a hallucination); hallucination score = 1 − P(true).
- F1 needs a cut-off. It is cross-fitted: answers split into 5 groups, each group classified with
  the cut-off that maximises F1 on the other 4. No sentence helps choose its own cut-off.
- Significance by *cluster* bootstrap: whole answers resampled (sentences of one answer are not
  independent), 2,000 times.

**D37. Study of loopy BP against exact inference as loops increase (mentor feedback).**
- *Why:* the Review 1 plan promised, "per mentor feedback", a comparison of exact inference with
  loopy BP on graphs of increasing loopiness. Until now we had one small looped graph checked
  against brute force, plus convergence on real graphs.
- *Design:* random 10-node binary graphs = a random spanning tree plus 0, 1, 2, 3, 4, 6, 8 or 10
  extra edges (the number of independent cycles). 200 graphs per setting, two coupling regimes
  (mixed link types like our real graphs; all strong equivalence links, the hard case), with and
  without damping. Exact marginals by brute force over all 2^10 assignments.
- *Result:* exact on trees (error 0); mean error of P(true) rises with loops — mixed 0.023 at
  1 cycle, 0.094 at 3, 0.148 at 10; strong 0.096 at 1, 0.159 at 3, 0.193 at 10; worst single
  error up to 0.85. Convergence at least 99.5% undamped. Damping 0.5 did not help (at least 97%,
  about twice the rounds), so it is a safe but unnecessary choice; every real run converged.
- *What it means for our results:* of the 31 test answers that got any cross link, 26 are
  loop-free, where BP is exact; only 5 contain a cycle. Our graph gains therefore come mostly from
  linking sentences, not from the loopy part — loopy BP matters for the minority with cycles, and
  would matter more on denser graphs, where this study shows its error is large.

## Journal plan — Phase 9 (docs/phases/journal-plan.md)

**D38. The FELM-Science / Llama-3-8B run becomes the frozen exploratory pilot.**
- *What:* the result files behind every pilot number are frozen in
  `results/frozen/pilot-2026-12/` with a manifest (SHA-256 per file, code commit, FELM file hash,
  fit/test answer IDs, digest of the 8,254-file LLM cache, known gaps). `.gitattributes` keeps
  them byte-exact so the hashes hold on any clone.
- *Why:* the original `results/` were lost once and recovered from a copy; numbers in a paper must
  trace to committed evidence. The test half has been looked at more than once (D28), so it can
  no longer back a final claim: final claims come from locked-protocol runs on unseen data
  (Phase 15).
- *Cost:* FELM-Science numbers in the paper carry a "development data" disclosure.

**D39. AP is the primary metric; comparisons use a paired cluster bootstrap with intervals.**
- *What:* `src/eval/bootstrap.py` resamples whole answers, scores both methods on the same
  resample, and reports the difference on the full data with a percentile 95% interval.
  Class-empty resamples are skipped and counted. "AUC-PR" is sklearn's average precision; the
  paper calls it AP. Brier score and log loss join the metrics for probability quality.
- *Why:* earlier tables reported the bootstrap mean difference and the share of resamples above
  zero, which reads as stronger evidence than it is. Corrected values: graph − raw AP +0.146
  (−0.021 to +0.275), graph − tree AP +0.072 (−0.044 to +0.196), tree − raw AP +0.074
  (−0.038 to +0.186). Every interval includes zero.
- *Also corrected:* cycle counts were runs, not answers — all links: 16 cyclic answers (32 runs);
  no-contradiction: 5 cyclic answers (10 runs). The surrogate result is retrospective: no call was
  skipped at run time.

**D40. Adopt the journal plan (Phases 9–19).**
- *What:* continue with the same tools, git workflow and decision log; each phase has a doc,
  branches, a gate and a Definition of Done.
- *Why:* the pilot does not beat BTProp like-for-like, its gains are within noise, loopy BP is
  barely exercised, baselines are copied, and the evaluation is one dataset and one model. The
  plan addresses each of these (P1–P12) and defines fallbacks if a gate fails.
- *Open items:* write access for the second author's GitHub account; private artifact store;
  permission from the BTProp authors to reuse their prompts (email sent 2026-12-13, also
  asking for the labelled FELM-Science file; both granted, see D63).

## Journal plan — Phases 10–15 (design decisions; outcome decisions follow the runs)

**D47. How two NLI directions become a distribution over relations.**
- *What:* contradiction mass c = 1 - (1 - c_f)(1 - c_b); the remaining 1 - c is split in
  proportion to e_f·e_b (equivalence), e_f(1 - e_b) (i ⇒ j), (1 - e_f)e_b (j ⇒ i) and
  (1 - e_f)(1 - e_b) (neutral). An optional temperature on the log-probabilities is fitted on
  human-labelled pairs from the fit half only.
- *Why:* hard labels treated a 0.51 contradiction like a 0.99 one, and the only fix we had was to
  delete every contradiction link. Until the Phase 11 audit validates it, the softmax is described
  as a heuristic confidence, not a calibrated probability.

**D48. Fit three link strengths by exact likelihood; no general EM.**
- *What:* λ_ent, λ_eq, λ_con ≥ 0, fitted by the exact conditional likelihood of all root labels on
  root-collapsed development graphs, with an L2 penalty toward weak propagation chosen by grouped
  CV. Within-tree BTProp transitions stay fixed.
- *Why:* every development sentence has a human label, so the likelihood is exact by enumeration.
  General EM over loopy graphs would need approximate E-steps and global normalisation for little
  gain with three parameters.
- *Constraint found:* trees were only ever built for the pilot test half; the fit half has root
  confidences only. On the pilot, strengths are therefore fitted on root-only fit-half graphs;
  full-tree development data comes from the depth-2 runs.

**D50. Semantic entropy estimator.**
- *What:* count-based discrete entropy over the correction step's 5 samples, clusters by
  question-conditioned bidirectional entailment ≥ 0.5 in a deterministic order.
- *Why / cost:* it reuses samples we already have, at no extra LLM cost, but it is coarse and
  covers a selected subset (pilot test half: 74 of 304 sentences, 12 of 49 false). It is not the
  original probability-weighted estimator; the matched baseline is Phase 14.

**D51. How entropy enters the model.**
- *What:* as a second observation on sentence roots. The product p(S | Z)·p(H | Z) is kept as a
  conditional-independence ablation beside a joint logistic scorer used as root evidence; a reuse
  control removes correction children, which share samples with entropy.

**D53. Baseline protocols.**
- *What:* every baseline runs on the same statements, split, verifier and metric code as our
  method. SelfCheckGPT-NLI: 10 responses at temperature 1.0, DeBERTa-v3-large,
  P(true) = 1 - mean contradiction / (contradiction + entailment). Semantic entropy: claim
  questions written by the verifier, 10 answers each at temperature 1.0, question-conditioned
  bidirectional-entailment clusters, discrete entropy.
- *Deviations:* samples come from the verifier, not the original generator (ChatGPT); 10 samples
  instead of 20. F1 is cross-fitted for every method; oracle-threshold F1 is reported separately
  only to compare with printed numbers.

## Journal plan — measurements and gate outcomes (pilot)

**D41. Compute measured on Kaggle (R1).**
- *Measured* (2× T4, Hugging Face `generate`, Llama-3-8B, 5 answers / 27 sentences): depth 1 has
  4.0 nodes per sentence, depth 2 has 11.3 (no tree hit the 30-node cap). New calls cost about
  3.5 s (`complete`), 11 s (`complete_samples`) and 0.2 s (confidence); sampling and generation
  are 97% of the time, at about 20 generated tokens/s.
- *Estimates:* about 7.6 min per answer at depth 2 without cache, 2.3 min at depth 1.
  FELM-Science at depth 2 (R2) ≈ 13–14 GPU-hours; held-out sets (270 answers) ≈ 34 h per verifier
  at depth 2, ≈ 10 h at depth 1; baseline sampling ≈ 10 h per verifier.

**D42. R2 = all of FELM-Science at depth 2.**
- *Why:* matches BTProp's depth, and gives full-tree development data for the fit half, which
  the pilot never had (D48). Running on Kaggle with live upload and resume.

**D43. Generation backend stays Hugging Face for now.**
- *Why:* it is the path the pilot and R2 use; a backend change mid-study would confound results.
  A batched-generation / vLLM speed test, with an output parity check, is deferred until after
  R2 and only matters if the full depth-2 grid is chosen (see D49).

**D44. Phase 11 gate: the pilot graph gain is not evidence propagation along NLI links.**
- *Evidence (05-results §3h):* shuffled links of the same kind match the real ones; removing the
  coupling removes the gain; reversing link direction hurts (all links: −0.102 AP, interval
  excludes 0).
- *Consequence:* the hypothesis changes before scaling, as the gate prescribed. Any graph result
  must now beat shuffled links and plain answer-level pooling; the answer-pooling control was
  added to the Phase 12 comparison.

**D49. Phase 12 gate (pilot): not passed.**
- *Evidence:* order-invariant soft factors with strengths fitted on the fit half score AP 0.386
  vs 0.403 for trees and 0.475 for the old order-dependent tables, and equal their own
  no-coupling control. Fitted contradiction strength is 0.
- *Caveat:* strengths were fitted on root-only fit-half graphs (no fit-half trees exist yet); the
  R2 depth-2 run provides full development data to re-check before the protocol is locked.
- *Consequence:* the evidence currently supports the analysis-paper path in plan §7, not a
  method-beats-BTProp claim. The choice of paper is the team's (pending).

**D52. Phase 13 gate (pilot): not passed.**
- *Evidence:* on the 74 sentences with samples, five-sample discrete entropy is at chance (AUROC
  0.478) and fusing it with P(True) lowers AP. Consistent with BTProp's own 52.5 AUROC for
  semantic uncertainty on FELM-Science.
- *Consequence:* entropy stays as a reported negative ablation; no GPU budget goes to
  full-coverage sampling for it. The matched semantic-entropy baseline (Phase 14) still runs.

**D49 (confirmed on R2, depth 2). The Phase 12 gate is not passed.**
- *Evidence (05-results §3i):* with strengths fitted on fit-half depth-2 trees (contradiction
  λ = 0 again), the order-invariant soft graph scores AP 0.376 vs 0.384 for trees and equals its
  no-coupling control; shuffled links (0.424) beat real ones (0.413); answer pooling (0.412)
  matches the graph. Depth 2 itself lowers BTProp's AP from 0.403 to 0.384.
- *Consequence:* no evidence supports a "method beats BTProp" claim. The supported paper is the
  analysis path of plan §7 (path A); the team's choice is pending. GPU work beyond R2 waits for it.

## Paper path and protocol lock (Phase 15)

**D57. Paper path A: the analysis paper. Phases 16 and 17 are dropped.**
- *Why:* D44, D49 (confirmed at depth 2) and D52 all failed their gates; no evidence supports a
  "method beats BTProp" claim. The supported contribution is the analysis of where the
  answer-graph gain comes from, tested on held-out data. Chosen by the team on 2026-12-04.
- *Consequence:* held-out runs at depth 1 with two verifiers (about 30 GPU-hours, D41 rates)
  instead of the full depth-2 grid (about 90). Adaptive compute (Phase 16) and claim-level links
  (Phase 17) are not run; their decision numbers D57–D60 are not used for them (D57 is this
  entry).

**D56. Evaluation protocol locked (`docs/protocol.md`).**
- *What:* four confirmatory comparisons, each pooled over {FELM-wk, Factcheck-Bench} × {Llama,
  Qwen}: Graph − Trees, Graph − Shuffled links, Graph − Answer pooling, Trees − SelfCheckGPT-NLI.
  AP is primary; pooled paired cluster bootstrap with Holm correction; calibration fitted on
  FELM-Science and transferred; whole held-out datasets scored; split files with answer IDs
  committed; overlap with FELM-Science excluded (1 FELM-wk and 2 Factcheck-Bench answers, found by
  normalised question match; `docs/datasets.md` had reported 0 and 1 from exact matching).
- *Why pooled and transferred:* with 177 and 90 answers, per-cell tests can only detect AP
  differences of about 0.10–0.14 (protocol §8); pooling and scoring every held-out answer is the
  most power available without more data.
- *Merged before any held-out generation run.*

**D58. Deviation: the Hugging Face copies of two Qwen runs are inconsistent; the session's own
output is authoritative.**
- *What happened (2026-12-08):* stage 3 was started again while its results were already
  complete. The second session downloaded `h3-felm-science-qwen-d1` and `h4-felm-wk-qwen-d1`
  from the Hugging Face dataset and found shard files that do not match their index checksums
  (first at `h3` shard 3 and `h4` shard 0). The most likely cause is two sessions writing the
  same run at once, each uploading its own samples; a single killed session cannot produce this
  (the index is written after the shard and unlisted shards are regenerated).
- *What we use:* the output zip of one uninterrupted session (one session file per run, commit
  `7fe3d72`). Every shard in it matches its checksum; all answers are present once; 0 failures.
  Its `index.json` files are committed in `results/frozen/heldout/`, so the exact data is pinned.
- *Why this is safe:* the choice was made on integrity grounds only, before any held-out metric
  existed; no result was seen for either copy. `h5` was unaffected.
- *Consequence:* the Hugging Face copies of `h3` and `h4` must not be used; they should be
  replaced from the authoritative copy. Kaggle stages are to be run one session at a time.
- *Also recorded:* Qwen leaves 33–42% of sentences without children (Llama 9–17%). Protocol
  unchanged; reported as a property of the second verifier.

**D59. Deviation: index rebuilt for `b2-felm-science-qwen` (development data).**
- *What happened (2026-12-09):* stage 4 stopped at the weekly quota after 90 FELM-Science
  answers and was completed by a later session. In the copy downloaded from Hugging Face, shards
  0–5 of `b2-felm-science-qwen` did not match their index checksums (answer IDs did match); the
  index entries came from another session that wrote the same run.
- *What we did:* the six shard files were shown to be the first session's output: their summed
  per-answer seconds equal that session's logged timings (581 s vs 580.6 s for answers 1–10,
  481 s vs 480.6 s for answers 11–20), and each holds 10 complete records with 10 responses and
  no failures. The index was rebuilt from the files; the rebuilt `index.json` is committed.
- *Why this is safe:* decided on provenance and integrity only, before any metric was computed
  from this run. The run is FELM-Science (development data) and enters no confirmatory
  comparison. The two held-out Qwen baseline runs passed every checksum unchanged.
- *Consequence:* as in D58, one session at a time; the Hugging Face copy of this run should be
  replaced from the committed one.

## Held-out outcome (Phase 18)

**D60. Confirmatory outcome: the answer-graph gain does not replicate and is not due to the
NLI links.**
- *Evidence (05-results §4, `results/frozen/heldout-results/`):* pooled over FELM-wk and
  Factcheck-Bench × Llama and Qwen, Graph − Trees = +0.004 AP (−0.007, +0.013); Graph −
  Shuffled graph = −0.003 (−0.008, +0.001); Trees − SelfCheckGPT-NLI = −0.006 (−0.063, +0.050).
  Graph − Answer pooling = +0.060 (+0.028, +0.089) holds, but pooling scores below raw P(True)
  in every cell, so it is reported as a weak control, not as graph value.
- *Consequence:* the paper is the analysis paper of D57 with a clear main result: a development
  gain of +0.072 AP vanished on pre-registered held-out data, and real links match random ones
  for two verifiers and two datasets. No method claim is made. Next: the secondary analyses
  S2–S8 of the protocol, figures, human audits, manuscript.
- *Protocol status:* no deviation in scoring; the C3 diagnosis is labelled exploratory.

**D61. Secondary analyses S2, S3, S4, S6, S7 run as pre-specified; they support D60.**
- *Evidence (05-results §5, `results/frozen/heldout-secondary/`):* in-domain calibration
  leaves C1–C4 unchanged (Graph − Trees +0.008, Graph − Shuffled −0.002). Unary-only, reversed
  and cycle-free links match the real graph, and fitted link strengths go to almost zero on
  three of four fit halves. 10–40% link-label noise moves AP by ≤ 0.007. Regenerating the trees
  moves Graph − Trees by ±0.013. On the development data, shuffled links matched real ones too.
- *Checked, not a fault:* SelfCheckGPT-NLI with Qwen is at chance on the FELM-Science test
  half. The same answers are at chance for Llama's independent samples, so the cause is the
  answers, not the D59 shards.
- *Consequence:* the paper reports the graph gain as a development artefact. A plausible
  mechanism is answer-level score smoothing, not information in the links. S5 (added
  2026-12-11): semantic entropy is at or near chance (AUROC 0.49, 0.59) and below Trees in both
  Llama cells. S8 needs two annotators.

**D62. The shuffled-links control (C2) is nearly uninformative; D60 and D61 overstate it.**
- *What we found (2026-12-14, while drafting the paper):* the shuffle keeps each sentence's number
  of links, so it returns the original graph for every answer with one link. It can change 6 of 49
  linked FELM-wk answers, 2 of 19 on Factcheck-Bench and 10 of 31 on the FELM-Science test half.
  "Real links match random ones" was close to guaranteed.
- *What we did:* added an exploratory control, random placement, which can change 41, 15 and 30 of
  those answers. Pooled held-out: real − random +0.003 AP (−0.006, +0.010); random − Trees +0.001
  (−0.007, +0.009) (05-results §6).
- *Consequence:* C2 is still reported, because it was planned, but not as evidence about the links.
  The titles and consequences of D60 and D61 should be read without "not due to the NLI links" and
  "real links match random ones". Whether the links carry information is open. The main result, C1,
  stands: no reliable gain over the trees. The paper recommends reporting a control's reach.
- *Protocol status:* C1–C4 are unchanged. The new control is labelled exploratory.

**D63. The BTProp authors gave permission for the prompts and shared their labelled FELM-Science file.**
- *What (reply received December 2026):* the first author allows use of the prompts in their
  repository and has no preference about the licence. The prompts in `src/llm/prompts.py` stay;
  the rewrite planned as a fallback is not needed. The e-mail itself is kept by the team.
- *The file:* 125 answers, 618 labelled sentences, 98 false. Three sentences are empty strings. It
  is named `felm_science_preprocess.json`; their code loads `felm_science_preprocess_v4.json`, so
  it may be a different version. All 618 sentences have a confidence in their public repository
  and 582 have a belief-tree record, so the file fits their published GPT-3.5 trees.
- *Handling:* kept locally in `data/btprop-authors/` (gitignored). It was sent to us, not
  published, and is derived from FELM (CC BY-NC-SA 4.0). Do not commit or redistribute it without
  asking them.
- *Consequence:* a like-for-like check of our inference on their trees is now possible. It is
  exploratory and uses development data; C1-C4 do not change. Not done yet.

**D65. Our BTProp inference reproduces the authors' results on their own trees; our Llama trees gain less.**
- *Evidence (05-results §7):* on the authors' GPT-3.5 trees our code gives the same probabilities as
  theirs, and 78.8 AUROC / 51.3 AP against the published 79.1 / 52.3. With the same emission table
  our Llama depth-2 trees add +0.017 AP, against +0.100 in the paper.
- *Consequence:* the gap to the paper comes from the sentences or the tree generation, not from the
  inference. Recommended next run: our Llama generator at depth 2 on the authors' 618 sentences
  (about 11 to 12 GPU-hours). Exploratory; C1-C4 do not change.
- *Number D64* is reserved for the human audit.

**D66. The BTProp authors confirm the correction-evidence values (17 Dec 2026).**
- *What:* the first author replied that the paper's method reads the separate correction values of
  the configuration file (0.8 / 0.2; their appendix, p. 12), and that the released code not reading
  them is a bug introduced when the code was refactored. They plan to update the code.
- *Consequence:* the "correction evidence 0.8 / 0.2" row of 05-results §7 is the faithful
  reproduction, and our pipeline has matched the paper's method on this point all along. The
  "code as released" row documents the bug. No result changes.

**D67. Run R2's generator on the BTProp authors' sentences (run x3, exploratory).**
- *Why:* D65 left two explanations for our Llama trees gaining less than the published ones: the
  sentences (our rewrites against theirs) or the tree generation. Same model, same settings, their
  sentences separates the two.
- *What:* `notebooks/kaggle_btprop_sentences.ipynb`. Llama-3-8B-Instruct, depth 2, at most 30
  nodes, BTProp prompts, as in R2. The 618 segments of the authors' file are used as given (they
  are already stand-alone; no rewriting), loaded by `src/data/btprop.py` as the local dataset
  `btprop-felm-science`. Answer IDs come from the authors' index, because two pairs of answers are
  identical. Run ID `x3-btprop-felm-science-llama-d2`.
- *Scoring:* `scripts/check_authors_trees.py` adds it as `our_llama_authors_sentences`, with the
  authors' emission table, unfitted, exactly as for R2.
- *Reading, fixed before the run:* a gain in AP over raw confidence close to the published +0.100
  points to the sentences; a gain close to our +0.017 points to the tree generation. In between,
  both are reported without a verdict. Development data; C1-C4 do not change.
- *Handling:* the authors' file goes to Kaggle only as a private dataset, and the shards, which
  contain its sentences, only to the private Hugging Face dataset. Neither is committed.
