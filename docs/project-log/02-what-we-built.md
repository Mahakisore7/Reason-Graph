# What We Built

Each phase is on its own git branch, reviewed and merged through a pull request.

## Phase 0 — The math engine

**Branch:** `phase-0/hmt-implementation` · **Merged:** PR #1 · **Commit:** `131e80d`

**What it does:** takes a finished belief tree (claims + confidence scores) and computes the
probability that the top claim is true. No AI, no internet — pure probability.

**How it works, simply:** start at the leaves of the tree and move upward. At each claim, ask:
"how well do the scores below me fit if I'm true, vs. if I'm false?" At the top, combine both
answers with Bayes' rule. This is the **upward pass of a Hidden Markov Tree**.

**Two kinds of parent-child link (transition models):**
- *Independent children* — each child's truth depends on the parent, separately
  (used for premises and corrections).
- *Decomposition* — the parent is true **only if every child is true** (used when a claim is
  split into its separate facts).

**File:** `src/inference/hmt.py`

**How we know it's right:** 8 tests in `tests/test_hmt.py`, including three small trees whose
answer was **worked out by hand first**, then compared to the code to many decimal places.

## Phase 1 — Talking to LLMs

**Branch:** `phase-1/llm-client` · **Merged:** PR #3 · **Commits:** `c8dbc99`, `1e1b80b`

| Piece | File | Why it exists |
|---|---|---|
| Common interface | `src/llm/base.py` | Every LLM looks the same to the rest of the code, so we can swap Groq ↔ OpenAI by changing one line |
| Fake LLM | `src/llm/fake.py` | Canned answers for tests — free, instant, same result every time |
| Disk cache | `src/llm/cache.py` | Saves every answer to disk; asking the same thing twice never costs twice. Also means a crashed run resumes where it stopped |
| Prompts | `src/llm/prompts.py` | All question wording in one place |
| OpenAI client | `src/llm/openai_client.py` | The paper's method: reads the model's internal probability for "True" vs "False". **Works, but account has no credit yet** |
| Groq client | `src/llm/groq_client.py` | Free. Groq doesn't expose internal probabilities, so the model types out a number 0–1 instead — a weaker method |
| Open-source model client | `src/llm/hf_client.py` | Runs an open model ourselves (Llama-3-8B on Kaggle) and reads the real True/False probabilities — the paper's method, free. *(added during Phase 2)* |

**How we know it's right:** cache tests (4); both real clients tested live. OpenAI correctly
reported "no credit" after retrying; Groq returned sensible scores.

## Phase 2 — Building trees and testing on real data

**Branch:** `phase-2/tree-construction` · **Commits:** `eff26d0`, `c1843df`, `7e90e33`, `469d872`
· **Not merged yet**

| Piece | File | What it does |
|---|---|---|
| Strategies | `src/tree/strategies.py` | Decomposition, Premises, Correction — each turns one claim into child claims |
| Tree builder | `src/tree/builder.py` | Runs the strategies level by level up to a max depth; records every claim, its confidence, and its link to its parent |
| Relationship types | `src/tree/relationships.py` | The 5 link types (equivalence, entailment, reverse entailment, contradiction, neutral) and starting transition numbers for each |
| NLI labeller | `src/tree/nli_labeler.py` | A dedicated sentence-relationship model (same one the official code uses), run in both directions |
| Calibration fitting | `scripts/fit_emission_model.py` | Learns "how often is a claim with confidence X actually true?" from labelled data |
| Evaluation | `scripts/evaluate_felm.py` | Builds a tree per test sentence, runs the Phase 0 math, measures accuracy (AUROC) |
| Backend choice | `scripts/backends.py` | `--backend groq` or `--backend hf --model ...`; separate cache and result files per model |
| Kaggle notebook | `notebooks/kaggle_felm_llama3.ipynb` | Runs both scripts on Kaggle's free GPUs with Llama-3-8B |

**How we know it's right:**
- 9 tests for strategies + builder, all using the fake LLM: decomposed children get the
  "equivalence" link, unrelated premises are dropped, correction children get confidence fixed
  at 1.0 and are never re-scored, the tree stops at exactly the max depth.
- 6 tests for how the two NLI directions combine into one link type.
- 3 tests for the fit/test data split.
- 3 tests for the True/False probability arithmetic. The open-model client was also run for
  real with a small model (Qwen2.5-0.5B): true statements scored 0.95 / 0.82, false ones
  0.24 / 0.03, and the whole fit → evaluate flow completed.
- NLI model checked live: "in Paris" → "in France" correctly labelled one-way (entailment),
  a paraphrase labelled equivalence, Berlin vs. Paris labelled contradiction.
- The tree → math conversion was checked on a hand-built tree: a strongly supporting,
  confident child pushes an uncertain parent upward, as it should.

**35 tests total, all passing.** Every commit also passes automatic checks: `ruff` (style),
`mypy --strict` (types), `pytest`.

## Phase 3 — one graph per answer, loopy belief propagation (novelty 1)

**In one sentence:** instead of checking each sentence alone, all sentences of one answer go
into one graph, linked where they support or contradict each other, and loopy belief
propagation works out every sentence's probability of being true at once.

**Example.** An answer says (1) "The Eiffel Tower is in Berlin" and (2) "The Eiffel Tower is
in Paris". Checked alone, each might look fairly likely. NLI labels them a contradiction, so
in the graph they cannot both be true — the evidence for one now counts against the other.

**What was built:**
- `src/inference/loopy.py` — loopy BP on a factor graph. A *factor* is a small table saying how
  likely each true/false combination of a few claims is: the LLM evidence for one claim, a
  tree's parent-children rule, or a link between two sentences. Messages are passed between
  factors and claims until nothing changes (or a round limit is hit, reported as "not
  converged").
- `scripts/evaluate_graph.py` — builds the graph for every test answer from the paper's trees
  plus NLI links between sentences, and reports tree vs. graph AUROC and convergence counts.

**How we know it's right:**
- On a plain tree the graph code reproduces the exact tree math to 12 decimals.
- On a graph with a loop it is checked against brute force (all 16 combinations): close, not
  exact — the known behaviour of loopy BP.
- With no links between sentences, every sentence keeps exactly its tree score; a contradiction
  link lowers both sentences; an equivalence link pulls a weak sentence up.
- A real trial (small model, 2 FELM answers) ran end to end; every run converged.

## Phase 4 — cheap surrogate confidence scores (novelty 2)

**In one sentence:** a tiny text model learns to guess what Llama's True/False confidence would
be, so some tree nodes can skip the Llama call.

**Example.** Llama gave "Water boils at 100 °C at sea level" 0.97 and "The Moon is made of
cheese" 0.02. After seeing a few hundred such (sentence, Llama score) pairs, the tiny model
guesses a score for a new sentence from its words alone, in microseconds, on a laptop.

**What was built:**
- `src/surrogate/embedder.py` — turns a sentence into numbers by hashing its words and word
  pairs into 4096 slots (no download, nothing to learn).
- `src/surrogate/model.py` — ridge regression from those numbers to Llama's confidence,
  clipped to [0, 1]; refuses to predict before it has been trained.
- `scripts/evaluate_surrogate.py` — replaces 0–100% of nodes' Llama scores with the surrogate's
  and reports how AUROC changes, plus how far the surrogate is from Llama compared with just
  guessing the average.

**How we know it's right:**
- On made-up sentences it learns a real pattern: "All politicians always tell the complete
  truth" scores clearly lower than "Many politicians try to be honest most of the time", though
  neither was in its training data.
- It never predicts a node with a model that saw that node's answer (tested).
- A real trial (small model, 3 FELM answers) ran end to end.

## Phase 5 — the whole method in one call

**In one sentence:** `verify_statement("…")` runs the paper's method on any sentence and
`verify_answer([...])` runs our answer-level graph, each returning P(true) *and* its working.

**What was built:**
- `src/pipeline.py` — the tree → probability conversion (`DispatchingTransition`: each parent
  looks up its own rule — decomposition, or each child's own relationship), `verify_statement`,
  and the answer-graph code with the chosen link rule (D35). The experiment scripts now import
  these, so reported numbers come from exactly this code. Re-running the FELM evaluation after
  the move gave identical scores for every sentence.
- `scripts/verify.py` — a demo that prints the tree and the verdict. Example (Groq backend):

```
[root, -, confidence 0.00] The Eiffel Tower, completed in 1889, is located in Berlin.
    [decomposition, contradiction, confidence 1.00] The Eiffel Tower was completed in 1889.
    [decomposition, reverse_entailment, confidence 0.00] The Eiffel Tower is located in Berlin.
P(true) = 0.224 -> LIKELY HALLUCINATION
```

**How we know it's right:** a decomposition tree gives exactly the number of the same tree
built by hand with Phase 0's code; a premise + correction tree matches a brute-force sum over
all 8 true/false combinations (catches a child using the wrong relationship); the threshold
changes the verdict, never the probability; a root-only tree equals the calibrated confidence.

## Phase 9 — freezing the pilot (journal plan)

**In one sentence:** the FELM-Science run is frozen with hashes so every pilot number traces to a
committed file, and comparisons now come with real confidence intervals.

**What was built:**
- `src/eval/bootstrap.py` — paired cluster bootstrap: whole answers resampled, both methods scored
  on the same resample, difference with a 95% interval; class-empty resamples skipped and counted.
- `src/eval/metrics.py` — Brier score and log loss added; "AUC-PR" documented as average precision.
- `scripts/compare_variants.py` — the pilot comparison table, from `results/` or a frozen folder.
- `scripts/freeze_artifacts.py` — copies result files into `results/frozen/<name>/` with a manifest
  (file hashes, commit, FELM hash, fit/test answer IDs, cache digest, known gaps).
- `.gitattributes` — frozen files stored byte-exact, so hashes survive a Windows checkout.

**How we know it's right:** paired resampling gives exactly +0.1 everywhere when one scorer is the
other plus 0.1 (an unpaired bootstrap would not); identical scorers give [0, 0]; class-empty
resamples are counted; the fit/test answer IDs are disjoint and cover all 123 answers; a fresh
clone reproduces every manifest hash.

## Phase 10 — generate once, score many times

**In one sentence:** one GPU run per dataset and model now saves everything later experiments
need, and all scoring replays it on a CPU.

**What was built:**
- `src/tree/nli_labeler.py`, `src/tree/nli_cache.py` — NLI class probabilities (labels are their
  argmax, so nothing changed), a disk cache that logs every pair, and `ReplayNLI`, which refuses
  anything not saved.
- `src/llm/recording.py` — every LLM call recorded (prompt, result, seconds, tokens, cache hit);
  `build_belief_tree` attaches the calls made while expanding a node to that node, so sampled
  answers are kept. Optional node cap for depth 2.
- `src/artifacts/` — one record per answer (sentences, trees, NLI for every tree edge and both
  directions of every sentence pair), atomic checksummed shards that resume after a kill and can
  upload each shard as it is written.
- `scripts/generate_artifacts.py`, `scripts/replay_from_shards.py`, `scripts/run_summary.py`,
  `notebooks/kaggle_generate_v2.ipynb`.

**How we know it's right:** shard tests (resume equals an uninterrupted run, tampering detected,
runs cannot mix). End to end: the pilot test half was regenerated offline from `llm_cache/`, then
replayed from shards; every tree and graph score of all 304 sentences equals the frozen pilot
exactly, with the same 168 / 72 links and 16 / 5 cyclic answers.

## Phase 11 — graph diagnostics

`src/inference/exact.py` gives exact answers by enumeration and collapses each belief tree into one
exact factor on its root, so answer graphs with root-only links can be solved exactly.
`src/inference/controls.py` builds control versions of an answer's links: shuffled within the
answer (each sentence keeps its link count and labels), reversed, cut to a forest, replaced by
their one-sided effects, plus duplicated sentences and label noise. `scripts/graph_controls.py`
runs them all from shards next to the real graph and exact inference, with paired intervals
against the trees. For the human audit, `docs/annotation-guidelines.md` defines the labels,
`scripts/sample_audit.py` writes blind sheets with separate keys, and
`scripts/audit_agreement.py` reports Cohen's kappa, NLI precision per relation and rewrite
label-change rates. Checked by hand-computed values (0.275 entailment bias, kappa 0.4) and an
end-to-end run on synthetic shards.

## Phase 12 — reliability-aware link factors

`src/inference/link_factors.py` replaces conditional link tables with order-invariant
compatibility potentials: each relation penalises only the assignments it forbids, by
e^(-λ). `src/tree/relation_distribution.py` maps both NLI directions to a distribution over
relations (D47), optionally temperature-calibrated on human-labelled pairs.
`build_soft_answer_graph` in `src/pipeline.py` uses them for cross-sentence links only.
`scripts/fit_link_strengths.py` fits three strengths by exact conditional likelihood on
root-collapsed development graphs (L2 toward weak propagation, chosen by grouped CV; D48), and
`scripts/compare_link_factors.py` produces the comparison incl. unary-only and
independent-fusion controls. Tests: neutral links change nothing; swapping endpoints and
direction leaves every marginal the same; hand values 0.3442 / 0.6558; known strengths are
recovered from synthetic answers.

## Phase 13 — semantic uncertainty

`src/uncertainty/semantic_entropy.py` groups the correction step's sampled answers into meaning
clusters by question-conditioned bidirectional entailment and measures their spread as discrete
semantic entropy (D50). `scripts/se_coverage.py` reports which sentences have samples (pilot test
half: 74 of 304, of which 12 of 49 false, so pilot results are descriptive only).
`src/uncertainty/emission.py` and `scripts/fusion_ablation.py` compare P(True), entropy, their
logistic fusion, the graph, the graph with an entropy observation, and a reuse control, all on the
same sentences (D51). `docs/error-type-rubric.md` defines the error-type labels. Checked against
hand values (0, ln 5, 0.6730).

## Phase 14 — baselines run by us

`src/baselines/selfcheck.py` scores SelfCheckGPT-NLI (P(true) = 1 - mean over sampled responses
of contradiction / (contradiction + entailment)) and its prompt variant.
`scripts/generate_baseline_samples.py` saves, as shards, 10 verifier responses per question with
NLI for every (response, sentence) pair, plus claim questions with 10 answers each for the
semantic-entropy baseline. `scripts/score_baselines.py` scores them aligned sentence by sentence
with the main run, cross-fitted F1 for every method, oracle-threshold F1 kept apart (D53).
`docs/baselines.md` records protocols and deviations.

## Phase 15 — datasets and a second verifier (code)

`src/data/` loads FELM-Science (the same 62 / 61 answer split as the pilot, checked against the
frozen manifest), FELM world knowledge (178 answers, 140 false segments) and Factcheck-Bench
(92 answers, 129 false sentences; claim labels available separately), split by answer and
question. `docs/datasets.md` records roles, licences and open protocol questions.
`generate_artifacts.py --dataset` runs any of them. `HuggingFaceClient` supports
Qwen2.5-7B-Instruct (all True/False variants are single tokens); `scripts/verifier_parity.py`
checks it on a GPU.

## Not built yet

- Review deck and final report (Phases 6, 8); optional: depth-2 trees, the other two datasets
