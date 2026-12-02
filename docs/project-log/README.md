# Project Log

`docs/phases/` is the **plan** — what we intended to build. This folder is the **record** —
what we actually built, why we made each choice, and what came out. Written in plain language,
so it can be read before a mentor review or used to explain the project to someone new.

## Read in this order

| File | What it answers |
|---|---|
| [01-big-picture.md](01-big-picture.md) | What problem are we solving, and how does the method work? (with a worked example) |
| [02-what-we-built.md](02-what-we-built.md) | What exists in the code now, phase by phase, and how each piece was checked |
| [03-decisions.md](03-decisions.md) | Every real choice we made, the alternatives, and why we picked what we picked |
| [04-dataset-felm-science.md](04-dataset-felm-science.md) | Where the data comes from, what's inside it, how we cleaned and split it |
| [05-results.md](05-results.md) | Numbers so far, what they do and don't show, known weaknesses |
| [06-glossary.md](06-glossary.md) | Short definitions of every technical term used here |
| [07-running-on-kaggle.md](07-running-on-kaggle.md) | Step-by-step: running the Llama-3-8B reproduction on Kaggle's free GPUs |
| [08-draft-corrections.md](08-draft-corrections.md) | Errors and overstatements in the paper draft, with the corrected values |

## Status at a glance

| Phase | What | State |
|---|---|---|
| 0 | Belief-propagation math engine (Hidden Markov Tree) | Done, merged (PR #1) |
| 1 | Connection to LLMs (fake, cache, OpenAI, Groq) | Done, merged (PR #3) |
| 2 | Belief-tree construction + first real evaluation on FELM-Science | First Llama run: tree lowered AUROC (0.670 → 0.588) — our trees weren't the paper's. Rebuilt with the paper's own method (D29) + stand-alone sentences (D30); Kaggle run pending |
| 3 | Our novelty 1: one graph per answer + loopy belief propagation | Done. With contradiction links dropped (chosen on fit half): AUROC 0.773 vs tree 0.741 — results 3f |
| 5 | Whole method in one call: `verify_statement`, `verify_answer`, demo script | Done |
| 4 | Our novelty 2: cheap surrogate confidence scorer | Done. Retrospectively, replacing all child confidences (63% of calls) did not lower AUROC — results 3e |
| 9 | Journal plan: pilot frozen, paired intervals, docs corrected | Done, merged (PRs #16–#19) — results/frozen/pilot-2026-12, D38–D40 |
| 10 | Artifact pipeline: NLI probabilities, call recording, shards, Kaggle v2 | Code merged (#20–#24, #35); pilot reproduces exactly from shards. R1 timing run pending |
| 11–14 | Diagnostics, soft link factors, semantic entropy, baselines | Code merged (#23, #25–#32); pilot analyses running; GPU runs pending |
| 15 | Dataset loaders (FELM-wk, Factcheck-Bench), Qwen2.5 support | Code merged (#33, #34); protocol after the Phase 12–14 gates |

## Open items

- **Faithful reproduction run.** Run the updated notebook on Kaggle (paper's method +
  stand-alone sentences) — steps in [07-running-on-kaggle.md](07-running-on-kaggle.md).
- **Groq held-out run** (old prompts) is superseded and won't be continued (D31).
- **Transition parameters are hand-set guesses** (see [03-decisions.md](03-decisions.md)), not
  learned from data.
- **Tree depth is 1** to keep API calls affordable; the paper's trees go deeper.
- **API keys** pasted into a chat session earlier should be rotated (platform.openai.com,
  console.groq.com).

Keep this folder updated as we go: new decision → add to `03-decisions.md`; new number →
add to `05-results.md`.
