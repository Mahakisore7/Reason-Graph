# TODO — Reason-Graph

Last updated: 2026-12-14. Context and how-to: [HANDOFF.md](HANDOFF.md).
All GPU runs are done; confirmatory (D60) and secondary (D61) results are frozen.

## Needs the team (not code)

- [ ] Name two annotators for the audits (S8)
- [x] Send the licence email to the BTProp authors (2026-12-13, D40), also asking for their
      labelled FELM-Science file (`felm_science_preprocess_v4.json`, not in their repo)
- [x] BTProp reply received: prompts may be used, labelled FELM-Science file shared (D63)
- [x] Like-for-like check: our code matches the authors' on their GPT-3.5 trees (D65); authors confirmed the 0.8/0.2 values and the code bug (D66)
- [ ] Recommended, about 11-12 GPU-hours (D65, D67): our Llama depth-2 trees on the authors' 618
      sentences. Notebook ready: `notebooks/kaggle_btprop_sentences.ipynb`; then rerun
      `scripts/check_authors_trees.py`
- [ ] Choose the venue with the mentor (Knowledge-Based Systems or IEEE Access are the plan's
      candidates for an analysis paper)
- [ ] Decide what to do with untracked `results/annotation/question_leak.csv`

## Analyses (Phase 18)

- [x] Confirmatory C1–C4 with Holm (D60; `results/frozen/heldout-results/`)
- [x] S1 per cell (in `heldout-results/comparisons.json`)
- [x] S2 in-domain calibration, S3 controls and fitted strengths, S4 mechanism checks, S6
      seeds, S7 development (D61; `results/frozen/heldout-secondary/`)
- [x] S5 semantic entropy, Llama (`heldout-secondary/s5_semantic_entropy/`, 05-results §5)
- [ ] S8 human audits: generate sheets with `scripts/sample_audit.py`, hand out with
      `docs/annotation-guidelines.md`, agreement with `scripts/audit_agreement.py`
- [x] Paper figures: `confirmatory_forest`, `method_ap_by_cell`, `shuffled_vs_real`,
      `dev_vs_heldout` (`scripts/make_paper_figures.py`)
- [x] Exploratory random-placement control (D62; `heldout-secondary/x1_random_placement/`)
- [ ] Optional figures: duplicate drift, loopy vs exact, seed spread, cost
- [ ] Tag `phase-15-complete` and `phase-18-complete`

## Manuscript (Phase 19)

- [x] First full draft for path A, IEEE format (kept outside this public repo)
- [ ] Fill the draft's red placeholders: authors, funding, audit (S8), BTProp check, release tag
- [ ] Confirm three references on a publisher page: Murphy 1999, Platt 1999, Holm 1979
- [ ] Apply every item in `docs/project-log/08-draft-corrections.md`
- [ ] Repeat the related-work search for controls on graph or propagation methods
- [ ] Decide whether the surrogate scorer gets a secondary section
- [x] State that our SelfCheckGPT is the NLI variant with 10 samples (BTProp: prompt variant, 20)
- [x] State that BTProp scores Factcheck-Bench claims and we score sentences
- [ ] Limitations: power, small held-out sets, two verifiers, LLM rewrites, duplicate
      double-counting (S4)
- [ ] Licence and attribution statements (FELM CC BY-NC-SA 4.0, Factcheck-Bench Apache-2.0)
- [ ] Release checklist: code, split files, frozen results, run instructions

## Housekeeping

- [ ] Replace the Hugging Face copies of `h3`, `h4` (D58) and `b2-felm-science-qwen` (D59)
      with the committed copies
- [ ] Delete merged local `phase-*` and `agent-base` branches
- [ ] Remove the sibling worktrees in `../rg-wt/`
- [ ] Update `docs/project-log/02-what-we-built.md` with the Phase 15–18 tooling
- [ ] Second author's GitHub write access (D40 open item)
