# TODO — Reason-Graph

Last updated: 2026-12-09. Context and how-to: [HANDOFF.md](HANDOFF.md).
Rule that governs everything below: no held-out metric is computed until all four Kaggle stages
are complete ([docs/protocol.md](docs/protocol.md) §10).

## Now — GPU runs (Kaggle, `notebooks/kaggle_heldout.ipynb`)

- [x] Stage 1 `STAGE = "llama"` — done 2026-12-07, 0 failures, intake in `results/frozen/heldout/`
- [x] Stage 2 `STAGE = "llama-baselines"` — done 2026-12-08, 0 failures, aligned with the main runs
- [x] Stage 3 `STAGE = "qwen"` — done 2026-12-08, parity passed, 0 failures; Qwen calibration fitted (D58 for the HF copy)
- [x] Stage 4 `STAGE = "qwen-baselines"` — done 2026-12-09, 0 failures (D59 for the FELM-Science index)

Kaggle quota is 30 GPU-hours a week; the four stages need about 31.

## Now — no GPU needed

- [ ] Send the licence email to the BTProp authors; record the date in D40
- [ ] Name two annotators for the audits
- [ ] Generate audit sheets with `scripts/sample_audit.py` (rewrites and NLI links) and hand
      them out with `docs/annotation-guidelines.md`
- [ ] Decide what to do with untracked `results/annotation/question_leak.csv`
- [x] Phase 18 scoring script `scripts/score_protocol.py` (development mode reproduces the
      frozen pilot; confirmatory mode refuses until every run has an intake record)
- [ ] Look for the BTProp supplemental material (processed FELM-Science file)
- [ ] State in the paper that our SelfCheckGPT is the NLI variant with 10 samples, not the
      prompt variant with 20 that BTProp compared against
- [ ] Write the figure code and test it on FELM-Science (forest plot of the four comparisons,
      grouped AP bars, shuffled-link histogram, precision–recall, reliability, duplicate drift,
      loopy vs exact, cost)

## As each stage's zip arrives

- [ ] Unzip into `results/shards/`; check answer counts and failures against the split files
- [ ] Commit run summaries, the FELM-wk rewrites file and the Qwen parity report under
      `results/frozen/heldout/`
- [x] After stage 3: `split_run.py` on `h3-felm-science-qwen-d1`, then
      `fit_calibration_from_shards.py`; commit Qwen's calibration file
- [ ] Replace the Hugging Face copies of `h3`, `h4` (D58) and `b2-felm-science-qwen` (D59) with the committed copies
- [ ] Record any failure, resume or deviation as a decision entry

## After all four stages (Phase 18)

- [x] Score the four cells; confirmatory comparisons C1–C4 with Holm correction (D60;
      `results/frozen/heldout-results/`)
- [ ] Secondary analyses S1–S7 from the protocol
- [ ] Seed-variability table (S6)
- [ ] Human audit agreement (`scripts/audit_agreement.py`, S8)
- [x] Freeze the confirmatory results and update `05-results.md` §4
- [ ] Final tables and figures
- [ ] Tag `phase-15-complete` and `phase-18-complete`

## Manuscript (Phase 19)

- [ ] Rewrite the draft for path A: new title, abstract, questions, contributions
- [ ] Apply every item in `docs/project-log/08-draft-corrections.md`
- [ ] Repeat the related-work search for controls on graph or propagation methods
- [ ] Decide whether the surrogate scorer gets a secondary section
- [ ] Limitations section: power, small held-out sets, two verifiers, LLM rewrites
- [ ] Choose the venue with the mentor (Knowledge-Based Systems or IEEE Access are the plan's
      candidates for an analysis paper)
- [ ] Licence and attribution statements (FELM CC BY-NC-SA 4.0, Factcheck-Bench Apache-2.0)
- [ ] Release checklist: code, split files, frozen results, run instructions

## Housekeeping

- [ ] Delete merged local `phase-*` and `agent-base` branches
- [ ] Remove the sibling worktrees in `../rg-wt/`
- [ ] Update `docs/project-log/02-what-we-built.md` with the Phase 15 tooling
- [ ] Second author's GitHub write access (D40 open item)
