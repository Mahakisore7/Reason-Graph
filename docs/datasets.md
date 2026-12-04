# Datasets (Phase 15)

Loaders live in `src/data/`; every benchmark becomes a list of `Answer`s (one LLM response,
its labelled segments, optional dataset-provided stand-alone rewrites). Splits come from
`split_answers_by_id`: whole answers, answers to the same question kept together, stratified by
"answer contains an error", fit fraction 0.5, seed 42. On FELM-Science this reproduces the frozen
pilot split exactly (62 / 61 answers; regression test in `tests/test_datasets.py`).

Counts: `uv run python scripts/dataset_report.py` (writes `results/dataset_report.json`).

| Dataset | Role (plan §15.1) | Answers | Answers with an error | Segments | False segments | False rate |
|---|---|---|---|---|---|---|
| FELM-Science | development + like-for-like comparison with BTProp | 123 (62 fit / 61 test) | 39 | 595 (291 / 304) | 102 (53 / 49) | 17% |
| FELM world knowledge (`wk`) | held-out, same benchmark family | 178 (89 / 89) | 80 | 489 (273 / 216) | 140 (78 / 62) | 29% |
| Factcheck-Bench | held-out, external (BTProp's "FactCheckGPT") | 92 (46 / 46) | 68 | 277 (148 / 129) | 129 (69 / 60) | 47% |

## FELM (`hkust-nlp/felm`, `all.jsonl`)

- **Licence:** CC BY-NC-SA 4.0 — non-commercial, share-alike, attribution.
- **Domains** (exact strings): `science` (125 records), `wk` (184), `math` (194),
  `reasoning` (208), `writing_rec` (136).
- **Unit:** FELM's own segments, labelled true/false by annotators. Same cleaning as the pilot
  (D26): segments under 4 words and list openers dropped; word-for-word duplicate responses kept
  once. `wk`: 184 records → 178 answers after these rules.
- **Data quirk:** two records (wk 548, reasoning 350) have no `response` text (NaN) but intact
  segments; the response is rebuilt by joining the segments so the answer keeps a stable ID.
- **Stand-alone rewriting:** not shipped. Run
  `scripts/decontextualize_felm.py --dataset felm-wk` (LLM rewrite + NLI entailment guard, D30),
  then pass the output to `scripts/generate_artifacts.py --standalone-file`.

## Factcheck-Bench (`yuxiaw/Factcheck-GPT`, `factcheck-GPT-benchmark.jsonl`)

- **Source:** Wang et al. (2024), *Factcheck-Bench*, Findings of EMNLP. Downloaded on demand into
  `data/factcheck-bench/` (gitignored); never committed.
- **Licence:** Apache-2.0 (repository licence).
- **Content:** 94 ChatGPT responses → 311 sentences → 678 claims, with labels at three levels:
  - response: `response_factuality` True 24 / False 68 / "NA" 2;
  - sentence: `sentence_factuality_label` True 148 / False 129 / "NA" 34 — "NA" exactly when the
    sentence is not check-worthy (`sentence_checkworthiness` = other 16, opinion 13,
    not_a_claim 5);
  - claim: `claims_factuality_label` True 472 / False 159 / "unknown" 47.
- **Primary unit: sentence**, matching FELM segments. Check-worthy sentences with a True/False
  label are kept; "NA" sentences are dropped (2 responses then have none → 92 answers).
- **Stand-alone text:** each sentence has the annotators' `decontext`; 144 of the 277 kept
  sentences differ from their original text. With `--standalone`, `generate_artifacts.py` scores
  the `decontext` version (human decontextualisation, as BTProp used this benchmark); labels stay
  the sentence labels.
- **Claim level:** `src.data.factcheck_bench.load_factcheck_claims` gives 631 labelled claims
  (159 false), keyed by answer and sentence position, for a native-granularity analysis.
- `Factbench.jsonl` in the same repository is a different, larger collection (HaluEval-Dolly
  4,507, FELM-wk 184, Factcheck-GPT 94, FacTool-QA 50) with response-level and claim-level labels
  only; it overlaps FELM-wk and is **not** used.

## Open questions for the protocol (`docs/protocol.md`, Phase 15)

**Resolved in `docs/protocol.md` (D56):** 1 exclude (normalised matching finds 1 FELM-wk and 2 Factcheck-Bench overlaps); 2 AP with prevalence, cells weighted equally; 3 whole held-out sets scored with calibration transferred from FELM-Science, halves only for secondary analyses; 4 human `decontext`; 5 run H0; 6 claim level exploratory only; 7 confirmed. The original questions follow.

1. **Overlap:** one Factcheck-Bench question also appears in FELM-Science (none in FELM-wk).
   Exclude that answer from Factcheck-Bench results, or keep it and disclose? (Recommended:
   exclude, since FELM-Science is development data.)
2. **Prevalence differs a lot** (17% / 29% / 47% false). AP must be reported with prevalence, and
   pooled analyses need per-dataset weighting or stay secondary.
3. **Held-out sizes:** test halves have 62 (FELM-wk) and 60 (Factcheck-Bench) false segments —
   only modestly more than the pilot's 49. Either evaluate on the whole held-out datasets with
   calibration transferred from FELM-Science (the OOD setting), or accept wide intervals and
   pool. Decide with the power estimate (protocol item 6).
4. **Stand-alone text for Factcheck-Bench:** human `decontext` (closer to BTProp's setup) vs our
   LLM rewriting (consistent with FELM). Recommended: human, with LLM rewriting as a sensitivity
   check.
5. **FELM-wk rewriting** needs a new LLM stage (`decontextualize_felm.py --dataset felm-wk`) on
   GPU before generation.
6. **Claim-level reporting** for Factcheck-Bench: secondary analysis only, or a second primary
   unit?
7. **Response-level "NA"** answers (2) and sentence "NA" handling as above — confirm.
