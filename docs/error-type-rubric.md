# Error-Type Rubric (Phase 13.5)

Written before any labelling. Used to ask whether semantic entropy and the answer graph catch
different kinds of false sentence. The results are **stratified diagnostics**, not evidence about
causes inside the model.

## What you see

`results/annotation/error_types.csv` (from `scripts/export_error_types.py`): one row per false
sentence that has sampled answers. Columns: the claim, the key question the model generated
about it, and the 5 sampled answers to that question (separated by `||`). You do **not** see the
entropy, cluster assignments, model scores or any other annotator's labels. Do not look them up.

## Labels (`error_type` column)

| Label | When to use it |
|---|---|
| `stable` (sample-stable incorrect) | At least 4 of 5 samples give the **same answer in meaning**, and that answer agrees with the false claim. The model is consistently wrong. |
| `variable` | The samples give **two or more different answers in meaning** (no single answer has 4 of 5), whether or not one of them matches the claim. The model is unsure. |
| `stable_other` | At least 4 of 5 samples agree in meaning, but on an answer that **contradicts** the claim. The model knows better when asked directly. |
| `uncertain` | You cannot decide: the question does not target the false part of the claim, samples are off-topic or refusals, or meaning is too vague to compare. Explain in `notes`. |

Rules for "same in meaning":
- Paraphrases, added detail that does not change the answer, and different units of the same
  value count as the same ("Paris" = "the French capital, Paris").
- A more specific answer that is consistent with a less specific one counts as the same only if
  it answers the question the same way ("in Europe" vs "in Paris" for "Which city?" are different).
- A refusal or "I don't know" is its own meaning.

If the question does not ask about the part of the claim that makes it false, label `uncertain`
and write "question misses the error" in `notes`. Also record in `notes` if the question gives
away the claim's answer (leaks it).

## Procedure

1. Two annotators label independently, without discussion.
2. Agreement is reported as Cohen's kappa over the four labels.
3. Disagreements are then discussed and a resolved label is recorded in a separate column
   (`resolved`); both original labels are kept.
4. Analysis uses resolved labels; `uncertain` rows are reported but excluded from per-type
   detection rates.

## Report

For each scorer in `scripts/fusion_ablation.py`: the share of `stable` and of `variable` false
sentences ranked in the lowest-P(true) decile and the mean rank percentile, with counts. With
the pilot's 12 labelled rows this is descriptive only.
