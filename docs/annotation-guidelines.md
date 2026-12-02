# Annotation Guidelines — Phase 11 Audits

Written before anyone labels (Phase 11, [phase doc](phases/phase-11-graph-diagnostics.md)). Two
annotators label every item independently; agreement is reported as Cohen's kappa
(`scripts/audit_agreement.py`). Do not discuss items until both have finished.

**Blind labelling.** The sheets (`results/annotation/*.csv`, made by `scripts/sample_audit.py`)
never show the NLI label, the LLM's confidence, the graph's score, or whether a rewrite was
accepted. The matching `*_key.csv` files hold those; **do not open them** until both annotators
have finished and disagreements are resolved.

**General rules**
- Judge with ordinary scientific knowledge and the text itself. Do not search the web: we are
  auditing what the text says, not whether it is true (except for the rewrite audit's
  "label preserved" question, below).
- When genuinely unsure, write `unsure` and a short note. Never guess to fill a cell.
- Write notes in one short sentence.

---

## 1. Cross-link audit (`cross_links.csv`)

Each row is a pair of sentences from the same answer: `sentence_a` and `sentence_b`. Choose the
one relation that best describes them, assuming both are read as plain statements:

| Value | Meaning | Example |
|---|---|---|
| `equivalence` | Each says the same thing as the other (paraphrase). | "Water boils at 100 °C at sea level." / "At sea level, the boiling point of water is 100 °C." |
| `a_entails_b` | If a is true, b must be true; not the other way round. | a: "The Eiffel Tower is in Paris." b: "The Eiffel Tower is in France." |
| `b_entails_a` | If b is true, a must be true; not the other way round. | (as above, swapped) |
| `contradiction` | They cannot both be true. | "The tower is in Paris." / "The tower is in Berlin." |
| `compatible_different` | Same topic, both can be true, neither follows from the other. | "Bluetooth uses 2.4 GHz." / "Bluetooth has a shorter range than WiFi." |
| `unrelated` | Different topics; neither informs the other. | |

Rules:
- Two different facts about one topic are `compatible_different`, **not** `contradiction`. This
  distinction is the main thing the audit measures (the NLI model is suspected of over-calling
  contradiction).
- Use `contradiction` only if both being true is impossible, not merely unusual.
- Entailment must hold for any reader, not only with extra assumptions.
- Pronouns: resolve them from the other sentence of the pair only if it is unambiguous;
  otherwise judge as written.

## 2. Rewrite audit (`rewrites.csv`)

Each row has an `original` FELM segment and a `rewrite` that tries to make it stand alone. Some
rewrites were kept by the pipeline and some were rejected; you are not told which. Answer:

| Column | Values | Question |
|---|---|---|
| `label_preserved` | `yes` / `no` / `unsure` | Would a fact-checker give the rewrite the same true/false verdict as the original? `no` if the rewrite fixes, removes or introduces an error. |
| `content_added` | `yes` / `no` | Does the rewrite state a fact the original did not (beyond resolving pronouns and context)? |
| `content_omitted` | `yes` / `no` | Does the rewrite drop a fact or clause the original stated? |

Resolving "they" to "ground spoilers" from the answer's context is **not** added content.

## 3. Helps / hurts audit (`helps_hurts.csv`)

The 10 sentences the answer graph moved most towards their correct label, and the 10 it moved
most away from it. This audit is explanatory, not blind: the sheet shows the sentence, its
human label, the tree score, the graph score, and the linked sentences with their link labels.
In `cause`, write one sentence on why the score moved, choosing a lead tag where possible:
`correct_support`, `wrong_link` (the link label is wrong), `true_but_irrelevant_link`,
`duplicate_evidence`, `label_error` (FELM label looks wrong), `other`. No agreement statistic is
computed for this audit; both annotators' notes are kept.

---

## Resolving disagreements

1. After both finish, run `python scripts/audit_agreement.py` to get kappa on the raw labels.
2. Meet, discuss only the rows where the labels differ, and write the agreed value into a third
   file (`*_resolved.csv`, same columns). If no agreement, the resolved value is `unsure`.
3. Raw files are never edited after the kappa is computed; the resolved file is what the
   precision and label-change statistics use.
4. Record the date, the annotators' initials and the kappa values in the decision log
   (D45, D46).
