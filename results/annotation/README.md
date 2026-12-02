# Human audit sheets (Phase 11)

Made by `scripts/sample_audit.py`; labelled by two annotators following
[docs/annotation-guidelines.md](../../docs/annotation-guidelines.md); scored by
`scripts/audit_agreement.py`.

| File | What it is |
|---|---|
| `cross_links.csv` | Blind sentence pairs for the cross-link audit |
| `rewrites.csv` | Blind original/rewrite pairs for the rewrite audit |
| `helps_hurts.csv` | Sentences the graph moved most, with scores (explanatory) |
| `*_key.csv` | Model labels, NLI probabilities, accepted/rejected flags — open only after labelling |
| `*_A.csv`, `*_B.csv` | Each annotator's labels (never edited after kappa is computed) |
| `*_resolved.csv` | Agreed labels after discussion |

These files are committed: they are our data and the paper depends on them.

The sentences are derived from FELM (Chen et al., 2023,
<https://huggingface.co/datasets/hkust-nlp/felm>), licensed CC BY-NC-SA 4.0; they are shared
under the same licence, for non-commercial use, with attribution.
