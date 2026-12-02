# Frozen pilot — FELM-Science, Llama-3-8B-Instruct, depth 1 (D38)

The exact files behind every pilot number in `docs/project-log/05-results.md` and the draft.
`manifest.json` lists each file's SHA-256, the code commit, models, dataset hash, the fit and
test answer IDs, a digest of `llm_cache/`, and the known gaps.

This is the **exploratory pilot**: the test half was looked at more than once during
development (D28). Final claims come from the locked-protocol runs (Phase 15).

Regenerate the comparison table:

```bash
uv run python scripts/compare_variants.py --frozen pilot-2026-12
```

Files containing FELM text are derived from FELM (Chen et al., 2023,
<https://huggingface.co/datasets/hkust-nlp/felm>), licensed CC BY-NC-SA 4.0; they are shared
under the same licence, for non-commercial use, with attribution.
