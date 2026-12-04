"""Fits the emission model (calibration) from a generation run's shards, without the LLM.

Each sentence's tree root carries the verifier's P(True) for the stand-alone statement -- the
same number scripts/fit_emission_model.py asks the LLM for -- so the lookup table and the
logistic curve can be fitted from saved artifacts. Used for the second verifier (protocol §4):
Qwen's FELM-Science fit-half run gives the calibration that is then transferred unchanged to the
held-out datasets.

Only answers listed in the manifest's `fit_answer_ids` are used; anything else in the run is
refused, so a test-half answer can never leak into the fit.

Usage:
    python scripts/fit_calibration_from_shards.py \\
        --run results/shards/h3-felm-science-qwen2.5-7b-instruct-d1-fit \\
        --name qwen2.5-7b-instruct-standalone
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from scripts.fit_emission_model import BIN_EDGES, FIT_FRACTION, SPLIT_SEED, bin_index, fit_logistic
from src.artifacts.shards import read_meta, read_records

MANIFEST = Path("results/frozen/pilot-2026-12/manifest.json")


def root_examples(records: Iterable[dict[str, Any]]) -> list[tuple[float, bool]]:
    """(root confidence, label) per sentence with a tree; sentences without one are skipped."""
    examples = []
    for record in records:
        for sentence, tree in zip(record["sentences"], record["trees"], strict=True):
            if tree is None:
                continue
            root = next(n for n in tree["nodes"] if n["node_id"] == tree["root_id"])
            examples.append((float(root["confidence"]), bool(sentence["label"])))
    return examples


def fit_emission(examples: list[tuple[float, bool]]) -> dict[str, Any]:
    num_bins = len(BIN_EDGES) + 1
    counts = {True: [0] * num_bins, False: [0] * num_bins}
    for confidence, is_true in examples:
        counts[is_true][bin_index(confidence)] += 1
    probs = {label: [c / sum(cs) if sum(cs) else 0.0 for c in cs] for label, cs in counts.items()}
    logistic = fit_logistic([c for c, _ in examples], [t for _, t in examples])
    return {
        "num_examples": len(examples),
        "bins_sep": BIN_EDGES,
        "counts_true": counts[True],
        "counts_false": counts[False],
        "emission_probs_true": probs[True],
        "emission_probs_false": probs[False],
        "lookup_table": {
            str(b): {"true": probs[True][b], "false": probs[False][b]} for b in range(num_bins)
        },
        "logistic": {
            "slope": logistic.slope,
            "intercept": logistic.intercept,
            "base_rate_true": logistic.base_rate_true,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, required=True, help="a fit-half run (split_run.py)")
    parser.add_argument("--name", required=True, help="e.g. qwen2.5-7b-instruct-standalone")
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--out-dir", type=Path, default=Path("results"))
    args = parser.parse_args()

    fit_ids = set(json.loads(args.manifest.read_text(encoding="utf-8"))["fit_answer_ids"])
    records = list(read_records(args.run))
    outside = [r["answer_id"] for r in records if r["answer_id"] not in fit_ids]
    if outside:
        raise SystemExit(f"{len(outside)} answers are not in the fit half; split the run first")
    examples = root_examples(records)
    meta = read_meta(args.run)
    result = {
        "dataset": "FELM-Science",
        "llm": meta.get("llm"),
        "confidence_method": meta.get("confidence_method"),
        "split": {"part": "fit", "fit_fraction": FIT_FRACTION, "seed": SPLIT_SEED},
        "standalone_rewrites": bool(meta.get("standalone")),
        "source_run": meta.get("run_id"),
        **fit_emission(examples),
    }
    out = args.out_dir / f"emission_model_felm_science_{args.name}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    false = sum(not t for _, t in examples)
    print(f"Fitted on {len(examples)} sentences ({false} false) from {len(records)} answers")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
