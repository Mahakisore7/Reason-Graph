"""Scores the sampling baselines from shards (scripts/generate_baseline_samples.py) on CPU,
aligned sentence by sentence with a main run (scripts/generate_artifacts.py), so every method is
compared on the same sentences with the same metric code.

    selfcheck_nli      SelfCheckGPT-NLI from the saved (response, sentence) NLI probabilities.
    semantic_entropy   HOOK: enabled once src/uncertainty/semantic_entropy.py is merged; scored
                       as P(true) = exp(-H) (monotone in entropy, so ranking metrics are exact;
                       Brier and log loss are not meaningful for it).

F1 is cross-fitted for every method (D36). The oracle-threshold F1 -- threshold chosen on the
same data, as in BTProp's tables -- is reported separately, for historical comparison only.

Usage:
    python scripts/score_baselines.py --baselines results/shards/baselines-<...> \\
        [--main results/shards/felm-science-test-<...>] [--semantic-entropy]
"""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from src.artifacts.shards import read_meta, read_records
from src.baselines.selfcheck import selfcheck_nli_p_true
from src.eval.metrics import all_metrics, best_threshold, f1_false
from src.tree.nli_labeler import DirectionalNLI

Scorer = Callable[[dict[str, Any]], list[float | None]]


def selfcheck_scores(record: dict[str, Any]) -> list[float | None]:
    return [selfcheck_nli_p_true(per_sample) for per_sample in record["selfcheck_nli"]]


def semantic_entropy_scorer(nli: DirectionalNLI) -> Scorer:
    """HOOK for the semantic-entropy baseline. Needs src.uncertainty.semantic_entropy
    (cluster_by_bidirectional_entailment, discrete_semantic_entropy) from the Phase 13 branch.
    A sentence's entropy is the mean over its claim questions; no question -> None (dropped from
    the comparison, and counted)."""
    from src.uncertainty.semantic_entropy import (
        cluster_by_bidirectional_entailment,
        discrete_semantic_entropy,
    )

    def score(record: dict[str, Any]) -> list[float | None]:
        out: list[float | None] = []
        for items in record["claim_questions"]:
            entropies = [
                discrete_semantic_entropy(
                    cluster_by_bidirectional_entailment(it["question"], it["answers"], nli)
                )
                for it in items
                if it["answers"]
            ]
            out.append(math.exp(-sum(entropies) / len(entropies)) if entropies else None)
        return out

    return score


def aligned_rows(
    baseline_records: Sequence[dict[str, Any]], main_records: Sequence[dict[str, Any]] | None
) -> list[tuple[str, dict[str, Any], int]]:
    """(answer_id, baseline record, sentence index) in the main run's order. Without a main run,
    the baseline run's own order. Statements must match the main run exactly."""
    by_id = {r["answer_id"]: r for r in baseline_records}
    order = main_records if main_records is not None else baseline_records
    rows = []
    for main in order:
        record = by_id.get(main["answer_id"])
        if record is None:
            raise ValueError(f"answer {main['answer_id']} missing from the baseline run")
        ours = [s["statement"] for s in main["sentences"]]
        theirs = [s["statement"] for s in record["sentences"]]
        if ours != theirs:
            raise ValueError(f"answer {main['answer_id']}: sentences differ from the main run")
        rows += [(main["answer_id"], record, k) for k in range(len(ours))]
    return rows


def score_method(rows: Sequence[tuple[str, dict[str, Any], int]], scorer: Scorer) -> dict[str, Any]:
    per_record: dict[str, list[float | None]] = {}
    labels, scores, groups, kept = [], [], [], []
    for answer, record, k in rows:
        if answer not in per_record:
            per_record[answer] = scorer(record)
        value = per_record[answer][k]
        kept.append(value)
        if value is None:
            continue
        labels.append(bool(record["sentences"][k]["label"]))
        scores.append(value)
        groups.append(answer)
    group_ids = {g: i for i, g in enumerate(dict.fromkeys(groups))}
    metrics: dict[str, Any] = dict(all_metrics(labels, scores, [group_ids[g] for g in groups]))
    oracle_t = best_threshold(labels, scores)
    return {
        "metrics": metrics,
        "historical_oracle_threshold_f1": {
            "value": f1_false(labels, scores, oracle_t),
            "note": "threshold chosen on the scored data itself (BTProp's protocol); "
            "for comparison with printed numbers only, never a result",
        },
        "num_scored": len(scores),
        "num_missing": sum(v is None for v in kept),
        "p_true": kept,
    }


def cost(records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    calls = [c for r in records for c in r["calls"]]
    return {
        "llm_calls": len(calls),
        "uncached_calls": sum(c["cached"] is False for c in calls),
        "prompt_tokens": sum(c["prompt_tokens"] or 0 for c in calls),
        "completion_tokens": sum(c["completion_tokens"] or 0 for c in calls),
        "llm_seconds": sum(c["seconds"] for c in calls),
        "nli_pairs": sum(len(r["nli"]) for r in records),
        "answer_seconds": sum(r["seconds"] for r in records),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baselines", type=Path, required=True)
    parser.add_argument("--main", type=Path, default=None, help="main run, for sentence order")
    parser.add_argument("--semantic-entropy", action="store_true")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    records = list(read_records(args.baselines))
    main_records = list(read_records(args.main)) if args.main else None
    rows = aligned_rows(records, main_records)
    methods: dict[str, Scorer] = {"selfcheck_nli": selfcheck_scores}
    if args.semantic_entropy:
        from src.tree.nli_cache import CachedNLI
        from src.tree.nli_labeler import CrossEncoderDirectionalNLI

        nli = CachedNLI(CrossEncoderDirectionalNLI(), Path("nli_cache"))
        methods["semantic_entropy"] = semantic_entropy_scorer(nli)

    report = {
        "baseline_run": read_meta(args.baselines),
        "main_run": read_meta(args.main)["run_id"] if args.main else None,
        "answer_ids": list(dict.fromkeys(a for a, _, _ in rows)),
        "statements": [r["sentences"][k]["statement"] for _, r, k in rows],
        "labels": [r["sentences"][k]["label"] for _, r, k in rows],
        "methods": {name: score_method(rows, fn) for name, fn in methods.items()},
        "cost": cost(records),
    }
    for name, result in report["methods"].items():
        m = result["metrics"]
        print(
            f"{name:<18} AP {m['auc_pr_false']:.3f}  AUROC {m['auroc']:.3f}  "
            f"F1 {m['f1_false']:.3f}  ({result['num_scored']} scored, "
            f"{result['num_missing']} missing)"
        )
    out = args.out or Path(f"results/baselines_{args.baselines.name}.json")
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
