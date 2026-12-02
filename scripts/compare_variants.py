"""Paired comparisons between scoring variants, with 95% intervals from a paired cluster
bootstrap over whole answers (D39). Reads saved predictions only -- no model calls.

Usage:
    python scripts/compare_variants.py                         # from results/
    python scripts/compare_variants.py --frozen pilot-2026-12  # from results/frozen/<name>/
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.eval.bootstrap import Metric, paired_cluster_bootstrap
from src.eval.metrics import auc_pr_false, auroc

DEFAULT_NAME = "meta-llama-3-8b-instruct-standalone"

# (baseline, candidate): the comparisons reported in the paper.
COMPARISONS = [
    ("raw", "curve_tree"),
    ("curve_tree", "curve_graph_no_contradiction"),
    ("raw", "curve_graph_no_contradiction"),
    ("curve_tree", "curve_graph"),
    ("table_tree", "table_graph_no_contradiction"),
]

METRICS: dict[str, Metric] = {"ap": auc_pr_false, "auroc": auroc}


def load_columns(folder: Path, name: str) -> tuple[list[str], list[bool], dict[str, list[float]]]:
    """Per-sentence scores for every variant, aligned by statement, grouped by answer."""
    graph = json.loads((folder / f"felm_science_graph_{name}.json").read_text(encoding="utf-8"))
    sentences = [s for answer in graph["answers"] for s in answer["sentences"]]
    groups = [str(a) for a, answer in enumerate(graph["answers"]) for _ in answer["sentences"]]
    tree = json.loads((folder / f"felm_science_auroc_{name}.json").read_text(encoding="utf-8"))
    predictions = tree["predictions"]
    if [p["statement"] for p in predictions] != [s["statement"] for s in sentences]:
        raise ValueError("tree and graph results are not in the same sentence order")

    columns = {v: [float(p[v]) for p in predictions] for v in tree["auroc"]}
    for v in ("table_graph", "curve_graph"):
        columns[v] = [float(s[v]) for s in sentences]
    for path in sorted(folder.glob(f"felm_science_graph_{name}-*.json")):
        rule = path.stem.removeprefix(f"felm_science_graph_{name}-")
        rows = [
            s
            for answer in json.loads(path.read_text(encoding="utf-8"))["answers"]
            for s in answer["sentences"]
        ]
        if [r["statement"] for r in rows] != [s["statement"] for s in sentences]:
            raise ValueError(f"{path.name} is not in the same sentence order")
        for v in ("table_graph", "curve_graph"):
            columns[f"{v}_{rule}"] = [float(r[v]) for r in rows]
    return groups, [bool(s["label"]) for s in sentences], columns


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", default=DEFAULT_NAME)
    parser.add_argument("--frozen", default=None, help="read results/frozen/<FROZEN>/")
    parser.add_argument("--resamples", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    folder = Path("results/frozen") / args.frozen if args.frozen else Path("results")
    groups, labels, columns = load_columns(folder, args.name)
    print(f"{len(labels)} sentences, {labels.count(False)} false, {len(set(groups))} answers")
    print(f"{'comparison':<52} {'metric':<6} {'diff':>7} {'95% interval':>18} {'>0':>5}")

    rows = []
    for base, cand in COMPARISONS:
        if base not in columns or cand not in columns:
            continue
        for metric_name, metric in METRICS.items():
            r = paired_cluster_bootstrap(
                groups,
                labels,
                columns[base],
                columns[cand],
                metric,
                n_resamples=args.resamples,
                seed=args.seed,
            )
            rows.append(
                {
                    "baseline": base,
                    "candidate": cand,
                    "metric": metric_name,
                    "diff": r.diff,
                    "ci_low": r.ci_low,
                    "ci_high": r.ci_high,
                    "share_above_zero": r.share_above_zero,
                    "n_valid": r.n_valid,
                    "n_skipped": r.n_skipped,
                }
            )
            label = f"{cand} - {base}"
            interval = f"[{r.ci_low:+.3f}, {r.ci_high:+.3f}]"
            print(
                f"{label:<52} {metric_name:<6} {r.diff:+7.3f} {interval:>18} "
                f"{r.share_above_zero:5.0%}"
            )

    out = folder / f"comparisons_{args.name}.json"
    out.write_text(
        json.dumps(
            {
                "resamples": args.resamples,
                "seed": args.seed,
                "unit": "answer (paired cluster bootstrap, percentile 95% interval)",
                "comparisons": rows,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
