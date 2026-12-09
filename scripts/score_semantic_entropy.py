"""Protocol S5: semantic entropy (Llama only), alone and against Trees, on the held-out cells.

Reads the semantic-entropy scores written by `score_baselines.py --semantic-entropy` (one file per
dataset, rows in the main run's order) and the frozen confirmatory per-sentence scores, pairs
them sentence by sentence, and reports AP/AUROC of each and the paired cluster bootstrap of
AP(Trees) - AP(semantic entropy). Only the confirmatory answers are used (exclusions and the
missing-data rule already applied there). Sentences with no semantic-entropy score (no parseable
claim question) are dropped from S5 only, and counted (protocol §9).

Usage: python scripts/score_semantic_entropy.py
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from scripts.score_baselines import aligned_rows
from src.artifacts.shards import read_records
from src.eval.bootstrap import bootstrap_p_value, paired_cluster_bootstrap
from src.eval.metrics import auc_pr_false, auroc

SHARDS = Path("results/shards")
SECONDARY = Path("results/protocol/secondary")
CELLS = (
    ("felm-wk", "b1-felm-wk-llama", "h1-felm-wk-llama-d1"),
    ("factcheck-bench", "b1-factcheck-bench-llama", "h2-factcheck-bench-llama-d1"),
)


def keyed(groups: Sequence[str], values: Sequence[Any]) -> dict[tuple[str, int], Any]:
    """(answer_id, sentence index within the answer) -> value, for rows grouped by answer."""
    out: dict[tuple[str, int], Any] = {}
    seen: dict[str, int] = {}
    for g, v in zip(groups, values, strict=True):
        k = seen.get(g, 0)
        out[(g, k)] = v
        seen[g] = k + 1
    return out


def pair(se_rows: Sequence[tuple[str, int, float | None]], cell: dict[str, Any]) -> dict[str, Any]:
    trees = keyed(cell["groups"], cell["scores"]["trees"])
    labels = keyed(cell["groups"], cell["labels"])
    groups, ys, a, b, missing = [], [], [], [], 0
    for answer, k, se in se_rows:
        if (answer, k) not in trees:
            continue  # not a confirmatory answer
        if se is None:
            missing += 1
            continue
        groups.append(answer)
        ys.append(bool(labels[(answer, k)]))
        a.append(float(se))
        b.append(float(trees[(answer, k)]))
    result = paired_cluster_bootstrap(groups, ys, a, b, auc_pr_false)
    return {
        "answers": len(set(groups)),
        "sentences": len(ys),
        "false": sum(not y for y in ys),
        "missing_semantic_entropy": missing,
        "semantic_entropy": {"ap": auc_pr_false(ys, a), "auroc": auroc(ys, a)},
        "trees": {"ap": auc_pr_false(ys, b), "auroc": auroc(ys, b)},
        "trees_minus_semantic_entropy_ap": {
            "diff": result.diff,
            "ci_low": result.ci_low,
            "ci_high": result.ci_high,
            "p": bootstrap_p_value(result),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--scores", type=Path, default=Path("results/frozen/heldout-results/scores.json")
    )
    parser.add_argument("--out", type=Path, default=SECONDARY / "semantic_entropy.json")
    args = parser.parse_args()
    cells = {
        c["dataset"]: c
        for c in json.loads(args.scores.read_text(encoding="utf-8"))
        if c["verifier"] == "llama"
    }
    report: dict[str, Any] = {"analysis": "S5 semantic entropy, Llama (secondary)", "cells": {}}
    for dataset, baseline, main_run in CELLS:
        se = json.loads(
            (SECONDARY / f"baselines_se_{dataset}-llama.json").read_text(encoding="utf-8")
        )
        rows = aligned_rows(
            list(read_records(SHARDS / baseline)), list(read_records(SHARDS / main_run))
        )
        p_true = se["methods"]["semantic_entropy"]["p_true"]
        se_rows = [(answer, k, p) for (answer, _, k), p in zip(rows, p_true, strict=True)]
        r = pair(se_rows, cells[dataset])
        report["cells"][f"{dataset}/llama"] = r
        d = r["trees_minus_semantic_entropy_ap"]
        print(
            f"{dataset:16s} {r['sentences']} sentences ({r['missing_semantic_entropy']} without SE)"
            f"  SE AP {r['semantic_entropy']['ap']:.3f} AUROC {r['semantic_entropy']['auroc']:.3f}"
            f"  Trees AP {r['trees']['ap']:.3f}  Trees - SE {d['diff']:+.3f} "
            f"[{d['ci_low']:+.3f}, {d['ci_high']:+.3f}]"
        )
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
