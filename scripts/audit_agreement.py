"""Agreement and audit statistics for the Phase 11 sheets (docs/annotation-guidelines.md):

    Cohen's kappa between two annotators, per labelled column (blank cells skipped, `unsure`
    kept as a category);
    links:    NLI precision per model relation against the resolved human labels, and what the
              model's contradictions really were (the over-calling check);
    rewrites: label-change, added- and omitted-content rates, for accepted and rejected rewrites.

Usage:
    python scripts/audit_agreement.py --kind links \\
        --a results/annotation/cross_links_A.csv --b results/annotation/cross_links_B.csv \\
        [--resolved results/annotation/cross_links_resolved.csv \\
         --key results/annotation/cross_links_key.csv]
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

LABEL_COLUMNS = {
    "links": ["relation"],
    "rewrites": ["label_preserved", "content_added", "content_omitted"],
}
NO_LINK = {"compatible_different", "unrelated"}


def cohen_kappa(a: Sequence[str], b: Sequence[str]) -> float:
    """(p_observed - p_chance) / (1 - p_chance) over items both annotators labelled."""
    pairs = [(x, y) for x, y in zip(a, b, strict=True) if x and y]
    if not pairs:
        raise ValueError("no item was labelled by both annotators")
    n = len(pairs)
    observed = sum(x == y for x, y in pairs) / n
    count_a = Counter(x for x, _ in pairs)
    count_b = Counter(y for _, y in pairs)
    chance = sum(count_a[c] * count_b[c] for c in count_a) / (n * n)
    if chance == 1.0:
        return 1.0  # both used one identical label everywhere
    return (observed - chance) / (1 - chance)


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def agreement(
    rows_a: Sequence[Mapping[str, str]], rows_b: Sequence[Mapping[str, str]], columns: Sequence[str]
) -> dict[str, Any]:
    by_id = {r["item_id"]: r for r in rows_b}
    common = [r for r in rows_a if r["item_id"] in by_id]
    out: dict[str, Any] = {}
    for column in columns:
        a = [r[column].strip().lower() for r in common]
        b = [by_id[r["item_id"]][column].strip().lower() for r in common]
        both = [(x, y) for x, y in zip(a, b, strict=True) if x and y]
        out[column] = {
            "items_labelled_by_both": len(both),
            "raw_agreement": sum(x == y for x, y in both) / len(both) if both else None,
            "kappa": cohen_kappa(a, b) if both else None,
        }
    return out


def nli_precision(
    resolved: Sequence[Mapping[str, str]], key: Sequence[Mapping[str, str]]
) -> dict[str, Any]:
    """For each model relation: how often the resolved human relation agrees. A model
    `no_link` counts as right when humans said compatible_different or unrelated."""
    human = {r["item_id"]: r["relation"].strip().lower() for r in resolved}
    per: dict[str, dict[str, Any]] = {}
    for row in key:
        label = human.get(row["item_id"], "")
        if not label or label == "unsure":
            continue
        model = row["model_relation"]
        entry = per.setdefault(model, {"n": 0, "correct": 0, "human": Counter()})
        entry["n"] += 1
        entry["correct"] += label in NO_LINK if model == "no_link" else label == model
        entry["human"][label] += 1
    return {
        model: {
            "n": e["n"],
            "precision": e["correct"] / e["n"],
            "human_labels": dict(e["human"]),
        }
        for model, e in sorted(per.items())
    }


def rewrite_rates(
    resolved: Sequence[Mapping[str, str]], key: Sequence[Mapping[str, str]]
) -> dict[str, Any]:
    human = {r["item_id"]: r for r in resolved}
    out: dict[str, Any] = {}
    for status in ("True", "False"):
        rows = [
            human[k["item_id"]] for k in key if k["accepted"] == status and k["item_id"] in human
        ]
        decided = [r for r in rows if r["label_preserved"].strip().lower() in ("yes", "no")]
        name = "accepted" if status == "True" else "rejected"
        out[name] = {
            "n": len(rows),
            "unsure": len(rows) - len(decided),
            "label_change_rate": (
                sum(r["label_preserved"].strip().lower() == "no" for r in decided) / len(decided)
                if decided
                else None
            ),
            "content_added_rate": _rate(rows, "content_added"),
            "content_omitted_rate": _rate(rows, "content_omitted"),
        }
    return out


def _rate(rows: Sequence[Mapping[str, str]], column: str) -> float | None:
    decided = [
        r[column].strip().lower() for r in rows if r[column].strip().lower() in ("yes", "no")
    ]
    return sum(x == "yes" for x in decided) / len(decided) if decided else None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--kind", choices=tuple(LABEL_COLUMNS), required=True)
    parser.add_argument("--a", type=Path, required=True)
    parser.add_argument("--b", type=Path, required=True)
    parser.add_argument("--resolved", type=Path, default=None)
    parser.add_argument("--key", type=Path, default=None)
    args = parser.parse_args()

    report: dict[str, Any] = {
        "kind": args.kind,
        "agreement": agreement(read_rows(args.a), read_rows(args.b), LABEL_COLUMNS[args.kind]),
    }
    if args.resolved and args.key:
        resolved, key = read_rows(args.resolved), read_rows(args.key)
        if args.kind == "links":
            report["nli_precision"] = nli_precision(resolved, key)
        else:
            report["rewrite_rates"] = rewrite_rates(resolved, key)
    print(json.dumps(report, indent=2))
    out = args.a.parent / f"audit_report_{args.kind}.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
