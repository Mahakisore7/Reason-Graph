"""Exploratory, added after the confirmatory scoring: how strong is the C2 shuffled-link control,
and does the answer change with a control that can actually move the links?

C2 rewires links while keeping every sentence's number of links. An answer with one link has only
one such configuration, so its "shuffled" graph is the real graph. This script counts, per cell,
how many linked answers each control can change, then compares the graph with the same number of
links (same labels) placed on sentence pairs drawn uniformly at random (`place_links`).

Same statements, trees, calibration, answers, metric and bootstrap as scripts/score_protocol.py.
Not in docs/protocol.md, so every number here is exploratory.

Usage: python scripts/random_placement_control.py [--resamples 2000]
Writes results/protocol/secondary/random_placement.json
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from scripts.graph_controls import Answer, graph_posteriors, load_answers
from scripts.score_protocol import (
    CONFIRMATORY,
    DEVELOPMENT,
    RULE,
    SEEDS,
    SHARDS,
    CellSpec,
    allowed_ids,
    as_dict,
    curve,
    require_complete_grid,
)
from src.eval.bootstrap import BootstrapResult, Cell, _percentile
from src.eval.metrics import auc_pr_false
from src.inference.controls import Link, place_links, rewire_links
from src.inference.hmt import posterior_root_true
from src.pipeline import build_hidden_markov_tree

OUT = Path("results/protocol/secondary/random_placement.json")
Control = Callable[[Sequence[Link], int, random.Random], list[Link]]
PROBE_SEEDS = 200  # draws used to decide whether a control can change an answer at all


def can_change(links: Sequence[Link], num_sentences: int, control: Control) -> bool:
    """Does any draw give a different set of (pair, label) links?"""
    original = {(x.child, x.parent, x.relationship) for x in links}
    for seed in range(PROBE_SEEDS):
        drawn = control(links, num_sentences, random.Random(seed))
        if {(x.child, x.parent, x.relationship) for x in drawn} != original:
            return True
    return False


def reach(answers: Sequence[Answer]) -> dict[str, int]:
    linked = [a for a in answers if a.links[RULE]]
    return {
        "answers": len(answers),
        "answers_with_several_sentences": sum(len(a.trees) > 1 for a in answers),
        "sentence_pairs": sum(len(a.trees) * (len(a.trees) - 1) // 2 for a in answers),
        "linked_answers": len(linked),
        "links": sum(len(a.links[RULE]) for a in linked),
        "linked_answers_with_one_link": sum(len(a.links[RULE]) == 1 for a in linked),
        "changeable_by_degree_preserving": sum(
            can_change(a.links[RULE], len(a.trees), rewire_links) for a in linked
        ),
        "changeable_by_random_placement": sum(
            can_change(a.links[RULE], len(a.trees), place_links) for a in linked
        ),
    }


def weighted_ap(labels: Sequence[bool], p_true: Sequence[float], weights: Any) -> Any:
    """AP for the false class (sklearn's definition, ties grouped) for every row of `weights`,
    a resamples x sentences matrix of how often each sentence was drawn."""
    risk = np.array([1 - p for p in p_true])
    order = np.argsort(-risk, kind="stable")
    last_of_tie = np.append(np.diff(risk[order]) != 0, True)
    w = weights[:, order]
    false = np.array([not y for y in labels], dtype=float)[order]
    tp = np.cumsum(w * false, axis=1)[:, last_of_tie]
    drawn = np.cumsum(w, axis=1)[:, last_of_tie]
    precision = np.divide(tp, drawn, out=np.zeros_like(tp), where=drawn > 0)
    recall = tp / tp[:, -1:]
    return (np.diff(recall, axis=1, prepend=0.0) * precision).sum(axis=1)


def fast_pooled_bootstrap(
    cells: Sequence[Cell], *, n_resamples: int = 2000, seed: int = 0
) -> BootstrapResult:
    """pooled_paired_cluster_bootstrap for AP, vectorised over resamples. Same random draws in the
    same order, so the result is the same (tested); about 100 times faster with 50 seeds."""
    clusters = {c.dataset: sorted(set(c.groups), key=str) for c in cells}
    rng = random.Random(seed)
    counts = {d: np.zeros((n_resamples + 1, len(ids))) for d, ids in clusters.items()}
    for d in counts:
        counts[d][0] = 1  # row 0 is the full data
    for r in range(1, n_resamples + 1):
        for d, ids in clusters.items():
            for _ in ids:
                counts[d][r, rng.randrange(len(ids))] += 1
    total = np.zeros(n_resamples + 1)
    valid = np.ones(n_resamples + 1, dtype=bool)
    for c in cells:
        column = {g: k for k, g in enumerate(clusters[c.dataset])}
        weights = counts[c.dataset][:, [column[g] for g in c.groups]]
        truth = np.array(c.labels, dtype=bool)
        ok = (weights[:, truth].sum(axis=1) > 0) & (weights[:, ~truth].sum(axis=1) > 0)
        valid &= ok
        safe = np.where(ok[:, None], weights, 1.0)  # skipped rows: any defined value will do
        for vectors, sign in ((c.scores_b, 1.0), (c.scores_a, -1.0)):
            for v in vectors:
                total += sign * weighted_ap(c.labels, v, safe) / len(vectors)
    total /= len(cells)
    diffs = sorted(float(x) for x in total[1:][valid[1:]])
    return BootstrapResult(
        diff=float(total[0]),
        ci_low=_percentile(diffs, 0.025),
        ci_high=_percentile(diffs, 0.975),
        share_above_zero=sum(d > 0 for d in diffs) / len(diffs),
        n_valid=len(diffs),
        n_skipped=n_resamples - len(diffs),
    )


def score(spec: CellSpec, resamples: int) -> tuple[dict[str, Any], Cell, Cell]:
    calibration = curve(spec.calibration)
    answers = load_answers(SHARDS / spec.run, allowed_ids(spec))
    labels = [y for a in answers for y in a.labels]
    groups = [a.answer_id for a in answers for _ in a.labels]
    trees = [
        posterior_root_true(build_hidden_markov_tree(t, calibration))
        for a in answers
        for t in a.trees
    ]
    memo: dict[tuple[str, tuple[Link, ...]], list[float]] = {}

    def posteriors(a: Answer, links: Sequence[Link]) -> list[float]:
        # Short answers draw the same few graphs again and again: compute each once. Sorted, so
        # the order of the factors (which cannot change the result) does not split the cache.
        key = (a.answer_id, tuple(sorted(links, key=lambda x: (x.child, x.parent))))
        if key not in memo:
            memo[key] = graph_posteriors(a.trees, key[1], calibration)[0]
        return memo[key]

    graph = [p for a in answers for p in posteriors(a, a.links[RULE])]
    placed = []
    for seed in range(SEEDS):
        rng = random.Random(seed)
        placed.append(
            [
                p
                for a in answers
                for p in posteriors(a, place_links(a.links[RULE], len(a.trees), rng))
            ]
        )
    real_ap = auc_pr_false(labels, graph)
    placed_ap = [auc_pr_false(labels, v) for v in placed]
    vs_placed = Cell(spec.dataset, groups, labels, placed, [graph])
    placed_vs_trees = Cell(spec.dataset, groups, labels, [trees], placed)
    row = {
        "dataset": spec.dataset,
        "verifier": spec.verifier,
        "run": spec.run,
        "reach": reach(answers),
        "ap": {
            "trees": auc_pr_false(labels, trees),
            "graph": real_ap,
            "random_placement_mean": statistics.fmean(placed_ap),
            "random_placement_sd": statistics.stdev(placed_ap),
            "random_placement_per_seed": placed_ap,
        },
        "share_of_seeds_at_least_real": statistics.fmean(x >= real_ap for x in placed_ap),
        "graph_minus_random_placement": as_dict(
            fast_pooled_bootstrap([vs_placed], n_resamples=resamples)
        ),
    }
    return row, vs_placed, placed_vs_trees


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--resamples", type=int, default=2000)
    args = parser.parse_args()
    require_complete_grid(CONFIRMATORY)

    report: dict[str, Any] = {"status": "exploratory (not in docs/protocol.md)", "seeds": SEEDS}
    for name, specs in (("heldout", CONFIRMATORY), ("development", DEVELOPMENT)):
        scored = [(s, *score(s, args.resamples)) for s in specs]
        report[name] = {
            "cells": [row for _, row, _, _ in scored],
            "pooled_graph_minus_random_placement": as_dict(
                fast_pooled_bootstrap(
                    [c for s, _, c, _ in scored if s.pooled],
                    n_resamples=args.resamples,
                )
            ),
            "pooled_random_placement_minus_trees": as_dict(
                fast_pooled_bootstrap(
                    [c for s, _, _, c in scored if s.pooled],
                    n_resamples=args.resamples,
                )
            ),
        }
        for row in report[name]["cells"]:
            d = row["graph_minus_random_placement"]
            print(
                f"{row['dataset']}/{row['verifier']}: trees {row['ap']['trees']:.3f} graph "
                f"{row['ap']['graph']:.3f} placed {row['ap']['random_placement_mean']:.3f}"
                f"±{row['ap']['random_placement_sd']:.3f}  real-placed {d['diff']:+.3f} "
                f"[{d['ci_low']:+.3f}, {d['ci_high']:+.3f}]  seeds>=real "
                f"{row['share_of_seeds_at_least_real']:.0%}  {row['reach']}"
            )
        for key in ("pooled_graph_minus_random_placement", "pooled_random_placement_minus_trees"):
            d = report[name][key]
            print(f"  {name} {key}: {d['diff']:+.4f} [{d['ci_low']:+.4f}, {d['ci_high']:+.4f}]")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2), encoding="utf-8", newline="\n")
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    main()
