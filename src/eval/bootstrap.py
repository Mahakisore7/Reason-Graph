"""Paired cluster bootstrap for comparing two scorers on the same statements.

Statements of one answer are not independent, so whole answers (clusters) are resampled with
replacement; both scorers are evaluated on the SAME resample, which is what makes it paired.
The result is the point difference (B minus A on the full data) with a percentile 95% interval.

A resample that contains no false statement (or no true one) leaves AUROC and AP undefined. Such
resamples are skipped and counted in `n_skipped`, never filled in.
"""

from __future__ import annotations

import random
from collections.abc import Callable, Hashable, Sequence
from dataclasses import dataclass

Metric = Callable[[Sequence[bool], Sequence[float]], float]


@dataclass(frozen=True)
class BootstrapResult:
    diff: float  # metric(B) - metric(A) on the full data
    ci_low: float
    ci_high: float
    share_above_zero: float  # secondary only; the interval is the result
    n_valid: int
    n_skipped: int


def _percentile(sorted_values: Sequence[float], q: float) -> float:
    """Linear interpolation between closest ranks (numpy's default)."""
    position = q * (len(sorted_values) - 1)
    lower = int(position)
    upper = min(lower + 1, len(sorted_values) - 1)
    weight = position - lower
    return sorted_values[lower] * (1 - weight) + sorted_values[upper] * weight


def paired_cluster_bootstrap(
    groups: Sequence[Hashable],
    labels: Sequence[bool],
    scores_a: Sequence[float],
    scores_b: Sequence[float],
    metric: Metric,
    *,
    n_resamples: int = 2000,
    seed: int = 0,
    confidence: float = 0.95,
) -> BootstrapResult:
    if not (len(groups) == len(labels) == len(scores_a) == len(scores_b)):
        raise ValueError("groups, labels and both score lists must have the same length")

    members: dict[Hashable, list[int]] = {}
    for i, g in enumerate(groups):
        members.setdefault(g, []).append(i)
    clusters = list(members.values())

    rng = random.Random(seed)
    diffs: list[float] = []
    skipped = 0
    for _ in range(n_resamples):
        picks = [rng.randrange(len(clusters)) for _ in clusters]
        idx = [i for c in picks for i in clusters[c]]
        sample_labels = [labels[i] for i in idx]
        if all(sample_labels) or not any(sample_labels):
            skipped += 1
            continue
        a = metric(sample_labels, [scores_a[i] for i in idx])
        b = metric(sample_labels, [scores_b[i] for i in idx])
        diffs.append(b - a)

    if not diffs:
        raise ValueError("every resample was missing a class; the comparison is undefined")
    diffs.sort()
    tail = (1 - confidence) / 2
    return BootstrapResult(
        diff=metric(labels, scores_b) - metric(labels, scores_a),
        ci_low=_percentile(diffs, tail),
        ci_high=_percentile(diffs, 1 - tail),
        share_above_zero=sum(d > 0 for d in diffs) / len(diffs),
        n_valid=len(diffs),
        n_skipped=skipped,
    )


def bootstrap_p_value(result: BootstrapResult) -> float:
    """Two-sided bootstrap p-value, 2 * min(share above 0, share at or below 0), capped at 1.
    Used only for the Holm correction across the protocol's confirmatory comparisons."""
    return min(1.0, 2 * min(result.share_above_zero, 1 - result.share_above_zero))


def holm_adjust(p_values: Sequence[float]) -> list[float]:
    """Holm-Bonferroni adjusted p-values, in the input order."""
    order = sorted(range(len(p_values)), key=lambda i: p_values[i])
    adjusted = [0.0] * len(p_values)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(p_values) - rank) * p_values[i]))
        adjusted[i] = running
    return adjusted


@dataclass(frozen=True)
class Cell:
    """One (dataset, verifier) cell of a pooled comparison. `scores_a` / `scores_b` hold one or
    more score vectors; a cell's metric is the mean over its vectors (e.g. 50 shuffled-link
    seeds count as one comparator)."""

    dataset: str
    groups: Sequence[Hashable]
    labels: Sequence[bool]
    scores_a: Sequence[Sequence[float]]
    scores_b: Sequence[Sequence[float]]


def _cell_value(
    metric: Metric, labels: Sequence[bool], vectors: Sequence[Sequence[float]], idx: Sequence[int]
) -> float:
    sample_labels = [labels[i] for i in idx]
    return sum(metric(sample_labels, [v[i] for i in idx]) for v in vectors) / len(vectors)


def pooled_paired_cluster_bootstrap(
    cells: Sequence[Cell],
    metric: Metric,
    *,
    n_resamples: int = 2000,
    seed: int = 0,
    confidence: float = 0.95,
) -> BootstrapResult:
    """Mean over cells of metric(B) - metric(A), with cells weighted equally.

    Answers are resampled within each dataset, once per resample, and the same resampled answers
    are used by every cell of that dataset (two verifiers score the same answers, so they stay
    paired). A resample in which any cell lacks a class is skipped and counted."""
    if not cells:
        raise ValueError("no cells")
    clusters: dict[str, list[Hashable]] = {}
    for cell in cells:
        n = len(cell.labels)
        if len(cell.groups) != n or any(len(v) != n for v in [*cell.scores_a, *cell.scores_b]):
            raise ValueError(f"cell {cell.dataset!r}: lengths differ")
        if not cell.scores_a or not cell.scores_b:
            raise ValueError(f"cell {cell.dataset!r}: no score vectors")
        ids = sorted(set(cell.groups), key=str)
        if cell.dataset in clusters and clusters[cell.dataset] != ids:
            raise ValueError(f"cells of {cell.dataset!r} cover different answers")
        clusters[cell.dataset] = ids
    members = []
    for cell in cells:
        index: dict[Hashable, list[int]] = {}
        for i, g in enumerate(cell.groups):
            index.setdefault(g, []).append(i)
        members.append(index)

    def pooled(picks: dict[str, list[Hashable]] | None) -> float | None:
        total = 0.0
        for cell, index in zip(cells, members, strict=True):
            if picks is None:
                idx = list(range(len(cell.labels)))
            else:
                idx = [i for g in picks[cell.dataset] for i in index[g]]
            sample = [cell.labels[i] for i in idx]
            if all(sample) or not any(sample):
                return None
            total += _cell_value(metric, cell.labels, cell.scores_b, idx)
            total -= _cell_value(metric, cell.labels, cell.scores_a, idx)
        return total / len(cells)

    full = pooled(None)
    if full is None:
        raise ValueError("a cell is missing a class on the full data")
    rng = random.Random(seed)
    diffs: list[float] = []
    skipped = 0
    for _ in range(n_resamples):
        picks = {d: [ids[rng.randrange(len(ids))] for _ in ids] for d, ids in clusters.items()}
        value = pooled(picks)
        if value is None:
            skipped += 1
        else:
            diffs.append(value)
    if not diffs:
        raise ValueError("every resample was missing a class; the comparison is undefined")
    diffs.sort()
    tail = (1 - confidence) / 2
    return BootstrapResult(
        diff=full,
        ci_low=_percentile(diffs, tail),
        ci_high=_percentile(diffs, 1 - tail),
        share_above_zero=sum(d > 0 for d in diffs) / len(diffs),
        n_valid=len(diffs),
        n_skipped=skipped,
    )
