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
