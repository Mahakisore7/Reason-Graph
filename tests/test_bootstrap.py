"""Tests for the paired cluster bootstrap."""

from __future__ import annotations

from collections.abc import Sequence

import pytest

from src.eval.bootstrap import (
    BootstrapResult,
    Cell,
    _percentile,
    bootstrap_p_value,
    holm_adjust,
    paired_cluster_bootstrap,
    pooled_paired_cluster_bootstrap,
)
from src.eval.metrics import auc_pr_false, auroc, brier, log_loss

GROUPS = ["a", "a", "b", "b", "c", "c", "d", "d"]
LABELS = [True, False] * 4


def mean_score(labels: Sequence[bool], scores: Sequence[float]) -> float:
    return sum(scores) / len(scores)


def test_identical_scores_give_zero_difference_and_zero_interval() -> None:
    scores = [0.9, 0.2, 0.8, 0.3, 0.7, 0.4, 0.6, 0.1]
    r = paired_cluster_bootstrap(GROUPS, LABELS, scores, scores, auroc, n_resamples=200)
    assert (r.diff, r.ci_low, r.ci_high) == (0.0, 0.0, 0.0)


def test_resamples_are_paired() -> None:
    # B = A + 0.1 everywhere, so on ANY shared resample the mean differs by exactly 0.1. An
    # unpaired bootstrap would draw different answers for A and B and spread the difference.
    a = [0.9, 0.2, 0.8, 0.3, 0.7, 0.4, 0.6, 0.1]
    b = [x + 0.1 for x in a]
    r = paired_cluster_bootstrap(GROUPS, LABELS, a, b, mean_score, n_resamples=200)
    assert r.ci_low == pytest.approx(0.1)
    assert r.ci_high == pytest.approx(0.1)


def test_better_scorer_has_interval_above_zero() -> None:
    perfect = [0.9, 0.1] * 4
    reversed_ = [0.1, 0.9] * 4
    r = paired_cluster_bootstrap(GROUPS, LABELS, reversed_, perfect, auc_pr_false)
    assert r.diff > 0
    assert r.ci_low > 0
    assert r.share_above_zero == 1.0


def test_class_empty_resamples_are_skipped_and_counted() -> None:
    groups = ["a", "b", "c"]
    labels = [True, True, False]  # one false statement, in its own answer
    scores = [0.8, 0.6, 0.3]
    r = paired_cluster_bootstrap(groups, labels, scores, scores, auroc, n_resamples=300)
    assert r.n_skipped > 0
    assert r.n_valid + r.n_skipped == 300


def test_mismatched_lengths_are_rejected() -> None:
    with pytest.raises(ValueError):
        paired_cluster_bootstrap(["a"], [True, False], [0.5, 0.5], [0.5, 0.5], auroc)


def test_percentile_interpolates_linearly() -> None:
    assert _percentile([0.0, 1.0, 2.0, 3.0], 0.5) == pytest.approx(1.5)
    assert _percentile([0.0, 1.0, 2.0, 3.0], 0.0) == 0.0


def test_brier_and_log_loss_hand_values() -> None:
    labels = [True, False]
    p = [0.8, 0.4]
    assert brier(labels, p) == pytest.approx((0.2**2 + 0.4**2) / 2)
    assert log_loss(labels, p) == pytest.approx((0.22314355 + 0.51082562) / 2)  # -ln 0.8, -ln 0.6


def test_holm_adjustment_matches_hand_computation() -> None:
    assert holm_adjust([0.01, 0.04, 0.03, 0.20]) == pytest.approx([0.04, 0.09, 0.09, 0.20])


def test_bootstrap_p_value_is_two_sided() -> None:
    r = BootstrapResult(0.1, 0.0, 0.2, share_above_zero=0.99, n_valid=100, n_skipped=0)
    assert bootstrap_p_value(r) == pytest.approx(0.02)
    assert bootstrap_p_value(BootstrapResult(0, 0, 0, 0.5, 100, 0)) == 1.0


def cell(dataset: str, a: list[float], b: list[list[float]]) -> Cell:
    return Cell(dataset, GROUPS, LABELS, [a], b)


def test_pooled_bootstrap_averages_cells_equally_and_stays_paired() -> None:
    a = [0.9, 0.2, 0.8, 0.3, 0.7, 0.4, 0.6, 0.1]
    cells = [
        cell("x", a, [[s + 0.1 for s in a]]),
        cell("x", a, [[s + 0.3 for s in a]]),  # second verifier on the same answers
        cell("y", a, [[s + 0.2 for s in a], [s + 0.4 for s in a]]),  # mean of two vectors
    ]
    r = pooled_paired_cluster_bootstrap(cells, mean_score, n_resamples=200)
    assert r.diff == pytest.approx((0.1 + 0.3 + 0.3) / 3)
    assert r.ci_low == pytest.approx(r.diff)
    assert r.ci_high == pytest.approx(r.diff)


def test_pooled_bootstrap_rejects_cells_of_one_dataset_on_different_answers() -> None:
    a = [0.5] * 8
    other = Cell("x", ["a", "a", "b", "b", "c", "c", "e", "e"], LABELS, [a], [a])
    with pytest.raises(ValueError, match="different answers"):
        pooled_paired_cluster_bootstrap([cell("x", a, [a]), other], mean_score)
