"""Tests for the paired cluster bootstrap."""

from __future__ import annotations

from collections.abc import Sequence

import pytest

from src.eval.bootstrap import _percentile, paired_cluster_bootstrap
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
