from __future__ import annotations

import random

import pytest

from scripts.random_placement_control import can_change, fast_pooled_bootstrap
from src.eval.bootstrap import Cell, pooled_paired_cluster_bootstrap
from src.eval.metrics import auc_pr_false
from src.inference.controls import Link, place_links, rewire_links


def test_fast_bootstrap_equals_the_generic_one() -> None:
    rng = random.Random(3)

    def cell(dataset: str, answers: int) -> Cell:
        groups = [f"{dataset}{a}" for a in range(answers) for _ in range(1 + a % 4)]
        labels = [rng.random() < 0.6 for _ in groups]
        labels[0], labels[1] = True, False

        def scores() -> list[float]:
            return [round(rng.random(), 1) for _ in groups]  # one decimal: many ties

        return Cell(dataset, groups, labels, [scores(), scores(), scores()], [scores()])

    cells = [cell("a", 9), cell("b", 6)]
    slow = pooled_paired_cluster_bootstrap(cells, auc_pr_false, n_resamples=300, seed=0)
    fast = fast_pooled_bootstrap(cells, n_resamples=300, seed=0)
    assert fast.n_valid == slow.n_valid
    assert fast.n_skipped == slow.n_skipped
    for name in ("diff", "ci_low", "ci_high", "share_above_zero"):
        assert getattr(fast, name) == pytest.approx(getattr(slow, name), abs=1e-12)


def test_lone_link_is_out_of_reach_of_the_degree_preserving_shuffle() -> None:
    lone = [Link(1, 0, "entailment")]
    assert not can_change(lone, 4, rewire_links)
    assert can_change(lone, 4, place_links)
    assert not can_change(lone, 2, place_links)  # two sentences: only one pair exists
