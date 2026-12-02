"""Checks for the NLI -> relation distribution mapping and temperature fitting (Phase 12)."""

from __future__ import annotations

import pytest

from src.inference.link_factors import Relation
from src.tree.relation_distribution import (
    fit_temperature,
    relation_distribution,
    relation_log_loss,
    temper,
)

FORWARD = {"contradiction": 0.1, "entailment": 0.6, "neutral": 0.3}
BACKWARD = {"contradiction": 0.2, "entailment": 0.3, "neutral": 0.5}


def test_hand_computed_distribution() -> None:
    q = relation_distribution(FORWARD, BACKWARD)
    c = 1 - 0.9 * 0.8  # 0.28
    rest = 1 - c  # 0.72
    assert q[Relation.CONTRADICTION] == pytest.approx(0.28)
    assert q[Relation.EQUIVALENCE] == pytest.approx(rest * 0.6 * 0.3)  # 0.1296
    assert q[Relation.I_ENTAILS_J] == pytest.approx(rest * 0.6 * 0.7)  # 0.3024
    assert q[Relation.J_ENTAILS_I] == pytest.approx(rest * 0.4 * 0.3)  # 0.0864
    assert q[Relation.NEUTRAL] == pytest.approx(rest * 0.4 * 0.7)  # 0.2016


@pytest.mark.parametrize("temperature", [0.5, 1.0, 2.0, 5.0])
def test_distribution_sums_to_one(temperature: float) -> None:
    q = relation_distribution(FORWARD, BACKWARD, temperature=temperature)
    assert sum(q.values()) == pytest.approx(1.0)
    assert all(v >= 0 for v in q.values())


def test_swapping_directions_swaps_entailments() -> None:
    q = relation_distribution(FORWARD, BACKWARD)
    r = relation_distribution(BACKWARD, FORWARD)
    assert r[Relation.J_ENTAILS_I] == pytest.approx(q[Relation.I_ENTAILS_J])
    assert r[Relation.CONTRADICTION] == pytest.approx(q[Relation.CONTRADICTION])


def test_temperature_one_is_identity_and_large_flattens() -> None:
    assert temper(FORWARD, 1.0) == pytest.approx(FORWARD)
    flat = temper(FORWARD, 1000.0)
    assert all(v == pytest.approx(1 / 3, abs=1e-3) for v in flat.values())


def test_fit_temperature_prefers_softening_an_overconfident_model() -> None:
    # The model is confidently "contradiction", but humans call half of these pairs neutral.
    sure = {"contradiction": 0.98, "entailment": 0.01, "neutral": 0.01}
    pairs = [(sure, sure)] * 10
    human = [Relation.CONTRADICTION] * 5 + [Relation.NEUTRAL] * 5
    t = fit_temperature(pairs, human)
    assert t > 1.0
    assert relation_log_loss(pairs, human, t) < relation_log_loss(pairs, human, 1.0)
