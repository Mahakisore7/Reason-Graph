"""Checks for compatibility link factors (Phase 12): identity, order invariance, exact values."""

from __future__ import annotations

import math

import pytest

from src.inference.exact import exact_marginals
from src.inference.link_factors import (
    LinkStrengths,
    Relation,
    compatibility_factor,
    relation_table,
    swap_relation,
)
from src.inference.loopy import FactorGraph, unary_factor

STRONG = LinkStrengths(entail=3.0, equivalence=3.0, contradiction=3.0)


def _graph(p_i: float, p_j: float) -> FactorGraph:
    g = FactorGraph()
    g.add_variable("i")
    g.add_variable("j")
    g.add_factor(unary_factor("i", 1 - p_i, p_i))
    g.add_factor(unary_factor("j", 1 - p_j, p_j))
    return g


def test_neutral_link_is_the_identity() -> None:
    g = _graph(0.7, 0.2)
    before = exact_marginals(g)
    g.add_factor(compatibility_factor("i", "j", {Relation.NEUTRAL: 1.0}, STRONG))
    after = exact_marginals(g)
    assert after == pytest.approx(before)


def test_hand_computed_entailment_between_uninformative_nodes() -> None:
    # Weights (F,F) = (F,T) = (T,T) = 1, (T,F) = e^-3:
    # P(i=T) = (1 + e^-3) / (3 + e^-3), P(j=T) = 2 / (3 + e^-3).
    g = _graph(0.5, 0.5)
    g.add_factor(compatibility_factor("i", "j", {Relation.I_ENTAILS_J: 1.0}, STRONG))
    m = exact_marginals(g)
    assert m["i"] == pytest.approx(0.3442, abs=1e-4)
    assert m["j"] == pytest.approx(0.6558, abs=1e-4)
    e = math.exp(-3)
    assert m["i"] == pytest.approx((1 + e) / (3 + e))


@pytest.mark.parametrize(
    "q",
    [
        {Relation.I_ENTAILS_J: 0.6, Relation.CONTRADICTION: 0.1, Relation.NEUTRAL: 0.3},
        {Relation.J_ENTAILS_I: 0.5, Relation.EQUIVALENCE: 0.5},
        {Relation.CONTRADICTION: 1.0},
    ],
)
def test_swapping_endpoints_and_direction_leaves_marginals_unchanged(
    q: dict[Relation, float],
) -> None:
    forward = _graph(0.8, 0.3)
    forward.add_factor(compatibility_factor("i", "j", q, STRONG))
    backward = _graph(0.8, 0.3)
    backward.add_factor(
        compatibility_factor("j", "i", {swap_relation(r): w for r, w in q.items()}, STRONG)
    )
    assert exact_marginals(forward) == pytest.approx(exact_marginals(backward))


def test_zero_strength_equals_no_link() -> None:
    weak = LinkStrengths(0.0, 0.0, 0.0)
    q = {Relation.I_ENTAILS_J: 0.4, Relation.EQUIVALENCE: 0.3, Relation.CONTRADICTION: 0.3}
    linked = _graph(0.9, 0.1)
    linked.add_factor(compatibility_factor("i", "j", q, weak))
    assert exact_marginals(linked) == pytest.approx(exact_marginals(_graph(0.9, 0.1)))


def test_contradiction_penalises_only_both_true() -> None:
    table = relation_table(Relation.CONTRADICTION, STRONG)
    assert table[(True, True)] == pytest.approx(math.exp(-3))
    assert table[(True, False)] == table[(False, True)] == table[(False, False)] == 1.0


def test_invalid_inputs_are_refused() -> None:
    with pytest.raises(ValueError):
        LinkStrengths(-1.0, 0.0, 0.0)
    with pytest.raises(ValueError):
        compatibility_factor("i", "j", {Relation.NEUTRAL: 0.5}, STRONG)
