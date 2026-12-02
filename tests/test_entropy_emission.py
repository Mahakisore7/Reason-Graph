"""Tests for the entropy emission."""

from __future__ import annotations

import pytest

from src.inference.exact import exact_marginals
from src.inference.loopy import FactorGraph, unary_factor
from src.uncertainty.emission import EntropyEmission, entropy_factor, fit_entropy_emission


def test_prob_divides_by_the_base_rate() -> None:
    emission = EntropyEmission(slope=0.0, intercept=0.0, base_rate_true=0.8)  # P(true|H) = 0.5
    assert emission.prob(1.0, True) == pytest.approx(0.5 / 0.8)
    assert emission.prob(1.0, False) == pytest.approx(0.5 / 0.2)


def test_fitted_emission_says_high_entropy_means_false() -> None:
    entropies = [0.0, 0.0, 0.1, 0.2, 1.2, 1.4, 1.6, 0.0]
    labels = [True, True, True, True, False, False, False, True]
    emission = fit_entropy_emission(entropies, labels)
    assert emission.slope < 0
    assert emission.p_true_given_entropy(0.0) > emission.p_true_given_entropy(1.5)


def test_factor_combines_with_other_evidence_by_multiplication() -> None:
    # Prior evidence 0.5/0.5 times an emission with P(true|H)=0.5 at base rate 0.8:
    # weights F: 0.5 * 2.5, T: 0.5 * 0.625 -> P(T) = 0.625 / 3.125 = 0.2
    g = FactorGraph()
    g.add_variable("r")
    g.add_factor(unary_factor("r", 0.5, 0.5))
    g.add_factor(entropy_factor("r", 1.0, EntropyEmission(0.0, 0.0, 0.8)))
    assert exact_marginals(g)["r"] == pytest.approx(0.2)


def test_one_class_is_refused() -> None:
    with pytest.raises(ValueError):
        fit_entropy_emission([0.1, 0.2], [True, True])
