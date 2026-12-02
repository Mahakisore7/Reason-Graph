"""Semantic entropy as a second observation on a sentence root (Phase 13, D51).

Fitted the same way as LogisticEmission: P(true | H) = sigmoid(slope * H + intercept) on
labelled development data, then divided by the base rate to give a likelihood p(H | Z) up to a
constant. Multiplying it onto a root next to the confidence evidence assumes the two
observations are conditionally independent given the truth -- an assumption the fusion ablation
tests rather than takes for granted.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from src.inference.loopy import Factor, unary_factor


@dataclass(frozen=True)
class EntropyEmission:
    slope: float
    intercept: float
    base_rate_true: float

    def p_true_given_entropy(self, entropy: float) -> float:
        return 1 / (1 + math.exp(-(self.slope * entropy + self.intercept)))

    def prob(self, entropy: float, truth: bool) -> float:
        p = self.p_true_given_entropy(entropy)
        return p / self.base_rate_true if truth else (1 - p) / (1 - self.base_rate_true)


def fit_entropy_emission(entropies: Sequence[float], labels: Sequence[bool]) -> EntropyEmission:
    from sklearn.linear_model import LogisticRegression

    if len(set(labels)) < 2:
        raise ValueError("need both true and false examples to fit an entropy emission")
    model = LogisticRegression().fit([[h] for h in entropies], list(labels))
    return EntropyEmission(
        slope=float(model.coef_[0][0]),
        intercept=float(model.intercept_[0]),
        base_rate_true=sum(labels) / len(labels),
    )


def entropy_factor(variable: str, entropy: float, emission: EntropyEmission) -> Factor:
    return unary_factor(variable, emission.prob(entropy, False), emission.prob(entropy, True))
