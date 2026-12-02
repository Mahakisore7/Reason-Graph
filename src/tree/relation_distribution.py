"""From two directional NLI distributions to a distribution over link relations (Phase 12, D47).

Inputs: forward = P(class | premise=i, hypothesis=j), backward = P(class | premise=j,
hypothesis=i), each over contradiction / entailment / neutral. Documented mapping:

    contradiction  c = 1 - (1 - c_f)(1 - c_b)        either direction may flag it
    the rest (1 - c) is split in proportion to
        equivalence    e_f * e_b
        i => j         e_f * (1 - e_b)
        j => i         (1 - e_f) * e_b
        neutral        (1 - e_f) * (1 - e_b)

Those four weights already sum to 1, so q sums to 1. Softmax probabilities of an NLI model are
a heuristic confidence until calibrated: `temperature` rescales log-probabilities before the
mapping (T > 1 softens, T < 1 sharpens), and `fit_temperature` chooses T on human-labelled
pairs by log loss (development pairs only).
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

from src.inference.link_factors import Relation
from src.tree.nli_labeler import NLI_CLASSES

DEFAULT_TEMPERATURES = tuple(round(0.25 * k, 2) for k in range(2, 25))  # 0.5 ... 6.0
_EPS = 1e-12


def temper(probs: Mapping[str, float], temperature: float) -> dict[str, float]:
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    logits = [math.log(max(probs[c], _EPS)) / temperature for c in NLI_CLASSES]
    top = max(logits)
    exps = [math.exp(x - top) for x in logits]
    total = sum(exps)
    return {c: e / total for c, e in zip(NLI_CLASSES, exps, strict=True)}


def relation_distribution(
    forward: Mapping[str, float], backward: Mapping[str, float], *, temperature: float = 1.0
) -> dict[Relation, float]:
    f = temper(forward, temperature)
    b = temper(backward, temperature)
    contradiction = 1 - (1 - f["contradiction"]) * (1 - b["contradiction"])
    e_f, e_b = f["entailment"], b["entailment"]
    rest = 1 - contradiction
    return {
        Relation.CONTRADICTION: contradiction,
        Relation.EQUIVALENCE: rest * e_f * e_b,
        Relation.I_ENTAILS_J: rest * e_f * (1 - e_b),
        Relation.J_ENTAILS_I: rest * (1 - e_f) * e_b,
        Relation.NEUTRAL: rest * (1 - e_f) * (1 - e_b),
    }


def relation_log_loss(
    pairs: Sequence[tuple[Mapping[str, float], Mapping[str, float]]],
    human_relations: Sequence[Relation],
    temperature: float,
) -> float:
    total = 0.0
    for (forward, backward), truth in zip(pairs, human_relations, strict=True):
        q = relation_distribution(forward, backward, temperature=temperature)
        total -= math.log(max(q[truth], _EPS))
    return total / len(pairs)


def fit_temperature(
    pairs: Sequence[tuple[Mapping[str, float], Mapping[str, float]]],
    human_relations: Sequence[Relation],
    *,
    grid: Sequence[float] = DEFAULT_TEMPERATURES,
) -> float:
    """The grid temperature with the lowest log loss against human relation labels. Ties go to
    the temperature closest to 1 (no change)."""
    if not pairs:
        raise ValueError("need at least one labelled pair")
    return min(
        grid,
        key=lambda t: (round(relation_log_loss(pairs, human_relations, t), 12), abs(t - 1.0)),
    )
