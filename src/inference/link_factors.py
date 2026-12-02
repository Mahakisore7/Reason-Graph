"""Order-invariant compatibility potentials for links between claims (Phase 12, D47).

A link says which joint truth assignments the relation forbids; it penalises exactly those, by a
factor exp(-lambda), and leaves every other assignment at 1:

    neutral         nothing penalised
    i => j          (T, F)
    j => i          (F, T)
    equivalence     (T, F) and (F, T)
    contradiction   (T, T)   -- both cannot be true; says nothing about either being true

With uncertainty over the relation, the factor is the mixture sum_r q_r * psi_r. Swapping i and
j while swapping the two entailment directions transposes the table, so marginals never depend
on which sentence was named first -- unlike a conditional table P(child | parent).
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum

from src.inference.loopy import Factor


class Relation(Enum):
    NEUTRAL = "neutral"
    I_ENTAILS_J = "i_entails_j"
    J_ENTAILS_I = "j_entails_i"
    EQUIVALENCE = "equivalence"
    CONTRADICTION = "contradiction"


@dataclass(frozen=True)
class LinkStrengths:
    entail: float
    equivalence: float
    contradiction: float

    def __post_init__(self) -> None:
        for name in ("entail", "equivalence", "contradiction"):
            value = getattr(self, name)
            if not value >= 0 or math.isinf(value):
                raise ValueError(f"link strength {name} must be finite and >= 0, got {value}")


_PENALISED: dict[Relation, tuple[tuple[bool, bool], ...]] = {
    Relation.NEUTRAL: (),
    Relation.I_ENTAILS_J: ((True, False),),
    Relation.J_ENTAILS_I: ((False, True),),
    Relation.EQUIVALENCE: ((True, False), (False, True)),
    Relation.CONTRADICTION: ((True, True),),
}


def _strength(relation: Relation, strengths: LinkStrengths) -> float:
    if relation is Relation.EQUIVALENCE:
        return strengths.equivalence
    if relation is Relation.CONTRADICTION:
        return strengths.contradiction
    return strengths.entail


def relation_table(relation: Relation, strengths: LinkStrengths) -> dict[tuple[bool, bool], float]:
    penalty = math.exp(-_strength(relation, strengths))
    table = {(a, b): 1.0 for a in (False, True) for b in (False, True)}
    for assignment in _PENALISED[relation]:
        table[assignment] = penalty
    return table


def compatibility_factor(
    i: str, j: str, q: Mapping[Relation, float], strengths: LinkStrengths
) -> Factor:
    """psi(z_i, z_j) = sum_r q_r psi_r(z_i, z_j). `q` need not list every relation; missing
    relations have weight 0. Weights must be non-negative and sum to 1."""
    if any(w < 0 for w in q.values()):
        raise ValueError("relation weights must be non-negative")
    if abs(sum(q.values()) - 1.0) > 1e-9:
        raise ValueError(f"relation weights must sum to 1, got {sum(q.values())}")
    table: dict[tuple[bool, ...], float] = {
        (a, b): 0.0 for a in (False, True) for b in (False, True)
    }
    for relation, weight in q.items():
        for key, value in relation_table(relation, strengths).items():
            table[key] += weight * value
    return Factor((i, j), table)


def swap_relation(relation: Relation) -> Relation:
    """The same relation seen with i and j exchanged."""
    if relation is Relation.I_ENTAILS_J:
        return Relation.J_ENTAILS_I
    if relation is Relation.J_ENTAILS_I:
        return Relation.I_ENTAILS_J
    return relation
