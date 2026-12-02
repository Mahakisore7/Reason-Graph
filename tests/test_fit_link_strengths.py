"""Checks for link-strength fitting (Phase 12): exact objective, agreement with generic
enumeration, and recovery of known strengths from synthetic answers."""

from __future__ import annotations

import math
import random

import numpy as np
import pytest

from scripts.fit_link_strengths import (
    FitAnswer,
    answer_log_likelihood,
    choose_l2,
    fit_strengths,
)
from src.inference.exact import exact_log_probability
from src.inference.link_factors import LinkStrengths, Relation, compatibility_factor
from src.inference.loopy import FactorGraph, unary_factor
from src.pipeline import SoftLink


def _answer(
    unaries: list[tuple[float, float]], links: list[SoftLink], labels: list[bool]
) -> FitAnswer:
    log_unary = np.log(np.array(unaries, dtype=float))
    return FitAnswer("a", log_unary, links, labels)


def test_two_sentence_hand_computed() -> None:
    # Unaries (F, T): s0 = (0.2, 0.8), s1 = (0.6, 0.4); pure "0 entails 1", lambda = 2.
    # Weights: FF .12, FT .08, TF .48 e^-2, TT .32. Label (T, F) has weight .48 e^-2.
    link = SoftLink(0, 1, {Relation.I_ENTAILS_J: 1.0})
    answer = _answer([(0.2, 0.8), (0.6, 0.4)], [link], [True, False])
    e = math.exp(-2)
    expected = math.log(0.48 * e / (0.12 + 0.08 + 0.48 * e + 0.32))
    assert answer_log_likelihood(answer, [2.0, 0.0, 0.0]) == pytest.approx(expected)


def test_agrees_with_generic_enumeration() -> None:
    q = {Relation.CONTRADICTION: 0.3, Relation.J_ENTAILS_I: 0.5, Relation.NEUTRAL: 0.2}
    q2 = {Relation.EQUIVALENCE: 0.7, Relation.NEUTRAL: 0.3}
    unaries = [(0.3, 0.7), (0.5, 0.5), (0.9, 0.1)]
    links = [SoftLink(0, 1, q), SoftLink(1, 2, q2), SoftLink(0, 2, q)]
    labels = [True, False, False]
    strengths = LinkStrengths(1.5, 0.7, 2.5)

    g = FactorGraph()
    for k, (pf, pt) in enumerate(unaries):
        g.add_variable(f"v{k}")
        g.add_factor(unary_factor(f"v{k}", pf, pt))
    for link in links:
        g.add_factor(compatibility_factor(f"v{link.i}", f"v{link.j}", link.q, strengths))
    generic = exact_log_probability(g, {f"v{k}": label for k, label in enumerate(labels)})
    fast = answer_log_likelihood(_answer(unaries, links, labels), [1.5, 0.7, 2.5])
    assert fast == pytest.approx(generic)


def _sample_labels(answer: FitAnswer, strengths: list[float], rng: random.Random) -> list[bool]:
    n = answer.log_unary.shape[0]
    probs = []
    for code in range(2**n):
        labels = [bool(code >> k & 1) for k in range(n)]
        probs.append(
            math.exp(
                answer_log_likelihood(
                    FitAnswer("a", answer.log_unary, answer.links, labels), strengths
                )
            )
        )
    code = rng.choices(range(2**n), weights=probs)[0]
    return [bool(code >> k & 1) for k in range(n)]


def test_fit_recovers_known_strengths_roughly() -> None:
    rng = random.Random(1)
    true = [2.0, 1.0, 1.5]
    answers = []
    relations = [
        Relation.I_ENTAILS_J,
        Relation.J_ENTAILS_I,
        Relation.EQUIVALENCE,
        Relation.CONTRADICTION,
    ]
    for a in range(500):
        n = 3
        unaries = []
        for _ in range(n):
            p = rng.uniform(0.2, 0.8)
            unaries.append((1 - p, p))
        links = [
            SoftLink(i, j, {rng.choice(relations): 1.0}) for i in range(n) for j in range(i + 1, n)
        ]
        draft = FitAnswer(str(a), np.log(np.array(unaries)), links, [False] * n)
        answers.append(FitAnswer(str(a), draft.log_unary, links, _sample_labels(draft, true, rng)))
    fitted = fit_strengths(answers, l2=0.0)
    assert fitted.entail == pytest.approx(true[0], abs=0.8)
    assert fitted.equivalence == pytest.approx(true[1], abs=0.8)
    assert fitted.contradiction == pytest.approx(true[2], abs=0.8)


def test_cv_prefers_strong_penalty_when_links_carry_no_signal() -> None:
    rng = random.Random(2)
    answers = []
    for a in range(60):
        unaries = [(0.5, 0.5), (0.5, 0.5)]
        labels = [rng.random() < 0.5, rng.random() < 0.5]  # independent of the link
        answers.append(
            FitAnswer(
                str(a),
                np.log(np.array(unaries)),
                [SoftLink(0, 1, {Relation.EQUIVALENCE: 1.0})],
                labels,
            )
        )
    l2, scores = choose_l2(answers, grid=(0.0, 10.0))
    assert fit_strengths(answers, l2).equivalence < 1.0
    assert set(scores) == {0.0, 10.0}
