"""Tests for discrete semantic entropy and bidirectional-entailment clustering."""

from __future__ import annotations

import math

import pytest

from src.tree.nli_labeler import FakeDirectionalNLI
from src.uncertainty.semantic_entropy import (
    cluster_answers,
    cluster_by_bidirectional_entailment,
    discrete_semantic_entropy,
)

Q = "Where is the Eiffel Tower?"
ENTAIL = {"contradiction": 0.0, "entailment": 0.9, "neutral": 0.1}
CONTRA = {"contradiction": 0.9, "entailment": 0.05, "neutral": 0.05}


def _same_meaning(groups: list[list[str]]) -> FakeDirectionalNLI:
    """Answers in the same group entail each other both ways; all other pairs are neutral."""
    probs = {}
    for group in groups:
        for a in group:
            for b in group:
                probs[(f"{Q} {a}", f"{Q} {b}")] = ENTAIL
    return FakeDirectionalNLI(probs=probs)


def test_identical_meanings_give_zero_entropy() -> None:
    answers = ["Paris.", "In Paris.", "Paris, France."]
    ids = cluster_by_bidirectional_entailment(Q, answers, _same_meaning([answers]))
    assert ids == [0, 0, 0]
    assert discrete_semantic_entropy(ids) == 0.0


def test_five_distinct_meanings_give_log_five() -> None:
    answers = ["Paris.", "Berlin.", "Rome.", "Madrid.", "Oslo."]
    ids = cluster_by_bidirectional_entailment(Q, answers, _same_meaning([[a] for a in answers]))
    assert ids == [0, 1, 2, 3, 4]
    assert discrete_semantic_entropy(ids) == pytest.approx(math.log(5))


def test_three_two_split_hand_value() -> None:
    assert discrete_semantic_entropy([0, 0, 0, 1, 1]) == pytest.approx(0.6730, abs=1e-4)


def test_clustering_is_deterministic_in_order() -> None:
    paris, berlin = ["Paris.", "In Paris."], ["Berlin.", "In Berlin."]
    nli = _same_meaning([paris, berlin])
    answers = ["Berlin.", "Paris.", "In Berlin.", "In Paris."]
    assert cluster_by_bidirectional_entailment(Q, answers, nli) == [0, 1, 0, 1]
    assert cluster_by_bidirectional_entailment(Q, answers, nli) == [0, 1, 0, 1]


def test_one_way_entailment_does_not_merge_and_contradictions_are_reported() -> None:
    nli = FakeDirectionalNLI(
        probs={
            (f"{Q} In Paris.", f"{Q} Paris."): ENTAIL,
            (f"{Q} Paris.", f"{Q} In Paris."): CONTRA,
        }
    )
    result = cluster_answers(Q, ["Paris.", "In Paris."], nli)
    assert result.cluster_ids == [0, 1]
    assert result.contradictory == [(1, 0)]
    assert result.num_clusters == 2


def test_no_samples_is_an_error() -> None:
    with pytest.raises(ValueError):
        discrete_semantic_entropy([])
