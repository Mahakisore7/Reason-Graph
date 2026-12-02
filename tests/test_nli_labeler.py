"""Tests for the forward/backward -> 5-way Relationship combination logic in
NLIRelationshipLabeler. Uses FakeDirectionalNLI -- no model download needed."""

from __future__ import annotations

from pathlib import Path

from src.tree.nli_labeler import FakeDirectionalNLI, NLIRelationshipLabeler
from src.tree.relationships import Relationship

CHILD = "The Eiffel Tower is in Paris."
PARENT = "The Eiffel Tower is in France."


def _labeler(forward: str, backward: str) -> NLIRelationshipLabeler:
    directional = FakeDirectionalNLI(
        labels={
            (CHILD, PARENT): forward,
            (PARENT, CHILD): backward,
        }
    )
    return NLIRelationshipLabeler(directional=directional)


def test_both_directions_entail_gives_equivalence() -> None:
    assert _labeler("entailment", "entailment").label(CHILD, PARENT) is Relationship.EQUIVALENCE


def test_only_forward_entails_gives_entailment() -> None:
    assert _labeler("entailment", "neutral").label(CHILD, PARENT) is Relationship.ENTAILMENT


def test_only_backward_entails_gives_reverse_entailment() -> None:
    assert _labeler("neutral", "entailment").label(CHILD, PARENT) is Relationship.REVERSE_ENTAILMENT


def test_either_direction_contradiction_gives_contradiction() -> None:
    assert _labeler("contradiction", "neutral").label(CHILD, PARENT) is Relationship.CONTRADICTION
    assert _labeler("neutral", "contradiction").label(CHILD, PARENT) is Relationship.CONTRADICTION


def test_both_neutral_gives_neutral() -> None:
    assert _labeler("neutral", "neutral").label(CHILD, PARENT) is Relationship.NEUTRAL


def test_contradiction_wins_even_if_other_direction_entails() -> None:
    # Contradiction is checked first: if either direction contradicts, that's decisive,
    # regardless of what the other direction says.
    assert (
        _labeler("contradiction", "entailment").label(CHILD, PARENT) is Relationship.CONTRADICTION
    )


# ---- Probabilities (Phase 10) ----------------------------------------------------------------


def test_argmax_label_breaks_ties_deterministically() -> None:
    from src.tree.nli_labeler import argmax_label

    assert argmax_label({"contradiction": 0.2, "entailment": 0.7, "neutral": 0.1}) == "entailment"
    assert (
        argmax_label({"contradiction": 0.4, "entailment": 0.2, "neutral": 0.4}) == "contradiction"
    )


def test_softmax_sums_to_one_and_keeps_order() -> None:
    from src.tree.nli_labeler import softmax

    probs = softmax([2.0, 0.0, -1.0])
    assert abs(sum(probs) - 1.0) < 1e-12
    assert probs[0] > probs[1] > probs[2]


def test_fake_probabilities_agree_with_labels() -> None:
    from src.tree.nli_labeler import FakeDirectionalNLI

    fake = FakeDirectionalNLI(
        labels={("a", "b"): "entailment"},
        probs={("c", "d"): {"contradiction": 0.6, "entailment": 0.1, "neutral": 0.3}},
    )
    assert fake.probabilities("a", "b")["entailment"] == 1.0
    assert fake.label_direction("c", "d") == "contradiction"
    assert fake.probabilities("x", "y")["neutral"] == 1.0  # default


def test_cached_nli_writes_once_and_logs(tmp_path: Path) -> None:
    from src.tree.nli_cache import CachedNLI
    from src.tree.nli_labeler import FakeDirectionalNLI

    calls = []

    class Counting(FakeDirectionalNLI):
        def probabilities(self, premise: str, hypothesis: str) -> dict[str, float]:
            calls.append((premise, hypothesis))
            return super().probabilities(premise, hypothesis)

    first = CachedNLI(Counting(labels={("a", "b"): "entailment"}), tmp_path)
    assert first.label_direction("a", "b") == "entailment"
    second = CachedNLI(Counting(), tmp_path)  # fresh process, same cache: no model call
    assert second.probabilities("a", "b")["entailment"] == 1.0
    assert calls == [("a", "b")]
    assert second.log == {("a", "b"): {"contradiction": 0.0, "entailment": 1.0, "neutral": 0.0}}


def test_replay_nli_refuses_unknown_pairs() -> None:
    import pytest

    from src.tree.nli_cache import ReplayNLI

    replay = ReplayNLI({("a", "b"): {"contradiction": 0.1, "entailment": 0.8, "neutral": 0.1}})
    assert replay.label_direction("a", "b") == "entailment"
    with pytest.raises(KeyError):
        replay.probabilities("b", "a")
