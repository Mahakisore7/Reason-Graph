"""Hand-computed checks for the SelfCheckGPT baselines."""

from __future__ import annotations

import pytest

from src.baselines.selfcheck import (
    contradiction_score,
    parse_yes_no,
    selfcheck_nli_p_true,
    selfcheck_prompt_p_true,
)


def test_nli_variant_hand_computed() -> None:
    samples = [
        {"contradiction": 0.6, "entailment": 0.2, "neutral": 0.2},  # 0.75
        {"contradiction": 0.1, "entailment": 0.4, "neutral": 0.5},  # 0.2
    ]
    assert selfcheck_nli_p_true(samples) == pytest.approx(1 - (0.75 + 0.2) / 2)


def test_neutral_only_counts_as_undecided() -> None:
    assert contradiction_score({"contradiction": 0.0, "entailment": 0.0, "neutral": 1.0}) == 0.5


def test_no_samples_is_an_error() -> None:
    with pytest.raises(ValueError):
        selfcheck_nli_p_true([])


def test_prompt_variant() -> None:
    answers = ["Yes.", "No, it is not.", "**Yes**", "Maybe"]
    supports = [parse_yes_no(a) for a in answers]
    assert supports == [1.0, 0.0, 1.0, None]
    assert selfcheck_prompt_p_true(supports) == pytest.approx(2 / 3)
    assert selfcheck_prompt_p_true([None]) == 0.5
