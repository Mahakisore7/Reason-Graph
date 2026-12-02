"""Tests for the probability arithmetic in HuggingFaceClient -- no model download."""

from __future__ import annotations

import pytest

from src.llm.hf_client import true_probability


def test_normalises_over_true_and_false_only() -> None:
    # vocab of 4: ids 0,1 mean "True", id 2 means "False", id 3 is something else
    probs = [0.3, 0.1, 0.2, 0.4]
    assert true_probability(probs, {0, 1}, {2}) == pytest.approx(0.4 / 0.6)


def test_no_mass_on_either_word_falls_back_to_half() -> None:
    assert true_probability([0.0, 0.0, 1.0], {0}, {1}) == 0.5


def test_all_mass_on_false() -> None:
    assert true_probability([0.0, 0.9, 0.1], {0}, {1}) == 0.0


class _FakeTokenizer:
    """Encodes each listed spelling to the given ids; anything else is two tokens."""

    def __init__(self, vocab: dict[str, list[int]]) -> None:
        self.vocab = vocab

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return self.vocab.get(text, [0, 0])


def test_only_single_token_spellings_count() -> None:
    from src.llm.hf_client import true_false_token_ids

    tok = _FakeTokenizer({"True": [5], " True": [6], "true": [7, 8], "False": [9], " false": [10]})
    assert true_false_token_ids(tok) == ({5, 6}, {9, 10})


def test_tokenizer_without_true_or_false_is_refused() -> None:
    import pytest

    from src.llm.hf_client import true_false_token_ids

    with pytest.raises(ValueError, match="single-token"):
        true_false_token_ids(_FakeTokenizer({"True": [5]}))
    with pytest.raises(ValueError, match="both"):
        true_false_token_ids(_FakeTokenizer({"True": [5], "False": [5]}))
