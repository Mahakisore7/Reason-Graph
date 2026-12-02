"""Tests for the artifact freezer -- pure helpers, no dataset download."""

from __future__ import annotations

from pathlib import Path

from scripts.fit_emission_model import FelmAnswer
from scripts.freeze_artifacts import answer_id, cache_digest, split_ids


def _answers() -> list[FelmAnswer]:
    with_errors = [FelmAnswer(f"q{i}", f"err{i}", [("a", True), ("b", False)]) for i in range(6)]
    error_free = [FelmAnswer(f"q{i}", f"ok{i}", [("a", True), ("b", True)]) for i in range(6)]
    return with_errors + error_free


def test_cache_digest_changes_when_an_entry_changes(tmp_path: Path) -> None:
    (tmp_path / "a.json").write_text("1")
    (tmp_path / "b.json").write_text("2")
    count, before = cache_digest(tmp_path)
    assert count == 2
    assert cache_digest(tmp_path)[1] == before  # stable
    (tmp_path / "b.json").write_text("3")
    assert cache_digest(tmp_path)[1] != before


def test_answer_id_is_stable_and_distinct() -> None:
    a, b = _answers()[:2]
    assert answer_id(a) == answer_id(FelmAnswer(a.question, a.response, []))
    assert answer_id(a) != answer_id(b)


def test_split_ids_are_disjoint_and_cover_every_answer() -> None:
    answers = _answers()
    fit, test = split_ids(answers)
    assert not set(fit) & set(test)
    assert set(fit) | set(test) == {answer_id(a) for a in answers}
    assert split_ids(answers) == (fit, test)  # same seed, same split
