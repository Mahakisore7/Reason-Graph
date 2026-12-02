"""The error-type sheet holds false sentences with samples only, and nothing that would bias
the annotator."""

from __future__ import annotations

from scripts.export_error_types import COLUMNS, error_type_rows


def test_only_false_sentences_with_samples_and_no_scores() -> None:
    sentences = [
        {"answer_id": "a", "index": 0, "statement": "T.", "label": True, "question": "Q?",
         "samples": ["x"], "entropy": 0.1},
        {"answer_id": "a", "index": 1, "statement": "F1.", "label": False, "question": "Q?",
         "samples": ["x", "y"], "entropy": 0.7},
        {"answer_id": "b", "index": 0, "statement": "F2.", "label": False, "question": None,
         "samples": [], "entropy": None},
    ]  # fmt: skip
    rows = error_type_rows(sentences)
    assert rows == [["a", "1", "F1.", "Q?", "x || y", "", ""]]
    assert "entropy" not in COLUMNS and "label" not in COLUMNS
