from __future__ import annotations

from typing import Any

import pytest

from scripts.fit_calibration_from_shards import fit_emission, root_examples


def _tree(confidence: float) -> dict[str, Any]:
    return {
        "root_id": "r",
        "nodes": [
            {"node_id": "c", "confidence": 0.01},
            {"node_id": "r", "confidence": confidence},
        ],
    }


def test_root_examples_use_the_root_and_skip_missing_trees() -> None:
    record = {
        "sentences": [{"label": True}, {"label": False}, {"label": True}],
        "trees": [_tree(0.95), _tree(0.1), None],
    }
    assert root_examples([record]) == [(0.95, True), (0.1, False)]


def test_fit_emission_counts_bins_and_normalises() -> None:
    examples = [(0.95, True), (0.95, True), (0.1, False), (0.5, True), (0.92, False)]
    fit = fit_emission(examples)
    assert fit["num_examples"] == 5
    assert fit["counts_true"] == [0, 0, 1, 0, 2]
    assert fit["counts_false"] == [1, 0, 0, 0, 1]
    assert sum(fit["emission_probs_true"]) == pytest.approx(1.0)
    assert fit["lookup_table"]["4"] == {"true": pytest.approx(2 / 3), "false": 0.5}
    assert set(fit["logistic"]) == {"slope", "intercept", "base_rate_true"}


def test_select_by_ids_keeps_file_order_and_rejects_unknown_ids(tmp_path: Any) -> None:
    import json

    from scripts.generate_artifacts import select_by_ids
    from src.data import Answer

    answers = [Answer(i, "q" + i, "r", [("s", True)], "d", "x") for i in ("a", "b", "c")]
    path = tmp_path / "split.json"
    path.write_text(json.dumps({"test_answer_ids": ["c", "a"], "fit_answer_ids": ["z"]}))
    assert [a.answer_id for a in select_by_ids(answers, path, "test")] == ["c", "a"]
    with pytest.raises(SystemExit):
        select_by_ids(answers, path, "fit")
