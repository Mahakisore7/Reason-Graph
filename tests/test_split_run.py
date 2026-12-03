"""Tests for splitting a run into fit and test runs."""

from __future__ import annotations

from pathlib import Path

from scripts.split_run import split_run
from src.artifacts.shards import ShardWriter, read_meta, read_records


def test_split_run_routes_answers_and_is_idempotent(tmp_path: Path) -> None:
    run = tmp_path / "all"
    writer = ShardWriter(run, {"run_id": "all", "split": "all"}, shard_size=2)
    for i in range(5):
        writer.add({"answer_id": f"a{i}", "nli": []})
    writer.flush()
    fit, test = {"a0", "a2"}, {"a1", "a3"}
    assert split_run(run, fit, test) == {"fit": 2, "test": 2, "unassigned": 1}
    assert split_run(run, fit, test) == {"fit": 2, "test": 2, "unassigned": 1}  # rerun: no dupes
    assert [r["answer_id"] for r in read_records(tmp_path / "all-fit")] == ["a0", "a2"]
    assert read_meta(tmp_path / "all-test")["split"] == "test"
