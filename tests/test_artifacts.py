"""Tests for answer records and shards."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.artifacts.records import nli_from_records, tree_from_dict, tree_to_dict
from src.artifacts.shards import ShardWriter, read_index, read_records
from src.llm.recording import CallRecord
from src.tree.builder import RawBeliefTree, RawNode
from src.tree.relationships import Relationship

META = {"run_id": "test", "schema_version": 1}


def _record(i: int) -> dict[str, object]:
    return {"answer_id": f"a{i}", "nli": [], "payload": i}


def test_tree_round_trips_through_json() -> None:
    tree = RawBeliefTree(
        nodes={
            "n0": RawNode(
                "n0",
                "Root.",
                0.7,
                None,
                None,
                "root",
                ["n1"],
                [CallRecord("true_false_confidence", "Root.", 0.7)],
            ),
            "n1": RawNode("n1", "Child.", 0.4, "n0", Relationship.ENTAILMENT, "premise"),
        },
        root_id="n0",
        truncated=True,
    )
    again = tree_from_dict(tree_to_dict(tree))
    assert again == tree


def test_shards_are_written_indexed_and_read_back(tmp_path: Path) -> None:
    uploaded: list[str] = []
    writer = ShardWriter(tmp_path, META, shard_size=2, on_shard=lambda p: uploaded.append(p.name))
    for i in range(5):
        writer.add(_record(i))
    writer.flush()
    assert [e["answer_ids"] for e in read_index(tmp_path)] == [["a0", "a1"], ["a2", "a3"], ["a4"]]
    assert uploaded == ["shard_00000.jsonl", "shard_00001.jsonl", "shard_00002.jsonl"]
    assert [r["payload"] for r in read_records(tmp_path)] == [0, 1, 2, 3, 4]


def test_a_killed_run_resumes_to_the_same_output(tmp_path: Path) -> None:
    killed = tmp_path / "killed"
    writer = ShardWriter(killed, META, shard_size=2)
    for i in range(3):  # a0, a1 flushed; a2 buffered, then the process dies
        writer.add(_record(i))
    resumed = ShardWriter(killed, META, shard_size=2)
    assert resumed.completed() == {"a0", "a1"}
    for i in range(5):
        if f"a{i}" not in resumed.completed():
            resumed.add(_record(i))
    resumed.flush()

    clean = tmp_path / "clean"
    straight = ShardWriter(clean, META, shard_size=2)
    for i in range(5):
        straight.add(_record(i))
    straight.flush()
    assert list(read_records(killed)) == list(read_records(clean))


def test_checksum_mismatch_is_detected(tmp_path: Path) -> None:
    writer = ShardWriter(tmp_path, META, shard_size=1)
    writer.add(_record(0))
    (tmp_path / "shard_00000.jsonl").write_text('{"answer_id": "tampered"}\n')
    with pytest.raises(ValueError, match="checksum"):
        list(read_records(tmp_path))


def test_a_different_run_cannot_write_into_the_same_folder(tmp_path: Path) -> None:
    ShardWriter(tmp_path, META)
    with pytest.raises(ValueError, match="different run"):
        ShardWriter(tmp_path, {**META, "run_id": "other"})


def test_duplicate_answers_are_refused(tmp_path: Path) -> None:
    writer = ShardWriter(tmp_path, META, shard_size=1)
    writer.add(_record(0))
    with pytest.raises(ValueError, match="already"):
        writer.add(_record(0))


def test_nli_from_records_merges_answers() -> None:
    probs = {"contradiction": 0.1, "entailment": 0.8, "neutral": 0.1}
    records = [
        {"nli": [{"premise": "a", "hypothesis": "b", "probs": probs}]},
        {"nli": [{"premise": "c", "hypothesis": "d", "probs": probs}]},
    ]
    assert set(nli_from_records(records)) == {("a", "b"), ("c", "d")}


def test_replay_comparison_ignores_answer_order(tmp_path: Path) -> None:
    import json

    from scripts.replay_from_shards import compare

    def answers(order: list[int], shift: float = 0.0) -> dict[str, object]:
        rows = [
            {
                "sentences": [
                    {"statement": f"s{k}", "label": True, "curve_graph": 0.1 * k + shift}
                ],
                "links": [],
            }  # fmt: skip
            for k in order
        ]
        return {"answers": rows}

    new, old = tmp_path / "new", tmp_path / "old"
    new.mkdir()
    old.mkdir()
    name = "felm_science_graph_x.json"
    (old / name).write_text(json.dumps(answers([0, 1, 2])))
    (new / name).write_text(json.dumps(answers([2, 0, 1])))
    assert compare(new, old) == []
    (new / name).write_text(json.dumps(answers([2, 0, 1], shift=0.01)))
    assert compare(new, old) == ["felm_science_graph_x.json: curve_graph differs by up to 0.01"]
