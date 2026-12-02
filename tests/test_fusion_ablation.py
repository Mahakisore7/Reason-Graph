"""Tests for the fusion ablation: correction stripping and an end-to-end run on synthetic shards."""

from __future__ import annotations

import json
import math
import random
from pathlib import Path

import pytest

from scripts.fusion_ablation import (
    SCORERS,
    load_answers,
    load_entropies,
    run_ablation,
    strip_corrections,
    summarise,
)
from src.artifacts.records import nli_from_records, tree_to_dict
from src.artifacts.shards import ShardWriter, read_records
from src.inference.hmt import LogisticEmission
from src.pipeline import Calibration
from src.tree.builder import RawBeliefTree, RawNode
from src.tree.nli_cache import ReplayNLI
from src.tree.relationships import Relationship

NEUTRAL = {"contradiction": 0.05, "entailment": 0.05, "neutral": 0.9}
CALIBRATION = Calibration(
    "curve", LogisticEmission(slope=1.0, intercept=0.0, base_rate_true=0.7), lambda c: c
)


def _tree(statement: str, confidence: float, with_correction: bool) -> RawBeliefTree:
    nodes = {"n0": RawNode("n0", statement, confidence, None, None, "root")}
    if with_correction:
        nodes["n1"] = RawNode(
            "n1", statement + " (corrected)", 1.0, "n0", Relationship.CONTRADICTION, "correction"
        )
        nodes["n0"].children.append("n1")
    return RawBeliefTree(nodes=nodes, root_id="n0")


def _records(num_answers: int = 12, seed: int = 0) -> list[dict[str, object]]:
    rng = random.Random(seed)
    records = []
    for a in range(num_answers):
        sentences, trees, nli = [], [], []
        statements = [f"Answer {a} sentence {k}." for k in range(3)]
        for k, s in enumerate(statements):
            label = rng.random() > 0.35
            confidence = rng.uniform(0.5, 0.95) if label else rng.uniform(0.1, 0.8)
            sentences.append({"index": k, "statement": s, "label": label})
            trees.append(tree_to_dict(_tree(s, confidence, with_correction=k == 0)))
        for p in statements:
            for h in statements:
                if p != h:
                    nli.append({"premise": p, "hypothesis": h, "probs": NEUTRAL})
        records.append(
            {
                "answer_id": f"a{a}",
                "sentences": sentences,
                "trees": trees,
                "nli": nli,
                "failures": [],
            }
        )
    return records


def _entropies(records: list[dict[str, object]]) -> dict[tuple[str, int], float]:
    out = {}
    for r in records:
        for s in r["sentences"]:
            if s["index"] != 2:  # sentence 2 has no samples: outside the matched subset
                out[(r["answer_id"], s["index"])] = 0.2 if s["label"] else 1.1
    return out


def test_strip_corrections_removes_correction_children() -> None:
    stripped = strip_corrections(_tree("S.", 0.6, with_correction=True))
    assert list(stripped.nodes) == ["n0"]
    assert stripped.nodes["n0"].children == []


def test_end_to_end_on_synthetic_shards(tmp_path: Path) -> None:
    run = tmp_path / "run"
    writer = ShardWriter(run, {"run_id": "synthetic", "split": "test"}, shard_size=5)
    records = _records()
    for r in records:
        writer.add(r)
    writer.flush()
    saved = list(read_records(run))
    entropy_file = tmp_path / "se.json"
    entropy_file.write_text(
        json.dumps(
            {
                "sentences": [
                    {"answer_id": a, "index": k, "entropy": h}
                    for (a, k), h in _entropies(records).items()
                ]
            }
        )
    )

    answers = load_answers(saved, load_entropies(entropy_file))
    result = run_ablation(answers, CALIBRATION, ReplayNLI(nli_from_records(saved)), num_folds=3)
    assert len(result.labels) == 24  # 12 answers x 2 matched sentences
    for name in SCORERS:
        assert len(result.scores[name]) == 24
        assert all(0.0 <= p <= 1.0 and not math.isnan(p) for p in result.scores[name])
    # Entropy separates the classes perfectly here, so SE alone ranks perfectly.
    table = summarise(result, resamples=200)
    assert table["metrics"]["se"]["auroc"] == pytest.approx(1.0)
    # No links (all pairs neutral) and no corrections on sentence 1: graph = ptrue there.
    assert result.scores["graph"][1] == pytest.approx(result.scores["ptrue"][1])
    assert {c["candidate"] for c in table["comparisons"]} >= {"graph_se", "graph_se_reuse"}
