"""End-to-end check of scripts/graph_controls.py on a tiny synthetic shard run (no models)."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import pytest

from scripts.graph_controls import run_controls
from src.artifacts.records import tree_to_dict
from src.artifacts.shards import ShardWriter
from src.tree.builder import RawBeliefTree, RawNode
from src.tree.relationships import Relationship

NEUTRAL = {"contradiction": 0.05, "entailment": 0.05, "neutral": 0.9}
ENTAIL = {"contradiction": 0.02, "entailment": 0.9, "neutral": 0.08}


def _tree(statement: str, confidence: float, child_confidence: float) -> RawBeliefTree:
    return RawBeliefTree(
        nodes={
            "n0": RawNode("n0", statement, confidence, None, None, "root", ["n1"]),
            "n1": RawNode(
                "n1",
                f"Premise of {statement}",
                child_confidence,
                "n0",
                Relationship.ENTAILMENT,
                "premise",
            ),
        },
        root_id="n0",
    )


def _record(a: int, rng: random.Random, linked: bool) -> dict[str, Any]:
    n = 3
    labels = [True, False, True] if a % 2 else [True, True, False]
    statements = [f"Answer {a} sentence {k}." for k in range(n)]
    trees = [
        tree_to_dict(_tree(s, rng.uniform(0.6, 0.95) if y else rng.uniform(0.1, 0.6), rng.random()))
        for s, y in zip(statements, labels, strict=True)
    ]
    nli = []
    for i in range(n):
        for j in range(n):
            if i != j:
                probs = ENTAIL if linked else NEUTRAL  # linked answers: a 3-cycle of equivalences
                nli.append({"premise": statements[i], "hypothesis": statements[j], "probs": probs})
    return {
        "answer_id": f"a{a}",
        "question": "q",
        "sentences": [
            {"index": k, "original": s, "statement": s, "rewritten": False, "label": y}
            for k, (s, y) in enumerate(zip(statements, labels, strict=True))
        ],
        "trees": trees,
        "nli": nli,
        "cross_pairs": [[i, j] for i in range(n) for j in range(i + 1, n)],
        "failures": [],
        "seconds": 0.0,
    }


@pytest.fixture
def synthetic_run(tmp_path: Path) -> tuple[Path, Path]:
    run_dir = tmp_path / "run"
    writer = ShardWriter(run_dir, {"run_id": "synthetic"}, shard_size=3)
    rng = random.Random(0)
    for a in range(6):
        writer.add(_record(a, rng, linked=a < 3))
    writer.flush()
    calibration = tmp_path / "emission.json"
    calibration.write_text(
        json.dumps(
            {
                "lookup_table": {
                    str(b): {"true": t, "false": f}
                    for b, (t, f) in enumerate(
                        [(0.1, 0.4), (0.1, 0.2), (0.2, 0.2), (0.2, 0.1), (0.4, 0.1)]
                    )
                },
                "logistic": {"slope": 1.0, "intercept": 0.5, "base_rate_true": 0.7},
            }
        )
    )
    return run_dir, calibration


def test_controls_run_end_to_end(synthetic_run: tuple[Path, Path]) -> None:
    run_dir, calibration = synthetic_run
    report = run_controls(run_dir, calibration, seeds=3, noise_seeds=2, resamples=30)
    assert report["num_sentences"] == 18
    curve = report["calibrations"]["curve"]
    variants = curve["variants"]
    assert {
        "none",
        "real[any]",
        "unary_only[any]",
        "reversed[any]",
        "forest[any]",
        "exact[any]",
    } <= set(variants)
    assert variants["none"]["mean_abs_shift_vs_none"] == 0.0
    assert variants["none"]["ap_vs_none"]["diff"] == 0.0
    # Three linked answers, each a 3-cycle: all converge, all cyclic.
    assert variants["real[any]"]["answers_with_cycles"] == 3
    assert variants["real[any]"]["converged"] == 6
    # Loopy BP is approximate on the cycles, but close; exact inference never refuses here.
    exact = curve["exact_vs_loopy"]["any"]
    assert len(exact["cyclic_answers"]) == 3
    assert exact["answers_too_large_for_exact"] == 0
    assert 0.0 < exact["max_abs_error"] < 0.5
    # A forest has no cycles left, so it differs from the real graph.
    assert variants["forest[any]"]["mean_abs_shift_vs_none"] > 0
    stress = report["stress"]
    assert set(stress["duplicates"]) == {"1", "2", "4"}
    assert (
        stress["duplicates"]["4"]["mean_abs_drift"] >= stress["duplicates"]["1"]["mean_abs_drift"]
    )
    assert set(stress["link_noise"]) == {"0.1", "0.2", "0.4"}
