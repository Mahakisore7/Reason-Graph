"""Smoke and unit checks for the Phase 12 comparison script, on synthetic shards."""

from __future__ import annotations

import json
import math
import random
from pathlib import Path

import pytest

from scripts.compare_link_factors import VARIANTS, compare, hard_to_soft, unary_only
from scripts.fit_link_strengths import load_shard_answers
from src.artifacts.records import tree_to_dict
from src.artifacts.shards import ShardWriter
from src.inference.exact import exact_marginals
from src.inference.hmt import LogisticEmission
from src.inference.link_factors import LinkStrengths, Relation
from src.pipeline import Calibration, CrossLink, soft_graph
from src.tree.builder import RawBeliefTree, RawNode
from src.tree.relationships import Relationship

CURVE = Calibration("curve", LogisticEmission(slope=1.0, intercept=0.5, base_rate_true=0.8), float)


def _tree(statement: str, confidence: float) -> RawBeliefTree:
    return RawBeliefTree({"n0": RawNode("n0", statement, confidence, None, None, "root")}, "n0")


def _probs(rng: random.Random) -> dict[str, float]:
    c, e = rng.random() * 0.5, rng.random() * 0.5
    return {"contradiction": c, "entailment": e, "neutral": 1 - c - e}


def _write_shards(run_dir: Path, num_answers: int = 12, seed: int = 0) -> None:
    rng = random.Random(seed)
    writer = ShardWriter(run_dir, {"run_id": "synthetic"}, shard_size=4)
    for a in range(num_answers):
        n = rng.randint(2, 4)
        statements = [f"answer {a} sentence {k}" for k in range(n)]
        labels = [rng.random() < 0.75 for _ in range(n)]
        confidences = [min(max(rng.gauss(0.75 if y else 0.4, 0.2), 0.01), 0.99) for y in labels]
        nli = [
            {"premise": statements[i], "hypothesis": statements[j], "probs": _probs(rng)}
            for i in range(n)
            for j in range(n)
            if i != j
        ]
        writer.add(
            {
                "answer_id": f"a{a}",
                "sentences": [
                    {"index": k, "statement": s, "label": y}
                    for k, (s, y) in enumerate(zip(statements, labels, strict=True))
                ],
                "trees": [
                    tree_to_dict(_tree(s, c)) for s, c in zip(statements, confidences, strict=True)
                ],
                "nli": nli,
                "cross_pairs": [[i, j] for i in range(n) for j in range(i + 1, n)],
                "failures": [],
            }
        )
    writer.flush()


def test_hard_labels_map_to_the_right_direction() -> None:
    # CrossLink(child=1, parent=0): ENTAILMENT means the child (1) entails the parent (0).
    soft = hard_to_soft([CrossLink(1, 0, Relationship.ENTAILMENT)])
    assert (soft[0].i, soft[0].j) == (0, 1)
    assert soft[0].q == {Relation.J_ENTAILS_I: 1.0}


def test_unary_only_keeps_one_sided_effects_but_no_coupling() -> None:
    trees = [_tree("a", 0.5), _tree("b", 0.5)]
    from src.pipeline import SoftLink

    link = SoftLink(0, 1, {Relation.I_ENTAILS_J: 1.0})
    graph = soft_graph(trees, [link], CURVE, LinkStrengths(3.0, 3.0, 3.0), root_only=True)
    control = unary_only(graph)
    assert len(control.graph.factors) == 4  # two roots + two one-sided effects
    alone = exact_marginals(
        soft_graph(trees, [], CURVE, LinkStrengths(3.0, 3.0, 3.0), root_only=True).graph
    )
    p = alone[graph.root_names[0]]
    e = math.exp(-3)
    # i => j summed over j is (F: 2, T: 1 + e^-3); summed over i it is (F: 1 + e^-3, T: 2).
    expected_i = p * (1 + e) / (p * (1 + e) + (1 - p) * 2)
    expected_j = p * 2 / (p * 2 + (1 - p) * (1 + e))
    m = exact_marginals(control.graph)
    assert m[graph.root_names[0]] == pytest.approx(expected_i)
    assert m[graph.root_names[1]] == pytest.approx(expected_j)


def test_comparison_runs_on_synthetic_shards(tmp_path: Path) -> None:
    _write_shards(tmp_path)
    answers = load_shard_answers(tmp_path)
    report = compare(answers, CURVE, num_folds=3, resamples=50)
    assert set(report["metrics"]) == set(VARIANTS)
    assert report["sentences"] == sum(len(a.statements) for a in answers)
    for v in VARIANTS:
        assert len(report["scores"][v]) == report["sentences"]
        assert all(0.0 <= p <= 1.0 for p in report["scores"][v])
    json.dumps(report)  # serialisable


def test_fixed_strengths_are_used_when_given(tmp_path: Path) -> None:
    _write_shards(tmp_path, num_answers=6, seed=3)
    answers = load_shard_answers(tmp_path)
    zero = compare(
        answers, CURVE, strengths=LinkStrengths(0.0, 0.0, 0.0), num_folds=2, resamples=20
    )
    assert zero["scores"]["oi_soft_fitted"] == pytest.approx(zero["scores"]["trees"])


def test_pooling_features_use_only_the_other_sentences() -> None:
    import math

    from scripts.compare_link_factors import pooling_features

    rows = pooling_features([0.5, 0.9, 0.1])
    logit = lambda p: math.log(p / (1 - p))  # noqa: E731
    assert rows[0][0] == 0.0
    assert rows[0][1] == pytest.approx((logit(0.9) + logit(0.1)) / 2)  # = 0
    assert rows[1][2] == pytest.approx(logit(0.1))
    assert rows[2][1] == pytest.approx((0.0 + logit(0.9)) / 2)
    assert pooling_features([0.7]) == [[pytest.approx(logit(0.7)), 0.0, 0.0, 1.0]]
