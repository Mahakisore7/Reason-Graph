"""Checks for the soft, order-invariant answer graph (Phase 12)."""

from __future__ import annotations

import pytest

from src.inference.exact import exact_marginals
from src.inference.hmt import LogisticEmission, posterior_root_true
from src.inference.link_factors import LinkStrengths
from src.inference.loopy import run_loopy_bp
from src.pipeline import (
    Calibration,
    build_hidden_markov_tree,
    build_soft_answer_graph,
)
from src.tree.builder import RawBeliefTree, RawNode
from src.tree.nli_labeler import FakeDirectionalNLI
from src.tree.relationships import Relationship

CURVE = Calibration("curve", LogisticEmission(slope=1.0, intercept=0.5, base_rate_true=0.8), float)
STRENGTHS = LinkStrengths(entail=2.0, equivalence=2.0, contradiction=2.0)
STATEMENTS = ["Water boils at 100 C at sea level.", "Water boils.", "Ice is cold."]
CONFIDENCES = [0.9, 0.4, 0.7]


def _tree(statement: str, confidence: float) -> RawBeliefTree:
    nodes = {
        "n0": RawNode("n0", statement, confidence, None, None, "root", ["n1"]),
        "n1": RawNode(
            "n1", f"Premise for {statement}", 0.6, "n0", Relationship.ENTAILMENT, "premise"
        ),
    }
    return RawBeliefTree(nodes, "n0")


def _nli() -> FakeDirectionalNLI:
    a, b, c = STATEMENTS
    return FakeDirectionalNLI(
        probs={
            (a, b): {"contradiction": 0.05, "entailment": 0.85, "neutral": 0.10},
            (b, a): {"contradiction": 0.05, "entailment": 0.20, "neutral": 0.75},
            (b, c): {"contradiction": 0.40, "entailment": 0.10, "neutral": 0.50},
            (c, b): {"contradiction": 0.30, "entailment": 0.10, "neutral": 0.60},
        }
    )


def _marginals(statements: list[str], confidences: list[float], root_only: bool) -> list[float]:
    trees = [_tree(s, c) for s, c in zip(statements, confidences, strict=True)]
    graph = build_soft_answer_graph(
        trees, statements, _nli(), CURVE, STRENGTHS, root_only=root_only
    )
    m = exact_marginals(graph.graph)
    return [m[r] for r in graph.root_names]


def test_neutral_nli_leaves_tree_posteriors_unchanged() -> None:
    trees = [_tree(s, c) for s, c in zip(STATEMENTS, CONFIDENCES, strict=True)]
    graph = build_soft_answer_graph(trees, STATEMENTS, FakeDirectionalNLI(), CURVE, STRENGTHS)
    result = run_loopy_bp(graph.graph, max_iterations=200, convergence_tol=1e-10, damping=0.0)
    for tree, root in zip(trees, graph.root_names, strict=True):
        expected = posterior_root_true(build_hidden_markov_tree(tree, CURVE))
        assert result.marginals[root] == pytest.approx(expected)


def test_root_only_graph_equals_full_graph() -> None:
    assert _marginals(STATEMENTS, CONFIDENCES, True) == pytest.approx(
        _marginals(STATEMENTS, CONFIDENCES, False)
    )


def test_sentence_order_does_not_change_any_sentence_score() -> None:
    forward = _marginals(STATEMENTS, CONFIDENCES, True)
    backward = _marginals(STATEMENTS[::-1], CONFIDENCES[::-1], True)
    assert backward[::-1] == pytest.approx(forward)


def test_entailment_link_pulls_the_entailed_sentence_up() -> None:
    linked = _marginals(STATEMENTS[:2], CONFIDENCES[:2], True)
    trees = [_tree(s, c) for s, c in zip(STATEMENTS[:2], CONFIDENCES[:2], strict=True)]
    alone = posterior_root_true(build_hidden_markov_tree(trees[1], CURVE))
    assert linked[1] > alone
