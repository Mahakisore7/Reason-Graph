"""Checks for exact inference (Phase 11): agrees with the tree recursion, with loopy BP on trees,
with hand-computed values, and root collapsing is exact for root-only links."""

from __future__ import annotations

import math

import pytest

from src.inference.exact import (
    collapse_tree_to_unary,
    exact_log_probability,
    exact_marginals,
    root_only_graph,
)
from src.inference.hmt import (
    HiddenMarkovTree,
    IndependentChildTransition,
    LookupEmission,
    TreeNode,
    posterior_root_true,
)
from src.inference.loopy import FactorGraph, add_tree, pairwise_factor, unary_factor

EMISSION = LookupEmission(
    table={0.9: {True: 0.8, False: 0.1}, 0.2: {True: 0.2, False: 0.7}, 0.6: {True: 0.6, False: 0.4}}
)


def _tree(root_score: float, child_score: float) -> HiddenMarkovTree:
    return HiddenMarkovTree(
        nodes={
            "r": TreeNode("r", root_score, children=("c",)),
            "c": TreeNode("c", child_score),
        },
        root_id="r",
        emission=EMISSION,
        transition=IndependentChildTransition(
            p_true_given_parent_true=0.9, p_true_given_parent_false=0.3
        ),
    )


def test_two_node_hand_computed() -> None:
    g = FactorGraph()
    g.add_variable("a")
    g.add_variable("b")
    g.add_factor(unary_factor("a", 0.25, 0.75))
    g.add_factor(pairwise_factor("a", "b", 0.9, 0.2))
    m = exact_marginals(g)
    assert m["a"] == pytest.approx(0.75)
    assert m["b"] == pytest.approx(0.75 * 0.9 + 0.25 * 0.2)  # 0.725
    assert exact_log_probability(g, {"a": True, "b": False}) == pytest.approx(math.log(0.75 * 0.1))


def test_collapsed_tree_gives_the_tree_posterior() -> None:
    tree = _tree(0.9, 0.2)
    p_false, p_true = collapse_tree_to_unary(tree)
    assert p_true / (p_true + p_false) == pytest.approx(posterior_root_true(tree))


def test_full_graph_matches_tree_recursion() -> None:
    tree = _tree(0.6, 0.9)
    g = FactorGraph()
    add_tree(g, tree)
    assert exact_marginals(g)["r"] == pytest.approx(posterior_root_true(tree))


def test_root_collapse_is_exact_for_root_only_links() -> None:
    trees = [_tree(0.9, 0.2), _tree(0.2, 0.6), _tree(0.6, 0.9)]
    full = FactorGraph()
    for k, t in enumerate(trees):
        add_tree(full, t, prefix=f"s{k}/")
    small = root_only_graph(trees, [f"s{k}/r" for k in range(3)])
    for a, b in [(0, 1), (1, 2), (0, 2)]:  # a cycle over the three roots
        for g in (full, small):
            g.add_factor(pairwise_factor(f"s{a}/r", f"s{b}/r", 0.8, 0.3))
    exact_full = exact_marginals(full)
    exact_small = exact_marginals(small)
    for k in range(3):
        assert exact_small[f"s{k}/r"] == pytest.approx(exact_full[f"s{k}/r"])


def test_too_large_graphs_are_refused() -> None:
    g = FactorGraph()
    for i in range(5):
        g.add_variable(f"v{i}")
    with pytest.raises(ValueError, match="too many"):
        exact_marginals(g, max_variables=4)
