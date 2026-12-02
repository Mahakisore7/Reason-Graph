"""Exact inference by enumeration, for graphs small enough to allow it (Phase 11).

Loopy BP is approximate on graphs with cycles. To measure how much that costs on real answers,
and to fit link strengths by exact likelihood (Phase 12), we need exact answers. Two tools:

    collapse_tree_to_unary  A belief tree hangs off its root alone, so for links between sentence
                            roots, each tree can be replaced -- exactly -- by one factor on its
                            root: prior x p(every score in the tree | root). An answer graph then
                            has one variable per sentence, small enough to enumerate.
    exact_marginals /       Sum over all 2^n assignments. Refuses graphs above `max_variables`.
    exact_log_probability
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Iterator, Mapping, Sequence

from src.inference.hmt import HiddenMarkovTree, compute_beta
from src.inference.loopy import FactorGraph, unary_factor

DEFAULT_MAX_VARIABLES = 20


def collapse_tree_to_unary(tree: HiddenMarkovTree) -> tuple[float, float]:
    """(weight at root False, weight at root True) = prior x p(tree's scores | root)."""
    beta = compute_beta(tree, tree.root_id)
    return beta[False] * (1 - tree.prior_true), beta[True] * tree.prior_true


def root_only_graph(trees: Sequence[HiddenMarkovTree], names: Sequence[str]) -> FactorGraph:
    """One variable per sentence root, each carrying its collapsed tree; links are added by the
    caller. Root marginals equal those of the full graph whenever links touch only roots."""
    graph = FactorGraph()
    for tree, name in zip(trees, names, strict=True):
        graph.add_variable(name)
        p_false, p_true = collapse_tree_to_unary(tree)
        graph.add_factor(unary_factor(name, p_false, p_true))
    return graph


def _weights(graph: FactorGraph, max_variables: int) -> Iterator[tuple[tuple[bool, ...], float]]:
    n = len(graph.variables)
    if n > max_variables:
        raise ValueError(f"{n} variables is too many to enumerate (limit {max_variables})")
    position = {v: i for i, v in enumerate(graph.variables)}
    scopes = [(f, [position[v] for v in f.variables]) for f in graph.factors]
    for values in itertools.product((False, True), repeat=n):
        weight = 1.0
        for factor, idx in scopes:
            weight *= factor.table[tuple(values[i] for i in idx)]
            if weight == 0.0:
                break
        yield values, weight


def exact_marginals(
    graph: FactorGraph, *, max_variables: int = DEFAULT_MAX_VARIABLES
) -> dict[str, float]:
    """P(Z_v = True) for every variable, by enumerating all assignments."""
    totals = [0.0] * len(graph.variables)
    z = 0.0
    for values, weight in _weights(graph, max_variables):
        z += weight
        for i, value in enumerate(values):
            if value:
                totals[i] += weight
    if z <= 0:
        raise ValueError("every assignment has zero weight -- the factors contradict each other")
    return {v: totals[i] / z for i, v in enumerate(graph.variables)}


def exact_log_probability(
    graph: FactorGraph,
    assignment: Mapping[str, bool],
    *,
    max_variables: int = DEFAULT_MAX_VARIABLES,
) -> float:
    """log P(assignment of the named variables | all evidence), marginalising the rest."""
    unknown = set(assignment) - set(graph.variables)
    if unknown:
        raise ValueError(f"unknown variables {sorted(unknown)}")
    position = {v: i for i, v in enumerate(graph.variables)}
    fixed = [(position[v], value) for v, value in assignment.items()]
    z = 0.0
    matching = 0.0
    for values, weight in _weights(graph, max_variables):
        z += weight
        if all(values[i] == value for i, value in fixed):
            matching += weight
    if z <= 0:
        raise ValueError("every assignment has zero weight -- the factors contradict each other")
    return math.log(matching / z) if matching > 0 else -math.inf
