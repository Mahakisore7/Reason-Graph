"""Tests for the answer-graph control variants (Phase 11)."""

from __future__ import annotations

import random
from collections import Counter

import pytest

from src.inference.controls import (
    Link,
    duplicate_links,
    noisy_links,
    place_links,
    reverse_links,
    rewire_links,
    spanning_forest,
    unary_only,
)
from src.inference.exact import exact_marginals
from src.inference.loopy import FactorGraph, pairwise_factor


def test_unary_only_hand_computed_entailment_bias() -> None:
    # Softened entailment table: P(child T | parent T) = 0.5, P(child T | parent F) = 0.05.
    # Alone it pulls an uninformative child to 0.5*0.5 + 0.5*0.05 = 0.275 and leaves the
    # parent at 0.5 -- the edge-induced bias the control isolates.
    on_parent, on_child = unary_only(pairwise_factor("p", "c", 0.5, 0.05))
    assert on_child.table[(True,)] == pytest.approx(0.275)
    assert on_child.table[(False,)] == pytest.approx(0.725)
    assert on_parent.table[(True,)] == pytest.approx(0.5)
    assert on_parent.table[(False,)] == pytest.approx(0.5)

    g = FactorGraph()
    g.add_variable("p")
    g.add_variable("c")
    g.add_factor(on_parent)
    g.add_factor(on_child)
    assert exact_marginals(g)["c"] == pytest.approx(0.275)


def test_unary_only_matches_the_joint_factor_when_the_other_end_is_uninformative() -> None:
    joint = pairwise_factor("p", "c", 0.9, 0.2)
    g = FactorGraph()
    g.add_variable("p")
    g.add_variable("c")
    g.add_factor(joint)
    _, on_child = unary_only(joint)
    expected = on_child.table[(True,)] / (on_child.table[(True,)] + on_child.table[(False,)])
    assert exact_marginals(g)["c"] == pytest.approx(expected)


def test_rewire_preserves_degrees_and_labels() -> None:
    links = [
        Link(1, 0, "entailment"),
        Link(2, 1, "equivalence"),
        Link(3, 2, "contradiction"),
        Link(4, 3, "entailment"),
        Link(4, 0, "reverse_entailment"),
    ]

    def degrees(ls: list[Link]) -> Counter[int]:
        return Counter(x for link in ls for x in (link.child, link.parent))

    for seed in range(20):
        rewired = rewire_links(links, 5, random.Random(seed))
        assert degrees(rewired) == degrees(links)
        assert Counter(x.relationship for x in rewired) == Counter(x.relationship for x in links)
        assert all(x.child != x.parent for x in rewired)
        assert len({frozenset((x.child, x.parent)) for x in rewired}) == len(links)
        assert all(x.child > x.parent for x in rewired)


def test_rewire_falls_back_when_no_other_configuration_exists() -> None:
    links = [Link(1, 0, "entailment")]
    assert rewire_links(links, 2, random.Random(0)) == links


def test_place_links_moves_a_lone_link_and_keeps_labels() -> None:
    lone = [Link(1, 0, "entailment")]
    placed = [place_links(lone, 4, random.Random(s))[0] for s in range(50)]
    assert {(x.child, x.parent) for x in placed} == {(1, 0), (2, 0), (3, 0), (2, 1), (3, 1), (3, 2)}
    assert all(x.relationship == "entailment" for x in placed)
    # Degree-preserving rewiring cannot move it: the reason this control exists.
    assert all(rewire_links(lone, 4, random.Random(s)) == lone for s in range(50))

    links = [Link(1, 0, "entailment"), Link(2, 1, "equivalence"), Link(3, 2, "entailment")]
    for seed in range(20):
        out = place_links(links, 5, random.Random(seed))
        assert Counter(x.relationship for x in out) == Counter(x.relationship for x in links)
        assert len({(x.child, x.parent) for x in out}) == len(links)
        assert all(x.child > x.parent for x in out)


def test_reverse_swaps_ends_and_flips_direction() -> None:
    links = [
        Link(2, 0, "entailment"),
        Link(1, 0, "reverse_entailment"),
        Link(2, 1, "contradiction"),
    ]
    assert reverse_links(links) == [
        Link(0, 2, "reverse_entailment"),
        Link(0, 1, "entailment"),
        Link(1, 2, "contradiction"),
    ]
    assert reverse_links(reverse_links(links)) == links


def test_spanning_forest_drops_the_fewest_links() -> None:
    triangle_and_tail = [
        Link(1, 0, "entailment"),
        Link(2, 1, "entailment"),
        Link(2, 0, "entailment"),  # closes the cycle
        Link(3, 2, "equivalence"),
    ]
    forest = spanning_forest(triangle_and_tail, 4)
    assert forest == [triangle_and_tail[0], triangle_and_tail[1], triangle_and_tail[3]]
    assert spanning_forest(forest, 4) == forest


def test_duplicate_links_append_equivalent_copies() -> None:
    assert duplicate_links(1, 3, 2) == [Link(3, 1, "equivalence"), Link(4, 1, "equivalence")]


def test_noisy_links_relabels_at_the_requested_rate() -> None:
    links = [Link(1, 0, "entailment")] * 2000
    none = noisy_links(links, 0.0, random.Random(0))
    assert none == links
    noisy = noisy_links(links, 0.3, random.Random(0))
    changed = sum(x.relationship != "entailment" for x in noisy)
    assert 500 < changed < 700
    assert all(
        x.relationship != "entailment" for x in noisy_links(links[:50], 1.0, random.Random(1))
    )
