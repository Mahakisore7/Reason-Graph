"""Control variants for the answer-graph experiment (Phase 11): what would the graph do with
links that carry no real information, or with the joint coupling removed?

Links here are plain `Link(child, parent, relationship)` records, relationship given by its
string value ("equivalence", "entailment", "reverse_entailment", "contradiction"), so this
module needs nothing from src.tree or src.pipeline. Callers convert to and from their own types.

    unary_only        a pairwise factor -> its two one-sided effects (the other end summed out
                      under a uniform prior): what a link does to each sentence on its own,
                      without coupling the two. If this matches the real graph, the "gain" is
                      edge-induced bias, not propagation.
    rewire_links      same number of links, same labels, same degree per sentence, endpoints
                      shuffled: is it these links, or any links? Weak on short answers: a
                      lone link has only one valid configuration, itself.
    place_links       same number of links and same labels, put on sentence pairs drawn at random
                      (degrees not kept): the informative version for short answers.
    reverse_links     every link's endpoints swapped (directional labels flipped so the logical
                      claim is unchanged): exposes order dependence of conditional tables.
    spanning_forest   drop the fewest links that remove every cycle.
    duplicate_links   k copies of a sentence, each linked to it by equivalence: double counting.
    noisy_links       each link relabelled at random with probability p.
"""

from __future__ import annotations

import random
from collections.abc import Sequence
from dataclasses import dataclass

from src.inference.loopy import Factor, unary_factor

LINK_LABELS = ("equivalence", "entailment", "reverse_entailment", "contradiction")
_REVERSED = {"entailment": "reverse_entailment", "reverse_entailment": "entailment"}


@dataclass(frozen=True)
class Link:
    child: int
    parent: int
    relationship: str


def unary_only(factor: Factor) -> tuple[Factor, Factor]:
    """The one-sided effects of a two-variable factor psi(a, b):
    on a: sum_b psi(a, b) / 2;  on b: sum_a psi(a, b) / 2."""
    if len(factor.variables) != 2:
        raise ValueError("unary_only needs a pairwise factor")
    a, b = factor.variables
    t = factor.table
    on_a = unary_factor(
        a, (t[(False, False)] + t[(False, True)]) / 2, (t[(True, False)] + t[(True, True)]) / 2
    )
    on_b = unary_factor(
        b, (t[(False, False)] + t[(True, False)]) / 2, (t[(False, True)] + t[(True, True)]) / 2
    )
    return on_a, on_b


def _pair(link: Link) -> frozenset[int]:
    return frozenset((link.child, link.parent))


def rewire_links(
    links: Sequence[Link], num_sentences: int, rng: random.Random, *, attempts: int = 200
) -> list[Link]:
    """Endpoints shuffled at random (configuration model): every sentence keeps its number of
    links and the multiset of labels is unchanged; no self-links, no repeated pairs. If no valid
    shuffle is found in `attempts` tries (tiny answers often have only one), the original links
    are returned -- they are themselves a valid configuration."""
    if any(not 0 <= x < num_sentences for link in links for x in (link.child, link.parent)):
        raise ValueError("link endpoint outside the answer")
    stubs = [x for link in links for x in (link.child, link.parent)]
    labels = [link.relationship for link in links]
    for _ in range(attempts):
        rng.shuffle(stubs)
        pairs = [(stubs[2 * i], stubs[2 * i + 1]) for i in range(len(links))]
        seen = {frozenset(p) for p in pairs}
        if all(a != b for a, b in pairs) and len(seen) == len(pairs):
            rng.shuffle(labels)
            return [Link(max(a, b), min(a, b), r) for (a, b), r in zip(pairs, labels, strict=True)]
    return list(links)


def place_links(links: Sequence[Link], num_sentences: int, rng: random.Random) -> list[Link]:
    """Same number of links and multiset of labels, on distinct sentence pairs drawn uniformly
    from all pairs of the answer. Degrees are not preserved, so a lone link can move."""
    pairs = [(a, b) for a in range(num_sentences) for b in range(a + 1, num_sentences)]
    labels = [link.relationship for link in links]
    chosen = rng.sample(pairs, len(links))
    rng.shuffle(labels)
    return [Link(b, a, r) for (a, b), r in zip(chosen, labels, strict=True)]


def reverse_links(links: Sequence[Link]) -> list[Link]:
    return [
        Link(link.parent, link.child, _REVERSED.get(link.relationship, link.relationship))
        for link in links
    ]


def spanning_forest(links: Sequence[Link], num_sentences: int) -> list[Link]:
    """Links kept in the given order unless they close a cycle (union-find). A forest keeps
    num_sentences - components links, so this drops the fewest links possible."""
    parent = list(range(num_sentences))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    kept = []
    for link in links:
        a, b = find(link.child), find(link.parent)
        if a != b:
            parent[a] = b
            kept.append(link)
    return kept


def duplicate_links(target: int, num_sentences: int, k: int) -> list[Link]:
    """Links for k copies of sentence `target`, appended as sentences num_sentences ...
    num_sentences + k - 1, each linked to the original by equivalence."""
    return [Link(num_sentences + i, target, "equivalence") for i in range(k)]


def noisy_links(links: Sequence[Link], p: float, rng: random.Random) -> list[Link]:
    """Each link's label replaced, with probability p, by one of the other labels at random."""
    noisy = []
    for link in links:
        if rng.random() < p:
            others = [r for r in LINK_LABELS if r != link.relationship]
            noisy.append(Link(link.child, link.parent, rng.choice(others)))
        else:
            noisy.append(link)
    return noisy
