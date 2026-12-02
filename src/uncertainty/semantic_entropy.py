"""Discrete semantic entropy (Farquhar et al., 2024) over a handful of sampled answers.

Sampled answers to one question are grouped into meaning clusters by bidirectional entailment:
an answer joins a cluster when it and the cluster's first member entail each other (both NLI
directions, conditioned on the question). Entropy is then taken over the share of samples in
each cluster. With 5 samples this is a coarse, count-based estimate -- "discrete semantic
entropy" -- not the probability-weighted estimator of the original paper (D50).

Clusters are scanned in order of creation and answers in their given order, so the result is
deterministic for a fixed input order.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field

from src.tree.nli_labeler import DirectionalNLI


@dataclass(frozen=True)
class ClusterResult:
    cluster_ids: list[int]
    # (answer index, cluster representative index) pairs where one direction entailed and the
    # other contradicted -- inconsistent NLI judgements, reported rather than hidden.
    contradictory: list[tuple[int, int]] = field(default_factory=list)

    @property
    def entropy(self) -> float:
        return discrete_semantic_entropy(self.cluster_ids)

    @property
    def num_clusters(self) -> int:
        return len(set(self.cluster_ids))


def _with_question(question: str, answer: str) -> str:
    return f"{question} {answer}".strip()


def cluster_answers(
    question: str, answers: Sequence[str], nli: DirectionalNLI, *, threshold: float = 0.5
) -> ClusterResult:
    representatives: list[int] = []  # answer index of each cluster's first member
    cluster_ids: list[int] = []
    contradictory: list[tuple[int, int]] = []
    for i, answer in enumerate(answers):
        text = _with_question(question, answer)
        assigned = None
        for c, rep in enumerate(representatives):
            rep_text = _with_question(question, answers[rep])
            forward = nli.probabilities(text, rep_text)
            backward = nli.probabilities(rep_text, text)
            if forward["entailment"] >= threshold and backward["entailment"] >= threshold:
                assigned = c
                break
            if (forward["entailment"] >= threshold and backward["contradiction"] >= threshold) or (
                backward["entailment"] >= threshold and forward["contradiction"] >= threshold
            ):
                contradictory.append((i, rep))
        if assigned is None:
            assigned = len(representatives)
            representatives.append(i)
        cluster_ids.append(assigned)
    return ClusterResult(cluster_ids, contradictory)


def cluster_by_bidirectional_entailment(
    question: str, answers: Sequence[str], nli: DirectionalNLI, *, threshold: float = 0.5
) -> list[int]:
    return cluster_answers(question, answers, nli, threshold=threshold).cluster_ids


def discrete_semantic_entropy(cluster_ids: Sequence[int]) -> float:
    """-sum_c p_c log p_c, with p_c the share of samples in cluster c (natural log)."""
    if not cluster_ids:
        raise ValueError("no samples")
    counts = Counter(cluster_ids)
    n = len(cluster_ids)
    return -sum((k / n) * math.log(k / n) for k in counts.values())
