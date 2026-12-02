"""A dataset-neutral labelled answer, and the answer-level split every experiment uses.

Every benchmark becomes a list of `Answer`s: one LLM response to one question, split into labelled
segments (a segment's label is True when annotators judged it factually correct). `rewrites` holds
stand-alone versions of segments that a dataset ships itself (Factcheck-Bench's human
decontextualisation); LLM rewrites are a separate stage (scripts/decontextualize_felm.py).
"""

from __future__ import annotations

import hashlib
import random
from collections.abc import Sequence
from dataclasses import dataclass, field

Segments = list[tuple[str, bool]]


def make_answer_id(question: str, response: str) -> str:
    """Same formula as scripts/freeze_artifacts.answer_id, so FELM-Science IDs never change."""
    return hashlib.sha256((question + "\x00" + response).encode()).hexdigest()[:16]


@dataclass(frozen=True)
class Answer:
    answer_id: str
    question: str
    response: str
    segments: Segments
    domain: str
    source: str
    rewrites: dict[str, str] = field(default_factory=dict)

    @property
    def has_error(self) -> bool:
        return not all(label for _, label in self.segments)


def split_answers_by_id(
    answers: Sequence[Answer], fit_fraction: float, seed: int
) -> tuple[list[str], list[str]]:
    """(fit IDs, test IDs). Answers to the same question always land on the same side; groups
    are stratified by whether any answer in them contains an error. When every question has one
    answer, this is exactly scripts/fit_emission_model.split_answers (same shuffles, same order),
    so the FELM-Science split is unchanged."""
    groups: dict[str, list[Answer]] = {}
    for a in answers:
        groups.setdefault(a.question.strip(), []).append(a)
    ordered = list(groups.values())
    rng = random.Random(seed)
    fit: list[str] = []
    test: list[str] = []
    with_error = [g for g in ordered if any(a.has_error for a in g)]
    error_free = [g for g in ordered if not any(a.has_error for a in g)]
    for stratum in (with_error, error_free):
        shuffled = stratum[:]
        rng.shuffle(shuffled)
        num_fit = round(len(shuffled) * fit_fraction)
        fit += [a.answer_id for g in shuffled[:num_fit] for a in g]
        test += [a.answer_id for g in shuffled[num_fit:] for a in g]
    return fit, test
