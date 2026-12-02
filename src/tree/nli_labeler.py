"""A real, model-backed RelationshipLabeler. Uses the same checkpoint as the official BTProp
repo (cross-encoder/nli-deberta-v3-large via sentence_transformers.CrossEncoder), run in BOTH
directions, so we can tell entailment from reverse-entailment -- a single-direction NLI model
can only ever say "entails / contradicts / neutral", it has no notion of which way round.

Split into two pieces, same shape as the LLM clients (Protocol + real + fake):
    DirectionalNLI    -- one call, one direction: "does premise entail/contradict/ignore
                         hypothesis?" CrossEncoderDirectionalNLI is the real implementation;
                         FakeDirectionalNLI is a canned stand-in for tests.
    NLIRelationshipLabeler -- calls a DirectionalNLI twice (both directions) and combines the
                         two answers into our 5-way Relationship. This combination logic is
                         plain Python, so it's tested with FakeDirectionalNLI, no model needed.

How the two one-directional answers combine:
    forward  = directional.label_direction(child, parent)   i.e. does child entail parent?
    backward = directional.label_direction(parent, child)   i.e. does parent entail child?

    forward=entailment, backward=entailment  -> EQUIVALENCE   (each implies the other)
    forward=entailment, backward!=entailment -> ENTAILMENT    (child => parent, only)
    backward=entailment, forward!=entailment -> REVERSE_ENTAILMENT  (parent => child, only)
    either direction says contradiction      -> CONTRADICTION
    otherwise (both neutral)                 -> NEUTRAL
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from functools import cached_property
from typing import Any, Protocol

from src.tree.relationships import Relationship

NLI_CLASSES = ("contradiction", "entailment", "neutral")
NLIProbs = dict[str, float]  # class name -> probability, over NLI_CLASSES


def argmax_label(probs: Mapping[str, float]) -> str:
    """The most probable class; ties broken in NLI_CLASSES order, so labels are deterministic."""
    return max(NLI_CLASSES, key=lambda c: (probs[c], -NLI_CLASSES.index(c)))


def softmax(logits: Iterable[float]) -> list[float]:
    values = list(logits)
    top = max(values)
    exps = [math.exp(v - top) for v in values]
    total = sum(exps)
    return [e / total for e in exps]


class DirectionalNLI(Protocol):
    def label_direction(self, premise: str, hypothesis: str) -> str:
        """Returns one of "entailment", "contradiction", "neutral"."""
        ...

    def probabilities(self, premise: str, hypothesis: str) -> NLIProbs:
        """P(class) for each of NLI_CLASSES; label_direction is its argmax."""
        ...


@dataclass
class CrossEncoderDirectionalNLI:
    """Wraps sentence_transformers.CrossEncoder -- the same checkpoint the official BTProp
    repo uses for NLI labelling. Results are memoised in memory; prefetch() scores many pairs in
    batches, which is where most of the NLI time goes."""

    model_name: str = "cross-encoder/nli-deberta-v3-large"
    batch_size: int = 32
    _memo: dict[tuple[str, str], NLIProbs] = field(default_factory=dict, init=False, repr=False)

    @cached_property
    def _model(self) -> Any:
        # Imported locally: this module shouldn't hard-require sentence_transformers just to
        # be imported -- only actually scoring a pair does, same pattern as the LLM clients
        # importing `openai` locally.
        from sentence_transformers import CrossEncoder

        return CrossEncoder(self.model_name)

    @cached_property
    def _id2label(self) -> dict[int, str]:
        # Read the label order from the model itself instead of hard-coding it -- checkpoints
        # are not guaranteed to agree on whether index 0 means "contradiction" or "entailment".
        return {int(k): v.lower() for k, v in self._model.model.config.id2label.items()}

    def prefetch(self, pairs: Iterable[tuple[str, str]]) -> None:
        todo = list(dict.fromkeys(p for p in pairs if p not in self._memo))
        for start in range(0, len(todo), self.batch_size):
            batch = todo[start : start + self.batch_size]
            logits = self._model.predict(batch, batch_size=self.batch_size)
            for pair, row in zip(batch, logits, strict=True):
                probs = softmax(float(x) for x in row)
                self._memo[pair] = {self._id2label[i]: p for i, p in enumerate(probs)}

    def probabilities(self, premise: str, hypothesis: str) -> NLIProbs:
        self.prefetch([(premise, hypothesis)])
        return self._memo[(premise, hypothesis)]

    def label_direction(self, premise: str, hypothesis: str) -> str:
        return argmax_label(self.probabilities(premise, hypothesis))


@dataclass
class FakeDirectionalNLI:
    """Canned directional labels keyed by (premise, hypothesis), for testing the combination
    logic in NLIRelationshipLabeler without downloading a real model. Canned probabilities may
    be given too; otherwise the label gets probability 1."""

    labels: dict[tuple[str, str], str] = field(default_factory=dict)
    default: str = "neutral"
    probs: dict[tuple[str, str], NLIProbs] = field(default_factory=dict)

    def probabilities(self, premise: str, hypothesis: str) -> NLIProbs:
        if (premise, hypothesis) in self.probs:
            return dict(self.probs[(premise, hypothesis)])
        label = self.labels.get((premise, hypothesis), self.default)
        return {c: float(c == label) for c in NLI_CLASSES}

    def label_direction(self, premise: str, hypothesis: str) -> str:
        if (premise, hypothesis) in self.probs:
            return argmax_label(self.probs[(premise, hypothesis)])
        return self.labels.get((premise, hypothesis), self.default)


@dataclass
class NLIRelationshipLabeler:
    directional: DirectionalNLI

    def label(self, premise: str, hypothesis: str) -> Relationship:
        forward = self.directional.label_direction(premise, hypothesis)
        backward = self.directional.label_direction(hypothesis, premise)

        if forward == "contradiction" or backward == "contradiction":
            return Relationship.CONTRADICTION
        if forward == "entailment" and backward == "entailment":
            return Relationship.EQUIVALENCE
        if forward == "entailment":
            return Relationship.ENTAILMENT
        if backward == "entailment":
            return Relationship.REVERSE_ENTAILMENT
        return Relationship.NEUTRAL
