"""Tests for call recording, sample capture in trees, the node cap, and usage in the cache."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from src.llm.cache import CachingLLMClient
from src.llm.fake import FakeLLMClient
from src.llm.prompts import (
    decomposition_prompt,
    perturb_fillin_prompt,
    perturb_question_prompt,
    select_strategy_prompt,
    support_premises_prompt,
)
from src.llm.recording import RecordingLLMClient
from src.tree.builder import build_belief_tree
from src.tree.relationships import FakeRelationshipLabeler, Relationship

ROOT = "The Eiffel Tower, built in 1889, is in Berlin."
QUESTION = "Where is the Eiffel Tower?"
ANSWERS = ["Paris.", "In Paris, France.", "Paris."]
REVISED = "The Eiffel Tower, built in 1889, is in Paris."


def _correction_llm() -> FakeLLMClient:
    return FakeLLMClient(
        completions={
            decomposition_prompt(ROOT): f"Claim 1: {ROOT}",
            select_strategy_prompt(ROOT): "Output: Statement Perturbation",
            perturb_question_prompt(ROOT): f"Question: {QUESTION}",
            **{
                perturb_fillin_prompt(a, ROOT): f"Revised statement: {REVISED}"
                for a in set(ANSWERS)
            },
        },
        samples={QUESTION: ANSWERS},
        confidences={ROOT: 0.8},
    )


def _labeler() -> FakeRelationshipLabeler:
    return FakeRelationshipLabeler(
        labels={(REVISED, ROOT): Relationship.CONTRADICTION}, default=Relationship.CONTRADICTION
    )


def test_sampled_answers_are_attached_to_the_expanded_node() -> None:
    llm = RecordingLLMClient(_correction_llm())
    tree = build_belief_tree(llm, _labeler(), ROOT, max_depth=1)
    root = tree.nodes[tree.root_id]
    sample_calls = [c for c in root.calls if c.method == "complete_samples"]
    assert len(sample_calls) == 1
    assert sample_calls[0].prompt == QUESTION
    assert sample_calls[0].result == ANSWERS
    assert root.calls[0].method == "true_false_confidence"  # the root's own score comes first
    assert sum(len(n.calls) for n in tree.nodes.values()) == len(llm.records)


def test_without_recording_the_tree_is_unchanged() -> None:
    plain = build_belief_tree(_correction_llm(), _labeler(), ROOT, max_depth=1)
    recorded = build_belief_tree(RecordingLLMClient(_correction_llm()), _labeler(), ROOT)
    assert [n.statement for n in plain.nodes.values()] == [
        n.statement for n in recorded.nodes.values()
    ]
    assert all(not n.calls for n in plain.nodes.values())


def test_node_cap_truncates_and_says_so() -> None:
    premises = [f"Premise fact number {i}." for i in range(3)]
    lines = "\n".join(f"Premise {i + 1}: {p}" for i, p in enumerate(premises))
    llm = FakeLLMClient(
        completions={
            decomposition_prompt(ROOT): f"Claim 1: {ROOT}",
            select_strategy_prompt(ROOT): "Output: Logical Relation",
        },
        samples={support_premises_prompt(ROOT): [f"Judgement: True\n{lines}", "Judgement: True"]},
    )
    labeler = FakeRelationshipLabeler(default=Relationship.ENTAILMENT)
    full = build_belief_tree(llm, labeler, ROOT, max_depth=1)
    capped = build_belief_tree(llm, labeler, ROOT, max_depth=1, max_nodes=2)
    assert len(full.nodes) == 4 and not full.truncated
    assert len(capped.nodes) == 2 and capped.truncated


@dataclass
class _UsageReporting:
    """Minimal client that reports usage like HuggingFaceClient does."""

    calls: int = 0
    last_usage: dict[str, Any] | None = field(default=None, init=False)

    def complete(self, prompt: str, *, max_tokens: int = 512, temperature: float = 0.0) -> str:
        self.calls += 1
        self.last_usage = {"prompt_tokens": 7, "completion_tokens": 3, "seconds": 0.5}
        return "answer"

    def complete_samples(
        self, prompt: str, n: int, *, max_tokens: int = 512, temperature: float = 0.7
    ) -> list[str]:
        raise NotImplementedError

    def true_false_confidence(self, statement: str) -> float:
        raise NotImplementedError


def test_cache_stores_and_replays_usage(tmp_path: Path) -> None:
    inner = _UsageReporting()
    first = RecordingLLMClient(CachingLLMClient(inner, tmp_path))
    first.complete("q")
    assert first.records[0].cached is False
    assert first.records[0].prompt_tokens == 7

    second = RecordingLLMClient(CachingLLMClient(_UsageReporting(), tmp_path))
    second.complete("q")
    assert second.records[0].cached is True
    assert second.records[0].completion_tokens == 3  # replayed from the cache entry
    assert inner.calls == 1
