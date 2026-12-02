"""Tests for finding correction samples (shards and cache) and the coverage report."""

from __future__ import annotations

import csv
import math
from pathlib import Path

import pytest

from scripts.se_coverage import (
    SentenceSamples,
    add_entropy,
    correction_samples_from_cache,
    correction_samples_from_tree,
    coverage,
    write_leak_sheet,
)
from src.llm.cache import CachingLLMClient
from src.llm.fake import FakeLLMClient
from src.llm.prompts import perturb_question_prompt, support_premises_prompt
from src.tree.nli_labeler import FakeDirectionalNLI
from src.tree.strategies import correction_strategy

STATEMENT = "The Eiffel Tower is in Berlin."
QUESTION = "Where is the Eiffel Tower?"
ANSWERS = ["Paris.", "Paris.", "Berlin.", "Paris.", "Rome."]


def _tree(calls: list[dict[str, object]]) -> dict[str, object]:
    return {"root_id": "n0", "nodes": [{"node_id": "n0", "statement": STATEMENT, "calls": calls}]}


def test_tree_samples_skip_premise_sampling() -> None:
    calls = [
        {
            "method": "complete_samples",
            "prompt": support_premises_prompt(STATEMENT),
            "result": ["p1", "p2"],
        },
        {"method": "complete_samples", "prompt": QUESTION, "result": ANSWERS},
    ]
    assert correction_samples_from_tree(_tree(calls)) == (QUESTION, ANSWERS)
    assert correction_samples_from_tree(_tree(calls[:1])) is None


def test_cache_samples_use_the_pipeline_keys(tmp_path: Path) -> None:
    # Fill a cache by running the real correction strategy through CachingLLMClient, then read
    # it back with the coverage reader: the keys must match exactly.
    fake = FakeLLMClient(
        completions={perturb_question_prompt(STATEMENT): f"Question: {QUESTION}"},
        samples={QUESTION: ANSWERS},
    )
    tag = "test-tag"
    llm = CachingLLMClient(fake, tmp_path, model_tag=tag)
    with pytest.raises(KeyError):  # fill-in prompts are not canned; samples are cached already
        correction_strategy(llm, STATEMENT)
    assert correction_samples_from_cache(STATEMENT, tmp_path, tag) == (QUESTION, ANSWERS)
    assert correction_samples_from_cache("Another statement.", tmp_path, tag) is None


def test_entropy_and_subsets_with_fake_nli() -> None:
    same = {"contradiction": 0.0, "entailment": 1.0, "neutral": 0.0}
    paris = [f"{QUESTION} {a}" for a in ("Paris.",)]
    nli = FakeDirectionalNLI(probs={(paris[0], paris[0]): same})
    row = SentenceSamples("a", 0, STATEMENT, False, "test", QUESTION, list(ANSWERS))
    add_entropy([row], nli)
    # clusters: Paris x3, Berlin, Rome -> p = 3/5, 1/5, 1/5
    expected = -(0.6 * math.log(0.6) + 2 * 0.2 * math.log(0.2))
    assert row.entropy == pytest.approx(expected)
    assert row.num_clusters == 3
    assert row.entropy_by_size[3] == pytest.approx(
        -(2 / 3 * math.log(2 / 3) + 1 / 3 * math.log(1 / 3))
    )


def test_coverage_counts_by_split_and_label() -> None:
    rows = [
        SentenceSamples("a", 0, "s", True, "test", QUESTION, ["x"]),
        SentenceSamples("a", 1, "s", False, "test"),
        SentenceSamples("b", 0, "s", False, "test", QUESTION, ["x"]),
    ]
    summary = coverage(rows)
    assert summary["with_samples"] == 2
    assert summary["by_split"]["test"]["false"] == {"sentences": 2, "with_samples": 1}


def test_leak_sheet_is_blind_and_seeded(tmp_path: Path) -> None:
    rows = [
        SentenceSamples(f"a{i}", 0, f"claim {i}", i % 2 == 0, "test", QUESTION, ["x"])
        for i in range(40)
    ]
    path = tmp_path / "leak.csv"
    assert write_leak_sheet(rows, path, k=30, seed=1) == 30
    with path.open(encoding="utf-8") as f:
        header = next(csv.reader(f))
    assert "label" not in header and "entropy" not in header
    first = path.read_text(encoding="utf-8")
    write_leak_sheet(rows, path, k=30, seed=1)
    assert path.read_text(encoding="utf-8") == first
