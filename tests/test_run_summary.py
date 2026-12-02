"""Tests for the generation-run cost summary."""

from __future__ import annotations

from scripts.run_summary import summarise


def _call(method: str, cached: bool, tokens: int, seconds: float) -> dict[str, object]:
    return {"method": method, "cached": cached, "prompt_tokens": tokens,
            "completion_tokens": tokens // 2, "seconds": seconds}  # fmt: skip


def test_summary_counts_calls_tokens_and_failures() -> None:
    record = {
        "answer_id": "a",
        "sentences": [{}, {}],
        "nli": [{}, {}, {}],
        "seconds": 4.0,
        "failures": ["sentence 1: boom"],
        "trees": [
            {
                "truncated": True,
                "nodes": [
                    {"calls": [_call("true_false_confidence", False, 10, 1.0)]},
                    {"calls": [_call("complete_samples", True, 20, 0.0)]},
                ],
            },
            None,
        ],
    }
    s = summarise([record])
    assert (s["answers"], s["sentences"], s["nodes"], s["nli_pairs"]) == (1, 2, 2, 3)
    assert s["llm_calls"] == 2 and s["llm_calls_cached"] == 1
    assert s["by_method"]["complete_samples"]["prompt_tokens"] == 20
    assert s["truncated_trees"] == 1
    assert s["failures"] == ["a: sentence 1: boom"]
