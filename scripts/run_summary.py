"""Cost and throughput of a generation run, from its shards (Phase 10.6): LLM calls, tokens and
seconds by method and by tree strategy, cache hits, NLI pairs, nodes per sentence, truncated
trees, failures, and seconds per answer. These measurements size the Phase 15 grid.

Usage: python scripts/run_summary.py results/shards/<run_id>
"""

from __future__ import annotations

import argparse
import json
import statistics
from collections import defaultdict
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from src.artifacts.shards import read_meta, read_records


def summarise(records: Iterable[dict[str, Any]]) -> dict[str, Any]:
    by_method: dict[str, dict[str, float]] = defaultdict(
        lambda: {
            "calls": 0,
            "cached": 0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "seconds": 0.0,
        }
    )
    answers = sentences = nodes = truncated = nli_pairs = 0
    failures: list[str] = []
    answer_seconds: list[float] = []
    nodes_per_sentence: list[int] = []
    for record in records:
        answers += 1
        sentences += len(record["sentences"])
        nli_pairs += len(record["nli"])
        answer_seconds.append(float(record["seconds"]))
        failures += [f"{record['answer_id']}: {f}" for f in record["failures"]]
        for tree in record["trees"]:
            if tree is None:
                continue
            nodes += len(tree["nodes"])
            nodes_per_sentence.append(len(tree["nodes"]))
            truncated += bool(tree["truncated"])
            for node in tree["nodes"]:
                for call in node["calls"]:
                    m = by_method[call["method"]]
                    m["calls"] += 1
                    m["cached"] += bool(call.get("cached"))
                    m["prompt_tokens"] += call.get("prompt_tokens") or 0
                    m["completion_tokens"] += call.get("completion_tokens") or 0
                    m["seconds"] += float(call.get("seconds") or 0.0)
    total_calls = sum(m["calls"] for m in by_method.values())
    return {
        "answers": answers,
        "sentences": sentences,
        "nodes": nodes,
        "nodes_per_sentence_mean": statistics.mean(nodes_per_sentence) if nodes_per_sentence else 0,
        "truncated_trees": truncated,
        "nli_pairs": nli_pairs,
        "llm_calls": total_calls,
        "llm_calls_cached": sum(m["cached"] for m in by_method.values()),
        "by_method": {k: dict(v) for k, v in sorted(by_method.items())},
        "seconds_total": sum(answer_seconds),
        "seconds_per_answer_median": statistics.median(answer_seconds) if answer_seconds else 0,
        "failures": failures,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    summary = {"run": read_meta(args.run), **summarise(read_records(args.run))}
    out = args.run / "summary.json"
    out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"{summary['answers']} answers, {summary['sentences']} sentences, {summary['nodes']} nodes"
    )
    print(f"LLM calls {summary['llm_calls']} ({summary['llm_calls_cached']} from cache)")
    for method, m in summary["by_method"].items():
        print(
            f"  {method:<22} calls {m['calls']:>6.0f}  tokens in {m['prompt_tokens']:>8.0f} "
            f"out {m['completion_tokens']:>7.0f}  seconds {m['seconds']:>8.1f}"
        )
    print(
        f"NLI pairs {summary['nli_pairs']}; seconds total {summary['seconds_total']:.0f}, "
        f"median per answer {summary['seconds_per_answer_median']:.1f}"
    )
    print(f"failures {len(summary['failures'])}, truncated trees {summary['truncated_trees']}")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
