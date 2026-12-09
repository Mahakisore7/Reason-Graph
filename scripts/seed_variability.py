"""Protocol S6: how much do the scores move when the verifier's generations are redrawn?

The first 20 FELM-wk test-half answers (split-file order) were generated three times with Llama
at depth 1: once in the main run (`h1-felm-wk-llama-d1`, cache stage `felm-eval`) and twice more
under fresh cache stages (`s6-...-seed1`, `s6-...-seed2`). Same statements, same calibration;
only the sampled generations (confidences, premises, corrections) differ.

Reported per method (raw P(True), trees, graph): the per-sentence SD across the three
generations, and the AP of each generation with its range. Also the graph - trees AP difference
per generation, to set the confirmatory C1 effect against generation noise. These are not
bootstrap intervals and are reported separately from them (protocol §7, S6).

Usage: python scripts/seed_variability.py
"""

from __future__ import annotations

import argparse
import json
import statistics
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from scripts.graph_controls import Answer, graph_posteriors, load_answers
from scripts.score_protocol import LLAMA_CAL, RULE, SHARDS, curve
from src.eval.metrics import auc_pr_false
from src.inference.hmt import posterior_root_true
from src.pipeline import Calibration, build_hidden_markov_tree

RUNS = ("h1-felm-wk-llama-d1", "s6-felm-wk-llama-d1-seed1", "s6-felm-wk-llama-d1-seed2")
SPLIT = Path("results/protocol/splits/felm-wk.json")
NUM_ANSWERS = 20
METHODS = ("raw", "trees", "graph")


def method_scores(answers: Sequence[Answer], calibration: Calibration) -> dict[str, list[float]]:
    return {
        "raw": [t.nodes[t.root_id].confidence for a in answers for t in a.trees],
        "trees": [
            posterior_root_true(build_hidden_markov_tree(t, calibration))
            for a in answers
            for t in a.trees
        ],
        "graph": [
            p for a in answers for p in graph_posteriors(a.trees, a.links[RULE], calibration)[0]
        ],
    }


def summarise(
    generations: Sequence[Mapping[str, Sequence[float]]], labels: Sequence[bool]
) -> dict[str, Any]:
    """Per-sentence SD across generations and per-generation AP, for every method."""
    out: dict[str, Any] = {}
    for method in generations[0]:
        columns = list(zip(*(g[method] for g in generations), strict=True))
        sds = [statistics.stdev(c) for c in columns]
        aps = [auc_pr_false(labels, g[method]) for g in generations]
        out[method] = {
            "sentence_sd_mean": statistics.fmean(sds),
            "sentence_sd_median": statistics.median(sds),
            "sentence_sd_max": max(sds),
            "ap_per_generation": aps,
            "ap_range": max(aps) - min(aps),
        }
    if "graph" in out and "trees" in out:
        diffs = [g - t for g, t in zip(out["graph"]["ap_per_generation"],
                                       out["trees"]["ap_per_generation"], strict=True)]  # fmt: skip
        out["graph_minus_trees_ap"] = {"per_generation": diffs, "range": max(diffs) - min(diffs)}
    return out


def run(calibration_path: Path = LLAMA_CAL) -> dict[str, Any]:
    split = json.loads(SPLIT.read_text(encoding="utf-8"))
    ids = split["test_answer_ids"][:NUM_ANSWERS]
    calibration = curve(calibration_path)
    generations, labels, statements = [], None, None
    for run_id in RUNS:
        by_id = {a.answer_id: a for a in load_answers(SHARDS / run_id, set(ids))}
        missing = [i for i in ids if i not in by_id]
        if missing:
            raise SystemExit(f"{run_id}: {len(missing)} of the {NUM_ANSWERS} answers unusable")
        answers = [by_id[i] for i in ids]
        these = [s for a in answers for s in a.statements]
        if statements is None:
            statements, labels = these, [y for a in answers for y in a.labels]
        elif these != statements:
            raise SystemExit(f"{run_id}: statements differ from {RUNS[0]}")
        generations.append(method_scores(answers, calibration))
    assert labels is not None
    return {
        "analysis": "S6 seed variability (secondary)",
        "runs": list(RUNS),
        "answer_ids": ids,
        "num_sentences": len(labels),
        "num_false": sum(not y for y in labels),
        "methods": summarise(generations, labels),
        "scores": generations,
        "labels": labels,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--out", type=Path, default=Path("results/protocol/secondary/seed_variability.json")
    )
    args = parser.parse_args()
    report = run()
    print(
        f"{report['num_sentences']} sentences ({report['num_false']} false) "
        f"from {len(report['answer_ids'])} answers, {len(RUNS)} generations"
    )
    for method in METHODS:
        m = report["methods"][method]
        aps = ", ".join(f"{x:.3f}" for x in m["ap_per_generation"])
        print(
            f"  {method:6s} sentence SD mean {m['sentence_sd_mean']:.3f} "
            f"(median {m['sentence_sd_median']:.3f}, max {m['sentence_sd_max']:.3f})  "
            f"AP [{aps}] range {m['ap_range']:.3f}"
        )
    d = report["methods"]["graph_minus_trees_ap"]
    print(
        "  graph - trees AP per generation: "
        + ", ".join(f"{x:+.3f}" for x in d["per_generation"])
        + f"  range {d['range']:.3f}"
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
