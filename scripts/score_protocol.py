"""Scores the locked protocol (docs/protocol.md): the four confirmatory comparisons C1-C4, pooled
over dataset x verifier cells with Holm correction, and the same comparisons per cell (S1).

Two modes:

    --mode development   FELM-Science test half only (data we have already looked at). Used to
                         build and check this script. Never a paper claim.
    --mode confirmatory  the four held-out cells. Refuses to run unless every run of the grid
                         has its intake record in results/frozen/heldout/ AND the local shards
                         match the recorded index (protocol §10; D58 pins the exact data).

Methods per cell (protocol §1), all on the same statements with the curve calibration:
raw P(True), trees, graph (no_contradiction), shuffled graph (seeds 0-49), answer pooling
(cross-fitted, 5 answer folds), SelfCheckGPT-NLI.

Missing data (protocol §9): an excluded answer, an answer with a failure or missing tree in any
verifier's run, or one with no SelfCheckGPT score in any verifier's baseline run, is removed from
every method and both verifiers' cells of that dataset. Counts are reported.

Writes results/protocol/<mode>/comparisons.json and scores.json (per-sentence scores, for the
figures).

Usage: python scripts/score_protocol.py --mode development
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from scripts.compare_link_factors import cross_fitted_logistic, pooling_features
from scripts.fit_link_strengths import folds
from scripts.graph_controls import Answer, graph_posteriors, load_answers
from scripts.replay_from_shards import load_calibrations
from scripts.score_baselines import selfcheck_scores
from src.artifacts.shards import read_index, read_records
from src.eval.bootstrap import (
    BootstrapResult,
    Cell,
    bootstrap_p_value,
    holm_adjust,
    pooled_paired_cluster_bootstrap,
)
from src.eval.metrics import auc_pr_false, auroc
from src.inference.controls import rewire_links
from src.inference.hmt import posterior_root_true
from src.pipeline import Calibration, build_hidden_markov_tree

SHARDS = Path("results/shards")
FROZEN = Path("results/frozen/heldout")
PILOT = Path("results/frozen/pilot-2026-12")
RULE = "no_contradiction"
SEEDS = 50
FOLDS = 5
FOLD_SEED = 42
LLAMA_CAL = PILOT / "emission_model_felm_science_meta-llama-3-8b-instruct-standalone.json"
QWEN_CAL = FROZEN / "emission_model_felm_science_qwen2.5-7b-instruct-standalone.json"

# (label, B, A): the comparison is metric(B) - metric(A).
COMPARISONS = (
    ("C1 graph - trees", "graph", "trees"),
    ("C2 graph - shuffled graph", "graph", "shuffled"),
    ("C3 graph - answer pooling", "graph", "pooling"),
    ("C4 trees - SelfCheckGPT-NLI", "trees", "selfcheck"),
)


@dataclass(frozen=True)
class CellSpec:
    dataset: str
    verifier: str
    run: str
    baseline: str | None
    calibration: Path
    split_file: Path | None  # protocol split file (held-out) or None
    ids_from: Path | None = None  # manifest whose test_answer_ids restrict the cell


CONFIRMATORY = (
    CellSpec("felm-wk", "llama", "h1-felm-wk-llama-d1", "b1-felm-wk-llama", LLAMA_CAL,
             Path("results/protocol/splits/felm-wk.json")),
    CellSpec("felm-wk", "qwen", "h4-felm-wk-qwen-d1", "b2-felm-wk-qwen", QWEN_CAL,
             Path("results/protocol/splits/felm-wk.json")),
    CellSpec("factcheck-bench", "llama", "h2-factcheck-bench-llama-d1",
             "b1-factcheck-bench-llama", LLAMA_CAL,
             Path("results/protocol/splits/factcheck-bench.json")),
    CellSpec("factcheck-bench", "qwen", "h5-factcheck-bench-qwen-d1",
             "b2-factcheck-bench-qwen", QWEN_CAL,
             Path("results/protocol/splits/factcheck-bench.json")),
)  # fmt: skip
DEVELOPMENT = (
    CellSpec("felm-science", "llama", "felm-science-test-meta-llama-3-8b-instruct-d1-standalone",
             "b1-felm-science-llama", LLAMA_CAL, None, PILOT / "manifest.json"),
    CellSpec("felm-science", "qwen", "h3-felm-science-qwen-d1-test", "b2-felm-science-qwen",
             QWEN_CAL, None, PILOT / "manifest.json"),
)  # fmt: skip


def require_complete_grid(specs: Sequence[CellSpec]) -> None:
    """Protocol §10: every run finished, recorded, and identical to its record."""
    problems = []
    for run in [r for s in specs for r in (s.run, s.baseline) if r]:
        frozen = FROZEN / run / "index.json"
        if not frozen.exists():
            problems.append(f"{run}: no intake record in {FROZEN}")
        elif read_index(SHARDS / run) != json.loads(frozen.read_text(encoding="utf-8")):
            problems.append(f"{run}: local shards differ from the recorded index")
    if problems:
        raise SystemExit("Confirmatory scoring refused:\n  " + "\n  ".join(problems))


def unusable_answers(spec: CellSpec) -> set[str]:
    """Answers this cell cannot score: failures, missing trees, no SelfCheckGPT score."""
    bad = {
        r["answer_id"]
        for r in read_records(SHARDS / spec.run)
        if r["failures"] or None in r["trees"]
    }
    if spec.baseline and (SHARDS / spec.baseline).exists():
        present = set()
        for r in read_records(SHARDS / spec.baseline):
            present.add(r["answer_id"])
            if any(score is None for score in selfcheck_scores(r)):
                bad.add(r["answer_id"])
        bad |= {r["answer_id"] for r in read_records(SHARDS / spec.run)} - present
    return bad


def allowed_ids(spec: CellSpec) -> set[str] | None:
    if spec.split_file:
        split = json.loads(spec.split_file.read_text(encoding="utf-8"))
        return set(split["fit_answer_ids"]) | set(split["test_answer_ids"])
    if spec.ids_from:
        return set(json.loads(spec.ids_from.read_text(encoding="utf-8"))["test_answer_ids"])
    return None


def curve(path: Path) -> Calibration:
    return next(c for c in load_calibrations(path) if c.name == "curve")


def selfcheck_by_answer(spec: CellSpec, answers: Sequence[Answer]) -> list[float] | None:
    if not spec.baseline or not (SHARDS / spec.baseline).exists():
        return None
    records = {r["answer_id"]: r for r in read_records(SHARDS / spec.baseline)}
    out: list[float] = []
    for a in answers:
        record = records[a.answer_id]
        if [s["statement"] for s in record["sentences"]] != a.statements:
            raise SystemExit(f"{spec.baseline}: statements of {a.answer_id} differ from {spec.run}")
        out += [float(s) for s in selfcheck_scores(record) if s is not None]
    return out


def score_cell(spec: CellSpec, keep: set[str]) -> dict[str, Any]:
    """Per-sentence P(true) of every method, for the answers in `keep`, in shard order."""
    calibration = curve(spec.calibration)
    answers = [a for a in load_answers(SHARDS / spec.run) if a.answer_id in keep]
    labels = [y for a in answers for y in a.labels]
    groups = [a.answer_id for a in answers for _ in a.labels]
    per_answer_trees = [
        [posterior_root_true(build_hidden_markov_tree(t, calibration)) for t in a.trees]
        for a in answers
    ]
    scores: dict[str, Any] = {
        "raw": [t.nodes[t.root_id].confidence for a in answers for t in a.trees],
        "trees": [p for row in per_answer_trees for p in row],
        "graph": [
            p for a in answers for p in graph_posteriors(a.trees, a.links[RULE], calibration)[0]
        ],
    }
    shuffled = []
    for seed in range(SEEDS):
        rng = random.Random(seed)
        shuffled.append(
            [
                p
                for a in answers
                for p in graph_posteriors(
                    a.trees, rewire_links(a.links[RULE], len(a.trees), rng), calibration
                )[0]
            ]
        )
    scores["shuffled"] = shuffled
    ids = [a.answer_id for a in answers]
    split = folds(ids, min(FOLDS, len(ids)), FOLD_SEED)
    features = [row for post in per_answer_trees for row in pooling_features(post)]
    scores["pooling"] = cross_fitted_logistic(features, labels, groups, split, ids)
    selfcheck = selfcheck_by_answer(spec, answers)
    if selfcheck is not None:
        scores["selfcheck"] = selfcheck
    return {
        "dataset": spec.dataset,
        "verifier": spec.verifier,
        "run": spec.run,
        "num_answers": len(answers),
        "num_sentences": len(labels),
        "num_false": sum(not y for y in labels),
        "groups": groups,
        "labels": labels,
        "scores": scores,
    }


def vectors(cell: dict[str, Any], method: str) -> list[list[float]]:
    value = cell["scores"][method]
    return value if method == "shuffled" else [value]


def method_metrics(cell: dict[str, Any]) -> dict[str, dict[str, float]]:
    out = {}
    for method in cell["scores"]:
        vs = vectors(cell, method)
        out[method] = {
            "ap": statistics.fmean(auc_pr_false(cell["labels"], v) for v in vs),
            "auroc": statistics.fmean(auroc(cell["labels"], v) for v in vs),
        }
    return out


def as_dict(r: BootstrapResult) -> dict[str, float]:
    return {
        "diff": r.diff,
        "ci_low": r.ci_low,
        "ci_high": r.ci_high,
        "p": bootstrap_p_value(r),
        "n_valid": r.n_valid,
        "n_skipped": r.n_skipped,
    }


def compare(cells: Sequence[dict[str, Any]], b: str, a: str, resamples: int) -> BootstrapResult:
    return pooled_paired_cluster_bootstrap(
        [Cell(c["dataset"], c["groups"], c["labels"], vectors(c, a), vectors(c, b)) for c in cells],
        auc_pr_false,
        n_resamples=resamples,
        seed=0,
    )


def run(mode: str, resamples: int) -> dict[str, Any]:
    specs: tuple[CellSpec, ...] = CONFIRMATORY if mode == "confirmatory" else DEVELOPMENT
    if mode == "confirmatory":
        require_complete_grid(specs)
    specs = tuple(s for s in specs if (SHARDS / s.run).exists())

    removed: dict[str, dict[str, int]] = {}
    keep: dict[str, set[str]] = {}
    for dataset in dict.fromkeys(s.dataset for s in specs):
        group = [s for s in specs if s.dataset == dataset]
        candidates = {r["answer_id"] for r in read_records(SHARDS / group[0].run)}
        for s in group:
            allowed = allowed_ids(s)
            candidates &= {r["answer_id"] for r in read_records(SHARDS / s.run)}
            if allowed is not None:
                candidates &= allowed
        unusable = set().union(*(unusable_answers(s) for s in group)) & candidates
        keep[dataset] = candidates - unusable
        removed[dataset] = {"scored": len(keep[dataset]), "removed_missing_data": len(unusable)}

    cells = [score_cell(s, keep[s.dataset]) for s in specs]
    report: dict[str, Any] = {
        "mode": mode,
        "resamples": resamples,
        "answers": removed,
        "cells": [
            {k: c[k] for k in ("dataset", "verifier", "run", "num_answers", "num_sentences")}
            | {"false_rate": c["num_false"] / c["num_sentences"], "methods": method_metrics(c)}
            for c in cells
        ],
        "pooled": {},
        "per_cell": {},
    }
    pooled = []
    for label, b, a in COMPARISONS:
        usable = [c for c in cells if a in c["scores"] and b in c["scores"]]
        if not usable:
            continue
        # Cells of one dataset must cover the same answers; drop a dataset's cell only as a pair.
        result = compare(usable, b, a, resamples)
        pooled.append((label, len(usable), result))
        report["per_cell"][label] = {
            f"{c['dataset']}/{c['verifier']}": as_dict(compare([c], b, a, resamples))
            for c in usable
        }
    adjusted = holm_adjust([bootstrap_p_value(r) for _, _, r in pooled])
    for (label, n, result), p_holm in zip(pooled, adjusted, strict=True):
        report["pooled"][label] = as_dict(result) | {"cells": n, "p_holm": p_holm}
    report["_scores"] = cells
    return report


def print_report(report: dict[str, Any]) -> None:
    print(f"mode: {report['mode']}  answers: {report['answers']}")
    for c in report["cells"]:
        print(
            f"\n{c['dataset']} / {c['verifier']}: {c['num_answers']} answers, "
            f"{c['num_sentences']} sentences, false rate {c['false_rate']:.0%}"
        )
        for method, m in c["methods"].items():
            print(f"  {method:10s} AP {m['ap']:.3f}  AUROC {m['auroc']:.3f}")
    print("\nPooled comparisons (mean AP difference over cells, 95% interval, Holm):")
    for label, r in report["pooled"].items():
        print(
            f"  {label:30s} {r['diff']:+.3f} [{r['ci_low']:+.3f}, {r['ci_high']:+.3f}]  "
            f"p {r['p']:.3f}  Holm {r['p_holm']:.3f}  ({r['cells']} cells)"
        )
    print("\nPer cell (secondary, uncorrected):")
    for label, cells in report["per_cell"].items():
        for name, r in cells.items():
            print(
                f"  {label:30s} {name:24s} {r['diff']:+.3f} [{r['ci_low']:+.3f}, {r['ci_high']:+.3f}]"
            )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("development", "confirmatory"), required=True)
    parser.add_argument("--resamples", type=int, default=2000)
    args = parser.parse_args()
    report = run(args.mode, args.resamples)
    scores = report.pop("_scores")
    out = Path("results/protocol") / args.mode
    out.mkdir(parents=True, exist_ok=True)
    (out / "comparisons.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (out / "scores.json").write_text(json.dumps(scores), encoding="utf-8")
    print_report(report)
    print(f"\nWrote {out}/comparisons.json and scores.json")


if __name__ == "__main__":
    main()
