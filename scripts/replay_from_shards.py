"""Scoring phase of "generate once, score many times": rebuilds the tree and answer-graph results
from shards (scripts/generate_artifacts.py) on any CPU, with no LLM and no NLI model -- cross
links are labelled from the saved NLI probabilities (ReplayNLI refuses anything not saved).

Writes the same files as evaluate_felm.py and evaluate_graph.py (one per link rule) into
--out, so report_metrics / compare_variants work on them unchanged. With --check-against, every
per-sentence score is compared with an earlier results folder (e.g. the frozen pilot).

Usage:
    python scripts/replay_from_shards.py \\
        --run results/shards/felm-science-test-meta-llama-3-8b-instruct-d1-standalone \\
        --calibration results/frozen/pilot-2026-12 \\
        --check-against results/frozen/pilot-2026-12
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from sklearn.metrics import roc_auc_score

from scripts.evaluate_felm import root_only_posterior
from scripts.fit_emission_model import bin_index
from src.artifacts.records import nli_from_records, tree_from_dict
from src.artifacts.shards import read_meta, read_records
from src.inference.hmt import LogisticEmission, LookupEmission, posterior_root_true
from src.inference.loopy import run_loopy_bp
from src.pipeline import (
    CONVERGENCE_TOL,
    DAMPING,
    LINK_EPS,
    MAX_ITERATIONS,
    Calibration,
    RuleLabeler,
    build_answer_graph,
    build_hidden_markov_tree,
    label_cross_links,
)
from src.tree.builder import RawBeliefTree
from src.tree.nli_cache import ReplayNLI

RULES = ("any", "no_contradiction")


def load_calibrations(path: Path) -> list[Calibration]:
    data = json.loads(path.read_text(encoding="utf-8"))
    table = {
        float(b): {True: probs["true"], False: probs["false"]}
        for b, probs in data["lookup_table"].items()
    }
    return [
        Calibration("table", LookupEmission(table=table), lambda c: float(bin_index(c))),
        Calibration("curve", LogisticEmission(**data["logistic"]), lambda c: c),
    ]


def tree_rows(
    trees: Sequence[RawBeliefTree], calibrations: Sequence[Calibration]
) -> list[dict[str, float]]:
    rows = []
    for tree in trees:
        confidence = tree.nodes[tree.root_id].confidence
        row = {"raw": confidence}
        for c in calibrations:
            row[f"{c.name}_only"] = root_only_posterior(confidence, c)
            row[f"{c.name}_tree"] = posterior_root_true(build_hidden_markov_tree(tree, c))
        rows.append(row)
    return rows


def graph_answer(
    trees: Sequence[RawBeliefTree],
    statements: list[str],
    calibrations: Sequence[Calibration],
    labeler: RuleLabeler,
    answer_index: int,
) -> tuple[dict[str, list[float]], list[dict[str, Any]], list[dict[str, Any]]]:
    links = label_cross_links(statements, labeler)
    scores: dict[str, list[float]] = {}
    runs = []
    for c in calibrations:
        scores[f"{c.name}_tree"] = [
            posterior_root_true(build_hidden_markov_tree(t, c)) for t in trees
        ]
        answer_graph = build_answer_graph(list(trees), links, c)
        result = run_loopy_bp(
            answer_graph.graph,
            max_iterations=MAX_ITERATIONS,
            convergence_tol=CONVERGENCE_TOL,
            damping=DAMPING,
        )
        scores[f"{c.name}_graph"] = [result.marginals[r] for r in answer_graph.root_names]
        runs.append(
            {
                "answer": answer_index,
                "calibration": c.name,
                "has_cycle": answer_graph.has_cycle,
                "converged": result.converged,
                "iterations": result.iterations_used,
                "max_delta": result.max_message_delta_at_stop,
            }
        )
    link_dicts = [
        {"child": x.child, "parent": x.parent, "relationship": x.relationship.value} for x in links
    ]
    return scores, link_dicts, runs


def auroc(labels: list[bool], scores: list[float]) -> float | None:
    return float(roc_auc_score(labels, scores)) if len(set(labels)) == 2 else None


def replay(run_dir: Path, calibration_path: Path, out: Path, name: str) -> list[Path]:
    meta = read_meta(run_dir)
    records = list(read_records(run_dir))
    calibrations = load_calibrations(calibration_path)
    nli = ReplayNLI(nli_from_records(records))
    out.mkdir(parents=True, exist_ok=True)

    predictions: list[dict[str, Any]] = []
    skipped_answers = [r["answer_id"] for r in records if r["failures"] or None in r["trees"]]
    usable = [r for r in records if r["answer_id"] not in skipped_answers]
    for record in usable:
        trees = [tree_from_dict(t) for t in record["trees"]]
        for sentence, tree, row in zip(
            record["sentences"], trees, tree_rows(trees, calibrations), strict=True
        ):
            predictions.append(
                {
                    "statement": sentence["statement"],
                    "label": sentence["label"],
                    "tree_size": len(tree.nodes),
                    **row,
                }
            )
    labels = [bool(p["label"]) for p in predictions]
    variants = ["raw"] + [f"{c.name}_{k}" for c in calibrations for k in ("only", "tree")]
    tree_out = out / f"felm_science_auroc_{name}.json"
    tree_out.write_text(
        json.dumps(
            {
                "llm": meta["llm"],
                "confidence_method": meta.get("confidence_method"),
                "sample_size": len(predictions),
                "skipped": 0,
                "skipped_answers": skipped_answers,
                "max_depth": meta["max_depth"],
                "standalone_rewrites": meta["standalone"],
                "auroc": {v: auroc(labels, [p[v] for p in predictions]) for v in variants},
                "predictions": predictions,
                "replayed_from": meta["run_id"],
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    written = [tree_out]

    for rule in RULES:
        labeler = RuleLabeler(nli, rule)
        answers_out: list[dict[str, Any]] = []
        runs: list[dict[str, Any]] = []
        num_links = 0
        for a, record in enumerate(usable):
            trees = [tree_from_dict(t) for t in record["trees"]]
            statements = [s["statement"] for s in record["sentences"]]
            scores, links, answer_runs = graph_answer(trees, statements, calibrations, labeler, a)
            runs += answer_runs
            num_links += len(links)
            answers_out.append(
                {
                    "answer_id": record["answer_id"],
                    "sentences": [
                        {
                            "statement": s["statement"],
                            "label": s["label"],
                            **{v: scores[v][k] for v in scores},
                        }
                        for k, s in enumerate(record["sentences"])
                    ],
                    "links": links,
                }
            )
        sentences = [s for a in answers_out for s in a["sentences"]]
        graph_labels = [bool(s["label"]) for s in sentences]
        graph_variants = [f"{c.name}_{k}" for c in calibrations for k in ("tree", "graph")]
        looped = [r for r in runs if r["has_cycle"]]
        suffix = "" if rule == "any" else f"-{rule}"
        graph_out = out / f"felm_science_graph_{name}{suffix}.json"
        graph_out.write_text(
            json.dumps(
                {
                    "llm": meta["llm"],
                    "num_answers": len(answers_out),
                    "num_sentences": len(sentences),
                    "num_cross_links": num_links,
                    "settings": {
                        "link_rule": rule,
                        "link_eps": LINK_EPS,
                        "max_iterations": MAX_ITERATIONS,
                        "convergence_tol": CONVERGENCE_TOL,
                        "damping": DAMPING,
                    },
                    "auroc": {
                        v: auroc(graph_labels, [s[v] for s in sentences]) for v in graph_variants
                    },
                    "convergence": {
                        "runs": len(runs),
                        "converged": sum(r["converged"] for r in runs),
                        "answers_with_cycles": len({r["answer"] for r in looped}),
                        "runs_on_looped_graphs": len(looped),
                        "converged_on_looped_graphs": sum(r["converged"] for r in looped),
                        "max_iterations_used": max((r["iterations"] for r in runs), default=0),
                    },
                    "runs": runs,
                    "answers": answers_out,
                    "replayed_from": meta["run_id"],
                },
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        written.append(graph_out)
    return written


def _aligned_rows(
    a: dict[str, Any], b: dict[str, Any]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[str]]:
    """Per-sentence rows of two result files, paired regardless of answer order (generation keeps
    dataset order; the pilot kept split-shuffle order). Answers are matched by their sentences;
    flat prediction lists by (statement, label, raw confidence)."""
    problems: list[str] = []
    if "answers" in a:
        by_sentences = {tuple(s["statement"] for s in x["sentences"]): x for x in a["answers"]}
        rows_a, rows_b = [], []
        for x in b["answers"]:
            key = tuple(s["statement"] for s in x["sentences"])
            if key not in by_sentences:
                problems.append(f"answer missing: {key[0][:60]!r}")
                continue
            y = by_sentences[key]
            if len(y["links"]) != len(x["links"]):
                problems.append(f"link count differs for answer {key[0][:60]!r}")
            rows_a += y["sentences"]
            rows_b += x["sentences"]
        if len(by_sentences) != len(b["answers"]):
            problems.append("different number of answers")
        return rows_a, rows_b, problems

    def order(r: dict[str, Any]) -> tuple[str, bool, float]:
        return (r["statement"], bool(r["label"]), float(r["raw"]))

    rows_a, rows_b = sorted(a["predictions"], key=order), sorted(b["predictions"], key=order)
    if [order(r)[:2] for r in rows_a] != [order(r)[:2] for r in rows_b]:
        problems.append("different sentences")
    return rows_a, rows_b, problems


def compare(new: Path, old: Path, tol: float = 1e-9) -> list[str]:
    """Differences between per-sentence scores of two results folders (same file names),
    independent of the order in which answers were scored."""
    problems = []
    for path in sorted(new.glob("felm_science_*.json")):
        reference = old / path.name
        if not reference.exists():
            problems.append(f"{path.name}: no reference file")
            continue
        a, b = (json.loads(p.read_text(encoding="utf-8")) for p in (path, reference))
        rows_a, rows_b, found = _aligned_rows(a, b)
        problems += [f"{path.name}: {f}" for f in found]
        if found or not rows_b:
            continue
        for key in rows_b[0]:
            if key in ("statement", "label") or not isinstance(rows_b[0][key], float):
                continue
            worst = max(abs(x[key] - y[key]) for x, y in zip(rows_a, rows_b, strict=True))
            if worst > tol:
                problems.append(f"{path.name}: {key} differs by up to {worst:.3g}")
    return problems


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--calibration", type=Path, default=None, help="folder with the fit")
    parser.add_argument(
        "--calibration-file", type=Path, default=None, help="emission JSON (overrides --name)"
    )
    parser.add_argument("--name", default="meta-llama-3-8b-instruct-standalone")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--check-against", type=Path, default=None)
    args = parser.parse_args()

    out = args.out or Path("results/replay") / args.run.name
    if args.calibration_file:
        calibration = args.calibration_file
    elif args.calibration:
        calibration = args.calibration / f"emission_model_felm_science_{args.name}.json"
    else:
        parser.error("give --calibration or --calibration-file")
    for path in replay(args.run, calibration, out, args.name):
        print(f"Wrote {path}")
    if args.check_against:
        problems = compare(out, args.check_against)
        print("Matches the reference to 1e-9." if not problems else "\n".join(problems))


if __name__ == "__main__":
    main()
