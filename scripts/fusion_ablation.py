"""Phase 13.3: does semantic entropy add anything beyond P(True) and the answer graph?

Only sentences that have sampled answers (the "matched subset") are scored, and every scorer is
scored on exactly the same sentences. Anything fitted (entropy emission, logistic fusion) is
fitted on the other folds of a grouped cross-validation over answers -- no sentence helps fit
the model that scores it. These fits use human labels; the run's split is reported in the output
and must be read accordingly (on the pilot only the test half has trees, so this is a
diagnostic, not a final result).

Scorers (all return P(true) per sentence):
    ptrue              calibrated confidence alone (curve)
    se                 entropy alone (logistic on H)
    fused              logistic regression on [logit(confidence), H]
    graph              the current answer graph (no-contradiction links, curve calibration)
    graph_se           graph + entropy emission on the root (product form: assumes confidence
                       and entropy independent given the truth -- the ablation of that assumption)
    graph_fused        graph with each root's confidence evidence replaced by the fused scorer's
    graph_se_reuse     graph_se with correction children removed: the entropy and the
                       corrections come from the same samples, so this checks double counting

Usage:
    python scripts/fusion_ablation.py --run results/shards/<run_id> \\
        --calibration results/frozen/pilot-2026-12 --entropies results/se_pilot_<run>.json
"""

from __future__ import annotations

import argparse
import json
import math
import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from sklearn.linear_model import LogisticRegression

from scripts.evaluate_felm import root_only_posterior
from scripts.replay_from_shards import load_calibrations
from src.artifacts.records import nli_from_records, tree_from_dict
from src.eval.bootstrap import paired_cluster_bootstrap
from src.eval.metrics import auc_pr_false, auroc
from src.inference.loopy import Factor, run_loopy_bp, unary_factor
from src.pipeline import (
    CONVERGENCE_TOL,
    DAMPING,
    MAX_ITERATIONS,
    Calibration,
    RuleLabeler,
    build_answer_graph,
    label_cross_links,
)
from src.tree.builder import RawBeliefTree
from src.tree.nli_cache import ReplayNLI
from src.tree.nli_labeler import DirectionalNLI
from src.uncertainty.emission import entropy_factor, fit_entropy_emission

SCORERS = ("ptrue", "se", "fused", "graph", "graph_se", "graph_fused", "graph_se_reuse")
EPS = 1e-6


@dataclass(frozen=True)
class AnswerData:
    answer_id: str
    trees: list[RawBeliefTree]
    statements: list[str]
    labels: list[bool]
    entropies: list[float | None]  # None: no samples for this sentence

    @property
    def confidences(self) -> list[float]:
        return [t.nodes[t.root_id].confidence for t in self.trees]


def load_answers(
    records: Sequence[Mapping[str, Any]], entropies: Mapping[tuple[str, int], float]
) -> list[AnswerData]:
    answers = []
    for record in records:
        if record["failures"] or any(t is None for t in record["trees"]):
            continue
        answers.append(
            AnswerData(
                answer_id=record["answer_id"],
                trees=[tree_from_dict(t) for t in record["trees"]],
                statements=[s["statement"] for s in record["sentences"]],
                labels=[bool(s["label"]) for s in record["sentences"]],
                entropies=[
                    entropies.get((record["answer_id"], int(s["index"])))
                    for s in record["sentences"]
                ],
            )
        )
    return answers


def strip_corrections(tree: RawBeliefTree) -> RawBeliefTree:
    """The same tree without correction children (and anything below them)."""
    keep = {}
    for node_id, node in tree.nodes.items():
        if node.strategy == "correction":
            continue
        keep[node_id] = replace(
            node,
            children=[c for c in node.children if tree.nodes[c].strategy != "correction"],
            calls=list(node.calls),
        )
    return RawBeliefTree(nodes=keep, root_id=tree.root_id, truncated=tree.truncated)


def _logit(p: float) -> float:
    p = min(max(p, EPS), 1 - EPS)
    return math.log(p / (1 - p))


def graph_posteriors(
    answer: AnswerData,
    calibration: Calibration,
    labeler: RuleLabeler,
    *,
    trees: Sequence[RawBeliefTree] | None = None,
    root_factors: Mapping[int, Sequence[tuple[float, float]]] | None = None,
) -> list[float]:
    """Root marginals of the answer graph, with optional extra (F, T) weights on given roots."""
    links = label_cross_links(answer.statements, labeler)
    answer_graph = build_answer_graph(list(trees or answer.trees), links, calibration)
    extra: list[Factor] = []
    for k, weights in (root_factors or {}).items():
        for w_false, w_true in weights:
            extra.append(unary_factor(answer_graph.root_names[k], w_false, w_true))
    for factor in extra:
        answer_graph.graph.add_factor(factor)
    result = run_loopy_bp(
        answer_graph.graph,
        max_iterations=MAX_ITERATIONS,
        convergence_tol=CONVERGENCE_TOL,
        damping=DAMPING,
    )
    return [result.marginals[r] for r in answer_graph.root_names]


def answer_folds(answer_ids: Sequence[str], k: int, seed: int) -> dict[str, int]:
    ids = sorted(set(answer_ids))
    random.Random(seed).shuffle(ids)
    return {a: i % k for i, a in enumerate(ids)}


@dataclass
class AblationResult:
    groups: list[str]
    labels: list[bool]
    scores: dict[str, list[float]]


def run_ablation(
    answers: Sequence[AnswerData],
    calibration: Calibration,
    nli: DirectionalNLI,
    *,
    link_rule: str = "no_contradiction",
    num_folds: int = 5,
    seed: int = 42,
) -> AblationResult:
    labeler = RuleLabeler(nli, link_rule)
    fold_of = answer_folds([a.answer_id for a in answers], num_folds, seed)

    # Matched subset, in a fixed order: (answer position, sentence index).
    matched = [
        (i, k) for i, a in enumerate(answers) for k, h in enumerate(a.entropies) if h is not None
    ]
    if not matched:
        raise ValueError("no sentence has sampled answers")

    def conf(i: int, k: int) -> float:
        return answers[i].confidences[k]

    def ent(i: int, k: int) -> float:
        value = answers[i].entropies[k]
        assert value is not None
        return value

    base_graph = {i: graph_posteriors(a, calibration, labeler) for i, a in enumerate(answers)}
    scores: dict[str, list[float]] = {s: [0.0] * len(matched) for s in SCORERS}
    position = {key: n for n, key in enumerate(matched)}

    for n, (i, k) in enumerate(matched):
        scores["ptrue"][n] = root_only_posterior(conf(i, k), calibration)
        scores["graph"][n] = base_graph[i][k]

    for fold in range(num_folds):
        train = [(i, k) for i, k in matched if fold_of[answers[i].answer_id] != fold]
        test_answers = sorted({i for i, _ in matched if fold_of[answers[i].answer_id] == fold})
        if not test_answers:
            continue
        train_labels = [answers[i].labels[k] for i, k in train]
        if len(set(train_labels)) < 2:
            raise ValueError(f"fold {fold}: training data has only one class")
        emission = fit_entropy_emission([ent(i, k) for i, k in train], train_labels)
        fused = LogisticRegression().fit(
            [[_logit(conf(i, k)), ent(i, k)] for i, k in train], train_labels
        )
        base_rate = sum(train_labels) / len(train_labels)

        for i in test_answers:
            answer = answers[i]
            keys = [(i, k) for k in range(len(answer.statements)) if (i, k) in position]
            se_weights: dict[int, list[tuple[float, float]]] = {}
            fused_weights: dict[int, list[tuple[float, float]]] = {}
            for _, k in keys:
                h = ent(i, k)
                n = position[(i, k)]
                scores["se"][n] = emission.p_true_given_entropy(h)
                p_fused = float(fused.predict_proba([[_logit(conf(i, k)), h]])[0][1])
                scores["fused"][n] = p_fused
                factor = entropy_factor("x", h, emission)
                se_weights[k] = [(factor.table[(False,)], factor.table[(True,)])]
                # Replace the root's confidence evidence by the fused scorer's likelihood ratio.
                score = calibration.to_score(conf(i, k))
                fused_weights[k] = [
                    (
                        (1 - p_fused) / (1 - base_rate) / calibration.emission.prob(score, False),
                        p_fused / base_rate / calibration.emission.prob(score, True),
                    )
                ]
            with_se = graph_posteriors(answer, calibration, labeler, root_factors=se_weights)
            with_fused = graph_posteriors(answer, calibration, labeler, root_factors=fused_weights)
            stripped = [strip_corrections(t) for t in answer.trees]
            reuse = graph_posteriors(
                answer, calibration, labeler, trees=stripped, root_factors=se_weights
            )
            for _, k in keys:
                n = position[(i, k)]
                scores["graph_se"][n] = with_se[k]
                scores["graph_fused"][n] = with_fused[k]
                scores["graph_se_reuse"][n] = reuse[k]

    return AblationResult(
        groups=[answers[i].answer_id for i, _ in matched],
        labels=[answers[i].labels[k] for i, k in matched],
        scores=scores,
    )


def summarise(result: AblationResult, *, resamples: int = 2000, seed: int = 0) -> dict[str, Any]:
    labels = result.labels
    table: dict[str, Any] = {
        "sentences": len(labels),
        "false": labels.count(False),
        "answers": len(set(result.groups)),
        "metrics": {},
        "comparisons": [],
    }
    both = len(set(labels)) == 2
    for name, s in result.scores.items():
        table["metrics"][name] = (
            {"ap": auc_pr_false(labels, s), "auroc": auroc(labels, s)} if both else None
        )
    if not both:
        return table
    for base in ("ptrue", "graph"):
        for cand in SCORERS:
            if cand == base:
                continue
            for metric_name, metric in (("ap", auc_pr_false), ("auroc", auroc)):
                r = paired_cluster_bootstrap(
                    result.groups,
                    labels,
                    result.scores[base],
                    result.scores[cand],
                    metric,
                    n_resamples=resamples,
                    seed=seed,
                )
                table["comparisons"].append(
                    {
                        "baseline": base,
                        "candidate": cand,
                        "metric": metric_name,
                        "diff": r.diff,
                        "ci_low": r.ci_low,
                        "ci_high": r.ci_high,
                        "n_skipped": r.n_skipped,
                    }
                )
    return table


def load_entropies(path: Path) -> dict[tuple[str, int], float]:
    """Entropies from scripts/se_coverage.py output (run with --nli)."""
    data = json.loads(path.read_text(encoding="utf-8"))
    return {
        (row["answer_id"], int(row["index"])): float(row["entropy"])
        for row in data["sentences"]
        if row.get("entropy") is not None
    }


def main() -> None:
    from src.artifacts.shards import read_meta, read_records

    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--name", default="meta-llama-3-8b-instruct-standalone")
    parser.add_argument("--entropies", type=Path, required=True)
    parser.add_argument("--folds", type=int, default=5)
    args = parser.parse_args()

    meta = read_meta(args.run)
    records = list(read_records(args.run))
    calibration = next(
        c
        for c in load_calibrations(
            args.calibration / f"emission_model_felm_science_{args.name}.json"
        )
        if c.name == "curve"
    )
    answers = load_answers(records, load_entropies(args.entropies))
    result = run_ablation(
        answers, calibration, ReplayNLI(nli_from_records(records)), num_folds=args.folds
    )
    table = summarise(result)
    table["split"] = meta.get("split")
    table["note"] = "grouped CV by answer within this split; fits use human labels"
    for name, m in table["metrics"].items():
        if m:
            print(f"{name:<16} AP {m['ap']:.3f}  AUROC {m['auroc']:.3f}")
    out = Path(f"results/fusion_ablation_{args.run.name}.json")
    out.write_text(json.dumps(table, indent=2), encoding="utf-8")
    print(f"{table['sentences']} matched sentences ({table['false']} false). Wrote {out}")


if __name__ == "__main__":
    main()
