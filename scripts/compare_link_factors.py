"""The Phase 12 comparison (doc section 12.4): which kind of link between sentences helps?

Variants, all on the same sentences and the same trees and calibration (smooth curve):
    trees                       no links (BTProp)
    hard_all                    current conditional tables, every NLI label (rule "any")
    hard_no_contradiction       current tables, contradictions dropped (D35)
    oi_hard                     order-invariant compatibility factors, argmax relation, lambda=3
    oi_soft                     compatibility factors mixed by the NLI relation distribution, lambda=3
    oi_soft_fitted              as oi_soft with fitted strengths (cross-fitted over answers unless
                                --strengths gives strengths fitted on other data)
    oi_soft_fitted_unary_only   control: each link replaced by its two one-sided effects, no coupling
    independent_fusion          control: logistic regression on the tree posterior plus link-derived
                                features, grouped CV -- an equally informed scorer with no graph
    answer_pooling              control: logistic regression on the tree posterior plus the mean and
                                minimum posterior of the OTHER sentences of the answer, grouped CV.
                                Phase 11 found shuffled links as good as real ones (D44), so a
                                graph must beat plain answer-level pooling to claim anything.

If a flat classifier with the same inputs matches the graph, the graph adds nothing.

Usage:
    python scripts/compare_link_factors.py --source shards --run results/shards/<run>
    python scripts/compare_link_factors.py --source fit --backend hf --standalone --offline
"""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from sklearn.linear_model import LogisticRegression

from scripts.fit_link_strengths import (
    MAX_SENTENCES,
    AnswerData,
    choose_l2,
    fit_strengths,
    folds,
    load_curve,
    load_fit_half_answers,
    load_shard_answers,
    to_fit_answer,
)
from src.eval.bootstrap import paired_cluster_bootstrap
from src.eval.metrics import all_metrics, auc_pr_false, auroc
from src.inference.exact import exact_marginals
from src.inference.hmt import posterior_root_true
from src.inference.link_factors import LinkStrengths, Relation
from src.inference.loopy import Factor, FactorGraph, run_loopy_bp, unary_factor
from src.pipeline import (
    CONVERGENCE_TOL,
    DAMPING,
    MAX_ITERATIONS,
    AnswerGraph,
    Calibration,
    CrossLink,
    RuleLabeler,
    SoftLink,
    build_answer_graph,
    build_hidden_markov_tree,
    label_cross_links,
    soft_graph,
)
from src.tree.relationships import Relationship

HAND = LinkStrengths(entail=3.0, equivalence=3.0, contradiction=3.0)
VARIANTS = (
    "trees",
    "hard_all",
    "hard_no_contradiction",
    "oi_hard",
    "oi_soft",
    "oi_soft_fitted",
    "oi_soft_fitted_unary_only",
    "independent_fusion",
    "answer_pooling",
)
_CV_VARIANTS = ("independent_fusion", "answer_pooling")
_HARD_TO_RELATION = {
    # CrossLink(child=j, parent=i) with j > i; the label is for premise=child, hypothesis=parent.
    Relationship.ENTAILMENT: Relation.J_ENTAILS_I,
    Relationship.REVERSE_ENTAILMENT: Relation.I_ENTAILS_J,
    Relationship.EQUIVALENCE: Relation.EQUIVALENCE,
    Relationship.CONTRADICTION: Relation.CONTRADICTION,
}


def hard_to_soft(links: Sequence[CrossLink]) -> list[SoftLink]:
    return [SoftLink(x.parent, x.child, {_HARD_TO_RELATION[x.relationship]: 1.0}) for x in links]


def unary_only(graph: AnswerGraph) -> AnswerGraph:
    """Replaces every two-variable link factor between roots by its one-sided effects: the
    factor summed over the other endpoint (uniform), applied as a unary factor on each end."""
    roots = set(graph.root_names)
    out = FactorGraph(list(graph.graph.variables), [])
    for factor in graph.graph.factors:
        if len(factor.variables) == 2 and set(factor.variables) <= roots:
            i, j = factor.variables
            t = factor.table
            out.add_factor(
                unary_factor(
                    i, t[(False, False)] + t[(False, True)], t[(True, False)] + t[(True, True)]
                )
            )
            out.add_factor(
                unary_factor(
                    j, t[(False, False)] + t[(True, False)], t[(False, True)] + t[(True, True)]
                )
            )
        else:
            out.add_factor(Factor(factor.variables, dict(factor.table)))
    return AnswerGraph(out, list(graph.root_names))


def root_marginals(graph: AnswerGraph) -> list[float]:
    if len(graph.graph.variables) <= MAX_SENTENCES:
        m = exact_marginals(graph.graph, max_variables=MAX_SENTENCES)
    else:
        m = run_loopy_bp(
            graph.graph,
            max_iterations=MAX_ITERATIONS,
            convergence_tol=CONVERGENCE_TOL,
            damping=DAMPING,
        ).marginals
    return [m[r] for r in graph.root_names]


def link_features(n: int, links: Sequence[SoftLink]) -> list[list[float]]:
    """Per sentence: incoming entailment, outgoing entailment, equivalence and contradiction
    mass summed over its links, and the number of sentences in the answer."""
    feats = [[0.0, 0.0, 0.0, 0.0, float(n)] for _ in range(n)]
    for link in links:
        q = link.q
        feats[link.j][0] += q.get(Relation.I_ENTAILS_J, 0.0)
        feats[link.i][1] += q.get(Relation.I_ENTAILS_J, 0.0)
        feats[link.i][0] += q.get(Relation.J_ENTAILS_I, 0.0)
        feats[link.j][1] += q.get(Relation.J_ENTAILS_I, 0.0)
        for k in (link.i, link.j):
            feats[k][2] += q.get(Relation.EQUIVALENCE, 0.0)
            feats[k][3] += q.get(Relation.CONTRADICTION, 0.0)
    return feats


def _logit(p: float) -> float:
    p = min(max(p, 1e-6), 1 - 1e-6)
    return math.log(p / (1 - p))


def pooling_features(tree_post: Sequence[float]) -> list[list[float]]:
    """Per sentence: its own logit, and the mean and minimum logit of the other sentences of the
    answer (0 when it is alone), plus the answer length."""
    logits = [_logit(p) for p in tree_post]
    rows = []
    for k, own in enumerate(logits):
        others = logits[:k] + logits[k + 1 :]
        mean = sum(others) / len(others) if others else 0.0
        low = min(others) if others else 0.0
        rows.append([own, mean, low, float(len(logits))])
    return rows


def cross_fitted_logistic(
    features: Sequence[Sequence[float]],
    labels: Sequence[bool],
    groups: Sequence[str],
    split: Sequence[Sequence[int]],
    ids: Sequence[str],
) -> list[float]:
    """P(true) per sentence from a logistic regression fitted on the other folds' answers."""
    out = [0.0] * len(labels)
    for members in split:
        member_ids = {ids[i] for i in members}
        train = [k for k, g in enumerate(groups) if g not in member_ids]
        test = [k for k, g in enumerate(groups) if g in member_ids]
        if not test:
            continue
        y = [labels[k] for k in train]
        if len(set(y)) < 2:
            for k in test:
                out[k] = sum(y) / len(y)
            continue
        model = LogisticRegression(C=1.0, max_iter=1000).fit([features[k] for k in train], y)
        for k, p in zip(test, model.predict_proba([features[k] for k in test])[:, 1], strict=True):
            out[k] = float(p)
    return out


def compare(
    answers: Sequence[AnswerData],
    calibration: Calibration,
    *,
    strengths: LinkStrengths | None = None,
    num_folds: int = 5,
    seed: int = 42,
    resamples: int = 2000,
) -> dict[str, Any]:
    answers = list(answers)
    ids = [a.answer_id for a in answers]
    split = folds(ids, min(num_folds, len(answers)), seed)
    fold_of = {i: f for f, members in enumerate(split) for i in members}
    fit_answers = [to_fit_answer(a, calibration) for a in answers]

    if strengths is None:
        per_fold = {}
        for f, members in enumerate(split):
            train = [fit_answers[i] for i in range(len(answers)) if i not in set(members)]
            l2, _ = choose_l2(train, k=min(num_folds, len(train)), seed=seed)
            per_fold[f] = fit_strengths(train, l2)
        fitted_for: Callable[[int], LinkStrengths] = lambda i: per_fold[fold_of[i]]  # noqa: E731
    else:
        fixed = strengths
        fitted_for = lambda i: fixed  # noqa: E731

    scores: dict[str, list[float]] = {v: [] for v in VARIANTS if v not in _CV_VARIANTS}
    labels: list[bool] = []
    groups: list[str] = []
    features: list[list[float]] = []
    pooled: list[list[float]] = []
    for idx, (answer, fit_answer) in enumerate(zip(answers, fit_answers, strict=True)):
        trees, statements = answer.trees, answer.statements
        tree_post = [posterior_root_true(build_hidden_markov_tree(t, calibration)) for t in trees]
        scores["trees"] += tree_post
        for variant, rule in (("hard_all", "any"), ("hard_no_contradiction", "no_contradiction")):
            links = label_cross_links(statements, RuleLabeler(answer.nli, rule))
            g = build_answer_graph(trees, links, calibration)
            result = run_loopy_bp(
                g.graph,
                max_iterations=MAX_ITERATIONS,
                convergence_tol=CONVERGENCE_TOL,
                damping=DAMPING,
            )
            scores[variant] += [result.marginals[r] for r in g.root_names]
        hard = hard_to_soft(label_cross_links(statements, RuleLabeler(answer.nli, "any")))
        soft = fit_answer.links
        scores["oi_hard"] += root_marginals(
            soft_graph(trees, hard, calibration, HAND, root_only=True)
        )
        scores["oi_soft"] += root_marginals(
            soft_graph(trees, soft, calibration, HAND, root_only=True)
        )
        fitted_graph = soft_graph(trees, soft, calibration, fitted_for(idx), root_only=True)
        scores["oi_soft_fitted"] += root_marginals(fitted_graph)
        scores["oi_soft_fitted_unary_only"] += root_marginals(unary_only(fitted_graph))
        for p, f in zip(tree_post, link_features(len(statements), soft), strict=True):
            features.append([_logit(p), *f])
        pooled += pooling_features(tree_post)
        labels += answer.labels
        groups += [answer.answer_id] * len(statements)

    scores["independent_fusion"] = cross_fitted_logistic(features, labels, groups, split, ids)
    scores["answer_pooling"] = cross_fitted_logistic(pooled, labels, groups, split, ids)

    group_index = {g: n for n, g in enumerate(dict.fromkeys(groups))}
    int_groups = [group_index[g] for g in groups]
    report: dict[str, Any] = {
        "sentences": len(labels),
        "false": labels.count(False),
        "answers": len(answers),
        "strengths": "cross-fitted" if strengths is None else vars(strengths),
        "metrics": {v: all_metrics(labels, s, int_groups) for v, s in scores.items()},
        "vs_trees": {},
    }
    for v in VARIANTS[1:]:
        report["vs_trees"][v] = {}
        for name, metric in (("ap", auc_pr_false), ("auroc", auroc)):
            r = paired_cluster_bootstrap(
                groups, labels, scores["trees"], scores[v], metric, n_resamples=resamples
            )
            report["vs_trees"][v][name] = {"diff": r.diff, "ci": [r.ci_low, r.ci_high]}
    report["scores"] = scores
    return report


def main() -> None:
    from scripts.backends import add_backend_args
    from scripts.fit_emission_model import add_standalone_arg

    parser = argparse.ArgumentParser()
    add_backend_args(parser)
    add_standalone_arg(parser)
    parser.add_argument("--source", choices=("fit", "shards"), default="shards")
    parser.add_argument("--run", type=Path, default=None)
    parser.add_argument("--calibration", type=Path, default=Path("results/frozen/pilot-2026-12"))
    parser.add_argument("--name", default="meta-llama-3-8b-instruct-standalone")
    parser.add_argument("--strengths", type=Path, default=None, help="fit_link_strengths output")
    args = parser.parse_args()

    if args.source == "shards":
        if args.run is None:
            parser.error("--source shards needs --run")
        answers = load_shard_answers(args.run)
        tag = args.run.name
    else:
        answers = load_fit_half_answers(args)
        tag = f"fit-{args.name}"
    strengths = None
    if args.strengths:
        s = json.loads(args.strengths.read_text(encoding="utf-8"))["strengths"]
        strengths = LinkStrengths(s["entail"], s["equivalence"], s["contradiction"])
    report = compare(answers, load_curve(args.calibration, args.name), strengths=strengths)

    print(f"{report['sentences']} sentences, {report['false']} false, {report['answers']} answers")
    print(f"{'variant':<28} {'AP':>6} {'AUROC':>6}   AP vs trees [95%]")
    for v in VARIANTS:
        m = report["metrics"][v]
        line = f"{v:<28} {m['auc_pr_false']:6.3f} {m['auroc']:6.3f}"
        if v in report["vs_trees"]:
            d = report["vs_trees"][v]["ap"]
            line += f"   {d['diff']:+.3f} [{d['ci'][0]:+.3f}, {d['ci'][1]:+.3f}]"
        print(line)
    out = Path(f"results/link_factor_comparison_{tag}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
