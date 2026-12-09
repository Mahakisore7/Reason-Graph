"""Phase 11 diagnostics: which controls explain the answer-graph gain? Runs on shards only (no LLM,
no NLI model -- cross links come from the saved NLI probabilities).

Variants, per link rule (`any`, `no_contradiction`), both calibrations:
    none         trees only (BTProp)
    real         the links NLI found
    shuffled     same links rewired at random within each answer (50 seeds): is it THESE links?
    unary_only   each link replaced by its one-sided effects: bias, or propagation?
    reversed     endpoints swapped on every link: order dependence of the conditional tables
    forest       fewest links dropped to remove every cycle: what do cycles contribute?
    exact        root-collapsed exact inference: loopy BP's error in the real pipeline
Stress tests (curve calibration, `--stress-rule` links): duplicate injection (k copies of a
sentence linked by equivalence; posterior drift of the original) and link-label noise.

Usage:
    python scripts/graph_controls.py --run results/shards/<run> \\
        --calibration results/frozen/pilot-2026-12
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from scripts.replay_from_shards import load_calibrations
from src.artifacts.records import nli_from_records, tree_from_dict
from src.artifacts.shards import read_meta, read_records
from src.eval.bootstrap import paired_cluster_bootstrap
from src.eval.metrics import all_metrics, auc_pr_false, auroc
from src.inference.controls import (
    Link,
    duplicate_links,
    noisy_links,
    reverse_links,
    rewire_links,
    spanning_forest,
    unary_only,
)
from src.inference.exact import DEFAULT_MAX_VARIABLES, exact_marginals, root_only_graph
from src.inference.hmt import HiddenMarkovTree, posterior_root_true
from src.inference.loopy import Factor, pairwise_factor, run_loopy_bp
from src.pipeline import (
    CONVERGENCE_TOL,
    DAMPING,
    MAX_ITERATIONS,
    Calibration,
    RuleLabeler,
    build_answer_graph,
    build_hidden_markov_tree,
    label_cross_links,
    soften,
)
from src.tree.builder import RawBeliefTree
from src.tree.nli_cache import ReplayNLI
from src.tree.relationships import DEFAULT_TRANSITION_PARAMS, Relationship

RULES = ("any", "no_contradiction")
DUPLICATE_KS = (1, 2, 4)
NOISE_PS = (0.1, 0.2, 0.4)


@dataclass
class Answer:
    answer_id: str
    trees: list[RawBeliefTree]
    statements: list[str]
    labels: list[bool]
    links: dict[str, list[Link]]  # per rule


def to_link(child: int, parent: int, relationship: Relationship) -> Link:
    return Link(child, parent, relationship.value)


def link_factor(names: Sequence[str], link: Link) -> Factor:
    """The same softened conditional table build_answer_graph uses for a cross link."""
    p_tt, p_tf = DEFAULT_TRANSITION_PARAMS[Relationship(link.relationship)]
    return pairwise_factor(names[link.parent], names[link.child], soften(p_tt), soften(p_tf))


def load_answers(run_dir: Path, keep: set[str] | None = None) -> list[Answer]:
    """Usable answers of a run; with `keep`, only those IDs (protocol exclusions)."""
    records = [
        r
        for r in read_records(run_dir)
        if not r["failures"] and None not in r["trees"] and (keep is None or r["answer_id"] in keep)
    ]
    nli = ReplayNLI(nli_from_records(records))
    answers = []
    for record in records:
        statements = [s["statement"] for s in record["sentences"]]
        links = {
            rule: [
                to_link(x.child, x.parent, x.relationship)
                for x in label_cross_links(statements, RuleLabeler(nli, rule))
            ]
            for rule in RULES
        }
        answers.append(
            Answer(
                answer_id=record["answer_id"],
                trees=[tree_from_dict(t) for t in record["trees"]],
                statements=statements,
                labels=[bool(s["label"]) for s in record["sentences"]],
                links=links,
            )
        )
    return answers


def graph_posteriors(
    trees: Sequence[RawBeliefTree],
    links: Sequence[Link],
    calibration: Calibration,
    *,
    coupled: bool = True,
) -> tuple[list[float], bool, bool]:
    """(root marginals, converged, has_cycle). coupled=False adds each link's unary effects
    instead of the joint factor."""
    graph = build_answer_graph(list(trees), [], calibration)
    names = graph.root_names
    for link in links:
        factor = link_factor(names, link)
        if coupled:
            graph.graph.add_factor(factor)
        else:
            for effect in unary_only(factor):
                graph.graph.add_factor(effect)
    has_cycle = graph.graph.has_cycle()
    result = run_loopy_bp(
        graph.graph,
        max_iterations=MAX_ITERATIONS,
        convergence_tol=CONVERGENCE_TOL,
        damping=DAMPING,
    )
    return [result.marginals[n] for n in names], result.converged, has_cycle


def exact_posteriors(hmts: Sequence[HiddenMarkovTree], links: Sequence[Link]) -> list[float]:
    names = [f"s{k}" for k in range(len(hmts))]
    graph = root_only_graph(hmts, names)
    for link in links:
        graph.add_factor(link_factor(names, link))
    marginals = exact_marginals(graph)
    return [marginals[n] for n in names]


def summarise(
    labels: list[bool],
    groups: list[str],
    scores: list[float],
    baseline: list[float],
    resamples: int,
) -> dict[str, Any]:
    out: dict[str, Any] = {
        "metrics": all_metrics(labels, scores, groups),
        "mean_abs_shift_vs_none": statistics.fmean(
            abs(a - b) for a, b in zip(scores, baseline, strict=True)
        ),
    }
    for name, metric in (("ap", auc_pr_false), ("auroc", auroc)):
        r = paired_cluster_bootstrap(
            groups, labels, baseline, scores, metric, n_resamples=resamples
        )
        out[f"{name}_vs_none"] = {"diff": r.diff, "ci_low": r.ci_low, "ci_high": r.ci_high}
    return out


def _flatten(per_answer: Sequence[Sequence[float]]) -> list[float]:
    return [x for scores in per_answer for x in scores]


def scores_with(
    answers: Sequence[Answer],
    calibration: Calibration,
    transform: Callable[[Answer], list[Link]],
    *,
    coupled: bool = True,
) -> list[float]:
    return _flatten(
        [graph_posteriors(a.trees, transform(a), calibration, coupled=coupled)[0] for a in answers]
    )


def rule_controls(
    answers: Sequence[Answer],
    hmts: Sequence[Sequence[HiddenMarkovTree]],
    c: Calibration,
    rule: str,
    labels: list[bool],
    groups: list[str],
    none: list[float],
    seeds: int,
    resamples: int,
    progress: Callable[[str], None],
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Every control for one link rule: (variants, exact-vs-loopy report, shuffled report)."""
    variants: dict[str, Any] = {}

    real_runs = [graph_posteriors(a.trees, a.links[rule], c) for a in answers]
    real = _flatten([r[0] for r in real_runs])
    variants[f"real[{rule}]"] = summarise(labels, groups, real, none, resamples)
    variants[f"real[{rule}]"]["converged"] = sum(r[1] for r in real_runs)
    variants[f"real[{rule}]"]["answers_with_cycles"] = sum(r[2] for r in real_runs)
    variants[f"unary_only[{rule}]"] = summarise(
        labels,
        groups,
        scores_with(answers, c, lambda a: a.links[rule], coupled=False),
        none,
        resamples,
    )
    variants[f"reversed[{rule}]"] = summarise(
        labels,
        groups,
        scores_with(answers, c, lambda a: reverse_links(a.links[rule])),
        none,
        resamples,
    )
    variants[f"forest[{rule}]"] = summarise(
        labels,
        groups,
        scores_with(answers, c, lambda a: spanning_forest(a.links[rule], len(a.trees))),
        none,
        resamples,
    )

    exact_scores: list[list[float]] = []
    per_cyclic: list[dict[str, Any]] = []
    too_large = 0
    for a, hs, (loopy, _, cyclic) in zip(answers, hmts, real_runs, strict=True):
        if len(hs) > DEFAULT_MAX_VARIABLES:
            too_large += 1  # kept at the loopy value and counted, never dropped
            exact_scores.append(loopy)
            continue
        ex = exact_posteriors(hs, a.links[rule])
        exact_scores.append(ex)
        if cyclic:
            errors = [abs(x - y) for x, y in zip(loopy, ex, strict=True)]
            rank_loopy = sorted(range(len(loopy)), key=lambda k: loopy[k])
            rank_exact = sorted(range(len(ex)), key=lambda k: ex[k])
            per_cyclic.append(
                {
                    "answer_id": a.answer_id,
                    "sentences": len(loopy),
                    "max_abs_error": max(errors),
                    "mean_abs_error": statistics.fmean(errors),
                    "rank_changed": rank_loopy != rank_exact,
                }
            )
    variants[f"exact[{rule}]"] = summarise(labels, groups, _flatten(exact_scores), none, resamples)
    exact_report = {
        "cyclic_answers": per_cyclic,
        "max_abs_error": max((x["max_abs_error"] for x in per_cyclic), default=0.0),
        "answers_with_rank_change": sum(x["rank_changed"] for x in per_cyclic),
        "answers_too_large_for_exact": too_large,
    }

    progress(f"  {rule}: shuffled x{seeds}")
    seed_metrics = []
    for seed in range(seeds):
        rng = random.Random(seed)
        shuffled = scores_with(
            answers, c, lambda a, rng=rng: rewire_links(a.links[rule], len(a.trees), rng)
        )
        seed_metrics.append(all_metrics(labels, shuffled, groups))
    real_ap = variants[f"real[{rule}]"]["metrics"]["auc_pr_false"]
    shuffled_report: dict[str, Any] = {
        key: {
            "mean": statistics.fmean(m[key] for m in seed_metrics),
            "sd": statistics.pstdev(m[key] for m in seed_metrics),
            "min": min(m[key] for m in seed_metrics),
            "max": max(m[key] for m in seed_metrics),
        }
        for key in ("auroc", "auc_pr_false", "f1_false")
    }
    shuffled_report["share_of_seeds_with_ap_at_least_real"] = sum(
        m["auc_pr_false"] >= real_ap for m in seed_metrics
    ) / max(seeds, 1)
    return variants, exact_report, shuffled_report


def run_controls(
    run_dir: Path,
    calibration_path: Path,
    *,
    seeds: int = 50,
    noise_seeds: int = 20,
    resamples: int = 2000,
    stress_rule: str = "no_contradiction",
    keep: set[str] | None = None,
    progress: Callable[[str], None] = lambda _: None,
) -> dict[str, Any]:
    answers = load_answers(run_dir, keep)
    calibrations = load_calibrations(calibration_path)
    labels = [y for a in answers for y in a.labels]
    groups = [a.answer_id for a in answers for _ in a.labels]
    report: dict[str, Any] = {
        "run": read_meta(run_dir)["run_id"],
        "num_answers": len(answers),
        "filtered_by_ids": keep is not None,
        "num_sentences": len(labels),
        "num_false": labels.count(False),
        "settings": {"seeds": seeds, "noise_seeds": noise_seeds, "resamples": resamples},
        "calibrations": {},
    }

    for c in calibrations:
        progress(f"calibration {c.name}")
        hmts = [[build_hidden_markov_tree(t, c) for t in a.trees] for a in answers]
        none = _flatten([[posterior_root_true(h) for h in hs] for hs in hmts])
        variants: dict[str, Any] = {"none": summarise(labels, groups, none, none, resamples)}
        exact_report: dict[str, Any] = {}
        shuffled_report: dict[str, Any] = {}

        for rule in RULES:
            v, exact_report[rule], shuffled_report[rule] = rule_controls(
                answers, hmts, c, rule, labels, groups, none, seeds, resamples, progress
            )
            variants.update(v)

        report["calibrations"][c.name] = {
            "variants": variants,
            "shuffled": shuffled_report,
            "exact_vs_loopy": exact_report,
        }

    curve = next(c for c in calibrations if c.name == "curve")
    report["stress"] = stress_tests(answers, curve, stress_rule, noise_seeds, labels, groups)
    return report


def stress_tests(
    answers: Sequence[Answer],
    calibration: Calibration,
    rule: str,
    noise_seeds: int,
    labels: list[bool],
    groups: list[str],
) -> dict[str, Any]:
    base = [graph_posteriors(a.trees, a.links[rule], calibration)[0] for a in answers]
    duplicates: dict[str, Any] = {}
    for k in DUPLICATE_KS:
        drifts: list[float] = []
        extremity: list[float] = []
        for a, scores in zip(answers, base, strict=True):
            n = len(a.trees)
            for target in range(n):
                trees = list(a.trees) + [a.trees[target]] * k
                links = list(a.links[rule]) + duplicate_links(target, n, k)
                posterior = graph_posteriors(trees, links, calibration)[0][target]
                drifts.append(posterior - scores[target])
                extremity.append(abs(posterior - 0.5) - abs(scores[target] - 0.5))
        duplicates[str(k)] = {
            "mean_abs_drift": statistics.fmean(abs(d) for d in drifts),
            "max_abs_drift": max(abs(d) for d in drifts),
            "mean_extremity_increase": statistics.fmean(extremity),
        }

    noise: dict[str, Any] = {}
    clean_ap = auc_pr_false(labels, _flatten(base))
    for p in NOISE_PS:
        aps = []
        for seed in range(noise_seeds):
            rng = random.Random(seed)
            scores = _flatten(
                [
                    graph_posteriors(a.trees, noisy_links(a.links[rule], p, rng), calibration)[0]
                    for a in answers
                ]
            )
            aps.append(auc_pr_false(labels, scores))
        noise[str(p)] = {"ap_mean": statistics.fmean(aps), "ap_sd": statistics.pstdev(aps)}
    return {"rule": rule, "clean_ap": clean_ap, "duplicates": duplicates, "link_noise": noise}


def print_table(report: dict[str, Any]) -> None:
    print(
        f"{report['run']}: {report['num_sentences']} sentences, {report['num_false']} false, "
        f"{report['num_answers']} answers"
    )
    for name, block in report["calibrations"].items():
        print(f"\n[{name}] {'variant':<28} {'AP':>6} {'AUROC':>6}   AP vs none (95% CI)")
        for variant, v in block["variants"].items():
            m, d = v["metrics"], v["ap_vs_none"]
            print(
                f"    {variant:<30} {m['auc_pr_false']:6.3f} {m['auroc']:6.3f}   "
                f"{d['diff']:+.3f} [{d['ci_low']:+.3f}, {d['ci_high']:+.3f}]"
            )
        for rule, s in block["shuffled"].items():
            ap = s["auc_pr_false"]
            print(
                f"    shuffled[{rule}] AP {ap['mean']:.3f} ± {ap['sd']:.3f}; "
                f"seeds with AP >= real: {s['share_of_seeds_with_ap_at_least_real']:.0%}"
            )
        for rule, e in block["exact_vs_loopy"].items():
            print(
                f"    exact vs loopy [{rule}]: {len(e['cyclic_answers'])} cyclic answers, "
                f"max |error| {e['max_abs_error']:.2e}, rank changes {e['answers_with_rank_change']}"
            )
    s = report["stress"]
    print(f"\nstress ({s['rule']}, curve): clean AP {s['clean_ap']:.3f}")
    for k, d in s["duplicates"].items():
        print(
            f"    duplicates k={k}: mean |drift| {d['mean_abs_drift']:.3f}, max {d['max_abs_drift']:.3f}"
        )
    for p, d in s["link_noise"].items():
        print(f"    link noise p={p}: AP {d['ap_mean']:.3f} ± {d['ap_sd']:.3f}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--calibration", type=Path, required=True, help="folder with the fit")
    parser.add_argument("--name", default="meta-llama-3-8b-instruct-standalone")
    parser.add_argument("--seeds", type=int, default=50)
    parser.add_argument("--noise-seeds", type=int, default=20)
    parser.add_argument("--resamples", type=int, default=2000)
    parser.add_argument("--stress-rule", choices=RULES, default="no_contradiction")
    parser.add_argument(
        "--split-file",
        type=Path,
        default=None,
        help="protocol split file: keep only its fit and test answers (drops exclusions)",
    )
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    keep = None
    if args.split_file:
        split = json.loads(args.split_file.read_text(encoding="utf-8"))
        keep = set(split["fit_answer_ids"]) | set(split["test_answer_ids"])

    calibration = args.calibration / f"emission_model_felm_science_{args.name}.json"
    report = run_controls(
        args.run,
        calibration,
        seeds=args.seeds,
        noise_seeds=args.noise_seeds,
        resamples=args.resamples,
        stress_rule=args.stress_rule,
        keep=keep,
        progress=print,
    )
    print_table(report)
    out = args.out or Path("results") / f"graph_controls_{args.run.name}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
