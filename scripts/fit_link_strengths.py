"""Fits the three link strengths (lambda_ent, lambda_eq, lambda_con) of the compatibility factors
(Phase 12, D48-D49) on DEVELOPMENT answers only.

Every FELM sentence has a human label, so on development answers every sentence root is
observed. The objective is the exact conditional log-likelihood of all root labels given all
observations, on root-collapsed answer graphs (each tree folded into one exact factor on its
root): log P(z_1..z_n | evidence) = log w(z) - log sum_z' w(z'), enumerated per answer. An L2
penalty pulls the strengths toward 0 (weak propagation); its weight is chosen by grouped 5-fold
cross-validation over answers. Intervals come from resampling answers.

Data sources:
    --source fit     fit half, one root per sentence with its Llama confidence (no trees exist
                     there), NLI from nli_cache/ (DeBERTa runs only for pairs not cached)
    --source shards  a shard run with full trees (scripts/generate_artifacts.py), NLI replayed

Usage:
    python scripts/fit_link_strengths.py --source fit --backend hf --standalone --offline
    python scripts/fit_link_strengths.py --source shards --run results/shards/<run> \\
        --calibration results/frozen/pilot-2026-12
"""

from __future__ import annotations

import argparse
import json
import math
import random
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import minimize

from src.inference.exact import collapse_tree_to_unary
from src.inference.link_factors import LinkStrengths, Relation
from src.pipeline import Calibration, SoftLink, build_hidden_markov_tree, soft_links
from src.tree.builder import RawBeliefTree, RawNode
from src.tree.nli_labeler import DirectionalNLI

MAX_SENTENCES = 18  # 2^18 assignments; larger answers are skipped and counted
L2_GRID = (0.0, 0.01, 0.1, 1.0, 10.0)
UPPER = 20.0  # exp(-20) is effectively a hard constraint
_PENALISED = {
    Relation.I_ENTAILS_J: ((1, 0),),
    Relation.J_ENTAILS_I: ((0, 1),),
    Relation.EQUIVALENCE: ((1, 0), (0, 1)),
    Relation.CONTRADICTION: ((1, 1),),
}
_STRENGTH_INDEX = {
    Relation.I_ENTAILS_J: 0,
    Relation.J_ENTAILS_I: 0,
    Relation.EQUIVALENCE: 1,
    Relation.CONTRADICTION: 2,
}


@dataclass
class AnswerData:
    """One development or test answer: its trees, the scored statements, human labels, and the
    NLI used for its links. `answer_id` groups sentences for CV and the bootstrap."""

    answer_id: str
    trees: list[RawBeliefTree]
    statements: list[str]
    labels: list[bool]
    nli: DirectionalNLI


@dataclass
class FitAnswer:
    """What the objective needs: per-sentence collapsed unaries, soft links, labels."""

    answer_id: str
    log_unary: np.ndarray  # shape (n, 2): log weight at False, True
    links: list[SoftLink]
    labels: list[bool]


def single_node_tree(statement: str, confidence: float) -> RawBeliefTree:
    return RawBeliefTree({"n0": RawNode("n0", statement, confidence, None, None, "root")}, "n0")


def to_fit_answer(answer: AnswerData, calibration: Calibration) -> FitAnswer:
    rows = []
    for tree in answer.trees:
        p_false, p_true = collapse_tree_to_unary(build_hidden_markov_tree(tree, calibration))
        rows.append([math.log(p_false), math.log(p_true)])
    return FitAnswer(
        answer.answer_id,
        np.array(rows, dtype=float),
        soft_links(answer.statements, answer.nli),
        list(answer.labels),
    )


def _assignments(n: int) -> np.ndarray:
    return ((np.arange(2**n)[:, None] >> np.arange(n)[None, :]) & 1).astype(np.int8)


def answer_log_likelihood(answer: FitAnswer, strengths: Sequence[float]) -> float:
    """log P(all root labels | all evidence) for one answer, by exact enumeration."""
    n = len(answer.labels)
    if n > MAX_SENTENCES:
        raise ValueError(f"{n} sentences is too many to enumerate")
    z = _assignments(n)
    log_w = answer.log_unary[np.arange(n)[None, :], z].sum(axis=1)
    for link in answer.links:
        a, b = z[:, link.i], z[:, link.j]
        psi = np.zeros(len(z))
        for relation, weight in link.q.items():
            if weight == 0.0:
                continue
            factor = np.ones(len(z))
            for pa, pb in _PENALISED.get(relation, ()):
                lam = strengths[_STRENGTH_INDEX[relation]]
                factor = np.where((a == pa) & (b == pb), math.exp(-lam), factor)
            psi += weight * factor
        log_w += np.log(psi)
    target = sum(1 << k for k, label in enumerate(answer.labels) if label)
    top = log_w.max()
    log_z = top + math.log(float(np.exp(log_w - top).sum()))
    return float(log_w[target] - log_z)


def penalised_nll(params: Sequence[float], answers: Sequence[FitAnswer], l2: float) -> float:
    nll = -sum(answer_log_likelihood(a, params) for a in answers)
    return nll + l2 * float(sum(p * p for p in params))


def fit_strengths(answers: Sequence[FitAnswer], l2: float, *, start: float = 0.5) -> LinkStrengths:
    result = minimize(
        penalised_nll,
        x0=np.full(3, start),
        args=(list(answers), l2),
        method="L-BFGS-B",
        bounds=[(0.0, UPPER)] * 3,
    )
    e, q, c = (float(v) for v in result.x)
    return LinkStrengths(entail=e, equivalence=q, contradiction=c)


def _as_list(s: LinkStrengths) -> list[float]:
    return [s.entail, s.equivalence, s.contradiction]


def folds(ids: Sequence[str], k: int, seed: int) -> list[list[int]]:
    unique = sorted(set(ids))
    random.Random(seed).shuffle(unique)
    fold_of = {a: i % k for i, a in enumerate(unique)}
    return [[i for i, a in enumerate(ids) if fold_of[a] == f] for f in range(k)]


def choose_l2(
    answers: Sequence[FitAnswer], *, grid: Sequence[float] = L2_GRID, k: int = 5, seed: int = 42
) -> tuple[float, dict[float, float]]:
    """The penalty with the lowest held-out NLL over grouped folds (ties: the larger penalty,
    i.e. the weaker propagation)."""
    split = folds([a.answer_id for a in answers], min(k, len(answers)), seed)
    scores = {}
    for l2 in grid:
        held_out = 0.0
        for fold in split:
            train = [a for i, a in enumerate(answers) if i not in set(fold)]
            fitted = _as_list(fit_strengths(train, l2))
            held_out -= sum(answer_log_likelihood(answers[i], fitted) for i in fold)
        scores[l2] = held_out
    best = min(grid, key=lambda g: (round(scores[g], 9), -g))
    return best, scores


def bootstrap_intervals(
    answers: Sequence[FitAnswer], l2: float, *, n: int = 200, seed: int = 0
) -> dict[str, list[float]]:
    rng = random.Random(seed)
    draws = []
    for _ in range(n):
        sample = [answers[rng.randrange(len(answers))] for _ in answers]
        draws.append(_as_list(fit_strengths(sample, l2)))
    intervals = {}
    for k, name in enumerate(("entail", "equivalence", "contradiction")):
        values = sorted(d[k] for d in draws)
        intervals[name] = [values[int(0.025 * (n - 1))], values[int(0.975 * (n - 1))]]
    return intervals


# ---- data loading -----------------------------------------------------------------------------


def load_shard_answers(run_dir: Path) -> list[AnswerData]:
    from src.artifacts.records import nli_from_records, tree_from_dict
    from src.artifacts.shards import read_records
    from src.tree.nli_cache import ReplayNLI

    records = [r for r in read_records(run_dir) if not r["failures"] and None not in r["trees"]]
    nli = ReplayNLI(nli_from_records(records))
    return [
        AnswerData(
            r["answer_id"],
            [tree_from_dict(t) for t in r["trees"]],
            [s["statement"] for s in r["sentences"]],
            [bool(s["label"]) for s in r["sentences"]],
            nli,
        )
        for r in records
    ]


def load_fit_half_answers(args: argparse.Namespace) -> list[AnswerData]:
    from scripts.backends import make_backend
    from scripts.fit_emission_model import load_felm_science_answers, load_standalone
    from scripts.freeze_artifacts import answer_id, split_ids
    from src.tree.nli_cache import CachedNLI
    from src.tree.nli_labeler import CrossEncoderDirectionalNLI

    backend = make_backend(args)
    llm = backend.cached("emission-fit")
    rewrites = load_standalone(args, backend.run_name) or {}
    nli = CachedNLI(CrossEncoderDirectionalNLI(), Path("nli_cache"))
    answers = load_felm_science_answers()
    fit_ids = set(split_ids(answers)[0])
    out = []
    for answer in answers:
        if answer_id(answer) not in fit_ids:
            continue
        statements = [rewrites.get(s, s) for s, _ in answer.segments]
        trees = [single_node_tree(s, llm.true_false_confidence(s)) for s in statements]
        labels = [label for _, label in answer.segments]
        out.append(AnswerData(answer_id(answer), trees, statements, labels, nli))
    return out


def load_curve(calibration_folder: Path, name: str) -> Calibration:
    from scripts.replay_from_shards import load_calibrations

    path = calibration_folder / f"emission_model_felm_science_{name}.json"
    return next(c for c in load_calibrations(path) if c.name == "curve")


def run(answers: list[AnswerData], calibration: Calibration, *, bootstrap: int) -> dict[str, Any]:
    usable = [a for a in answers if len(a.statements) <= MAX_SENTENCES]
    fit_answers = [to_fit_answer(a, calibration) for a in usable]
    l2, cv = choose_l2(fit_answers)
    strengths = fit_strengths(fit_answers, l2)
    result: dict[str, Any] = {
        "answers": len(fit_answers),
        "skipped_too_large": len(answers) - len(usable),
        "sentences": sum(len(a.labels) for a in fit_answers),
        "l2": l2,
        "cv_heldout_nll": {str(k): v for k, v in cv.items()},
        "strengths": {
            "entail": strengths.entail,
            "equivalence": strengths.equivalence,
            "contradiction": strengths.contradiction,
        },
        "train_log_likelihood": sum(
            answer_log_likelihood(a, _as_list(strengths)) for a in fit_answers
        ),
        "no_link_log_likelihood": sum(
            answer_log_likelihood(a, [0.0, 0.0, 0.0]) for a in fit_answers
        ),
    }
    if bootstrap:
        result["intervals_95"] = bootstrap_intervals(fit_answers, l2, n=bootstrap)
    return result


def main() -> None:
    from scripts.backends import add_backend_args
    from scripts.fit_emission_model import add_standalone_arg

    parser = argparse.ArgumentParser()
    add_backend_args(parser)
    add_standalone_arg(parser)
    parser.add_argument("--source", choices=("fit", "shards"), default="fit")
    parser.add_argument("--run", type=Path, default=None)
    parser.add_argument("--calibration", type=Path, default=Path("results/frozen/pilot-2026-12"))
    parser.add_argument("--name", default="meta-llama-3-8b-instruct-standalone")
    parser.add_argument("--bootstrap", type=int, default=200)
    args = parser.parse_args()

    if args.source == "shards":
        if args.run is None:
            parser.error("--source shards needs --run")
        answers = load_shard_answers(args.run)
        tag = args.run.name
    else:
        answers = load_fit_half_answers(args)
        tag = f"fit-{args.name}"
    result = run(answers, load_curve(args.calibration, args.name), bootstrap=args.bootstrap)
    result["source"] = args.source
    print(json.dumps(result, indent=2))
    out = Path(f"results/link_strengths_{tag}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
