"""Like-for-like check of our BTProp inference on the BTProp authors' own material (D63).

The authors shared their preprocessed, labelled FELM-Science file by e-mail. Their public
repository holds the belief trees and confidences they generated for it with GPT-3.5. This script
scores those trees with our inference code and compares the result with the paper's Table 3. It
also scores our own depth-2 Llama trees with the authors' emission table, unfitted: on our own
sentences, and (D67, notebooks/kaggle_btprop_sentences.ipynb) on the authors' sentences.

Neither input is in this repository, and neither may be committed:
    git clone https://github.com/UCSB-NLP-Chang/BTProp <dir>
    data/btprop-authors/felm_science_preprocess.json   (from the authors, on request)

Usage:
    python scripts/check_authors_trees.py --repo <dir> [--run-authors-code]
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from src.artifacts.records import tree_from_dict
from src.artifacts.shards import read_records
from src.eval.bootstrap import paired_cluster_bootstrap
from src.eval.metrics import auc_pr_false, auroc
from src.inference.hmt import (
    EmissionModel,
    HiddenMarkovTree,
    LookupEmission,
    TreeNode,
    posterior_root_true,
)
from src.pipeline import CORRECTION_SCORE as CORRECTION
from src.pipeline import DispatchingTransition, WithCorrectionEmission
from src.tree.builder import RawBeliefTree, RawNode
from src.tree.relationships import Relationship

# Table 3 of the paper, FELM-Science, gpt-3.5-turbo-0125 and Llama-3-8B-Instruct (AUROC, AP).
PUBLISHED = {
    "gpt-3.5 prior confidence": (0.755, 0.372),
    "gpt-3.5 btprop": (0.791, 0.523),
    "llama-3-8b prior confidence": (0.761, 0.382),
    "llama-3-8b btprop": (0.778, 0.482),
}
# The repository labels an edge "<parent to child>-<child to parent>".
EDGES = {
    "entail-entail": Relationship.EQUIVALENCE,
    "entail-neutral": Relationship.REVERSE_ENTAILMENT,
    "neutral-entail": Relationship.ENTAILMENT,
}
STRATEGIES = {
    "decompose": "decomposition",
    "logical relation": "premise",
    "perturbation": "correction",
}
MAX_CORRECTIONS = 5
TOP_BUCKET = 4


def relationship(edge: str) -> Relationship | None:
    """None for an unrelated child, which is dropped."""
    if edge == "neutral-neutral":
        return None
    return Relationship.CONTRADICTION if "contradict" in edge else EDGES[edge]


def assemble_tree(
    root: str,
    expansions: Mapping[str, Mapping[str, Any]],
    confidence: Mapping[str, float],
    max_depth: int = 2,
) -> RawBeliefTree:
    """The authors' assembly rules: depth first from the root, each statement expanded once,
    at most five corrections, unrelated children dropped, corrections never expanded."""
    nodes = {"0": RawNode("0", root, confidence[root], None, None, "root", [])}
    depth = {"0": 0}
    first_with: dict[str, str] = {root: "0"}
    to_visit, visited = [root], set()
    while to_visit:
        statement = to_visit.pop()
        if statement not in expansions or statement in visited:
            continue
        visited.add(statement)
        parent = first_with[statement]
        for group in expansions[statement]["child_nodes"]:
            method = group["prem_gen_method"]
            limit = MAX_CORRECTIONS if method == "perturbation" else None
            children = zip(group["child_nodes"], group["mnli_relations"], strict=False)
            for child, edge in list(children)[:limit]:
                relation = relationship(edge)
                if relation is None or child.strip().lower() == statement.strip().lower():
                    continue
                node_id = str(len(nodes))
                score = 1.0 if method == "perturbation" else confidence[child]
                nodes[node_id] = RawNode(
                    node_id, child, score, parent, relation, STRATEGIES[method], []
                )
                nodes[parent].children.append(node_id)
                depth[node_id] = depth[parent] + 1
                first_with.setdefault(child, node_id)
                if depth[node_id] < max_depth and method != "perturbation":
                    to_visit.append(child)
    return RawBeliefTree(nodes=nodes, root_id="0", truncated=False)


def bucket(confidence: float, separators: Sequence[float]) -> int:
    return sum(confidence > s for s in separators)


def posterior(
    tree: RawBeliefTree,
    emission: EmissionModel,
    separators: Sequence[float],
    *,
    own_correction_evidence: bool,
    max_depth: int = 2,
) -> float:
    """The authors' released code gives a correction the top bucket of the table. Our pipeline
    gives it 0.8 / 0.2, the `perturb_` values of their configuration file, which that code never
    reads (own_correction_evidence=True). The authors confirmed that the paper used these values and
    that the released code has a bug here (D66). A root with no children keeps its raw confidence."""
    root = tree.nodes[tree.root_id]
    if not root.children or max_depth == 0:
        return root.confidence

    def score(node: RawNode) -> float:
        if node.strategy == "correction":
            return CORRECTION if own_correction_evidence else float(TOP_BUCKET)
        return float(bucket(node.confidence, separators))

    nodes = {i: TreeNode(i, score(n), tuple(n.children)) for i, n in tree.nodes.items()}
    if max_depth == 1:
        nodes = {i: n if i == tree.root_id else TreeNode(i, n.score, ()) for i, n in nodes.items()}
    return posterior_root_true(
        HiddenMarkovTree(
            nodes, tree.root_id, WithCorrectionEmission(emission), DispatchingTransition(tree)
        )
    )


def authors_posterior(
    repo: Path,
    root: str,
    expansions: Mapping[str, Mapping[str, Any]],
    confidence: Mapping[str, float],
) -> float:
    """The same sentence through the authors' own HMMTreeNode class, which both builds the tree
    (add_node_via_statement, driven as in their hmm_forward.py) and scores it."""
    module = sys.modules.get("btprop_hmm")
    if module is None:
        spec = importlib.util.spec_from_file_location("btprop_hmm", repo / "src/hmm.py")
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        sys.modules["btprop_hmm"] = module
        spec.loader.exec_module(module)
    tree = module.HMMTreeNode(str(repo / "configs/hmm.yaml"), root, confidence[root])
    to_visit, visited = [root], set()
    while to_visit:
        statement = to_visit.pop()
        if statement not in expansions or statement in visited:
            continue
        visited.add(statement)
        for group in expansions[statement]["child_nodes"]:
            method = group["prem_gen_method"]
            limit = MAX_CORRECTIONS if method == "perturbation" else None
            for k, child in enumerate(group["child_nodes"][:limit]):
                edge = group["mnli_relations"][k] if child != statement else "neutral-neutral"
                if edge == "neutral-neutral":
                    continue
                layer = tree.add_node_via_statement(
                    parent_statement=statement,
                    child_statement=child,
                    conf=1.0 if method == "perturbation" else confidence[child],
                    nli_rel=edge,
                    general_rel=method,
                )
                if layer < 2 and method != "perturbation":
                    to_visit.append(child)
    return float(tree.get_posterior()) if tree.child_nodes else confidence[root]


Vectors = list[list[float]]


def metrics(labels: Vectors, p: Vectors) -> dict[str, float]:
    y = [bool(v) for a in labels for v in a]
    flat = [v for a in p for v in a]
    return {"auroc": auroc(y, flat), "ap": auc_pr_false(y, flat)}


def gain(labels: Vectors, a: Vectors, b: Vectors, resamples: int) -> dict[str, float]:
    """AP(b) - AP(a), whole answers resampled."""
    groups = [i for i, answer in enumerate(labels) for _ in answer]
    y = [bool(v) for answer in labels for v in answer]
    flat_a, flat_b = ([v for answer in p for v in answer] for p in (a, b))
    r = paired_cluster_bootstrap(groups, y, flat_a, flat_b, auc_pr_false, n_resamples=resamples)
    return {"diff": r.diff, "ci_low": r.ci_low, "ci_high": r.ci_high}


def score_llama_run(
    run: Path, emission: EmissionModel, separators: Sequence[float], resamples: int
) -> dict[str, Any]:
    """Our Llama trees from one shard run, scored with the authors' emission table, unfitted."""
    records = list(read_records(run))
    labels: Vectors = [[float(s["label"]) for s in r["sentences"]] for r in records]
    trees = [[tree_from_dict(t) for t in r["trees"]] for r in records]

    def llama(own: bool, depth: int) -> Vectors:
        return [
            [
                posterior(t, emission, separators, own_correction_evidence=own, max_depth=depth)
                for t in a
            ]
            for a in trees
        ]

    scored = {
        "raw": llama(True, 0),
        "trees_d2_authors_table": llama(False, 2),
        "trees_d2_authors_table_our_correction_evidence": llama(True, 2),
        "trees_d1_authors_table": llama(False, 1),
    }
    return {
        "run": run.name,
        "answers": len(records),
        "sentences": sum(map(len, labels)),
        "false": sum(y == 0 for a in labels for y in a),
        "methods": {k: metrics(labels, v) for k, v in scored.items()},
        "trees_minus_raw_ap": gain(
            labels, scored["raw"], scored["trees_d2_authors_table"], resamples
        ),
        "trees_minus_raw_ap_our_correction_evidence": gain(
            labels,
            scored["raw"],
            scored["trees_d2_authors_table_our_correction_evidence"],
            resamples,
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument(
        "--data", type=Path, default=Path("data/btprop-authors/felm_science_preprocess.json")
    )
    parser.add_argument("--llama-run", type=Path, default=Path("results/shards/r2-felm-science-d2"))
    parser.add_argument(
        "--authors-sentences-run",
        type=Path,
        default=Path("results/shards/x3-btprop-felm-science-llama-d2"),
        help="our Llama depth-2 trees on the authors' sentences (D67); skipped if absent",
    )
    parser.add_argument("--run-authors-code", action="store_true")
    parser.add_argument("--resamples", type=int, default=2000)
    parser.add_argument("--out", type=Path, default=Path("results/protocol/secondary/authors.json"))
    args = parser.parse_args()

    import yaml

    def load(path: Path) -> Any:
        return json.loads(path.read_text(encoding="utf-8"))

    config = yaml.safe_load((args.repo / "configs/hmm.yaml").read_text(encoding="utf-8"))
    separators = config["bins_sep"]
    table = {
        float(i): {True: t, False: f}
        for i, (t, f) in enumerate(
            zip(config["emission_probs_true"], config["emission_probs_false"], strict=True)
        )
    }
    emission = LookupEmission(table)
    answers = load(args.data)
    confidence = {
        c["statement"]: c["probability"]
        for c in load(args.repo / "logs/conf_estimation/felm_chatgpt.json")
    }
    expansions = {
        t["statement"]: t for t in load(args.repo / "logs/belief_trees/felm_chatgpt.json")
    }

    labels: Vectors = [[float(y) for y in a["labels"]] for a in answers]
    statements = [a["segmented_response"] for a in answers]
    trees = {s: assemble_tree(s, expansions, confidence) for a in statements for s in a}

    def per_sentence(value: Any) -> Vectors:
        return [[float(value(s)) for s in a] for a in statements]

    def ours(own: bool, depth: int, untreed: float | None) -> Vectors:
        return per_sentence(
            lambda s: (
                untreed
                if untreed is not None and s not in expansions
                else posterior(
                    trees[s], emission, separators, own_correction_evidence=own, max_depth=depth
                )
            )
        )

    raw = per_sentence(lambda s: confidence[s])
    scored = {
        "raw": raw,
        # As released: 1.0 for a sentence with no tree record, corrections in the top bucket.
        "trees_d2_as_released": ours(False, 2, 1.0),
        "trees_d2_untreed_raw": ours(False, 2, None),
        "trees_d2_our_correction_evidence": ours(True, 2, 1.0),
        "trees_d1_as_released": ours(False, 1, 1.0),
    }
    report: dict[str, Any] = {
        "published_auroc_ap": PUBLISHED,
        "authors_gpt35": {
            "answers": len(answers),
            "sentences": sum(map(len, labels)),
            "false": sum(y == 0 for a in labels for y in a),
            "without_tree_record": sum(s not in expansions for a in statements for s in a),
            "with_children": sum(bool(trees[s].nodes["0"].children) for a in statements for s in a),
            "methods": {k: metrics(labels, v) for k, v in scored.items()},
            "trees_minus_raw_ap": gain(labels, raw, scored["trees_d2_as_released"], args.resamples),
            "trees_minus_raw_ap_our_correction_evidence": gain(
                labels, raw, scored["trees_d2_our_correction_evidence"], args.resamples
            ),
            "d2_minus_d1_ap": gain(
                labels,
                scored["trees_d1_as_released"],
                scored["trees_d2_as_released"],
                args.resamples,
            ),
        },
    }
    if args.run_authors_code:
        mine = {
            s: posterior(t, emission, separators, own_correction_evidence=False)
            for s, t in trees.items()
        }
        report["largest_difference_from_authors_code"] = max(
            abs(mine[s] - authors_posterior(args.repo, s, expansions, confidence)) for s in trees
        )

    report["our_llama"] = score_llama_run(args.llama_run, emission, separators, args.resamples)
    if args.authors_sentences_run.exists():
        report["our_llama_authors_sentences"] = score_llama_run(
            args.authors_sentences_run, emission, separators, args.resamples
        )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
