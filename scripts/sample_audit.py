"""Writes the Phase 11 human-audit sheets (docs/annotation-guidelines.md) into results/annotation/:

    cross_links.csv     every within-answer link NLI finds under rule `any`, plus 60 seeded
                        random NLI-neutral pairs, shuffled together -- blind
    rewrites.csv        60 accepted and 40 rejected stand-alone rewrites, mixed -- blind
    helps_hurts.csv     the 10 sentences the graph moved most towards their label, 10 most away
                        -- explanatory, shows scores
    *_key.csv           what the models said for each blind item; opened only after labelling

Usage:
    python scripts/sample_audit.py --run results/shards/<run> \\
        --standalone results/frozen/pilot-2026-12/felm_science_standalone_meta-llama-3-8b-instruct.json \\
        --graph results/frozen/pilot-2026-12/felm_science_graph_meta-llama-3-8b-instruct-standalone-no_contradiction.json
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from src.artifacts.records import nli_from_records
from src.artifacts.shards import read_records
from src.pipeline import RuleLabeler, label_cross_links
from src.tree.nli_cache import ReplayNLI

MODEL_TO_AUDIT = {
    "equivalence": "equivalence",
    "entailment": "a_entails_b",  # child (sentence a) entails parent (sentence b)
    "reverse_entailment": "b_entails_a",
    "contradiction": "contradiction",
}
LINK_COLUMNS = ["item_id", "answer_id", "sentence_a", "sentence_b", "relation", "notes"]
LINK_KEY_COLUMNS = ["item_id", "model_relation", "forward_probs", "backward_probs"]
REWRITE_COLUMNS = [
    "item_id",
    "original",
    "rewrite",
    "label_preserved",
    "content_added",
    "content_omitted",
    "notes",
]
REWRITE_KEY_COLUMNS = ["item_id", "accepted", "human_label"]
HELPS_COLUMNS = [
    "item_id",
    "answer_id",
    "statement",
    "human_label",
    "tree_score",
    "graph_score",
    "direction",
    "linked_sentences",
    "cause",
]


def link_items(
    records: Sequence[Mapping[str, Any]], *, neutral: int = 60, seed: int = 0
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """(blind rows, key rows). sentence_a is the later sentence (the link's child)."""
    nli = ReplayNLI(nli_from_records(records))
    labeler = RuleLabeler(nli, "any")
    linked: list[dict[str, Any]] = []
    unlinked: list[dict[str, Any]] = []
    for record in records:
        statements = [s["statement"] for s in record["sentences"]]
        found = {
            (x.child, x.parent): x.relationship.value
            for x in label_cross_links(statements, labeler)
        }
        for parent in range(len(statements)):
            for child in range(parent + 1, len(statements)):
                a, b = statements[child], statements[parent]
                item = {
                    "answer_id": record["answer_id"],
                    "sentence_a": a,
                    "sentence_b": b,
                    "model_relation": MODEL_TO_AUDIT.get(found.get((child, parent), ""), "no_link"),
                    "forward_probs": json.dumps(nli.probabilities(a, b)),
                    "backward_probs": json.dumps(nli.probabilities(b, a)),
                }
                (linked if (child, parent) in found else unlinked).append(item)
    rng = random.Random(seed)
    items = linked + rng.sample(unlinked, min(neutral, len(unlinked)))
    rng.shuffle(items)
    blind, key = [], []
    for k, item in enumerate(items, start=1):
        item_id = f"L{k:03d}"
        blind.append(
            {
                "item_id": item_id,
                "answer_id": item["answer_id"],
                "sentence_a": item["sentence_a"],
                "sentence_b": item["sentence_b"],
                "relation": "",
                "notes": "",
            }
        )
        key.append({"item_id": item_id, **{c: item[c] for c in LINK_KEY_COLUMNS[1:]}})
    return blind, key


def _stratified(pool: list[tuple[str, bool]], n: int, rng: random.Random) -> list[tuple[str, bool]]:
    """Up to half false-labelled items (false sentences are where a rewrite can hide an error),
    the rest true; topped up from whichever group has items left."""
    false = [x for x in pool if not x[1]]
    true = [x for x in pool if x[1]]
    take_false = min(len(false), n // 2)
    take_true = min(len(true), n - take_false)
    take_false = min(len(false), n - take_true)
    return rng.sample(false, take_false) + rng.sample(true, take_true)


def rewrite_items(
    standalone: Mapping[str, Any],
    label_of: Mapping[str, bool],
    *,
    accepted: int = 60,
    rejected: int = 40,
    seed: int = 0,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """(blind rows, key rows) for originals whose human label is known."""
    rewrites: Mapping[str, str] = standalone["rewrites"]
    rejections: Mapping[str, str] = standalone["rejected"]
    accepted_pool = [(o, label_of[o]) for o, r in rewrites.items() if r != o and o in label_of]
    rejected_pool = [(o, label_of[o]) for o in rejections if o in label_of]
    rng = random.Random(seed)
    items = [
        (o, rewrites[o], True, y) for o, y in _stratified(sorted(accepted_pool), accepted, rng)
    ] + [(o, rejections[o], False, y) for o, y in _stratified(sorted(rejected_pool), rejected, rng)]
    rng.shuffle(items)
    blind, key = [], []
    for k, (original, rewrite, was_accepted, label) in enumerate(items, start=1):
        item_id = f"R{k:03d}"
        blind.append(
            {
                "item_id": item_id,
                "original": original,
                "rewrite": rewrite,
                "label_preserved": "",
                "content_added": "",
                "content_omitted": "",
                "notes": "",
            }
        )
        key.append({"item_id": item_id, "accepted": was_accepted, "human_label": label})
    return blind, key


def helps_hurts_items(
    graph_results: Mapping[str, Any], *, k: int = 10, calibration: str = "curve"
) -> list[dict[str, Any]]:
    """The k sentences the graph moved most towards their human label, then the k most away."""
    moved = []
    for a, answer in enumerate(graph_results["answers"]):
        sentences = answer["sentences"]
        for s, sentence in enumerate(sentences):
            tree, graph = sentence[f"{calibration}_tree"], sentence[f"{calibration}_graph"]
            towards = (graph - tree) if sentence["label"] else (tree - graph)
            linked = [
                f"[{x['relationship']}] {sentences[x['parent'] if x['child'] == s else x['child']]['statement']}"
                for x in answer["links"]
                if s in (x["child"], x["parent"])
            ]
            moved.append((towards, a, sentence, linked))
    moved.sort(key=lambda m: m[0])
    chosen = [(m, "helped") for m in reversed(moved[-k:])] + [(m, "hurt") for m in moved[:k]]
    rows = []
    for n, ((towards, a, sentence, linked), direction) in enumerate(chosen, start=1):
        rows.append(
            {
                "item_id": f"H{n:02d}",
                "answer_id": graph_results["answers"][a].get("answer_id", str(a)),
                "statement": sentence["statement"],
                "human_label": sentence["label"],
                "tree_score": round(sentence[f"{calibration}_tree"], 4),
                "graph_score": round(sentence[f"{calibration}_graph"], 4),
                "direction": f"{direction} ({towards:+.3f})",
                "linked_sentences": " | ".join(linked),
                "cause": "",
            }
        )
    return rows


def write_csv(path: Path, rows: Sequence[Mapping[str, Any]], columns: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(columns))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--standalone", type=Path, required=True)
    parser.add_argument("--graph", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("results/annotation"))
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    records = [r for r in read_records(args.run) if not r["failures"]]
    label_of = {s["original"]: bool(s["label"]) for r in records for s in r["sentences"]}

    blind, key = link_items(records, seed=args.seed)
    write_csv(args.out / "cross_links.csv", blind, LINK_COLUMNS)
    write_csv(args.out / "cross_links_key.csv", key, LINK_KEY_COLUMNS)
    standalone = json.loads(args.standalone.read_text(encoding="utf-8"))
    blind, key = rewrite_items(standalone, label_of, seed=args.seed)
    write_csv(args.out / "rewrites.csv", blind, REWRITE_COLUMNS)
    write_csv(args.out / "rewrites_key.csv", key, REWRITE_KEY_COLUMNS)
    graph = json.loads(args.graph.read_text(encoding="utf-8"))
    write_csv(args.out / "helps_hurts.csv", helps_hurts_items(graph), HELPS_COLUMNS)
    print(f"Wrote audit sheets to {args.out}/")


if __name__ == "__main__":
    main()
