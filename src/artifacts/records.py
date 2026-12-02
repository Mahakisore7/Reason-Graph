"""What one generation run saves per answer -- everything any later experiment needs, so scoring
never needs the GPU again (Phase 10). Plain JSON-able dicts, one per answer:

    {
      "answer_id": str, "question": str,
      "sentences": [{"index", "original", "statement", "rewritten", "label"}],
      "trees": [tree_to_dict(...)],                 # one per sentence, same order
      "nli": [{"premise", "hypothesis", "probs"}],  # every NLI pair asked for this answer
      "cross_pairs": [[i, j], ...],                 # sentence pairs whose NLI is in "nli"
      "failures": [str], "seconds": float,
    }

`statement` is what was scored (the stand-alone rewrite if accepted, else the original);
`label` is always the original segment's human label.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

from src.llm.recording import CallRecord
from src.tree.builder import RawBeliefTree, RawNode
from src.tree.relationships import Relationship

SCHEMA_VERSION = 1


def tree_to_dict(tree: RawBeliefTree) -> dict[str, Any]:
    return {
        "root_id": tree.root_id,
        "truncated": tree.truncated,
        "nodes": [
            {
                "node_id": n.node_id,
                "statement": n.statement,
                "confidence": n.confidence,
                "parent_id": n.parent_id,
                "relationship": n.relationship_to_parent.value
                if n.relationship_to_parent
                else None,
                "strategy": n.strategy,
                "children": list(n.children),
                "calls": [c.to_dict() for c in n.calls],
            }
            for n in tree.nodes.values()
        ],
    }


def tree_from_dict(data: Mapping[str, Any]) -> RawBeliefTree:
    nodes = {}
    for n in data["nodes"]:
        nodes[n["node_id"]] = RawNode(
            node_id=n["node_id"],
            statement=n["statement"],
            confidence=float(n["confidence"]),
            parent_id=n["parent_id"],
            relationship_to_parent=Relationship(n["relationship"]) if n["relationship"] else None,
            strategy=n["strategy"],
            children=list(n["children"]),
            calls=[CallRecord(**c) for c in n.get("calls", [])],
        )
    return RawBeliefTree(nodes=nodes, root_id=data["root_id"], truncated=bool(data["truncated"]))


def nli_to_list(log: Mapping[tuple[str, str], Mapping[str, float]]) -> list[dict[str, Any]]:
    return [{"premise": p, "hypothesis": h, "probs": dict(probs)} for (p, h), probs in log.items()]


def nli_from_records(
    records: Iterable[Mapping[str, Any]],
) -> dict[tuple[str, str], dict[str, float]]:
    """All saved NLI results of many answers, keyed for src.tree.nli_cache.ReplayNLI."""
    saved: dict[tuple[str, str], dict[str, float]] = {}
    for record in records:
        for item in record["nli"]:
            saved[(item["premise"], item["hypothesis"])] = dict(item["probs"])
    return saved
