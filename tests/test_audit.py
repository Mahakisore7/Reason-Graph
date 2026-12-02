"""Tests for the Phase 11 audit sheets and agreement statistics."""

from __future__ import annotations

from typing import Any

import pytest

from scripts.audit_agreement import agreement, cohen_kappa, nli_precision, rewrite_rates
from scripts.sample_audit import helps_hurts_items, link_items, rewrite_items

NEUTRAL = {"contradiction": 0.05, "entailment": 0.05, "neutral": 0.9}
CONTRA = {"contradiction": 0.9, "entailment": 0.05, "neutral": 0.05}


def test_kappa_hand_computed() -> None:
    # 10 items. Agreement on 7 (yes,yes x4; no,no x3) -> p_o = 0.7.
    # A: yes 6, no 4. B: yes 5, no 5. p_e = (6*5 + 4*5) / 100 = 0.5. kappa = 0.2 / 0.5 = 0.4.
    a = ["yes"] * 4 + ["no"] * 3 + ["yes", "yes", "no"]
    b = ["yes"] * 4 + ["no"] * 3 + ["no", "no", "yes"]
    assert cohen_kappa(a, b) == pytest.approx(0.4)


def test_kappa_perfect_and_blank_cells() -> None:
    assert cohen_kappa(["x", "y", ""], ["x", "y", "z"]) == pytest.approx(1.0)
    with pytest.raises(ValueError):
        cohen_kappa(["", ""], ["a", ""])


def test_agreement_matches_items_by_id() -> None:
    a = [{"item_id": "L1", "relation": "contradiction"}, {"item_id": "L2", "relation": "unrelated"}]
    b = [{"item_id": "L2", "relation": "unrelated"}, {"item_id": "L1", "relation": "contradiction"}]
    result = agreement(a, b, ["relation"])
    assert result["relation"]["raw_agreement"] == 1.0


def _records() -> list[dict[str, Any]]:
    records = []
    for a in range(3):
        statements = [f"A{a} s{k}." for k in range(4)]
        nli = []
        for i in range(4):
            for j in range(4):
                if i != j:
                    contra = {i, j} == {0, 1}
                    nli.append(
                        {
                            "premise": statements[i],
                            "hypothesis": statements[j],
                            "probs": CONTRA if contra else NEUTRAL,
                        }
                    )
        records.append(
            {
                "answer_id": f"a{a}",
                "sentences": [
                    {"original": f"orig {s}", "statement": s, "label": k != 2}
                    for k, s in enumerate(statements)
                ],
                "nli": nli,
            }
        )
    return records


def test_link_items_are_blind_and_complete() -> None:
    blind, key = link_items(_records(), neutral=5, seed=1)
    assert len(blind) == 3 + 5  # one contradiction per answer + 5 sampled neutral pairs
    assert all(row["relation"] == "" for row in blind)
    assert all("model" not in col and "probs" not in col for col in blind[0])
    assert sum(k["model_relation"] == "contradiction" for k in key) == 3
    assert [r["item_id"] for r in blind] == [k["item_id"] for k in key]
    assert link_items(_records(), neutral=5, seed=1) == (blind, key)  # seeded


def test_rewrite_items_mix_accepted_and_rejected_blindly() -> None:
    originals = [f"o{i}" for i in range(20)]
    standalone = {
        "rewrites": {o: (f"{o} rewritten" if i < 10 else o) for i, o in enumerate(originals)},
        "rejected": {o: f"{o} bad" for o in originals[10:16]},
    }
    label_of = {o: i % 3 != 0 for i, o in enumerate(originals)}
    blind, key = rewrite_items(standalone, label_of, accepted=6, rejected=4, seed=0)
    assert sum(k["accepted"] for k in key) == 6
    assert sum(not k["accepted"] for k in key) == 4
    assert all("accepted" not in col for col in blind[0])
    false_accepted = [k for k in key if k["accepted"] and not k["human_label"]]
    assert len(false_accepted) == 3  # up to half false: 4 false available, half of 6 = 3


def test_helps_hurts_picks_the_extremes() -> None:
    graph = {
        "answers": [
            {
                "sentences": [
                    {"statement": "t up", "label": True, "curve_tree": 0.5, "curve_graph": 0.9},
                    {"statement": "t down", "label": True, "curve_tree": 0.5, "curve_graph": 0.2},
                    {"statement": "f down", "label": False, "curve_tree": 0.5, "curve_graph": 0.4},
                ],
                "links": [{"child": 1, "parent": 0, "relationship": "contradiction"}],
            }
        ]
    }
    rows = helps_hurts_items(graph, k=1)
    assert [r["statement"] for r in rows] == ["t up", "t down"]
    assert "t down" in rows[0]["linked_sentences"]


def test_precision_and_rewrite_rates() -> None:
    key = [
        {"item_id": "1", "model_relation": "contradiction"},
        {"item_id": "2", "model_relation": "contradiction"},
        {"item_id": "3", "model_relation": "no_link"},
        {"item_id": "4", "model_relation": "a_entails_b"},
    ]
    resolved = [
        {"item_id": "1", "relation": "contradiction"},
        {"item_id": "2", "relation": "compatible_different"},
        {"item_id": "3", "relation": "unrelated"},
        {"item_id": "4", "relation": "unsure"},
    ]
    p = nli_precision(resolved, key)
    assert p["contradiction"]["precision"] == 0.5
    assert p["no_link"]["precision"] == 1.0
    assert "a_entails_b" not in p  # unsure is not scored

    rkey = [
        {"item_id": "1", "accepted": "True"},
        {"item_id": "2", "accepted": "True"},
        {"item_id": "3", "accepted": "False"},
    ]
    rres = [
        {"item_id": "1", "label_preserved": "yes", "content_added": "no", "content_omitted": "no"},
        {"item_id": "2", "label_preserved": "no", "content_added": "yes", "content_omitted": "no"},
        {
            "item_id": "3",
            "label_preserved": "unsure",
            "content_added": "no",
            "content_omitted": "yes",
        },
    ]
    rates = rewrite_rates(rres, rkey)
    assert rates["accepted"]["label_change_rate"] == 0.5
    assert rates["accepted"]["content_added_rate"] == 0.5
    assert rates["rejected"]["unsure"] == 1
    assert rates["rejected"]["label_change_rate"] is None
