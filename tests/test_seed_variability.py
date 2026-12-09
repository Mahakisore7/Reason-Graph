import statistics

import pytest

from scripts.seed_variability import summarise


def test_identical_generations_have_zero_spread() -> None:
    scores = {"trees": [0.9, 0.2, 0.8, 0.1], "graph": [0.95, 0.1, 0.7, 0.3]}
    labels = [True, False, True, False]
    out = summarise([scores, scores, scores], labels)
    for method in ("trees", "graph"):
        assert out[method]["sentence_sd_max"] == 0.0
        assert out[method]["ap_range"] == 0.0
    assert out["graph_minus_trees_ap"]["range"] == 0.0


def test_sentence_sd_and_ap_range() -> None:
    labels = [True, False, True, False]
    a = {"trees": [0.9, 0.1, 0.8, 0.2], "graph": [0.9, 0.1, 0.8, 0.2]}
    b = {"trees": [0.1, 0.9, 0.8, 0.2], "graph": [0.9, 0.1, 0.8, 0.2]}
    c = {"trees": [0.9, 0.1, 0.8, 0.2], "graph": [0.9, 0.1, 0.8, 0.2]}
    out = summarise([a, b, c], labels)
    assert out["trees"]["sentence_sd_max"] == pytest.approx(statistics.stdev([0.9, 0.1, 0.9]))
    assert out["trees"]["sentence_sd_median"] == pytest.approx(
        statistics.stdev([0.9, 0.1, 0.9]) / 2
    )
    assert out["graph"]["ap_range"] == 0.0
    assert out["trees"]["ap_range"] > 0.0
    assert len(out["graph_minus_trees_ap"]["per_generation"]) == 3
