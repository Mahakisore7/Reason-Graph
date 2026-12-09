from scripts.score_semantic_entropy import keyed, pair


def test_keyed_indexes_sentences_within_each_answer() -> None:
    out = keyed(["a", "a", "b", "a"], [1, 2, 3, 4])
    assert out == {("a", 0): 1, ("a", 1): 2, ("b", 0): 3, ("a", 2): 4}


def test_pair_drops_missing_and_non_confirmatory_sentences() -> None:
    cell = {
        "groups": ["a", "a", "b", "b", "c", "c"],
        "labels": [True, False, True, False, True, False],
        "scores": {"trees": [0.9, 0.1, 0.8, 0.2, 0.7, 0.3]},
    }
    se_rows = [
        ("a", 0, 0.6),
        ("a", 1, None),  # no claim question: dropped from S5, counted
        ("b", 0, 0.7),
        ("b", 1, 0.4),
        ("c", 0, 0.8),
        ("c", 1, 0.2),
        ("x", 0, 0.5),  # excluded answer: not in the confirmatory cell
    ]
    r = pair(se_rows, cell)
    assert r["missing_semantic_entropy"] == 1
    assert r["sentences"] == 5
    assert r["answers"] == 3
    assert r["false"] == 2
    assert r["trees"]["ap"] == 1.0
