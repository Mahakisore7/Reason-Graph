import json

import pytest

from src.data.btprop import load_btprop_felm_science


def test_loads_the_authors_segments_with_index_based_ids(tmp_path):
    record = {
        "index": 7,
        "prompt": "Q?",
        "response": "A. B.",
        "segmented_response": ["Stand-alone A.", " Stand-alone B. "],
        "labels": [True, False],
        "source": "hc3",
    }
    path = tmp_path / "file.json"
    path.write_text(json.dumps([record, {**record, "index": 8}]), encoding="utf-8")
    answers = load_btprop_felm_science(path)
    assert [a.answer_id for a in answers] == ["btprop-007", "btprop-008"]  # same text, two IDs
    assert answers[0].segments == [("Stand-alone A.", True), ("Stand-alone B.", False)]
    assert answers[0].rewrites == {}


def test_missing_file_says_where_it_comes_from(tmp_path):
    with pytest.raises(SystemExit, match="BTProp authors"):
        load_btprop_felm_science(tmp_path / "absent.json")
