"""Tests for dataset-neutral answers, the answer-level split, and the loaders."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts.fit_emission_model import FelmAnswer, split_answers
from scripts.freeze_artifacts import answer_id
from src.data.answers import Answer, make_answer_id, split_answers_by_id
from src.data.factcheck_bench import load_factcheck_bench, load_factcheck_claims
from src.data.felm import load_felm

MANIFEST = Path("results/frozen/pilot-2026-12/manifest.json")


def _answer(question: str, response: str, error: bool) -> Answer:
    segments = [("A real claim here.", True), ("Another claim here.", not error)]
    return Answer(make_answer_id(question, response), question, response, segments, "d", "s")


def test_answer_id_matches_the_frozen_formula() -> None:
    felm = FelmAnswer("q", "r", [])
    assert make_answer_id("q", "r") == answer_id(felm)


def test_split_equals_the_pilot_split_when_questions_are_unique() -> None:
    answers = [_answer(f"q{i}", f"r{i}", error=i % 3 == 0) for i in range(20)]
    fit, test = split_answers_by_id(answers, 0.5, 42)
    old_fit, old_test = split_answers([a.segments for a in answers], 0.5, 42)
    by_segments = {id(a.segments): a.answer_id for a in answers}
    assert fit == [by_segments[id(r)] for r in old_fit]
    assert test == [by_segments[id(r)] for r in old_test]


def test_answers_to_one_question_stay_together() -> None:
    answers = [_answer(f"q{i // 2}", f"r{i}", error=i % 4 == 0) for i in range(20)]
    fit, test = split_answers_by_id(answers, 0.5, 0)
    side = {a: "fit" for a in fit} | {a: "test" for a in test}
    for i in range(0, 20, 2):
        assert side[answers[i].answer_id] == side[answers[i + 1].answer_id]
    assert len(fit) + len(test) == 20


def test_felm_loader_filters_and_dedupes(tmp_path: Path) -> None:
    rows = [
        {"domain": "wk", "prompt": "Q1", "response": "R1", "source": "x",
         "segmented_response": ["2.", "Paris is the capital of France.", "Intro:\n\n1."],
         "labels": [True, False, True]},
        {"domain": "wk", "prompt": "Q1", "response": "R1", "source": "x",
         "segmented_response": ["Paris is the capital of France."], "labels": [False]},
        {"domain": "science", "prompt": "Q2", "response": "R2", "source": "x",
         "segmented_response": ["Water boils at one hundred degrees."], "labels": [True]},
    ]  # fmt: skip
    path = tmp_path / "all.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    wk = load_felm("wk", str(path))
    assert len(wk) == 1
    assert wk[0].segments == [("Paris is the capital of France.", False)]
    with pytest.raises(ValueError):
        load_felm("biology", str(path))


def test_factcheck_bench_keeps_labelled_sentences_and_human_rewrites(tmp_path: Path) -> None:
    record = {
        "prompt": "Who?",
        "response": "He did it. It was 1980. I think so.",
        "sentences": {
            "sentence2": {"text": "It was 1980.", "decontext": "The event was in 1980.",
                          "sentence_factuality_label": False, "claims": ["It was 1980."],
                          "claims_factuality_label": [False]},
            "sentence1": {"text": "He did it.", "decontext": "He did it.",
                          "sentence_factuality_label": True, "claims": ["He did it."],
                          "claims_factuality_label": ["unknown"]},
            "sentence10": {"text": "I think so.", "decontext": "I think so.",
                           "sentence_factuality_label": "NA", "claims": [],
                           "claims_factuality_label": []},
        },
    }  # fmt: skip
    path = tmp_path / "fb.jsonl"
    path.write_text(json.dumps(record) + "\n", encoding="utf-8")
    [answer] = load_factcheck_bench(path)
    assert answer.segments == [("He did it.", True), ("It was 1980.", False)]
    assert answer.rewrites == {"It was 1980.": "The event was in 1980."}
    claims = load_factcheck_claims(path)
    assert [(c.sentence_index, c.label) for c in claims] == [(1, False)]


def test_felm_science_split_reproduces_the_frozen_pilot() -> None:
    try:
        answers = load_felm("science")
    except Exception as error:  # no network: the HF file cannot be fetched
        pytest.skip(f"FELM not available: {error}")
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    fit, test = split_answers_by_id(answers, 0.5, 42)
    assert fit == manifest["fit_answer_ids"]
    assert test == manifest["test_answer_ids"]


def test_generation_selects_the_pilot_test_half_and_merges_dataset_rewrites() -> None:
    from scripts.generate_artifacts import select_answers

    answers = [_answer(f"q{i}", f"r{i}", error=i % 3 == 0) for i in range(10)]
    _, test = split_answers_by_id(answers, 0.5, 42)
    assert [a.answer_id for a in select_answers(answers, "test")] == [
        a.answer_id for a in answers if a.answer_id in set(test)
    ]
    assert len(select_answers(answers, "all")) == 10


def test_answer_record_uses_dataset_rewrites_only_in_standalone_mode(tmp_path: Path) -> None:
    from scripts.generate_artifacts import answer_record
    from src.llm.fake import FakeLLMClient
    from src.llm.recording import RecordingLLMClient
    from src.tree.nli_cache import CachedNLI
    from src.tree.nli_labeler import FakeDirectionalNLI

    answer = Answer(
        "id1", "Q?", "It was 1980.", [("It was 1980.", False)], "fcb", "s",
        rewrites={"It was 1980.": "The event was in 1980."},
    )  # fmt: skip
    llm = RecordingLLMClient(FakeLLMClient())  # no canned prompts: tree building fails
    nli = CachedNLI(FakeDirectionalNLI(), tmp_path)
    plain = answer_record(answer, {}, llm, nli, max_depth=1, max_nodes=None)
    standalone = answer_record(
        answer, {}, llm, nli, max_depth=1, max_nodes=None, use_dataset_rewrites=True
    )
    assert plain["sentences"][0]["statement"] == "It was 1980."
    assert standalone["sentences"][0]["statement"] == "The event was in 1980."
    assert standalone["sentences"][0]["rewritten"] is True
    assert standalone["trees"] == [None] and len(standalone["failures"]) == 1  # recorded
