"""Smoke tests for baseline sample generation and scoring, with fakes only."""

from __future__ import annotations

from pathlib import Path

import pytest

from scripts.fit_emission_model import FelmAnswer
from scripts.freeze_artifacts import answer_id
from scripts.generate_baseline_samples import baseline_record, parse_questions
from scripts.score_baselines import aligned_rows, cost, score_method, selfcheck_scores
from src.artifacts.shards import ShardWriter, read_records
from src.llm.fake import FakeLLMClient
from src.llm.prompts import claim_questions_prompt, selfcheck_response_prompt
from src.llm.recording import RecordingLLMClient
from src.tree.nli_cache import CachedNLI
from src.tree.nli_labeler import FakeDirectionalNLI

QUESTION = "Where is the Eiffel Tower?"
TRUE_S = "The Eiffel Tower is in Paris."
FALSE_S = "The Eiffel Tower is in Berlin."
RESPONSES = ["It is in Paris.", "Paris, France.", "In Paris."]


def _answer(q: str = QUESTION) -> FelmAnswer:
    return FelmAnswer(q, f"{TRUE_S} {FALSE_S}", [(TRUE_S, True), (FALSE_S, False)])


def _llm(q: str = QUESTION) -> RecordingLLMClient:
    fake = FakeLLMClient(
        completions={
            claim_questions_prompt(TRUE_S): "Question 1: Where is the tower?",
            claim_questions_prompt(FALSE_S): "Question 1: Which city has the tower?\nnoise",
        },
        samples={
            selfcheck_response_prompt(q): RESPONSES,
            "Where is the tower?": ["Paris", "Paris"],
            "Which city has the tower?": ["Paris", "Lyon"],
        },
    )
    return RecordingLLMClient(fake)


def _nli(tmp_path: Path) -> CachedNLI:
    contradicts = {"contradiction": 0.9, "entailment": 0.05, "neutral": 0.05}
    supports = {"contradiction": 0.05, "entailment": 0.9, "neutral": 0.05}
    probs = {(r, FALSE_S): contradicts for r in RESPONSES}
    probs |= {(r, TRUE_S): supports for r in RESPONSES}
    return CachedNLI(FakeDirectionalNLI(probs=probs), tmp_path / "nli")


def test_parse_questions() -> None:
    out = "**Question 1:** A?\nQuestion 2: B?\nOther line\nQuestion 3: C?"
    assert parse_questions(out, 2) == ["A?", "B?"]


def test_record_holds_samples_nli_and_claim_questions(tmp_path: Path) -> None:
    record = baseline_record(
        _answer(), {}, _llm(), _nli(tmp_path), num_responses=3, num_answers=2, num_questions=1
    )
    assert record["responses"] == RESPONSES
    assert len(record["selfcheck_nli"]) == 2 and len(record["selfcheck_nli"][0]) == 3
    assert record["claim_questions"][1] == [
        {"question": "Which city has the tower?", "answers": ["Paris", "Lyon"]}
    ]
    assert len(record["nli"]) == 6 and not record["failures"]
    assert record["calls"]  # every LLM call kept for cost accounting


def test_scoring_ranks_the_contradicted_sentence_lower(tmp_path: Path) -> None:
    record = baseline_record(
        _answer(), {}, _llm(), _nli(tmp_path), num_responses=3, num_answers=2, num_questions=1
    )
    p_true, p_false = selfcheck_scores(record)
    assert p_true == pytest.approx(1 - 0.05 / 0.95)
    assert p_false == pytest.approx(1 - 0.9 / 0.95)


def test_end_to_end_through_shards_aligned_to_a_main_run(tmp_path: Path) -> None:
    answers = [_answer(f"{QUESTION} ({i})") for i in range(4)]
    writer = ShardWriter(tmp_path / "base", {"run_id": "b"}, shard_size=2)
    main = ShardWriter(tmp_path / "main", {"run_id": "m"}, shard_size=2)
    for a in answers:
        writer.add(
            baseline_record(
                a,
                {},
                _llm(a.question),
                _nli(tmp_path),
                num_responses=3,
                num_answers=2,
                num_questions=1,
                semantic_entropy=False,
            )
        )
        main.add(
            {
                "answer_id": answer_id(a),
                "sentences": [{"statement": TRUE_S}, {"statement": FALSE_S}],
            }
        )
    writer.flush()
    main.flush()
    records = list(read_records(tmp_path / "base"))
    rows = aligned_rows(records, list(reversed(list(read_records(tmp_path / "main")))))
    assert rows[0][0] == answer_id(answers[-1])  # main run's order wins
    result = score_method(rows, selfcheck_scores)
    assert result["metrics"]["auroc"] == pytest.approx(1.0)
    assert result["num_scored"] == 8 and result["num_missing"] == 0
    assert "historical_oracle_threshold_f1" in result
    assert cost(records)["llm_calls"] == 4


def test_mismatched_sentences_are_refused(tmp_path: Path) -> None:
    record = baseline_record(
        _answer(),
        {},
        _llm(),
        _nli(tmp_path),
        num_responses=3,
        num_answers=2,
        num_questions=1,
        semantic_entropy=False,
    )
    main = {"answer_id": record["answer_id"], "sentences": [{"statement": "Other."}]}
    with pytest.raises(ValueError, match="differ"):
        aligned_rows([record], [main])
