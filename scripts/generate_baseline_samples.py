"""Generation for the sampling baselines (Phase 14), saved as shards like generate_artifacts.py:

    SelfCheckGPT   N responses (default 10, temperature 1.0) from the verifier to the original
                   FELM question, and NLI probabilities of every (response, sentence) pair.
    Semantic       per sentence, questions whose answer is the claim's key fact
    entropy        (claim_questions_prompt), and M answers to each (default 10, temperature 1.0).
                   Clustering happens at scoring time (src.uncertainty, another branch).

Sentences are the same statements the main run scored (stand-alone rewrites with --standalone),
so baseline scores line up with ours sentence by sentence.

Usage:
    python scripts/generate_baseline_samples.py --backend hf --standalone --split test \\
        [--offline] [--hf-repo <user>/reason-graph-artifacts]
"""

from __future__ import annotations

import argparse
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from scripts.backends import PIPELINE_VERSION, add_backend_args, make_backend
from scripts.fit_emission_model import FelmAnswer, add_standalone_arg
from scripts.generate_artifacts import (
    NLI_MODEL,
    git_commit,
    load_rewrites,
    make_uploader,
    select_answers,
)
from src.artifacts.records import SCHEMA_VERSION, nli_to_list
from src.artifacts.shards import ShardWriter
from src.data import DATASET_DESCRIPTIONS, DATASETS, Answer, load_dataset
from src.data.answers import make_answer_id
from src.llm.prompts import claim_questions_prompt, selfcheck_response_prompt
from src.llm.recording import RecordingLLMClient
from src.tree.nli_cache import CachedNLI
from src.tree.nli_labeler import CrossEncoderDirectionalNLI

TEMPERATURE = 1.0
MAX_TOKENS_RESPONSE = 400
MAX_TOKENS_ANSWER = 60


def parse_questions(output: str, limit: int) -> list[str]:
    """'Question 1: ...' lines, in order, at most `limit`."""
    questions = []
    for line in output.split("\n"):
        stripped = line.strip().replace("*", "")
        if stripped.lower().startswith("question") and ":" in stripped:
            text = stripped.split(":", 1)[1].strip()
            if text:
                questions.append(text)
    return questions[:limit]


def baseline_record(
    answer: FelmAnswer | Answer,
    rewrites: dict[str, str],
    llm: RecordingLLMClient,
    nli: CachedNLI,
    *,
    num_responses: int,
    num_answers: int,
    num_questions: int,
    semantic_entropy: bool = True,
) -> dict[str, Any]:
    start = time.perf_counter()
    nli.log.clear()
    mark = llm.mark()
    sentences = [
        {"index": k, "statement": rewrites.get(original, original), "label": label}
        for k, (original, label) in enumerate(answer.segments)
    ]
    failures: list[str] = []

    responses = llm.complete_samples(
        selfcheck_response_prompt(answer.question),
        num_responses,
        max_tokens=MAX_TOKENS_RESPONSE,
        temperature=TEMPERATURE,
    )
    pairs = [(r, str(s["statement"])) for s in sentences for r in responses]
    nli.prefetch(pairs)
    selfcheck_nli = [
        [nli.probabilities(r, str(s["statement"])) for r in responses] for s in sentences
    ]

    claim_questions: list[list[dict[str, Any]]] = []
    if semantic_entropy:
        for s in sentences:
            items = []
            try:
                output = llm.complete(claim_questions_prompt(str(s["statement"])), max_tokens=200)
                for q in parse_questions(output, num_questions):
                    answers = llm.complete_samples(
                        q, num_answers, max_tokens=MAX_TOKENS_ANSWER, temperature=TEMPERATURE
                    )
                    items.append({"question": q, "answers": list(answers)})
            except Exception as error:  # recorded, never dropped
                failures.append(f"sentence {s['index']}: {type(error).__name__}: {error}")
            claim_questions.append(items)

    return {
        "answer_id": make_answer_id(answer.question, answer.response),
        "question": answer.question,
        "sentences": sentences,
        "responses": list(responses),
        "selfcheck_nli": selfcheck_nli,  # [sentence][response] -> NLI probs
        "claim_questions": claim_questions,  # [sentence] -> [{question, answers}]
        "nli": nli_to_list(nli.log),
        "calls": [c.to_dict() for c in llm.since(mark)],
        "failures": failures,
        "seconds": time.perf_counter() - start,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    add_backend_args(parser)
    add_standalone_arg(parser)
    parser.add_argument("--dataset", choices=DATASETS, default="felm-science")
    parser.add_argument(
        "--standalone-file", default=None, help="rewrites JSON from decontextualize_felm.py"
    )
    parser.add_argument("--split", choices=("fit", "test", "all"), default="test")
    parser.add_argument("--responses", type=int, default=10)
    parser.add_argument("--answers", type=int, default=10)
    parser.add_argument("--questions", type=int, default=1, help="claim questions per sentence")
    parser.add_argument("--no-semantic-entropy", action="store_true")
    parser.add_argument("--stage", default="baselines", help="LLM cache stage tag")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--shard-size", type=int, default=10)
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--hf-repo", default=None)
    args = parser.parse_args()
    backend = make_backend(args)

    run_id = args.run_id or (
        f"baselines-{args.dataset}-{args.split}-{backend.run_name}"
        + ("-standalone" if args.standalone else "")
    )
    meta = {
        "run_id": run_id,
        "schema_version": SCHEMA_VERSION,
        "kind": "baseline-samples",
        "dataset": DATASET_DESCRIPTIONS[args.dataset],
        "split": args.split,
        "llm": backend.model,
        "nli": NLI_MODEL,
        "prompt_version": PIPELINE_VERSION,
        "cache_stage": args.stage,
        "temperature": TEMPERATURE,
        "responses": args.responses,
        "answers": args.answers,
        "questions": args.questions,
        "semantic_entropy": not args.no_semantic_entropy,
        "standalone": bool(args.standalone),
    }
    if args.standalone_file:  # only when used, so earlier run.json files still match on resume
        meta["standalone_file"] = Path(args.standalone_file).name
    run_dir = Path("results/shards") / run_id
    on_shard = make_uploader(args.hf_repo, run_id) if args.hf_repo else None
    writer = ShardWriter(run_dir, meta, shard_size=args.shard_size, on_shard=on_shard)
    (run_dir / f"session-{datetime.now(UTC):%Y%m%dT%H%M%S}.txt").write_text(
        f"git_commit={git_commit()}\n", encoding="utf-8"
    )

    answers = select_answers(load_dataset(args.dataset), args.split)[: args.limit]
    llm_rewrites = load_rewrites(args, backend.run_name)
    llm = RecordingLLMClient(backend.cached(args.stage))
    nli = CachedNLI(CrossEncoderDirectionalNLI(NLI_MODEL), Path("nli_cache"), NLI_MODEL)

    done = writer.completed()
    print(f"{run_id}: {len(answers)} answers, {len(done)} already in shards")
    for n, answer in enumerate(answers):
        if make_answer_id(answer.question, answer.response) in done:
            continue
        # Same statements as generate_artifacts.answer_record scores.
        rewrites = {**answer.rewrites, **llm_rewrites} if args.standalone else llm_rewrites
        record = baseline_record(
            answer,
            rewrites,
            llm,
            nli,
            num_responses=args.responses,
            num_answers=args.answers,
            num_questions=args.questions,
            semantic_entropy=not args.no_semantic_entropy,
        )
        writer.add(record)
        print(
            f"  {n + 1}/{len(answers)}: {len(record['sentences'])} sentences, "
            f"{len(record['failures'])} failures, {record['seconds']:.1f}s"
        )
    writer.flush()
    print(f"Done: {run_dir}/")


if __name__ == "__main__":
    main()
