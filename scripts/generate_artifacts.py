"""Generation phase of "generate once, score many times" (Phase 10): for every answer, build every
sentence's belief tree and save EVERYTHING later experiments need -- trees, confidences, every
LLM call with its samples, tokens and seconds, and NLI class probabilities for every tree edge
and for both directions of every sentence pair in the answer -- as checksummed, resumable shards.
Scoring then runs from shards on any CPU (scripts/replay_from_shards.py).

With --offline it replays saved LLM answers only (the pilot: no GPU needed; NLI still runs once
and is cached in nli_cache/). With --hf-repo each finished shard is uploaded at once.

Usage:
    python scripts/generate_artifacts.py --backend hf --standalone --split test --offline
    python scripts/generate_artifacts.py --backend hf --standalone --split all --max-depth 2 \\
        --hf-repo <user>/reason-graph-artifacts
"""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from scripts.backends import PIPELINE_VERSION, add_backend_args, make_backend
from scripts.fit_emission_model import (
    FIT_FRACTION,
    SPLIT_SEED,
    add_standalone_arg,
    load_standalone,
)
from src.artifacts.records import SCHEMA_VERSION, nli_to_list, tree_to_dict
from src.artifacts.shards import ShardWriter
from src.data import (
    DATASET_DESCRIPTIONS,
    DATASETS,
    LOCAL_DATASETS,
    Answer,
    load_dataset,
    split_answers_by_id,
)
from src.llm.recording import RecordingLLMClient
from src.tree.builder import build_belief_tree
from src.tree.nli_cache import CachedNLI
from src.tree.nli_labeler import CrossEncoderDirectionalNLI, NLIRelationshipLabeler

NLI_MODEL = "cross-encoder/nli-deberta-v3-large"


def git_commit() -> str:
    result = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True)
    return result.stdout.strip() or "unknown"


def select_answers(answers: list[Answer], split: str) -> list[Answer]:
    """The answer-level split (src.data.split_answers_by_id; identical to the pilot's split on
    FELM-Science)."""
    if split == "all":
        return answers
    fit_ids, test_ids = split_answers_by_id(answers, FIT_FRACTION, SPLIT_SEED)
    wanted = set(fit_ids if split == "fit" else test_ids)
    return [a for a in answers if a.answer_id in wanted]


def select_by_ids(answers: list[Answer], ids_file: Path, part: str) -> list[Answer]:
    """Answers listed under `<part>_answer_ids` in a split file (results/protocol/splits/ or a
    frozen manifest), in the file's order."""
    ids = json.loads(ids_file.read_text(encoding="utf-8"))[f"{part}_answer_ids"]
    by_id = {a.answer_id: a for a in answers}
    missing = [i for i in ids if i not in by_id]
    if missing:
        raise SystemExit(f"{len(missing)} IDs from {ids_file} are not in the dataset")
    return [by_id[i] for i in ids]


def load_rewrites(args: argparse.Namespace, run_name: str) -> dict[str, str]:
    """LLM stand-alone rewrites: --standalone-file if given, else (FELM-Science) the default
    file written by scripts/decontextualize_felm.py. Rewrites shipped by the dataset itself
    (Factcheck-Bench's human decontextualisation) are applied per answer in answer_record."""
    if args.standalone_file:
        data: dict[str, str] = json.loads(Path(args.standalone_file).read_text(encoding="utf-8"))[
            "rewrites"
        ]
        return data
    if args.standalone and args.dataset == "felm-science":
        return load_standalone(args, run_name) or {}
    if args.standalone and args.dataset.startswith("felm-"):
        raise SystemExit(
            f"--standalone for {args.dataset} needs --standalone-file (run "
            f"scripts/decontextualize_felm.py --dataset {args.dataset} first)"
        )
    return {}


def answer_record(
    answer: Answer,
    rewrites: dict[str, str],
    llm: RecordingLLMClient,
    nli: CachedNLI,
    *,
    max_depth: int,
    max_nodes: int | None,
    use_dataset_rewrites: bool = False,
) -> dict[str, Any]:
    start = time.perf_counter()
    nli.log.clear()
    rewrites = {**answer.rewrites, **rewrites} if use_dataset_rewrites else rewrites
    labeler = NLIRelationshipLabeler(nli)
    sentences = [
        {
            "index": k,
            "original": original,
            "statement": rewrites.get(original, original),
            "rewritten": rewrites.get(original, original) != original,
            "label": label,
        }
        for k, (original, label) in enumerate(answer.segments)
    ]
    statements = [str(s["statement"]) for s in sentences]

    trees: list[dict[str, Any] | None] = []
    failures: list[str] = []
    for k, statement in enumerate(statements):
        try:
            tree = build_belief_tree(
                llm, labeler, statement, max_depth=max_depth, max_nodes=max_nodes
            )
            trees.append(tree_to_dict(tree))
        except Exception as error:  # recorded, never dropped (plan §5)
            trees.append(None)
            failures.append(f"sentence {k}: {type(error).__name__}: {error}")

    pairs = [(i, j) for i in range(len(statements)) for j in range(i + 1, len(statements))]
    directional = [(statements[i], statements[j]) for i, j in pairs]
    directional += [(statements[j], statements[i]) for i, j in pairs]
    nli.prefetch(directional)
    for premise, hypothesis in directional:
        nli.probabilities(premise, hypothesis)

    return {
        "answer_id": answer.answer_id,
        "question": answer.question,
        "sentences": sentences,
        "trees": trees,
        "nli": nli_to_list(nli.log),
        "cross_pairs": [list(p) for p in pairs],
        "failures": failures,
        "seconds": time.perf_counter() - start,
    }


def make_uploader(repo: str, run_id: str) -> Any:
    from huggingface_hub import HfApi

    api = HfApi()

    def upload(path: Path) -> None:
        for file in (path, path.parent / "index.json", path.parent / "run.json"):
            api.upload_file(
                path_or_fileobj=str(file),
                path_in_repo=f"{run_id}/{file.name}",
                repo_id=repo,
                repo_type="dataset",
            )

    return upload


def main() -> None:
    parser = argparse.ArgumentParser()
    add_backend_args(parser)
    add_standalone_arg(parser)
    parser.add_argument("--dataset", choices=DATASETS + LOCAL_DATASETS, default="felm-science")
    parser.add_argument(
        "--standalone-file", default=None, help="rewrites JSON from decontextualize_felm.py"
    )
    parser.add_argument("--split", choices=("fit", "test", "all"), default="test")
    parser.add_argument(
        "--ids-file", type=Path, default=None, help="split file; overrides --split's own split"
    )
    parser.add_argument("--max-depth", type=int, default=1)
    parser.add_argument("--max-nodes", type=int, default=None)
    parser.add_argument("--stage", default="felm-eval", help="LLM cache stage tag")
    parser.add_argument("--limit", type=int, default=None, help="only the first N answers")
    parser.add_argument("--shard-size", type=int, default=10)
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--hf-repo", default=None, help="upload each shard to this HF dataset")
    args = parser.parse_args()
    backend = make_backend(args)

    run_id = args.run_id or (
        f"{args.dataset}-{args.split}-{backend.run_name}-d{args.max_depth}"
        + ("-standalone" if args.standalone else "")
    )
    meta = {
        "run_id": run_id,
        "schema_version": SCHEMA_VERSION,
        "dataset": DATASET_DESCRIPTIONS[args.dataset],
        "split": args.split,
        "llm": backend.model,
        "confidence_method": backend.confidence_method,
        "nli": NLI_MODEL,
        "prompt_version": PIPELINE_VERSION,
        "cache_stage": args.stage,
        "max_depth": args.max_depth,
        "max_nodes": args.max_nodes,
        "standalone": bool(args.standalone),
    }
    if args.standalone_file:  # only when used, so earlier run.json files still match on resume
        meta["standalone_file"] = Path(args.standalone_file).name
    if args.ids_file:
        meta["ids_file"] = args.ids_file.name
    run_dir = Path("results/shards") / run_id
    on_shard = make_uploader(args.hf_repo, run_id) if args.hf_repo else None
    writer = ShardWriter(run_dir, meta, shard_size=args.shard_size, on_shard=on_shard)
    # Provenance that may differ between resumed sessions lives outside the run identity.
    (run_dir / f"session-{datetime.now(UTC):%Y%m%dT%H%M%S}.txt").write_text(
        f"git_commit={git_commit()}\n", encoding="utf-8"
    )

    dataset = load_dataset(args.dataset)
    if args.ids_file and args.split != "all":
        answers = select_by_ids(dataset, args.ids_file, args.split)[: args.limit]
    else:
        answers = select_answers(dataset, args.split)[: args.limit]
    rewrites = load_rewrites(args, backend.run_name)
    llm = RecordingLLMClient(backend.cached(args.stage))
    nli = CachedNLI(CrossEncoderDirectionalNLI(NLI_MODEL), Path("nli_cache"), NLI_MODEL)

    done = writer.completed()
    print(f"{run_id}: {len(answers)} answers, {len(done)} already in shards")
    for n, answer in enumerate(answers):
        if answer.answer_id in done:
            continue
        record = answer_record(
            answer,
            rewrites,
            llm,
            nli,
            max_depth=args.max_depth,
            max_nodes=args.max_nodes,
            use_dataset_rewrites=bool(args.standalone),
        )
        writer.add(record)
        nodes = sum(len(t["nodes"]) for t in record["trees"] if t)
        print(
            f"  {n + 1}/{len(answers)}: {len(record['sentences'])} sentences, {nodes} nodes, "
            f"{len(record['failures'])} failures, {record['seconds']:.1f}s"
        )
    writer.flush()
    print(f"Done: results/shards/{run_id}/")


if __name__ == "__main__":
    main()
