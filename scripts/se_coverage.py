"""Phase 13.1-13.2: which sentences already have sampled answers, and their discrete semantic
entropy.

Correction generation asks the LLM for the key question behind a statement and samples 5
answers to it (src/tree/strategies.py, correction_strategy). Those samples exist only for
sentences whose tree took the correction path -- a selected subset, reported by label and split;
a missing sample list stays missing (never imputed).

Two sources:
    --run DIR      a shard run (scripts/generate_artifacts.py): samples come from each root's
                   recorded calls.
    --pilot        the pilot directly from llm_cache/ (no shards needed): the question is read
                   from the cached perturb-question response and the samples from the cached
                   complete_samples entry, exactly as the pipeline would replay them.

With --nli (real DeBERTa through nli_cache/) it also clusters the samples and computes entropy,
including 3/4/5-sample subsets. Without it, it reports coverage only. It always writes 30
seeded (question, claim) rows to results/annotation/question_leak.csv for a human check of
whether the generated question leaks the claimed answer.

Usage:
    python scripts/se_coverage.py --pilot --cache-dir llm_cache [--nli]
    python scripts/se_coverage.py --run results/shards/<run_id> [--nli]
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from src.llm.cache import _hash_key
from src.llm.prompts import perturb_question_prompt, support_premises_prompt
from src.tree.nli_labeler import DirectionalNLI
from src.tree.strategies import (
    CORRECTION_ANSWER_TOKENS,
    CORRECTION_QUESTION_TOKENS,
    CORRECTION_SAMPLES,
    CORRECTION_TEMPERATURE,
    parse_key_question,
)
from src.uncertainty.semantic_entropy import cluster_answers, discrete_semantic_entropy

PILOT_TAG = "meta-llama-3-8b-instruct-felm-eval-btprop"
SUBSET_SIZES = (3, 4, 5)


@dataclass
class SentenceSamples:
    answer_id: str
    index: int
    statement: str
    label: bool
    split: str
    question: str | None = None
    samples: list[str] = field(default_factory=list)
    entropy: float | None = None
    entropy_by_size: dict[int, float] = field(default_factory=dict)
    num_clusters: int | None = None
    contradictory: int | None = None

    @property
    def has_samples(self) -> bool:
        return self.question is not None and len(self.samples) > 0


# ---- Finding the samples ---------------------------------------------------------------------


def correction_samples_from_tree(tree: Mapping[str, Any]) -> tuple[str, list[str]] | None:
    """(question, samples) of the root's correction path, from its recorded calls. Premise
    sampling (prompt = support_premises_prompt) is excluded; correction sampling uses the bare
    question as its prompt."""
    root = next(n for n in tree["nodes"] if n["node_id"] == tree["root_id"])
    premise_prompt = support_premises_prompt(root["statement"])
    for call in root.get("calls", []):
        if call["method"] == "complete_samples" and call["prompt"] != premise_prompt:
            return str(call["prompt"]), [str(s) for s in call["result"]]
    return None


def correction_samples_from_cache(
    statement: str, cache_dir: Path, model_tag: str = PILOT_TAG
) -> tuple[str, list[str]] | None:
    """(question, samples) for a statement, read from llm_cache/ entries with the exact keys the
    pipeline uses. None if the statement never took the correction path."""
    question_key = _hash_key(
        model_tag, "complete", perturb_question_prompt(statement), CORRECTION_QUESTION_TOKENS, 0.0
    )
    path = cache_dir / f"{question_key}.json"
    if not path.exists():
        return None
    question = parse_key_question(str(json.loads(path.read_text(encoding="utf-8"))["result"]))
    if not question:
        return None
    samples_key = _hash_key(
        model_tag,
        "complete_samples",
        question,
        CORRECTION_SAMPLES,
        CORRECTION_ANSWER_TOKENS,
        CORRECTION_TEMPERATURE,
    )
    samples_path = cache_dir / f"{samples_key}.json"
    if not samples_path.exists():
        return question, []
    result = json.loads(samples_path.read_text(encoding="utf-8"))["result"]
    return question, [str(s) for s in result]


def sentences_from_records(
    records: Iterable[Mapping[str, Any]], split: str
) -> list[SentenceSamples]:
    out = []
    for record in records:
        for sentence, tree in zip(record["sentences"], record["trees"], strict=True):
            row = SentenceSamples(
                record["answer_id"],
                int(sentence["index"]),
                str(sentence["statement"]),
                bool(sentence["label"]),
                split,
            )
            found = correction_samples_from_tree(tree) if tree else None
            if found:
                row.question, row.samples = found
            out.append(row)
    return out


# ---- Entropy and coverage ----------------------------------------------------------------------


def add_entropy(rows: Sequence[SentenceSamples], nli: DirectionalNLI) -> None:
    for row in rows:
        if not row.has_samples or row.question is None:
            continue
        result = cluster_answers(row.question, row.samples, nli)
        row.entropy = result.entropy
        row.num_clusters = result.num_clusters
        row.contradictory = len(result.contradictory)
        # Subsets reuse the full clustering: the first k samples keep their cluster ids, since
        # clustering only ever compares an answer with earlier cluster representatives.
        row.entropy_by_size = {
            k: discrete_semantic_entropy(result.cluster_ids[:k])
            for k in SUBSET_SIZES
            if k <= len(row.samples)
        }


def coverage(rows: Sequence[SentenceSamples]) -> dict[str, Any]:
    summary: dict[str, Any] = {"sentences": len(rows), "with_samples": 0, "by_split": {}}
    for row in rows:
        split = summary["by_split"].setdefault(row.split, {})
        key = "true" if row.label else "false"
        cell = split.setdefault(key, {"sentences": 0, "with_samples": 0})
        cell["sentences"] += 1
        if row.has_samples:
            cell["with_samples"] += 1
            summary["with_samples"] += 1
    return summary


def write_leak_sheet(
    rows: Sequence[SentenceSamples], path: Path, *, k: int = 30, seed: int = 0
) -> int:
    """Blind sheet: question and claim only, no label or entropy."""
    candidates = [r for r in rows if r.has_samples]
    chosen = random.Random(seed).sample(candidates, min(k, len(candidates)))
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["answer_id", "index", "claim", "question", "leaks_answer (yes/no/unsure)"])
        for r in chosen:
            writer.writerow([r.answer_id, r.index, r.statement, r.question, ""])
    return len(chosen)


# ---- Pilot loading -------------------------------------------------------------------------


def pilot_sentences(cache_dir: Path, split: str) -> list[SentenceSamples]:
    from scripts.fit_emission_model import load_felm_science_answers
    from scripts.freeze_artifacts import answer_id, split_ids

    rewrites: dict[str, str] = json.loads(
        Path(
            "results/frozen/pilot-2026-12/felm_science_standalone_meta-llama-3-8b-instruct.json"
        ).read_text(encoding="utf-8")
    )["rewrites"]
    answers = load_felm_science_answers()
    fit_ids, test_ids = split_ids(answers)
    wanted = {"fit": set(fit_ids), "test": set(test_ids)}
    rows = []
    for answer in answers:
        aid = answer_id(answer)
        which = "fit" if aid in wanted["fit"] else "test"
        if split != "all" and which != split:
            continue
        for k, (original, label) in enumerate(answer.segments):
            statement = rewrites.get(original, original)
            row = SentenceSamples(aid, k, statement, label, which)
            found = correction_samples_from_cache(statement, cache_dir)
            if found:
                row.question, row.samples = found
            rows.append(row)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--run", type=Path)
    source.add_argument("--pilot", action="store_true")
    parser.add_argument("--cache-dir", type=Path, default=Path("llm_cache"))
    parser.add_argument("--split", choices=("fit", "test", "all"), default="test")
    parser.add_argument("--nli", action="store_true", help="cluster with the real NLI model")
    args = parser.parse_args()

    if args.pilot:
        rows = pilot_sentences(args.cache_dir, args.split)
        run_name = f"pilot-{args.split}"
    else:
        from src.artifacts.shards import read_meta, read_records

        meta = read_meta(args.run)
        rows = sentences_from_records(read_records(args.run), str(meta.get("split", "?")))
        run_name = args.run.name

    if args.nli:
        from src.tree.nli_cache import CachedNLI
        from src.tree.nli_labeler import CrossEncoderDirectionalNLI

        model = "cross-encoder/nli-deberta-v3-large"
        add_entropy(rows, CachedNLI(CrossEncoderDirectionalNLI(model), Path("nli_cache"), model))

    summary = coverage(rows)
    print(json.dumps(summary, indent=2))
    leak = write_leak_sheet(rows, Path("results/annotation/question_leak.csv"))
    print(f"Wrote {leak} rows to results/annotation/question_leak.csv")

    out = Path(f"results/se_pilot_{run_name}.json")
    out.write_text(
        json.dumps(
            {"coverage": summary, "nli": bool(args.nli), "sentences": [asdict(r) for r in rows]},
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
