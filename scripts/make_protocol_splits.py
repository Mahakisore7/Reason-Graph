"""Writes the locked split files for the held-out datasets (docs/protocol.md, item 2).

For each held-out dataset: development (`fit_answer_ids`) and test (`test_answer_ids`) halves from
src.data.split_answers_by_id (fit fraction 0.5, seed 42 -- the pilot's rule), plus
`excluded_answer_ids`: answers whose question also appears in FELM-Science, our development
benchmark. Excluded answers are left out of both halves and of every held-out analysis.

The keys match results/frozen/pilot-2026-12/manifest.json, so scripts/split_run.py --manifest
accepts these files unchanged.

Usage: python scripts/make_protocol_splits.py   (writes results/protocol/splits/<dataset>.json)
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from src.data import Answer, load_dataset, split_answers_by_id

HELD_OUT = ("felm-wk", "factcheck-bench")
DEVELOPMENT = "felm-science"
FIT_FRACTION = 0.5
SPLIT_SEED = 42
OUT_DIR = Path("results/protocol/splits")


def normalise(question: str) -> str:
    return " ".join(question.lower().split())


def overlapping(answers: list[Answer], development: list[Answer]) -> list[str]:
    seen = {normalise(a.question) for a in development}
    return [a.answer_id for a in answers if normalise(a.question) in seen]


def split_file(name: str, answers: list[Answer], excluded: list[str]) -> dict[str, object]:
    kept = [a for a in answers if a.answer_id not in set(excluded)]
    fit_ids, test_ids = split_answers_by_id(kept, FIT_FRACTION, SPLIT_SEED)
    by_id = {a.answer_id: a for a in kept}

    def counts(ids: list[str]) -> dict[str, int]:
        segments = [label for i in ids for _, label in by_id[i].segments]
        return {
            "answers": len(ids),
            "answers_with_error": sum(by_id[i].has_error for i in ids),
            "segments": len(segments),
            "false_segments": sum(not label for label in segments),
        }

    all_ids = sorted(a.answer_id for a in answers)
    return {
        "dataset": name,
        "rule": {
            "function": "src.data.split_answers_by_id",
            "fit_fraction": FIT_FRACTION,
            "seed": SPLIT_SEED,
        },
        "all_answer_ids_sha256": hashlib.sha256("\n".join(all_ids).encode()).hexdigest(),
        "excluded_answer_ids": sorted(excluded),
        "excluded_reason": f"question also appears in {DEVELOPMENT} (development data)",
        "fit_answer_ids": fit_ids,
        "test_answer_ids": test_ids,
        "counts": {
            "fit": counts(fit_ids),
            "test": counts(test_ids),
            "all": counts(fit_ids + test_ids),
        },
    }


def main() -> None:
    development = load_dataset(DEVELOPMENT)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for name in HELD_OUT:
        answers = load_dataset(name)
        data = split_file(name, answers, overlapping(answers, development))
        path = OUT_DIR / f"{name}.json"
        path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
        print(f"{name}: excluded {len(data['excluded_answer_ids'])}, counts {data['counts']}")
        print(f"Wrote {path}")


if __name__ == "__main__":
    main()
