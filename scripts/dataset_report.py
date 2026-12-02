"""Counts per dataset and split: answers, segments, false segments, answers with an error, and
segments with a stand-alone version shipped by the dataset. Writes results/dataset_report.json.

Usage: python scripts/dataset_report.py [--fit-fraction 0.5] [--seed 42]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from src.data import DATASETS, load_dataset, split_answers_by_id
from src.data.answers import Answer


def counts(answers: list[Answer]) -> dict[str, Any]:
    segments = [label for a in answers for _, label in a.segments]
    return {
        "answers": len(answers),
        "answers_with_error": sum(a.has_error for a in answers),
        "segments": len(segments),
        "false_segments": segments.count(False),
        "false_rate": segments.count(False) / len(segments) if segments else 0.0,
        "dataset_rewrites": sum(len(a.rewrites) for a in answers),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fit-fraction", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    report: dict[str, Any] = {}
    for name in DATASETS:
        answers = load_dataset(name)
        fit, test = split_answers_by_id(answers, args.fit_fraction, args.seed)
        by_id = {a.answer_id: a for a in answers}
        report[name] = {
            "all": counts(answers),
            "fit": counts([by_id[i] for i in fit]),
            "test": counts([by_id[i] for i in test]),
        }
    print(
        f"{'dataset':<16} {'split':<5} {'answers':>7} {'w/ error':>8} {'segments':>8} {'false':>6}"
    )
    for name, splits in report.items():
        for split, c in splits.items():
            print(
                f"{name:<16} {split:<5} {c['answers']:>7} {c['answers_with_error']:>8} "
                f"{c['segments']:>8} {c['false_segments']:>6}"
            )
    out = Path("results/dataset_report.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
