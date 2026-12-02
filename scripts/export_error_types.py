"""Exports the false sentences that have sampled answers to a blind sheet for error-type
labelling (docs/error-type-rubric.md): claim, key question and the samples -- no entropy, no
model scores, no cluster ids. Reads the output of scripts/se_coverage.py.

Usage: python scripts/export_error_types.py --se results/se_pilot_<run>.json
"""

from __future__ import annotations

import argparse
import csv
import json
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

COLUMNS = ["answer_id", "index", "claim", "question", "samples", "error_type", "notes"]


def error_type_rows(sentences: Iterable[Mapping[str, Any]]) -> list[list[str]]:
    rows = []
    for s in sentences:
        if s["label"] or not s.get("samples"):
            continue
        rows.append(
            [
                str(s["answer_id"]),
                str(s["index"]),
                str(s["statement"]),
                str(s["question"]),
                " || ".join(str(x) for x in s["samples"]),
                "",
                "",
            ]
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--se", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("results/annotation/error_types.csv"))
    args = parser.parse_args()
    data = json.loads(args.se.read_text(encoding="utf-8"))
    rows = error_type_rows(data["sentences"])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(COLUMNS)
        writer.writerows(rows)
    print(f"Wrote {len(rows)} false sentences with samples to {args.out}")


if __name__ == "__main__":
    main()
