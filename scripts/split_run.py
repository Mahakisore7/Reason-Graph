"""Splits a generation run (e.g. --split all) into fit and test runs by answer ID, using the
frozen split (results/frozen/pilot-2026-12/manifest.json), so the analysis scripts can fit on one
half and evaluate on the other. Records are copied unchanged into new checksummed shards.

Usage: python scripts/split_run.py results/shards/r2-felm-science-d2
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.artifacts.shards import ShardWriter, read_meta, read_records

MANIFEST = Path("results/frozen/pilot-2026-12/manifest.json")


def split_run(run: Path, fit_ids: set[str], test_ids: set[str]) -> dict[str, int]:
    meta = read_meta(run)
    writers = {
        part: ShardWriter(
            run.parent / f"{run.name}-{part}", {**meta, "split": part, "split_from": run.name}
        )
        for part in ("fit", "test")
    }
    counts = {"fit": 0, "test": 0, "unassigned": 0}
    for record in read_records(run):
        part = (
            "fit"
            if record["answer_id"] in fit_ids
            else "test"
            if record["answer_id"] in test_ids
            else None
        )
        if part is None:
            counts["unassigned"] += 1
            continue
        if record["answer_id"] not in writers[part].completed():
            writers[part].add(record)
        counts[part] += 1
    for w in writers.values():
        w.flush()
    return counts


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    counts = split_run(args.run, set(manifest["fit_answer_ids"]), set(manifest["test_answer_ids"]))
    print(counts)


if __name__ == "__main__":
    main()
