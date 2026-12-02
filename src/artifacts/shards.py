"""Checksummed, resumable shards of answer records.

A run directory holds:
    run.json            run metadata (models, dataset, prompt version, seed, depth, commit, ...)
    shard_00000.jsonl   one answer record per line, about `shard_size` answers per file
    index.json          [{"file", "sha256", "answer_ids"}] -- written after each shard

Shards are written atomically (temp file, then rename) and the index is updated last, so a run
killed at any point leaves only complete, listed shards. On restart, answers already in the
index are skipped. `on_shard` is called with each finished shard's path, e.g. to upload it
right away so a lost session loses at most one shard.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

INDEX = "index.json"
RUN_META = "run.json"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _atomic_write(path: Path, text: str) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(text.encode("utf-8"))
    os.replace(tmp, path)


def read_index(run_dir: Path) -> list[dict[str, Any]]:
    path = run_dir / INDEX
    if not path.exists():
        return []
    entries: list[dict[str, Any]] = json.loads(path.read_text(encoding="utf-8"))
    return entries


@dataclass
class ShardWriter:
    run_dir: Path
    meta: Mapping[str, Any]
    shard_size: int = 10
    on_shard: Callable[[Path], None] | None = None
    _buffer: list[dict[str, Any]] = field(default_factory=list, init=False)
    _index: list[dict[str, Any]] = field(default_factory=list, init=False)

    def __post_init__(self) -> None:
        self.run_dir.mkdir(parents=True, exist_ok=True)
        meta_path = self.run_dir / RUN_META
        if meta_path.exists():
            existing = json.loads(meta_path.read_text(encoding="utf-8"))
            if existing != dict(self.meta):
                raise ValueError(f"{meta_path} describes a different run; refusing to mix outputs")
        else:
            _atomic_write(meta_path, json.dumps(dict(self.meta), indent=2))
        self._index = read_index(self.run_dir)

    def completed(self) -> set[str]:
        return {a for entry in self._index for a in entry["answer_ids"]}

    def add(self, record: Mapping[str, Any]) -> None:
        if record["answer_id"] in self.completed():
            raise ValueError(f"answer {record['answer_id']} is already in a shard")
        self._buffer.append(dict(record))
        if len(self._buffer) >= self.shard_size:
            self.flush()

    def flush(self) -> None:
        if not self._buffer:
            return
        path = self.run_dir / f"shard_{len(self._index):05d}.jsonl"
        _atomic_write(path, "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in self._buffer))
        self._index.append(
            {
                "file": path.name,
                "sha256": _sha256(path),
                "answer_ids": [r["answer_id"] for r in self._buffer],
            }
        )
        _atomic_write(self.run_dir / INDEX, json.dumps(self._index, indent=2))
        self._buffer = []
        if self.on_shard is not None:
            self.on_shard(path)


def read_records(run_dir: Path) -> Iterator[dict[str, Any]]:
    """Every answer record of a run, in index order. A shard whose checksum does not match its
    index entry raises instead of being read."""
    for entry in read_index(run_dir):
        path = run_dir / entry["file"]
        if _sha256(path) != entry["sha256"]:
            raise ValueError(f"checksum mismatch in {path}")
        with path.open(encoding="utf-8") as f:
            for line in f:
                yield json.loads(line)


def read_meta(run_dir: Path) -> dict[str, Any]:
    meta: dict[str, Any] = json.loads((run_dir / RUN_META).read_text(encoding="utf-8"))
    return meta
