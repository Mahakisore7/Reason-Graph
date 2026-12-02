"""Freezes the result files behind a set of reported numbers into results/frozen/<name>/,
with a manifest: SHA-256 of every file, the code commit, the models, the dataset file's hash,
the fit/test answer IDs, a digest of the LLM cache, and the known gaps (D38).

The frozen folder is committed on purpose; results/*.json stays out of git.

Usage: python scripts/freeze_artifacts.py --name pilot-2026-12
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
from dataclasses import asdict, dataclass
from datetime import date
from pathlib import Path
from typing import Any

from scripts.fit_emission_model import (
    FIT_FRACTION,
    SPLIT_SEED,
    FelmAnswer,
    load_felm_science_answers,
    split_answers,
)

RUN = "meta-llama-3-8b-instruct"
PILOT_FILES = [
    f"felm_science_standalone_{RUN}.json",
    f"emission_model_felm_science_{RUN}-standalone.json",
    f"felm_science_auroc_{RUN}-standalone.json",
    f"felm_science_graph_{RUN}-standalone.json",
    f"felm_science_graph_{RUN}-standalone-no_contradiction.json",
    f"link_rule_choice_{RUN}-standalone.json",
    f"felm_science_surrogate_{RUN}-standalone.json",
    f"felm_science_metrics_{RUN}-standalone.json",
    f"comparisons_{RUN}-standalone.json",
    "loopiness_study.json",
]
PILOT_GAPS = [
    "NLI class probabilities were not saved; only argmax labels (replayable from the cache).",
    "Sampled answers are in llm_cache/ but were not exported with the trees.",
    "Token counts and timings were not recorded.",
    "Trees are depth 1; the base paper uses depth 2.",
    "The test half has been looked at more than once during development (D28).",
    "Emission models are fitted on human labels of the fit half.",
]


@dataclass(frozen=True)
class ArtifactEntry:
    path: str
    sha256: str
    bytes: int


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def cache_digest(folder: Path) -> tuple[int, str]:
    """(number of files, SHA-256 over the sorted (name, file hash) pairs). Changes if any cache
    entry is added, removed or altered."""
    files = sorted(folder.glob("*.json"))
    digest = hashlib.sha256()
    for f in files:
        digest.update(f"{f.name}:{sha256_file(f)}\n".encode())
    return len(files), digest.hexdigest()


def answer_id(answer: FelmAnswer) -> str:
    """Stable ID for a FELM answer: FELM has no answer IDs of its own."""
    return hashlib.sha256((answer.question + "\x00" + answer.response).encode()).hexdigest()[:16]


def split_ids(answers: list[FelmAnswer]) -> tuple[list[str], list[str]]:
    """Answer IDs of the fit and test halves, using exactly the experiment's split."""
    by_segments = {id(a.segments): answer_id(a) for a in answers}
    fit, test = split_answers([a.segments for a in answers], FIT_FRACTION, SPLIT_SEED)
    return [by_segments[id(r)] for r in fit], [by_segments[id(r)] for r in test]


def git_commit() -> str:
    return subprocess.run(
        ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
    ).stdout.strip()


def freeze(
    name: str, source: Path, files: list[str], cache: Path, out_root: Path
) -> dict[str, Any]:
    out = out_root / name
    out.mkdir(parents=True, exist_ok=True)
    entries = []
    for f in files:
        src = source / f
        if not src.exists():
            raise FileNotFoundError(f"missing result file {src}")
        shutil.copy2(src, out / f)
        entries.append(ArtifactEntry(f, sha256_file(out / f), (out / f).stat().st_size))

    from huggingface_hub import hf_hub_download

    felm_path = Path(
        hf_hub_download(repo_id="hkust-nlp/felm", filename="all.jsonl", repo_type="dataset")
    )
    fit_ids, test_ids = split_ids(load_felm_science_answers())
    num_cache, cache_sha = cache_digest(cache)

    manifest: dict[str, Any] = {
        "name": name,
        "created": date.today().isoformat(),
        "git_commit": git_commit(),
        "llm": "NousResearch/Meta-Llama-3-8B-Instruct",
        "nli": "cross-encoder/nli-deberta-v3-large",
        "dataset": "hkust-nlp/felm all.jsonl, domain=science",
        "dataset_sha256": sha256_file(felm_path),
        "split": {"fit_fraction": FIT_FRACTION, "seed": SPLIT_SEED, "unit": "answer"},
        "fit_answer_ids": fit_ids,
        "test_answer_ids": test_ids,
        "cache_files": num_cache,
        "cache_sha256": cache_sha,
        "results": [asdict(e) for e in entries],
        "known_gaps": PILOT_GAPS,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", default="pilot-2026-12")
    args = parser.parse_args()
    manifest = freeze(
        args.name, Path("results"), PILOT_FILES, Path("llm_cache"), Path("results/frozen")
    )
    print(f"Froze {len(manifest['results'])} files into results/frozen/{args.name}/")
    print(
        f"fit answers {len(manifest['fit_answer_ids'])}, "
        f"test answers {len(manifest['test_answer_ids'])}"
    )
    print(f"cache: {manifest['cache_files']} files, sha256 {manifest['cache_sha256']}")


if __name__ == "__main__":
    main()
