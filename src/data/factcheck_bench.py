"""Factcheck-Bench (Wang et al., 2024, Findings of EMNLP; github.com/yuxiaw/Factcheck-GPT,
Apache-2.0): 94 ChatGPT responses, each split into sentences, each sentence decontextualised by
annotators and split into claims. Labels exist at three levels:

    response_factuality         True / False / "NA"
    sentence_factuality_label   True / False / "NA" (NA = sentence not check-worthy)
    claims_factuality_label     True / False / "unknown", one per claim

The primary unit here is the sentence (the same unit as FELM segments): check-worthy sentences
with a True/False label are kept, "NA" sentences are dropped. The annotators' `decontext` text is
the sentence's stand-alone version (`Answer.rewrites`), playing the role our LLM rewriting plays
for FELM -- and matching how BTProp used this benchmark ("FactCheckGPT"). Claim-level labels are
available through `load_factcheck_claims` for a native-granularity analysis.

File: factcheck-GPT-benchmark.jsonl, downloaded into data/factcheck-bench/ (gitignored).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.data.answers import Answer, make_answer_id

DATA_URL = (
    "https://raw.githubusercontent.com/yuxiaw/Factcheck-GPT/main/factcheck-GPT-benchmark.jsonl"
)
DEFAULT_PATH = Path("data/factcheck-bench/factcheck-GPT-benchmark.jsonl")


def ensure_downloaded(path: Path = DEFAULT_PATH) -> Path:
    if not path.exists():
        import urllib.request

        path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(DATA_URL, path)
    return path


def _records(path: Path | None) -> list[dict[str, Any]]:
    with ensure_downloaded(path or DEFAULT_PATH).open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def _ordered_sentences(record: dict[str, Any]) -> list[dict[str, Any]]:
    """sentence1, sentence2, ... in numeric order (keys are not guaranteed sorted)."""
    items = record["sentences"].items()
    return [s for _, s in sorted(items, key=lambda kv: int(kv[0].removeprefix("sentence")))]


def load_factcheck_bench(path: Path | None = None) -> list[Answer]:
    answers = []
    for record in _records(path):
        segments: list[tuple[str, bool]] = []
        rewrites: dict[str, str] = {}
        for s in _ordered_sentences(record):
            label = s["sentence_factuality_label"]
            if not isinstance(label, bool):  # "NA": not check-worthy
                continue
            text = s["text"].strip()
            segments.append((text, label))
            decontext = (s.get("decontext") or "").strip()
            if decontext and decontext != text:
                rewrites[text] = decontext
        if segments:
            answers.append(
                Answer(
                    answer_id=make_answer_id(record["prompt"], record["response"]),
                    question=record["prompt"],
                    response=record["response"],
                    segments=segments,
                    domain="factcheck-bench",
                    source="factcheck-gpt",
                    rewrites=rewrites,
                )
            )
    return answers


@dataclass(frozen=True)
class Claim:
    answer_id: str
    sentence_index: int  # position among ALL sentences of the response, NA ones included
    text: str
    label: bool


def load_factcheck_claims(path: Path | None = None) -> list[Claim]:
    """Claim-level labels; "unknown" claims are dropped."""
    claims = []
    for record in _records(path):
        aid = make_answer_id(record["prompt"], record["response"])
        for k, s in enumerate(_ordered_sentences(record)):
            for text, label in zip(s["claims"], s["claims_factuality_label"], strict=True):
                if isinstance(label, bool):
                    claims.append(Claim(aid, k, str(text).strip(), label))
    return claims
