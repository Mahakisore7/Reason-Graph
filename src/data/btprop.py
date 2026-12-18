"""The BTProp authors' preprocessed FELM-Science file (D63): 125 answers whose segments the authors
already rewrote to stand alone (`segmented_response`), with one label per segment.

The file was sent to us privately and must stay out of the repository: keep it in
data/btprop-authors/ (gitignored) or, on Kaggle, in a private dataset. Two pairs of answers share
the question and the response, so the answer ID comes from the authors' own index.
"""

from __future__ import annotations

import json
from pathlib import Path

from src.data.answers import Answer

DEFAULT_PATH = Path("data/btprop-authors/felm_science_preprocess.json")


def load_btprop_felm_science(path: Path | None = None) -> list[Answer]:
    path = path or DEFAULT_PATH
    if not path.exists():
        raise SystemExit(f"{path} not found: it comes from the BTProp authors, on request (D63)")
    answers = []
    for record in json.loads(path.read_text(encoding="utf-8")):
        segments = [
            (str(s).strip(), bool(y))
            for s, y in zip(record["segmented_response"], record["labels"], strict=True)
        ]
        answers.append(
            Answer(
                answer_id=f"btprop-{int(record['index']):03d}",
                question=record["prompt"],
                response=record["response"],
                segments=segments,
                domain="science",
                source=str(record.get("source", "")),
            )
        )
    return answers
