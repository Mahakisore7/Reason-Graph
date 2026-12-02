"""FELM (Chen et al., 2023; hkust-nlp/felm, CC BY-NC-SA 4.0): ChatGPT answers split into
segments, each labelled true/false by annotators. Domains in all.jsonl: "science", "wk" (world
knowledge), "math", "reasoning", "writing_rec".

The cleaning rules are the ones the FELM-Science pilot used (D26): non-claims (under 4 words) and
list openers are dropped, and word-for-word duplicate answers are kept once.
"""

from __future__ import annotations

import json
import re

from src.data.answers import Answer, make_answer_id

DOMAINS = ("science", "wk", "math", "reasoning", "writing_rec")

# FELM's segmenter sometimes emits non-claims as their own segment -- bare list numbers
# ("2."), filler ("Sure!", "Regenerate response"), single list items ("Mud."). On inspection
# all 64 science segments under 4 words are like this, all labelled true; real claims start at
# ~5 words ("This is known as unihemispheric sleep.").
MIN_WORDS = 4
# List openers: "Sure, here are some papers on summarization:\n\n1." -- an intro plus the first
# list number, not a claim. All 14 in the science data are labelled true; the LLM rightly rates
# them as not-true, which taught the calibration table that low confidence means true. Some
# segments contain a literal backslash-n instead of a real newline, so both are matched. A line
# break before the number is required, so "The ratio is 3:1." is not mistaken for one.
_LIST_OPENER = re.compile(r":[ \t]*(\n|\\n)(\s|\\n)*\d+[.)]?\s*$")


def is_claim(segment: str) -> bool:
    """False for segments that aren't checkable statements: too short, or a list opener."""
    return len(segment.split()) >= MIN_WORDS and not _LIST_OPENER.search(segment)


def felm_path() -> str:
    from huggingface_hub import hf_hub_download

    return str(hf_hub_download(repo_id="hkust-nlp/felm", filename="all.jsonl", repo_type="dataset"))


def load_felm(domain: str, path: str | None = None) -> list[Answer]:
    if domain not in DOMAINS:
        raise ValueError(f"unknown FELM domain {domain!r}; expected one of {DOMAINS}")
    answers: list[Answer] = []
    seen: set[str] = set()
    with open(path or felm_path(), encoding="utf-8") as f:
        for line in f:
            record = json.loads(line)
            if record.get("domain") != domain:
                continue
            # Two records (wk 548, reasoning 350) have no response text (NaN) but intact
            # segments; the response is rebuilt from them so the answer keeps a stable ID.
            if not isinstance(record["response"], str):
                record["response"] = " ".join(record["segmented_response"])
            # Some answers appear twice, word for word with identical labels -- keep one copy,
            # or the duplicate can land in the opposite fit/test half.
            if record["response"].strip() in seen:
                continue
            seen.add(record["response"].strip())
            segments = [
                (s, bool(label))
                for s, label in zip(record["segmented_response"], record["labels"], strict=True)
                if is_claim(s)
            ]
            if segments:
                answers.append(
                    Answer(
                        answer_id=make_answer_id(record["prompt"], record["response"]),
                        question=record["prompt"],
                        response=record["response"],
                        segments=segments,
                        domain=domain,
                        source=f"felm/{record.get('source', '')}",
                    )
                )
    return answers
