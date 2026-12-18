"""Benchmarks as dataset-neutral labelled answers (Phase 15)."""

from __future__ import annotations

from src.data.answers import Answer, split_answers_by_id
from src.data.btprop import load_btprop_felm_science
from src.data.factcheck_bench import load_factcheck_bench
from src.data.felm import load_felm

DATASETS = ("felm-science", "felm-wk", "factcheck-bench")
# Private files that are never in the repository and never part of the main grid (D63, D67).
LOCAL_DATASETS = ("btprop-felm-science",)
DATASET_DESCRIPTIONS = {
    "felm-science": "hkust-nlp/felm all.jsonl, domain=science",
    "felm-wk": "hkust-nlp/felm all.jsonl, domain=wk",
    "factcheck-bench": "yuxiaw/Factcheck-GPT factcheck-GPT-benchmark.jsonl, sentence level",
    "btprop-felm-science": "BTProp authors' felm_science_preprocess.json, their stand-alone segments",
}


def load_dataset(name: str) -> list[Answer]:
    if name == "felm-science":
        return load_felm("science")
    if name == "felm-wk":
        return load_felm("wk")
    if name == "factcheck-bench":
        return load_factcheck_bench()
    if name == "btprop-felm-science":
        return load_btprop_felm_science()
    raise ValueError(f"unknown dataset {name!r}; expected one of {DATASETS}")


__all__ = [
    "DATASETS",
    "DATASET_DESCRIPTIONS",
    "LOCAL_DATASETS",
    "Answer",
    "load_dataset",
    "split_answers_by_id",
]
