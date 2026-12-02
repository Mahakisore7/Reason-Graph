"""NLI results kept for later: a disk cache, a log of every pair asked, and a strict replayer.

CachedNLI   wraps any DirectionalNLI; every probability distribution goes to disk (one file
            per pair, keyed like llm_cache/), so a replay never reruns DeBERTa. `log` holds
            every pair asked in this process, which is how artifacts export NLI evidence.
ReplayNLI   answers only from saved probabilities and fails loudly on anything else, so a
            replay can never silently fall back to a different model.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path

from src.tree.nli_labeler import NLI_CLASSES, DirectionalNLI, NLIProbs, argmax_label


def _key(model_tag: str, premise: str, hypothesis: str) -> str:
    payload = json.dumps([model_tag, premise, hypothesis])
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


@dataclass
class CachedNLI:
    inner: DirectionalNLI
    cache_dir: Path
    model_tag: str = "cross-encoder/nli-deberta-v3-large"
    log: dict[tuple[str, str], NLIProbs] = field(default_factory=dict, init=False)

    def __post_init__(self) -> None:
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def _path(self, premise: str, hypothesis: str) -> Path:
        return self.cache_dir / f"{_key(self.model_tag, premise, hypothesis)}.json"

    def prefetch(self, pairs: Iterable[tuple[str, str]]) -> None:
        """Batch-score the pairs not yet on disk, if the inner model supports batching."""
        missing = [p for p in pairs if not self._path(*p).exists()]
        prefetch = getattr(self.inner, "prefetch", None)
        if missing and prefetch is not None:
            prefetch(missing)

    def probabilities(self, premise: str, hypothesis: str) -> NLIProbs:
        path = self._path(premise, hypothesis)
        if path.exists():
            probs: NLIProbs = json.loads(path.read_text(encoding="utf-8"))["probs"]
        else:
            probs = self.inner.probabilities(premise, hypothesis)
            path.write_text(
                json.dumps(
                    {
                        "model": self.model_tag,
                        "premise": premise,
                        "hypothesis": hypothesis,
                        "probs": probs,
                    }
                ),
                encoding="utf-8",
            )
        self.log[(premise, hypothesis)] = probs
        return probs

    def label_direction(self, premise: str, hypothesis: str) -> str:
        return argmax_label(self.probabilities(premise, hypothesis))


@dataclass
class ReplayNLI:
    """Serves saved probabilities only. Missing pairs raise KeyError."""

    saved: Mapping[tuple[str, str], Mapping[str, float]]

    def probabilities(self, premise: str, hypothesis: str) -> NLIProbs:
        try:
            probs = self.saved[(premise, hypothesis)]
        except KeyError as missing:
            raise KeyError(
                f"no saved NLI result for ({premise[:60]!r}, {hypothesis[:60]!r})"
            ) from missing
        return {c: float(probs[c]) for c in NLI_CLASSES}

    def label_direction(self, premise: str, hypothesis: str) -> str:
        return argmax_label(self.probabilities(premise, hypothesis))
