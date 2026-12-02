"""Records every LLM call -- what was asked, what came back, how long it took, how many tokens,
and whether the cache answered -- without the wrapped client knowing. Same composition pattern
as CachingLLMClient. The tree builder attaches the calls made while expanding a node to that
node, which is how sampled answers (for semantic uncertainty) and costs reach the artifacts.
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from typing import Any

from src.llm.base import LLMClient


@dataclass(frozen=True)
class CallRecord:
    method: str  # "complete" | "complete_samples" | "true_false_confidence"
    prompt: str  # the statement, for true_false_confidence
    result: Any  # str | list[str] | float
    n: int = 1
    temperature: float | None = None
    max_tokens: int | None = None
    seconds: float = 0.0
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    cached: bool | None = None  # None: the inner client does not say

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class RecordingLLMClient:
    inner: LLMClient
    records: list[CallRecord] = field(default_factory=list, init=False)

    def mark(self) -> int:
        return len(self.records)

    def since(self, mark: int) -> list[CallRecord]:
        return self.records[mark:]

    def _record(self, method: str, prompt: str, result: Any, start: float, **kw: Any) -> None:
        usage = getattr(self.inner, "last_usage", None) or {}
        self.records.append(
            CallRecord(
                method=method,
                prompt=prompt,
                result=result,
                seconds=time.perf_counter() - start,
                prompt_tokens=usage.get("prompt_tokens"),
                completion_tokens=usage.get("completion_tokens"),
                cached=getattr(self.inner, "last_cached", None),
                **kw,
            )
        )

    def complete(self, prompt: str, *, max_tokens: int = 512, temperature: float = 0.0) -> str:
        start = time.perf_counter()
        result = self.inner.complete(prompt, max_tokens=max_tokens, temperature=temperature)
        self._record(
            "complete", prompt, result, start, temperature=temperature, max_tokens=max_tokens
        )
        return result

    def complete_samples(
        self, prompt: str, n: int, *, max_tokens: int = 512, temperature: float = 0.7
    ) -> list[str]:
        start = time.perf_counter()
        result = self.inner.complete_samples(
            prompt, n, max_tokens=max_tokens, temperature=temperature
        )
        self._record(
            "complete_samples",
            prompt,
            list(result),
            start,
            n=n,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        return result

    def true_false_confidence(self, statement: str) -> float:
        start = time.perf_counter()
        result = self.inner.true_false_confidence(statement)
        self._record("true_false_confidence", statement, result, start)
        return result
