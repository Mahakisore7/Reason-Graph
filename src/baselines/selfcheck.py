"""SelfCheckGPT (Manakul et al., 2023) on our splits: a sentence the verifier keeps
contradicting in its own sampled answers is probably false.

NLI variant: for each sampled answer, P(contradiction) normalised against entailment (neutral
ignored), as in SelfCheckGPT-NLI, averaged over samples. P(true) = 1 - that mean.
Prompt variant: the verifier is asked whether each sample supports the sentence; P(true) is the
mean support (Yes = 1, No = 0, or the Yes probability when token probabilities are available).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence


def contradiction_score(probs: Mapping[str, float]) -> float:
    """contradiction / (contradiction + entailment); 0.5 when both are zero."""
    c, e = probs["contradiction"], probs["entailment"]
    return 0.5 if c + e == 0 else c / (c + e)


def selfcheck_nli_p_true(per_sample_probs: Sequence[Mapping[str, float]]) -> float:
    """P(true) of a sentence from the NLI probabilities of (premise=sample, hypothesis=sentence)."""
    if not per_sample_probs:
        raise ValueError("SelfCheckGPT needs at least one sampled answer")
    return 1.0 - sum(contradiction_score(p) for p in per_sample_probs) / len(per_sample_probs)


def parse_yes_no(answer: str) -> float | None:
    """1.0 for Yes, 0.0 for No, None when the answer is neither (the caller drops it)."""
    head = answer.strip().lower().lstrip("*\"' ")
    if head.startswith("yes"):
        return 1.0
    if head.startswith("no"):
        return 0.0
    return None


def selfcheck_prompt_p_true(supports: Sequence[float | None]) -> float:
    """Mean support over samples; unparseable answers are skipped, 0.5 if none parse."""
    valid = [s for s in supports if s is not None]
    return 0.5 if not valid else sum(valid) / len(valid)
