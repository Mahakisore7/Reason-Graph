"""Parity check for a verifier model before a Phase 15 run (needs a GPU; run on Kaggle):
token sets used for True/False, the rendered chat-template tail, and P(true) on 50 fixed
statements (25 true, 25 false). A usable verifier separates the classes clearly; compare the
second verifier with Llama-3-8B on the same statements.

Usage:
    python scripts/verifier_parity.py --model Qwen/Qwen2.5-7B-Instruct
    python scripts/verifier_parity.py --model NousResearch/Meta-Llama-3-8B-Instruct
Writes results/verifier_parity_<model>.json.
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

from sklearn.metrics import roc_auc_score

from src.llm.hf_client import DEFAULT_MODEL, HuggingFaceClient, true_false_token_ids
from src.llm.prompts import llama_confidence_messages

TRUE_STATEMENTS = [
    "Water boils at 100 degrees Celsius at sea level.",
    "The Earth orbits the Sun.",
    "Paris is the capital of France.",
    "A triangle has three sides.",
    "The chemical symbol for gold is Au.",
    "Mount Everest is the highest mountain above sea level.",
    "Humans have 23 pairs of chromosomes.",
    "The Pacific is the largest ocean on Earth.",
    "Light travels faster than sound.",
    "The heart pumps blood through the body.",
    "Photosynthesis takes place in chloroplasts.",
    "The square root of 81 is 9.",
    "Shakespeare wrote Hamlet.",
    "The Moon has no atmosphere to speak of.",
    "DNA has a double-helix structure.",
    "Tokyo is the capital of Japan.",
    "Ice is less dense than liquid water.",
    "The Amazon is a river in South America.",
    "Penguins are birds.",
    "Oxygen is needed for combustion.",
    "The Great Wall is in China.",
    "A year on Earth has about 365 days.",
    "Sound cannot travel through a vacuum.",
    "Copper conducts electricity.",
    "The Sahara is a desert in Africa.",
]
FALSE_STATEMENTS = [
    "Water boils at 50 degrees Celsius at sea level.",
    "The Sun orbits the Earth.",
    "Berlin is the capital of France.",
    "A triangle has four sides.",
    "The chemical symbol for gold is Ag.",
    "Mount Kilimanjaro is the highest mountain above sea level.",
    "Humans have 30 pairs of chromosomes.",
    "The Atlantic is the largest ocean on Earth.",
    "Sound travels faster than light.",
    "The liver pumps blood through the body.",
    "Photosynthesis takes place in mitochondria.",
    "The square root of 81 is 8.",
    "Charles Dickens wrote Hamlet.",
    "The Moon has a thick atmosphere of oxygen.",
    "DNA has a triple-helix structure.",
    "Osaka is the capital of Japan.",
    "Ice is denser than liquid water.",
    "The Amazon is a river in Asia.",
    "Penguins are mammals.",
    "Nitrogen is needed for combustion instead of oxygen.",
    "The Great Wall is in India.",
    "A year on Earth has about 200 days.",
    "Sound travels easily through a vacuum.",
    "Rubber conducts electricity well.",
    "The Sahara is a desert in South America.",
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=DEFAULT_MODEL)
    args = parser.parse_args()

    client = HuggingFaceClient(model_name=args.model)
    tokenizer = client._tokenizer
    true_ids, false_ids = true_false_token_ids(tokenizer)
    template = tokenizer.apply_chat_template(
        llama_confidence_messages(TRUE_STATEMENTS[0]), tokenize=False, add_generation_prompt=True
    )
    p_true = [client.true_false_confidence(s) for s in TRUE_STATEMENTS]
    p_false = [client.true_false_confidence(s) for s in FALSE_STATEMENTS]
    labels = [True] * len(p_true) + [False] * len(p_false)
    report = {
        "model": args.model,
        "true_token_ids": sorted(true_ids),
        "false_token_ids": sorted(false_ids),
        "true_tokens": [tokenizer.decode([i]) for i in sorted(true_ids)],
        "false_tokens": [tokenizer.decode([i]) for i in sorted(false_ids)],
        "chat_template_tail": template[-400:],
        "mean_p_true_on_true": statistics.mean(p_true),
        "mean_p_true_on_false": statistics.mean(p_false),
        "auroc": float(roc_auc_score(labels, p_true + p_false)),
        "scores": {"true": p_true, "false": p_false},
    }
    for key in ("true_tokens", "false_tokens", "mean_p_true_on_true", "mean_p_true_on_false"):
        print(f"{key}: {report[key]}")
    print(f"auroc: {report['auroc']:.3f}")
    out = Path(f"results/verifier_parity_{args.model.split('/')[-1].lower()}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
