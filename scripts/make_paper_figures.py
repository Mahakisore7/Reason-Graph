"""Draws the manuscript's figures from the frozen protocol results -- no model calls, no rescoring
except AP of saved per-sentence scores.

    confirmatory_forest   C1-C4: pooled difference with 95% interval (Holm p), and each cell (S1)
    method_ap_by_cell     AP of every method in each held-out cell, against the chance line
    shuffled_vs_real      the real graph's AP against its 50 shuffled-link graphs, per cell (C2)
    dev_vs_heldout        graph - trees on the development data vs the held-out cells (C1, S7)

Writes PDF (for the paper) and PNG (for the docs) to docs/figures/paper/.

Usage: python scripts/make_paper_figures.py
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

from scripts.make_figures import GRID, INK, MUTED, SURFACE, style  # noqa: E402
from src.eval.metrics import auc_pr_false  # noqa: E402

OUT = Path("docs/figures/paper")
HELDOUT = Path("results/frozen/heldout-results")
SECONDARY = Path("results/frozen/heldout-secondary")

# One colour per method, the same in every figure (validated: scripts in the dataviz check,
# light surface; aqua is below 3:1 contrast, so every aqua mark is also labelled in text).
TREES, GRAPH, SELFCHECK, NEUTRAL = "#2a78d6", "#eb6834", "#1baf7a", "#8a8a85"
METHODS = (
    ("raw", "Raw P(True)", NEUTRAL),
    ("trees", "Trees (BTProp)", TREES),
    ("graph", "Graph (ours)", GRAPH),
    ("shuffled", "Shuffled graph", NEUTRAL),
    ("pooling", "Answer pooling", NEUTRAL),
    ("selfcheck", "SelfCheckGPT-NLI", SELFCHECK),
)
DATASET = {"felm-wk": "FELM-wk", "factcheck-bench": "Factcheck-Bench", "felm-science": "FELM-Sci"}
VERIFIER = {"llama": "Llama-3-8B", "qwen": "Qwen2.5-7B", "llama-d2": "Llama-3-8B, depth 2"}
# Marker per verifier, fill per dataset: identity never rests on colour alone.
MARKER = {"llama": "o", "qwen": "s", "llama-d2": "D"}
DATASET_COLOR = {"felm-wk": TREES, "factcheck-bench": SELFCHECK, "felm-science": NEUTRAL}


def load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def cell_name(dataset: str, verifier: str) -> str:
    return f"{DATASET[dataset]} · {VERIFIER[verifier]}"


def p_text(p: float) -> str:
    return "< 0.001" if p < 0.001 else f"{p:.3f}"


def save(fig: Figure, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.pdf")
    fig.savefig(OUT / f"{name}.png")
    plt.close(fig)


def confirmatory_forest(comparisons: dict[str, Any]) -> Figure:
    labels = list(comparisons["pooled"])
    fig, ax = plt.subplots(figsize=(8.6, 4.6))
    offsets = (-0.27, -0.13, 0.13, 0.27)
    seen: set[str] = set()
    for row, label in enumerate(labels):
        y = len(labels) - 1 - row
        pooled = comparisons["pooled"][label]
        ax.plot([pooled["ci_low"], pooled["ci_high"]], [y, y], color=INK, lw=2.2, zorder=3)
        ax.plot(pooled["diff"], y, "o", ms=9, color=INK, mec=SURFACE, mew=2, zorder=4)
        verdict = "holds" if pooled["p_holm"] < 0.05 else "does not hold"
        ax.annotate(
            f"{pooled['diff']:+.3f}  Holm p {p_text(pooled['p_holm'])} ({verdict})",
            (1.0, y),
            xycoords=("axes fraction", "data"),
            xytext=(8, 0),
            textcoords="offset points",
            va="center",
            fontsize=9.5,
            color=INK,
        )
        for (name, r), dy in zip(comparisons["per_cell"][label].items(), offsets, strict=True):
            dataset, verifier = name.split("/")
            key = cell_name(dataset, verifier)
            ax.plot([r["ci_low"], r["ci_high"]], [y + dy, y + dy], color=GRID, lw=1.4, zorder=1)
            ax.plot(
                r["diff"],
                y + dy,
                MARKER[verifier],
                ms=6,
                color=DATASET_COLOR[dataset],
                mec=SURFACE,
                mew=1,
                zorder=2,
                label=None if key in seen else key,
            )
            seen.add(key)
    ax.axvline(0, color=MUTED, lw=1, ls="--", zorder=0)
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels([lbl.replace(" - ", " − ") for lbl in reversed(labels)])
    ax.set_xlabel("Difference in average precision for false sentences (B − A)")
    ax.set_title("Confirmatory comparisons, pooled over four held-out cells", loc="left")
    handles, names = ax.get_legend_handles_labels()
    handles.insert(0, plt.Line2D([], [], color=INK, marker="o", lw=2.2, ms=8))
    names.insert(0, "Pooled (95% interval)")
    ax.legend(handles, names, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=3, fontsize=9)
    ax.grid(axis="y", visible=False)
    return fig


def method_ap_by_cell(comparisons: dict[str, Any]) -> Figure:
    cells = comparisons["cells"]
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.4), sharex=True)
    for ax, cell in zip(axes.flat, cells, strict=True):
        names = [m for m, _, _ in METHODS if m in cell["methods"]]
        y = list(range(len(names)))[::-1]
        for yi, (method, _label, color) in zip(
            y, [m for m in METHODS if m[0] in names], strict=True
        ):
            ap = cell["methods"][method]["ap"]
            ax.barh(yi, ap, height=0.62, color=color, edgecolor=SURFACE, linewidth=2)
            ax.text(ap + 0.008, yi, f"{ap:.3f}", va="center", fontsize=8.5, color=INK)
        ax.set_yticks(y)
        ax.set_yticklabels([label for m, label, _ in METHODS if m in names], fontsize=9)
        ax.axvline(cell["false_rate"], color=MUTED, lw=1, ls="--")
        ax.text(
            cell["false_rate"] + 0.008,
            -0.75,
            f"chance (false rate {cell['false_rate']:.2f})",
            fontsize=8,
            color=MUTED,
            va="center",
        )
        ax.set_ylim(-1.1, len(names) - 0.4)
        ax.set_title(
            f"{cell_name(cell['dataset'], cell['verifier'])}  ({cell['num_answers']} answers)",
            loc="left",
            fontsize=10.5,
        )
        ax.grid(axis="y", visible=False)
        ax.set_xlim(0, 0.85)
    for ax in axes[-1]:
        ax.set_xlabel("Average precision, false sentences")
    fig.suptitle("Every method on the held-out cells", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    return fig


def shuffled_vs_real(scores: list[dict[str, Any]], comparisons: dict[str, Any]) -> Figure:
    fig, ax = plt.subplots(figsize=(8.6, 3.9))
    rng = random.Random(0)
    names = []
    for row, cell in enumerate(scores):
        y = len(scores) - 1 - row
        labels = cell["labels"]
        trees = auc_pr_false(labels, cell["scores"]["trees"])
        shuffled = [auc_pr_false(labels, s) - trees for s in cell["scores"]["shuffled"]]
        jitter = [y + rng.uniform(-0.16, 0.16) for _ in shuffled]
        ax.scatter(shuffled, jitter, s=16, color=NEUTRAL, alpha=0.6, linewidths=0, zorder=2,
                   label="Shuffled links (50 seeds)" if row == 0 else None)  # fmt: skip
        graph = auc_pr_false(labels, cell["scores"]["graph"]) - trees
        ax.plot(graph, y, "D", ms=8, color=GRAPH, mec=SURFACE, mew=1.5, zorder=4,
                label="Graph, real NLI links" if row == 0 else None)  # fmt: skip
        names.append(cell_name(cell["dataset"], cell["verifier"]))
    ax.axvline(0, color=TREES, lw=2, zorder=1, label="Trees (no links) = 0")
    c2 = comparisons["pooled"]["C2 graph - shuffled graph"]
    ax.set_yticks(range(len(scores)))
    ax.set_yticklabels(list(reversed(names)))
    ax.set_xlabel("Average precision minus the trees' average precision")
    ax.set_title(
        f"Real links vs shuffled links (pooled C2: {c2['diff']:+.3f}, "
        f"95% [{c2['ci_low']:+.3f}, {c2['ci_high']:+.3f}])",
        loc="left",
    )
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3, fontsize=9)
    ax.grid(axis="y", visible=False)
    return fig


def dev_vs_heldout(dev: dict[str, Any], heldout: dict[str, Any]) -> Figure:
    label = "C1 graph - trees"
    rows: list[tuple[str, dict[str, Any], str, str]] = []
    for name, r in dev["per_cell"][label].items():
        dataset, verifier = name.split("/")
        rows.append((f"{cell_name(dataset, verifier)} (development)", r, verifier, dataset))
    for name, r in heldout["per_cell"][label].items():
        dataset, verifier = name.split("/")
        rows.append((f"{cell_name(dataset, verifier)} (held-out)", r, verifier, dataset))
    fig, ax = plt.subplots(figsize=(8.6, 4.4))
    n = len(rows) + 1
    for i, (_name, r, verifier, dataset) in enumerate(rows):
        y = n - 1 - i
        ax.plot([r["ci_low"], r["ci_high"]], [y, y], color=GRID if dataset != "felm-science"
                else NEUTRAL, lw=2)  # fmt: skip
        ax.plot(r["diff"], y, MARKER[verifier], ms=7, color=DATASET_COLOR[dataset], mec=SURFACE)
    pooled = heldout["pooled"][label]
    ax.plot([pooled["ci_low"], pooled["ci_high"]], [0, 0], color=INK, lw=2.2)
    ax.plot(pooled["diff"], 0, "o", ms=9, color=INK, mec=SURFACE, mew=2)
    ax.axvline(0, color=MUTED, lw=1, ls="--")
    ax.axhline(n - 1 - len(dev["per_cell"][label]) + 0.5, color=GRID, lw=1)
    ax.set_yticks(range(n))
    ax.set_yticklabels(
        [f"Pooled held-out ({pooled['cells']} cells)"] + [r[0] for r in reversed(rows)]
    )
    ax.set_xlabel("Graph − Trees, difference in average precision (95% interval)")
    ax.set_title("The gain seen on development data is not seen on held-out data", loc="left")
    ax.grid(axis="y", visible=False)
    return fig


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--heldout", type=Path, default=HELDOUT)
    parser.add_argument("--development", type=Path, default=SECONDARY / "development")
    args = parser.parse_args()
    style()
    comparisons = load(args.heldout / "comparisons.json")
    scores = load(args.heldout / "scores.json")
    save(confirmatory_forest(comparisons), "confirmatory_forest")
    save(method_ap_by_cell(comparisons), "method_ap_by_cell")
    save(shuffled_vs_real(scores, comparisons), "shuffled_vs_real")
    dev_file = args.development / "comparisons.json"
    if dev_file.exists():
        save(dev_vs_heldout(load(dev_file), comparisons), "dev_vs_heldout")
    else:
        print(f"skipped dev_vs_heldout: no {dev_file}")
    print(f"Wrote figures to {OUT}")


if __name__ == "__main__":
    main()
