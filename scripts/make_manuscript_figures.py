"""Figures for paper/main.tex, sized for IEEE columns (3.5 in and 7.16 in wide), no titles (the
captions carry them). Reads only saved result files; no model calls.

Usage: python scripts/make_manuscript_figures.py     (writes paper/figures/*.pdf)
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

from scripts.make_paper_figures import GRAPH, NEUTRAL, SELFCHECK, TREES  # noqa: E402
from src.eval.metrics import auc_pr_false  # noqa: E402

OUT = Path("paper/figures")
HELDOUT = Path("results/frozen/heldout-results")
SECONDARY = Path("results/frozen/heldout-secondary")
PLACEMENT = SECONDARY / "x1_random_placement/random_placement.json"
INK, MUTED, GRID = "#1f2328", "#59636e", "#dddfe2"
COLUMN, PAGE = 3.5, 7.16
DATASET = {"felm-wk": "FELM-WK", "factcheck-bench": "FCB", "felm-science": "FELM-Sci"}
VERIFIER = {"llama": "Llama", "qwen": "Qwen", "llama-d2": "Llama, depth 2"}
MARKER = {"llama": "o", "qwen": "s", "llama-d2": "D"}
DATASET_COLOR = {"felm-wk": TREES, "factcheck-bench": SELFCHECK, "felm-science": NEUTRAL}
METHODS = (
    ("raw", "P(True)", NEUTRAL),
    ("trees", "Trees", TREES),
    ("graph", "Graph", GRAPH),
    ("shuffled", "Shuffled", NEUTRAL),
    ("pooling", "Pooling", NEUTRAL),
    ("selfcheck", "SelfCheck-NLI", SELFCHECK),
)


def load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def name(dataset: str, verifier: str) -> str:
    return f"{DATASET[dataset]}, {VERIFIER[verifier]}"


def style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "STIXGeneral"],
            "mathtext.fontset": "stix",
            "font.size": 8,
            "axes.labelsize": 8,
            "axes.titlesize": 8,
            "xtick.labelsize": 7.5,
            "ytick.labelsize": 7.5,
            "legend.fontsize": 7,
            "legend.frameon": False,
            "axes.edgecolor": MUTED,
            "axes.linewidth": 0.6,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.color": GRID,
            "grid.linewidth": 0.5,
            "pdf.fonttype": 42,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.02,
        }
    )


def save(fig: Figure, stem: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{stem}.pdf", metadata={"CreationDate": None})
    plt.close(fig)


def methods(comparisons: dict[str, Any]) -> Figure:
    fig, axes = plt.subplots(1, 4, figsize=(PAGE, 1.65), sharey=True)
    rows = METHODS[::-1]
    for ax, cell in zip(axes, comparisons["cells"], strict=True):
        for y, (method, _, color) in enumerate(rows):
            ap = cell["methods"][method]["ap"]
            ax.barh(y, ap, height=0.66, color=color)
            ax.text(ap + 0.012, y, f"{ap:.3f}", va="center", fontsize=7, color=INK)
        ax.axvline(cell["false_rate"], color=INK, lw=0.8, ls=(0, (3, 2)))
        ax.set_yticks(range(len(rows)), [label for _, label, _ in rows])
        ax.set_xlim(0, 0.84)
        ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8])
        ax.set_title(name(cell["dataset"], cell["verifier"]))
        ax.set_xlabel("Average precision")
        ax.grid(axis="y", visible=False)
        ax.tick_params(axis="y", length=0)
    fig.tight_layout(w_pad=0.8)
    return fig


def forest(comparisons: dict[str, Any]) -> Figure:
    names = {
        "C1 graph - trees": "C1: Graph $-$ Trees",
        "C2 graph - shuffled graph": "C2: Graph $-$ Shuffled",
        "C3 graph - answer pooling": "C3: Graph $-$ Pooling",
        "C4 trees - SelfCheckGPT-NLI": "C4: Trees $-$ SelfCheck",
    }
    fig, ax = plt.subplots(figsize=(COLUMN, 2.75))
    seen: set[str] = set()
    for row, (key, label) in enumerate(names.items()):
        y = 3 - row
        r = comparisons["pooled"][key]
        ax.plot([r["ci_low"], r["ci_high"]], [y + 0.28] * 2, color=INK, lw=1.8)
        ax.plot(r["diff"], y + 0.28, "o", ms=5, color=INK)
        ax.text(-0.262, y + 0.28, label, va="center", ha="left", fontsize=7.5, fontweight="bold",
                bbox={"fc": "white", "ec": "none", "pad": 0.6})  # fmt: skip
        for i, (cell, c) in enumerate(comparisons["per_cell"][key].items()):
            dataset, verifier = cell.split("/")
            yy = y + 0.10 - 0.13 * i
            color = DATASET_COLOR[dataset]
            ax.plot([c["ci_low"], c["ci_high"]], [yy, yy], color=color, lw=0.8, alpha=0.55)
            tag = name(dataset, verifier)
            ax.plot(c["diff"], yy, MARKER[verifier], ms=3, color=color,
                    label=None if tag in seen else tag)  # fmt: skip
            seen.add(tag)
    ax.axvline(0, color=MUTED, lw=0.7, ls="--")
    ax.set_xlim(-0.265, 0.18)
    ax.set_ylim(-0.45, 3.5)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("Difference in average precision")
    handles, labels = ax.get_legend_handles_labels()
    handles.insert(0, plt.Line2D([], [], color=INK, marker="o", ms=4, lw=1.8))
    labels.insert(0, "Pooled")
    ax.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=3,
              columnspacing=1.0, handletextpad=0.4)  # fmt: skip
    return fig


def dev_vs_heldout(dev: dict[str, Any], held: dict[str, Any]) -> Figure:
    key = "C1 graph - trees"
    rows = [(n, r, "dev") for n, r in dev["per_cell"][key].items()]
    rows += [(n, r, "held") for n, r in held["per_cell"][key].items()]
    fig, ax = plt.subplots(figsize=(COLUMN, 2.15))
    for i, (cell, r, _) in enumerate(rows):
        dataset, verifier = cell.split("/")
        y = len(rows) - i
        color = DATASET_COLOR[dataset]
        ax.plot([r["ci_low"], r["ci_high"]], [y, y], color=color, lw=1.2, alpha=0.7)
        ax.plot(r["diff"], y, MARKER[verifier], ms=4, color=color)
    pooled = held["pooled"][key]
    ax.plot([pooled["ci_low"], pooled["ci_high"]], [0, 0], color=INK, lw=1.8)
    ax.plot(pooled["diff"], 0, "o", ms=5, color=INK)
    ax.axvline(0, color=MUTED, lw=0.7, ls="--")
    ax.axhline(4.5, color=MUTED, lw=0.6)
    ax.text(0.205, 7.35, "development", ha="right", fontsize=7, style="italic", color=MUTED)
    ax.text(0.205, 4.1, "held-out", ha="right", va="center", fontsize=7, style="italic",
            color=MUTED)  # fmt: skip
    ax.set_yticks(
        range(len(rows) + 1), ["Pooled held-out", *[name(*c.split("/")) for c, _, _ in rows[::-1]]]
    )
    ax.set_xlabel("Graph $-$ Trees, average precision (95% interval)")
    ax.grid(axis="y", visible=False)
    return fig


def controls(scores: list[dict[str, Any]], placement: dict[str, Any]) -> Figure:
    """(a) how many linked answers each random control can change; (b) AP relative to the trees."""
    fig, (left, right) = plt.subplots(
        1, 2, figsize=(PAGE, 1.95), gridspec_kw={"width_ratios": [1, 1.75]}
    )
    cells = placement["heldout"]["cells"]
    by_dataset = {c["dataset"]: c["reach"] for c in cells}
    dev = placement["development"]["cells"][0]["reach"]
    rows = [("FELM-WK", by_dataset["felm-wk"]), ("FCB", by_dataset["factcheck-bench"]),
            ("FELM-Sci (dev.)", dev)]  # fmt: skip
    for i, (_, r) in enumerate(rows):
        y = len(rows) - 1 - i
        for dy, key, color in (
            (0.18, "changeable_by_degree_preserving", NEUTRAL),
            (-0.18, "changeable_by_random_placement", GRAPH),
        ):
            share = r[key] / r["linked_answers"]
            left.barh(y + dy, 100 * share, height=0.32, color=color)
            left.text(100 * share + 2, y + dy, f"{r[key]}/{r['linked_answers']}", va="center",
                      fontsize=7)  # fmt: skip
    left.set_yticks(range(len(rows)), [r[0] for r in rows[::-1]])
    left.set_xlim(0, 122)
    left.set_xticks([0, 25, 50, 75, 100])
    left.set_xlabel("Linked answers the control can change (%)")
    left.grid(axis="y", visible=False)
    left.set_title("(a) Reach of each control", loc="left")

    rng = random.Random(0)
    for i, (cell, place) in enumerate(zip(scores, cells, strict=True)):
        assert (cell["dataset"], cell["verifier"]) == (place["dataset"], place["verifier"])
        y = len(scores) - 1 - i
        base = place["ap"]["trees"]
        degree = [auc_pr_false(cell["labels"], s) - base for s in cell["scores"]["shuffled"]]
        uniform = [x - base for x in place["ap"]["random_placement_per_seed"]]
        for values, dy, color, label in (
            (degree, 0.2, NEUTRAL, "Degree-preserving shuffle (C2)"),
            (uniform, -0.2, GRAPH, "Random placement (exploratory)"),
        ):
            jitter = [y + dy + rng.uniform(-0.11, 0.11) for _ in values]
            right.scatter(values, jitter, s=5, color=color, alpha=0.55, linewidths=0,
                          label=label if i == 0 else None)  # fmt: skip
        right.plot([place["ap"]["graph"] - base] * 2, [y - 0.38, y + 0.38], color=INK, lw=1.8,
                   label="Real NLI links" if i == 0 else None)  # fmt: skip
    right.axvline(0, color=TREES, lw=1.2, ls="--", label="Trees (no links)")
    right.set_yticks(range(len(scores)), [name(c["dataset"], c["verifier"]) for c in scores[::-1]])
    right.set_xlabel("Average precision minus Trees")
    right.grid(axis="y", visible=False)
    right.set_title("(b) Real links against 50 random draws of each control", loc="left")
    handles, labels = right.get_legend_handles_labels()
    fig.tight_layout(w_pad=1.2)
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.02), ncol=4)
    return fig


def stress() -> Figure:
    fig, (left, right) = plt.subplots(1, 2, figsize=(COLUMN, 1.65))
    for path in sorted((SECONDARY / "s3s4_controls").glob("graph_controls_*.json")):
        report = load(path)
        dataset = "felm-wk" if "felm-wk" in path.stem else "factcheck-bench"
        verifier = "qwen" if "qwen" in path.stem else "llama"
        kw = {"color": DATASET_COLOR[dataset], "marker": MARKER[verifier], "ms": 3, "lw": 0.9,
              "ls": "-" if verifier == "llama" else "--"}  # fmt: skip
        s = report["stress"]
        left.plot([0, 1, 2, 4], [0] + [s["duplicates"][k]["mean_abs_drift"] for k in "124"],
                  label=name(dataset, verifier), **kw)  # fmt: skip
        right.plot(
            [0, 10, 20, 40],
            [0] + [s["link_noise"][p]["ap_mean"] - s["clean_ap"] for p in ("0.1", "0.2", "0.4")],
            **kw,
        )
    left.set_xlabel("Copies added")
    left.set_ylabel("Mean |score change|")
    left.set_ylim(0, 0.2)
    left.set_xticks([0, 1, 2, 4])
    left.set_title("(a) Duplicates", loc="left")
    right.set_xlabel("Links relabeled (%)")
    right.set_ylabel("AP change")
    right.set_ylim(-0.05, 0.05)
    right.set_title("(b) Link-label noise", loc="left")
    fig.tight_layout(w_pad=0.6)
    handles, labels = left.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.53, 0.04), ncol=2)
    return fig


def main() -> None:
    style()
    held = load(HELDOUT / "comparisons.json")
    save(methods(held), "methods")
    save(forest(held), "forest")
    save(dev_vs_heldout(load(SECONDARY / "development/comparisons.json"), held), "dev_vs_heldout")
    save(stress(), "stress")
    save(controls(load(HELDOUT / "scores.json"), load(PLACEMENT)), "controls")
    print(f"Wrote figures to {OUT}")


if __name__ == "__main__":
    main()
