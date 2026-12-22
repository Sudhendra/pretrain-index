"""Draw the largest paired discrepancy and the same sequence-only prediction for both."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from dataset import read_jsonl
from grade import restore, ap


def regions(binary):
    a = np.array(list(map(int, binary)))
    edges = np.diff(np.r_[0, a, 0])
    return np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)


def figure(directory=Path("results")):
    rows = read_jsonl(directory / "cohort.jsonl")
    test = [r for r in rows if r["split"] == "test"]
    pairs = read_jsonl(directory / "pairs.jsonl")
    original = {r["pdb"]: r for r in test}
    scores = restore(rows, directory / "scores.npz")

    def distance(p):
        a = original[p["original"]]["missing"][10:-10]
        b = p["missing"][10:-10]
        return sum(i != j for i, j in zip(a, b, strict=True))

    alt = max(pairs, key=distance)
    row = original[alt["original"]]
    n = len(row["seq"])
    color = "#05655f"
    navy = "#112f42"
    orange = "#bf461e"
    light = "#e6edf1"
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "text.color": navy,
            "xtick.color": navy,
            "ytick.color": navy,
            "svg.hashsalt": "residue-atlas",
        }
    )
    fig = plt.figure(figsize=(10.4, 4.25), facecolor="white")
    fig.text(
        0.042,
        0.90,
        "Identical sequence, different X-ray observations",
        size=18,
        weight="bold",
    )
    fig.text(
        0.042,
        0.825,
        f"The pair with the most disagreement differs at {distance(alt)} interior positions. "
        "Orange marks absent Cα coordinates.",
        size=10.5,
    )
    ax = fig.add_axes([0.17, 0.205, 0.785, 0.535])
    for base, key, mask in [
        (1.73, row["pdb"], row["missing"]),
        (1.30, alt["alternate"], alt["missing"]),
    ]:
        ax.barh(base, n, left=0.5, height=0.22, color=light)
        lo, hi = regions(mask)
        ax.barh(
            np.full(len(lo), base), hi - lo, left=lo + 0.5, height=0.22, color=orange
        )
        ax.text(-6, base, key.upper(), ha="right", va="center", weight="bold")
    x = np.arange(n) + 1
    y = scores["hybrid"][row["pdb"]]
    ax.plot(x, y, color=color, lw=1.6)
    ax.fill_between(x, y, color=color, alpha=0.11)
    ax.text(
        -6, 0.52, "Hybrid score", ha="right", color=color, va="center", weight="bold"
    )
    for i in (0, 1):
        ax.text(-6, i, str(i), va="center", ha="right", fontsize=9)
        ax.hlines(i, 0.5, n + 0.5, color="#bbcbd2", lw=0.75)
    for edge in (10.5, n - 9.5):
        ax.axvline(edge, color="#778b97", ls="--", lw=1)
    ax.set(
        xlim=(0.5, n + 0.5),
        ylim=(-0.03, 1.96),
        yticks=[],
        xticks=[1, *range(50, n - 15, 50), n],
    )
    ax.tick_params(length=0, pad=7, labelsize=9)
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.text(
        0.17,
        0.055,
        "Position in the deposited sequence. Vertical lines bound the primary evaluation region.",
        size=10,
    )
    fig.savefig(directory / "example.svg", metadata={"Date": None})
    plt.close(fig)
    svg = directory / "example.svg"
    svg.write_text(
        "\n".join(line.rstrip() for line in svg.read_text().splitlines()) + "\n"
    )

    # Descriptive sensitivity analysis. No retraining or selection.
    reference = {p["original"]: p for p in pairs}
    matched = [r for r in test if r["pdb"] in reference]
    alternative = [dict(r, missing=reference[r["pdb"]]["missing"]) for r in matched]
    analysis = {
        k: {
            "trim20": ap(test, v, 20),
            "trim30": ap(test, v, 30),
            "matched_primary": ap(matched, v),
            "matched_alternate": ap(alternative, v),
        }
        for k, v in scores.items()
    }
    (directory / "sensitivity.json").write_text(json.dumps(analysis, indent=2) + "\n")


if __name__ == "__main__":
    figure()
