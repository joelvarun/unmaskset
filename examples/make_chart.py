"""Render docs/before_after.png from the numbers demo.py measured.

Left panel: the forward pass versus distortion frontier for every arm.
Right panel: forward passes each arm needs to hold the same quality target.
"""

import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"

SERIES = [
    ("cut-budget", "cut budget (this repo)", "#2a78d6"),
    ("confidence", "confidence threshold", "#eb6834"),
    ("fixed-k", "fixed k per step", "#1baf7a"),
    ("entropy-budget", "entropy budget", "#eda100"),
]
ORACLE = ("oracle-coupling", "oracle coupling (upper bound)", MUTED)

DIRECT_LABELS = {
    "cut-budget": ("cut budget", 4.95, 0.0082, 8, 10),
    "confidence": ("confidence threshold", 14.14, 0.0718, 10, 12),
}


def style(ax):
    ax.set_facecolor(SURFACE)
    ax.grid(True, color=GRID, linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
        ax.spines[side].set_linewidth(1.0)
    ax.tick_params(colors=MUTED, labelsize=9, length=0)
    for label in ax.get_xticklabels() + ax.get_yticklabels():
        label.set_color(INK_2)


def main():
    with open(os.path.join(ROOT, "docs", "metrics.json")) as fh:
        data = json.load(fh)
    frontiers = data["frontiers"]
    headline = data["headline"]
    target = data["quality_target"]
    seq = data["reference"]["sequential_passes"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 5.2), dpi=170)
    fig.patch.set_facecolor(SURFACE)
    style(ax1)
    style(ax2)

    for key, label, color in SERIES:
        rows = sorted(frontiers[key], key=lambda r: r["passes"])
        xs = [r["passes"] for r in rows]
        ys = [r["excess"] for r in rows]
        ax1.plot(
            xs, ys, color=color, linewidth=2.0, marker="o", markersize=5.0,
            markeredgecolor=SURFACE, markeredgewidth=1.2, zorder=3, label=label,
        )
        if key in DIRECT_LABELS:
            text, x, y, dx, dy = DIRECT_LABELS[key]
            ax1.annotate(
                text,
                xy=(x, y),
                xytext=(dx, dy),
                textcoords="offset points",
                color=INK_2,
                fontsize=9.5,
                zorder=4,
            )

    rows = sorted(frontiers[ORACLE[0]], key=lambda r: r["passes"])
    ax1.plot(
        [r["passes"] for r in rows], [r["excess"] for r in rows],
        color=ORACLE[2], linewidth=1.8, linestyle=(0, (5, 3)), marker="o",
        markersize=4.0, markeredgecolor=SURFACE, markeredgewidth=1.0,
        zorder=2, label=ORACLE[1],
    )
    ax1.annotate(
        "oracle coupling",
        xy=(rows[0]["passes"], rows[0]["excess"]),
        xytext=(12, 10), textcoords="offset points", color=MUTED, fontsize=9.5,
    )

    ax1.axhline(0.0, color=AXIS, linewidth=1.0, zorder=1)
    ax1.plot([seq], [0.0], marker="D", markersize=6, color=INK, zorder=5)
    ax1.annotate(
        "sequential decode, exact",
        xy=(seq, 0.0), xytext=(-4, -20), textcoords="offset points",
        color=INK_2, fontsize=9.5, ha="right",
    )
    ax1.set_xlim(0, 26)
    ax1.set_ylim(-0.045, 0.33)
    ax1.set_xlabel("model forward passes per sequence", color=INK_2, fontsize=10)
    ax1.set_ylabel(
        "excess negative log likelihood (nats per token)", color=INK_2, fontsize=10
    )
    ax1.set_title(
        "Cost of parallel unmasking, lower and left is better",
        color=INK, fontsize=11.5, loc="left", pad=10,
    )
    legend = ax1.legend(
        loc="upper right", frameon=False, fontsize=9, labelcolor=INK_2, handlelength=2.4
    )
    legend.set_zorder(6)

    bars = []
    for key, label, color in SERIES:
        bars.append((label, headline[key]["passes_at_quality"], color))
    bars.append(
        (ORACLE[1], headline[ORACLE[0]]["passes_at_quality"], ORACLE[2])
    )
    bars.sort(key=lambda b: b[1])
    positions = range(len(bars))
    ax2.barh(
        list(positions),
        [b[1] for b in bars],
        height=0.6,
        color=[b[2] for b in bars],
        zorder=3,
    )
    ax2.set_yticks(list(positions))
    ax2.set_yticklabels([b[0] for b in bars], fontsize=9.5)
    for pos, bar in zip(positions, bars):
        ax2.text(
            bar[1] + 0.35, pos, f"{bar[1]:.1f}", va="center", ha="left",
            color=INK, fontsize=10,
        )
    ax2.set_xlim(0, 25)
    ax2.set_xlabel("model forward passes per sequence", color=INK_2, fontsize=10)
    ax2.set_title(
        f"Passes to hold quality within {target} nats per token",
        color=INK, fontsize=11.5, loc="left", pad=10,
    )

    ours = headline["cut-budget"]["passes_at_quality"]
    theirs = headline["confidence"]["passes_at_quality"]
    ax2.annotate(
        f"{theirs / ours:.1f}x fewer passes\nat the same quality",
        xy=(8.0, 0.85),
        color=INK, fontsize=11, ha="left", va="center",
    )

    fig.suptitle(
        "Parallel unmasking in a diffusion language model: budgeting the set, "
        "not the token",
        color=INK, fontsize=13, x=0.008, ha="left", y=0.985,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    out = os.path.join(ROOT, "docs", "before_after.png")
    fig.savefig(out, facecolor=SURFACE, dpi=170)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
