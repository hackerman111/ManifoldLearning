"""Observed ranges and means on two distinct measurement designs."""

import csv
from pathlib import Path

import matplotlib as mpl
import numpy as np

mpl.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parents[1]
mpl.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "svg.fonttype": "none",
        "svg.hashsalt": "grass26osc",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.spines.bottom": False,
        "text.color": "#1e3045",
        "xtick.color": "#40546a",
        "ytick.color": "#40546a",
        "axes.labelcolor": "#40546a",
    }
)
STYLES = [
    ("Grassmann", "#667581", "s"),
    ("Grassmann + уточнение", "#9d5a91", "D"),
    ("meanMAVE", "#0072b2", "^"),
    ("Гармоническая регрессия", "#c64a02", "o"),
]


def panel(ax, title, source, families, main):
    with (HERE / "outputs" / source).open() as stream:
        rows = [
            r
            for r in csv.DictReader(stream)
            if r.get("scheme", "independent") == "independent"
        ]
    ticks = np.arange(len(families))
    ax.set_title(title, fontsize=12, weight="bold", loc="left", pad=12)
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(len(families) - 0.47, -0.5)
    ax.set_yticks(ticks, ["Фазы" if k == "shifted" else f"a = {k}" for k in families])
    ax.set_xticks(np.arange(6) / 5)
    ax.set_xlabel("EDR", labelpad=7)
    ax.tick_params(length=0, pad=6)
    ax.set_axisbelow(True)
    ax.grid(axis="x", lw=0.6, color="#d8e1e9")
    ax.axvspan(0, 0.1, facecolor="#e7f5eb", lw=0, zorder=-2)
    ax.axvline(0.1, linewidth=0.8, ls="--", color="#47815b", zorder=0)
    ax.hlines(ticks[:-1] + 0.5, -0.02, 1.02, color="#d8e1e9", lw=0.6)
    for k, (arm, (name, color, marker)) in enumerate(
        zip(("grass", "pool", "mave", main), STYLES, strict=True)
    ):
        for i, family in enumerate(families):
            v = np.array(
                [
                    float(r["edr"])
                    for r in rows
                    if r["arm"] == arm and r.get("family", r.get("a")) == family
                ]
            )
            assert len(v) == (20 if main == "search" else 30 if family == "8" else 15)
            y = i + (k - 1.5) * 0.20
            ax.plot([v.min(), v.max()], [y, y], color=color, lw=1.35, alpha=0.73)
            ax.scatter(
                v.mean(),
                y,
                color=color,
                marker=marker,
                s=37,
                edgecolors="white",
                linewidth=0.6,
                label=name if i == 0 else None,
                zorder=3,
            )


if __name__ == "__main__":
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 6.65))
    fig.subplots_adjust(left=0.08, right=0.98, bottom=0.16, top=0.81, wspace=0.26)
    fig.text(
        0.025,
        0.944,
        "Восстановление трёх направлений при разной частоте",
        size=16,
        weight="bold",
    )
    fig.text(
        0.025,
        0.895,
        "Метка показывает среднюю EDR, отрезок охватывает все повторы. "
        "Зелёная полоса соответствует EDR ≤ 0.1.",
    )
    panel(
        axes[0],
        "Независимые точки",
        "scores.csv",
        ["0.5", "1", "1.5", "2", "3", "4", "6", "8"],
        "harmonic",
    )
    panel(
        axes[1],
        "Два радиуса и 300 независимых точек",
        "scales.csv",
        ["3", "4", "6", "8", "shifted"],
        "search",
    )
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="lower center",
        ncols=4,
        frameon=False,
        bbox_to_anchor=(0.5, 0.005),
        handletextpad=0.35,
    )
    target = HERE / "plots" / "frequency.svg"
    fig.savefig(target, metadata={"Date": None})
    target.write_text(
        "".join(line.rstrip() + "\n" for line in target.read_text().splitlines())
    )
    plt.close(fig)
