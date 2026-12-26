"""Generate the paired weak-axis chart from the checked scores."""

import csv
from pathlib import Path

import matplotlib as mpl
import numpy as np

mpl.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
ARMS = {
    "grass": ("Grassmann", "#606D78", "s"),
    "candidate": ("Новые окна", "#D55E00", "o"),
    "mave": ("meanMAVE", "#0072B2", "^"),
    "grass+pooled": ("Исходный + уточнение", "#96589E", "P"),
    "candidate+pooled": ("Окна + уточнение", "#009E73", "D"),
}
PATH_ARMS = {
    "grass": ARMS["grass"],
    "select": ("Выбор шага", "#D55E00", "o"),
    "mave": ARMS["mave"],
    "grass+pooled": ARMS["grass+pooled"],
    "select+pooled": ("Уточнение + выбор", "#009E73", "D"),
}
PANELS = {
    "additive": ("Additive (25, 3)", 1.0),
    "weak": ("Weak (8, 2)", 0.6),
    "mixture": ("Mixture (8, 2)", 0.6),
}
mpl.rcParams.update(
    {
        "font.size": 9,
        "axes.titleweight": "bold",
        "axes.titlesize": 11,
        "font.family": "DejaVu Sans",
        "text.color": "#243044",
        "xtick.color": "#435068",
        "ytick.color": "#435068",
        "axes.spines.top": False,
        "axes.spines.left": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#9fa9b3",
        "svg.hashsalt": "paired-weak",
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
    }
)


def plot(arms, groups, stem, heading):
    with (ROOT / "outputs/scores.csv").open() as stream:
        values = {
            (r["family"], r["arm"], int(r["seed"])): float(r["weak"])
            for r in csv.DictReader(stream)
            if r["group"] in groups and r["family"] in PANELS
        }
    seeds = sorted({s for _, _, s in values})
    loc = np.arange(len(seeds))
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3 + len(seeds) / 4), sharey=True)
    fig.subplots_adjust(left=0.086, right=0.98, top=0.90, bottom=0.06, wspace=0.12)
    fig.text(
        0.017,
        0.971,
        heading,
        fontsize=15,
        weight="bold",
    )
    fig.text(
        0.017,
        0.947,
        "Синус угла между осью и оценкой EDR. Каждая строка соответствует одному seed.",
    )
    for ax, (family, (title, limit)) in zip(axes, PANELS.items(), strict=True):
        ax.set_title(title, pad=10)
        if len(groups) > 1:
            ax.axhline(19.5, color="#58677c", lw=0.9, ls="--")
        data = np.array([[values[family, arm, s] for s in seeds] for arm in arms])
        if family == "additive":
            ax.axvspan(0.9, 1.0, color="#faece5", lw=0)
        else:
            limit = max(limit, np.ceil(10 * data.max()) / 10)
        ax.set_xlim(-0.015 * limit, limit * 1.022)
        ax.set_xticks(np.arange(0, limit + 0.001, 0.2 if limit > 0.7 else 0.1))
        ax.set_yticks(loc, labels=seeds)
        ax.set_ylim(len(seeds) - 0.45, -0.55)
        ax.tick_params(axis="both", length=0, pad=6)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#e2e7ec", lw=0.6)
        ax.hlines(loc, data.min(0), data.max(0), lw=1, color="#c8d0d6")
        for idx, (label, color, marker) in enumerate(arms.values()):
            ax.scatter(
                data[idx],
                loc + (idx - 2) * 0.175,
                s=22,
                label=label,
                c=color,
                marker=marker,
                linewidths=0.6,
                edgecolors="white",
                zorder=3,
            )
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="lower center",
        ncols=5,
        frameon=False,
        bbox_to_anchor=(0.5, 0.005),
        fontsize=9,
        handletextpad=0.2,
    )
    for ext in ["svg", "png", "pdf"]:
        path = ROOT / f"plots/{stem}.{ext}"
        fig.savefig(
            path,
            dpi=300,
            metadata={"Date": None} if ext == "svg" else {},
        )
        if ext == "svg":
            lines = path.read_text().splitlines()
            path.write_text("".join(line.rstrip() + "\n" for line in lines))
    plt.close(fig)


if __name__ == "__main__":
    plot(
        ARMS,
        ("holdout", "repeat"),
        "weak-axes",
        "Ошибка слабой оси на независимых выборках",
    )
    plot(PATH_ARMS, ("path",), "path", "Выбор шага по ошибке прогноза")
