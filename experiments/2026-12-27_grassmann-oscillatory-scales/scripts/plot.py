"""Plot measured EDR on each input design using the audited CSV only."""

import csv
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter

HERE = Path(__file__).resolve().parents[1]
LABELS = {
    "original2": "a = 2",
    "original8": "a = 8",
    "original32": "a = 32",
    "original64": "a = 64",
    "chirp": "Переменная частота",
    "triangle": "Треугольные волны",
    "beat": "Биения",
    "warped": "Искажённые волны",
    "radial": "Радиальная волна",
    "phase": "Модуляция фазы",
    "square": "Прямоугольные волны",
    "mixed": "Смесь частот",
    "amplitude": "Модуляция амплитуды",
    "switch": "Переключение знака",
}


def main():
    with (HERE / "outputs" / "summary.csv").open() as f:
        stats = {(r["family"], r["design"], r["arm"]): r for r in csv.DictReader(f)}
    assert set(LABELS) == {k[0] for k in stats}
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10.2,
            "svg.fonttype": "none",
            "svg.hashsalt": "oscillations-27",
            "axes.labelcolor": "#213148",
            "xtick.color": "#40526b",
            "ytick.color": "#213148",
            "text.color": "#213148",
        }
    )
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 6.6), sharey=True)
    fig.subplots_adjust(left=0.208, bottom=0.16, top=0.825, right=0.978, wspace=0.115)
    fig.text(
        0.028,
        0.941,
        "Восстановление трёх направлений при неизвестной частоте",
        fontsize=16,
        fontweight="bold",
    )
    fig.text(
        0.028,
        0.892,
        "Средняя EDR по 30 выборкам для a = 8 и по 12 для остальных строк. "
        "Меньше означает точнее.",
        color="#4b5c72",
        fontsize=11,
    )
    rows = np.arange(len(LABELS))
    for ax, design, title, main_arm, name in zip(
        axes,
        ("passive", "active"),
        ("Готовая выборка", "Управляемые измерения"),
        ("spectral", "adaptive"),
        ("Спектральный отбор", "Адаптивный метод"),
        strict=True,
    ):
        ax.set_title(title, loc="left", fontsize=12, fontweight="bold", pad=9)
        ax.set_xlim(-0.02, 1.02)
        ax.set_ylim(len(rows) - 0.42, -0.58)
        ax.axvspan(0, 0.1, facecolor="#dcefe5", alpha=0.72, zorder=0)
        ax.axvline(0.1, ls=(0, (3, 3)), color="#6f8f7e", lw=1, zorder=1)
        ax.set_xticks(np.arange(6) / 5)
        ax.set_yticks(rows, labels=LABELS.values())
        ax.xaxis.set_major_formatter(
            FuncFormatter(lambda x, pos: f"{x:.1f}".replace(".", ","))
        )
        ax.grid(axis="x", lw=0.65, color="#ccd4dc")
        ax.tick_params(length=0, pad=6)
        for y in [3.5, 9.5]:
            ax.axhline(y, color="#ccd4dc", lw=0.85)
        for spine in ax.spines.values():
            spine.set_visible(False)
        for offset, arm, label, m, color in (
            (-0.21, main_arm, name, "o", "#006d77"),
            (0, "pool", "Grassmann + pool", "s", "#586886"),
            (0.21, "mave", "meanMAVE", "^", "#bd5013"),
        ):
            xs = [float(stats[f, design, arm]["edr"]) for f in LABELS]
            ax.scatter(
                xs,
                rows + offset,
                s=31,
                label=label,
                marker=m,
                color=color,
                zorder=3,
                linewidth=0.48,
                edgecolors="white",
            )
        ax.legend(
            frameon=False,
            loc="upper center",
            bbox_to_anchor=(0.5, -0.062),
            ncol=3,
            fontsize=9.0,
            handlelength=1,
            handletextpad=0.38,
            columnspacing=0.85,
        )
    fig.text(
        0.028,
        0.024,
        "Зелёная область соответствует EDR ≤ 0,1. "
        "Внутри каждой панели методы получают одни и те же 1000 точек.",
        fontsize=10,
        color="#4b5c72",
    )
    out = HERE / "plots" / "recovery.svg"
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, metadata={"Date": None})
    plt.close(fig)
    out.write_text(
        "".join(line.rstrip() + "\n" for line in out.read_text().splitlines())
    )


if __name__ == "__main__":
    main()
