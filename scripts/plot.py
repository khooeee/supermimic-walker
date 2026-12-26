"""Draw the comparison from results/methods.json: uv run scripts/plot.py"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SURFACE, INK, MUTED, GRID = "#ffffff", "#191919", "#666666", "#e6e6e6"
METHODS = (("supermimic", "SuperMimic", "#257de0"), ("ppo", "PPO", "#f47230"))
RESULTS = Path("results")

plt.rcParams.update(
    {
        "font.family": ["Helvetica Neue", "Arial", "DejaVu Sans"],
        "font.size": 11,
        "text.color": INK,
        "axes.edgecolor": GRID,
        "axes.labelcolor": MUTED,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "lines.solid_capstyle": "round",
    }
)


def draw(axes, records: list[dict], key: str, scale: float, label: str) -> None:
    for method, name, color in METHODS:
        runs = [record["scores"] for record in records if record["method"] == method]
        x = np.mean([[score[key] * scale for score in run] for run in runs], axis=0)
        y = np.array([[score["return"] for score in run] for run in runs])
        axes.fill_between(x, y.min(0), y.max(0), color=color, alpha=0.1, lw=0)
        axes.plot(x, y.mean(0), color=color, linewidth=2, label=name)
    axes.set_xlim(0, None)
    axes.set_ylim(0, 1)
    axes.set_xlabel(label)
    axes.spines[["top", "right", "left"]].set_visible(False)
    axes.grid(axis="y", color=GRID, linewidth=1)
    axes.set_axisbelow(True)
    axes.tick_params(length=0)


if __name__ == "__main__":
    records = json.loads((RESULTS / "methods.json").read_text())
    figure, (by_time, by_steps) = plt.subplots(
        1, 2, figsize=(9.6, 4.6), dpi=160, facecolor=SURFACE, sharey=True
    )
    figure.subplots_adjust(left=0.075, right=0.975, top=0.77, bottom=0.13, wspace=0.1)
    figure.text(0.075, 0.93, "Learning to walk at the speed asked for", fontsize=14, weight="bold")
    figure.text(
        0.075, 0.875, "Average of 3 runs, shading shows the best and worst run", color=MUTED
    )
    draw(by_time, records, "seconds", 1, "Training time (seconds)")
    draw(by_steps, records, "sim_steps", 1e-6, "Simulator steps used (millions)")
    by_time.set_ylabel("Score (1 = perfect)")
    by_time.legend(loc="lower left", bbox_to_anchor=(-0.02, 1.0), ncols=2, frameon=False)
    figure.savefig(RESULTS / "methods.png")
