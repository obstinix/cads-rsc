"""Paths, model comparison and chart style shared by the studies."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import cross_validate

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RESULTS = ROOT / "results"
SEED = 42

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, SOFT, GRID, SURFACE = "#0b0b0b", "#52514e", "#e1e0d9", "#fcfcfb"

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "figure.dpi": 150, "savefig.bbox": "tight", "font.size": 10,
    "text.color": INK, "axes.labelcolor": SOFT, "xtick.color": SOFT, "ytick.color": SOFT,
    "axes.edgecolor": GRID, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 0.7,
    "axes.titlesize": 10, "axes.titleweight": "bold", "axes.titlelocation": "left",
})


def compare_models(models, X, y, cv, scoring, groups=None):
    """Cross-validates every model on the same folds. Returns one row per model, in the given order."""
    rows = []
    for name, model in models.items():
        scores = cross_validate(model, X, y, cv=cv, scoring=scoring, groups=groups)
        row = {"model": name}
        for metric in scoring:
            values = scores[f"test_{metric}"]
            values = -values if scoring[metric].startswith("neg_") else values
            row[metric], row[f"{metric}_sd"] = values.mean(), values.std(ddof=1)
        rows.append(row)
    return pd.DataFrame(rows).set_index("model")


def save_json(study, results):
    def plain(value):
        if isinstance(value, dict):
            return {str(k): plain(v) for k, v in value.items()}
        if isinstance(value, (list, tuple, np.ndarray)):
            return [plain(v) for v in value]
        if isinstance(value, np.generic):
            value = value.item()
        return round(value, 4) if isinstance(value, float) else value

    folder = RESULTS / study
    folder.mkdir(parents=True, exist_ok=True)
    text = json.dumps(plain(results), indent=2, ensure_ascii=False)
    (folder / "metrics.json").write_text(text + "\n", encoding="utf-8", newline="\n")


def save_figure(study, name, figure):
    folder = RESULTS / study
    folder.mkdir(parents=True, exist_ok=True)
    figure.savefig(folder / f"{name}.png", metadata={"Software": None})
    plt.close(figure)


def plot_comparison(axis, table, metric, label, chosen):
    """Mean cross-validation score per model with one standard deviation across folds."""
    table = table[::-1]
    positions = range(len(table))
    colors = [BLUE if name == chosen else SOFT for name in table.index]
    axis.hlines(positions, table[metric] - table[f"{metric}_sd"], table[metric] + table[f"{metric}_sd"], color=colors, linewidth=2)
    axis.scatter(table[metric], positions, color=colors, s=50, zorder=3)
    for position, value in zip(positions, table[metric]):
        axis.annotate(f"{value:.3f}", (value, position), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=9)
    axis.set_yticks(positions, table.index)
    axis.set_ylim(-0.6, len(table) - 0.3)
    axis.grid(axis="y", visible=False)
    axis.set_xlabel(label)


def plot_predictions(axis, actual, predicted, unit):
    low, high = 0, max(np.max(actual), np.max(predicted)) * 1.05
    axis.plot([low, high], [low, high], color=SOFT, linewidth=1)
    axis.scatter(actual, predicted, s=36, color=BLUE, edgecolor=SURFACE, linewidth=1, zorder=3)
    axis.text(0.97, 0.04, "Line: exact prediction", transform=axis.transAxes, ha="right", color=SOFT, fontsize=9)
    axis.set(xlabel=f"Actual {unit}", ylabel=f"Predicted {unit}", xlim=(low, high), ylim=(low, high), aspect="equal")
