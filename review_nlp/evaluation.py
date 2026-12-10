"""Evaluation metrics and plots for every task."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    hamming_loss,
    mean_absolute_error,
    precision_recall_fscore_support,
)
from sklearn.preprocessing import MultiLabelBinarizer


def rating_metrics(y_true: Sequence[int], y_pred: Sequence[int]) -> dict:
    """Ordinal-aware metrics for the 1-5 rating task.

    * ``accuracy`` and ``macro_f1`` treat ratings as classes,
    * ``mae`` and ``within_one`` reward near misses (4 vs 5 is not as bad as 1 vs 5),
    * ``qwk`` (quadratic weighted kappa) is the standard agreement score for ordinal labels.
    """
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    labels = [1, 2, 3, 4, 5]
    return {
        "n": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "within_one": float(np.mean(np.abs(y_true - y_pred) <= 1)),
        "qwk": float(cohen_kappa_score(y_true, y_pred, weights="quadratic", labels=labels)),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
        "labels": labels,
    }


def classification_metrics(y_true: Sequence[str], y_pred: Sequence[str], labels: Sequence[str]) -> dict:
    """Accuracy, macro-F1, per-class report and confusion matrix."""
    labels = list(labels)
    return {
        "n": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "report": classification_report(y_true, y_pred, labels=labels, output_dict=True, zero_division=0),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
        "labels": labels,
    }


def multilabel_metrics(y_true: Sequence[Sequence[str]], y_pred: Sequence[Sequence[str]], classes: Sequence[str]) -> dict:
    """Micro/macro/sample-averaged P/R/F1, subset accuracy and Hamming loss."""
    mlb = MultiLabelBinarizer(classes=list(classes))
    yt = mlb.fit_transform([list(y) for y in y_true])
    yp = mlb.transform([list(y) for y in y_pred])
    p_mi, r_mi, f_mi, _ = precision_recall_fscore_support(yt, yp, average="micro", zero_division=0)
    p_ma, r_ma, f_ma, _ = precision_recall_fscore_support(yt, yp, average="macro", zero_division=0)
    per_p, per_r, per_f, per_s = precision_recall_fscore_support(yt, yp, average=None, zero_division=0)
    per_class = {
        c: {"precision": float(p), "recall": float(r), "f1": float(f), "support": int(s)}
        for c, p, r, f, s in zip(classes, per_p, per_r, per_f, per_s)
    }
    return {
        "n": int(len(yt)),
        "micro_precision": float(p_mi),
        "micro_recall": float(r_mi),
        "micro_f1": float(f_mi),
        "macro_precision": float(p_ma),
        "macro_recall": float(r_ma),
        "macro_f1": float(f_ma),
        "samples_f1": float(f1_score(yt, yp, average="samples", zero_division=0)),
        "subset_accuracy": float(accuracy_score(yt, yp)),
        "hamming_loss": float(hamming_loss(yt, yp)),
        "per_class": per_class,
    }


# ---------------------------------------------------------------------------
# Plots: one sequential blue ramp for magnitudes, fixed categorical order for
# series, recessive axes; text stays in text colours.
# ---------------------------------------------------------------------------

SEQUENTIAL_BLUE = ["#f4f8fd", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
SERIES_COLORS = ["#257de0", "#f47230", "#00b894"]  # categorical slots 1-3, always in this order
TEXT_PRIMARY = "#191919"
TEXT_SECONDARY = "#666666"
GRID = "#e6e6e6"


def _pyplot():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.titleweight": "bold",
            "axes.edgecolor": GRID,
            "axes.labelcolor": TEXT_SECONDARY,
            "xtick.color": TEXT_SECONDARY,
            "ytick.color": TEXT_SECONDARY,
            "text.color": TEXT_PRIMARY,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    return plt


def _save(fig, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160, bbox_inches="tight", facecolor="white")
    import matplotlib.pyplot as plt

    plt.close(fig)


def plot_confusion_matrix(
    cm, labels, path: str | Path, title: str, normalize: bool = True, xlabel: str = "Predicted", ylabel: str = "True"
) -> None:
    """Save a confusion-matrix heat map (row-normalised by default; requires matplotlib)."""
    plt = _pyplot()
    from matplotlib.colors import LinearSegmentedColormap

    cm = np.asarray(cm, dtype=float)
    shown = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1) if normalize else cm
    size = max(3.6, 0.62 * len(labels) + 1.8)
    fig, ax = plt.subplots(figsize=(size + 0.9, size))
    cmap = LinearSegmentedColormap.from_list("blue_ramp", SEQUENTIAL_BLUE)
    vmax = 1 if normalize else max(float(shown.max()), 1.0)
    im = ax.imshow(shown, cmap=cmap, vmin=0, vmax=vmax)
    ax.set_xticks(range(len(labels)), [str(label) for label in labels], rotation=35 if len(labels) > 3 else 0, ha="right" if len(labels) > 3 else "center")
    ax.set_yticks(range(len(labels)), [str(label) for label in labels])
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title, loc="left")
    for spine in ax.spines.values():
        spine.set_visible(False)
    for i in range(len(labels)):
        for j in range(len(labels)):
            value = shown[i, j]
            text = f"{value:.2f}" if normalize else f"{int(value)}"
            dark_cell = value > 0.55 * vmax
            ax.text(j, i, text, ha="center", va="center", fontsize=8, color="white" if dark_cell else TEXT_PRIMARY)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.outline.set_visible(False)
    cbar.ax.tick_params(colors=TEXT_SECONDARY, labelsize=7)
    if normalize:
        cbar.set_label("share of the row", color=TEXT_SECONDARY)
    _save(fig, path)


def plot_per_class_f1(per_class: dict, path: str | Path, title: str) -> None:
    """Horizontal bar chart of per-class F1 (with support in the label)."""
    plt = _pyplot()
    names = list(per_class)
    f1s = [per_class[n]["f1"] for n in names]
    labels = [f"{n} (n={per_class[n]['support']})" if "support" in per_class[n] else n for n in names]
    fig, ax = plt.subplots(figsize=(6.2, 0.32 * len(names) + 1.2))
    ax.barh(labels, f1s, color=SERIES_COLORS[0], height=0.6)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.08)
    ax.set_xlabel("F1")
    ax.set_title(title, loc="left")
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for i, v in enumerate(f1s):
        ax.text(v + 0.01, i, f"{v:.2f}", va="center", fontsize=8, color=TEXT_PRIMARY)
    _save(fig, path)


def plot_grouped_bars(
    categories: Sequence[str], series: dict[str, Sequence[float]], path: str | Path, title: str, ylabel: str, ylim: float = 1.0
) -> None:
    """Grouped vertical bars, at most three series (fixed colour order) with value labels."""
    plt = _pyplot()
    names = list(series)[:3]
    n_cat, n_ser = len(categories), len(names)
    width = 0.8 / n_ser
    fig, ax = plt.subplots(figsize=(max(5.5, 1.25 * n_cat + 1.5), 3.4))
    x = np.arange(n_cat)
    for k, name in enumerate(names):
        values = np.asarray(series[name], dtype=float)
        pos = x - 0.4 + width * (k + 0.5)
        ax.bar(pos, values, width=width * 0.92, color=SERIES_COLORS[k], label=name)
        for xi, v in zip(pos, values):
            if not np.isnan(v):
                ax.text(xi, v + ylim * 0.012, f"{v:.2f}", ha="center", va="bottom", fontsize=7, color=TEXT_PRIMARY)
    ax.set_xticks(x, categories)
    ax.set_ylim(0, ylim * 1.08)
    ax.set_ylabel(ylabel)
    ax.set_title(title, loc="left")
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=8, ncol=n_ser, loc="upper left", bbox_to_anchor=(0, -0.12))
    _save(fig, path)


def plot_cv_curves(Cs: Sequence[float], curves: dict[str, Sequence[float]], path: str | Path, title: str, ylabel: str) -> None:
    """Cross-validated score against the regularisation strength C (log x-axis), one line per setting."""
    plt = _pyplot()
    fig, ax = plt.subplots(figsize=(5.2, 3.2))
    for k, (name, scores) in enumerate(list(curves.items())[:3]):
        ax.plot(Cs, scores, color=SERIES_COLORS[k], linewidth=2, marker="o", markersize=5, label=name)
        best = int(np.nanargmax(scores))
        ax.annotate(f"{scores[best]:.3f}", (Cs[best], scores[best]), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=7, color=TEXT_PRIMARY)
    ax.set_xscale("log")
    ax.minorticks_off()  # only the grid values as ticks; log minor labels would clutter the axis
    ax.set_xticks(list(Cs), [f"{c:g}" for c in Cs])
    ax.set_xlabel("C (inverse regularisation strength)")
    ax.set_ylabel(ylabel)
    ax.set_title(title, loc="left")
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=8)
    _save(fig, path)


def plot_difference_bars(
    differences: Sequence[int], shares: Sequence[float], path: str | Path, title: str, xlabel: str, flag_at: int = 2
) -> None:
    """Share of reviews per (text rating - stars) difference; differences of ``flag_at`` or more stand out."""
    plt = _pyplot()
    fig, ax = plt.subplots(figsize=(5.6, 3.2))
    diffs = list(differences)
    colors = [SERIES_COLORS[1] if abs(d) >= flag_at else SERIES_COLORS[0] for d in diffs]
    bars = ax.bar(diffs, shares, color=colors, width=0.72)
    for bar, v in zip(bars, shares):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.01, f"{100 * v:.1f}%", ha="center", va="bottom", fontsize=7, color=TEXT_PRIMARY)
    ax.set_xticks(diffs, [f"{d:+d}" if d else "0" for d in diffs])
    ax.set_xlabel(xlabel)
    ax.set_ylabel("share of reviews")
    ax.set_ylim(0, max(shares) * 1.15)
    from matplotlib.ticker import PercentFormatter

    ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.set_title(title, loc="left")
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    from matplotlib.patches import Patch

    ax.legend(
        handles=[Patch(color=SERIES_COLORS[0], label="within one star"), Patch(color=SERIES_COLORS[1], label=f"{flag_at}+ stars apart (flagged)")],
        frameon=False, fontsize=8, loc="upper left",
    )
    _save(fig, path)
