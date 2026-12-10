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


def plot_confusion_matrix(cm, labels, path: str | Path, title: str, normalize: bool = True) -> None:
    """Save a confusion-matrix heat map (requires matplotlib)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cm = np.asarray(cm, dtype=float)
    shown = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1) if normalize else cm
    size = max(4.0, 0.75 * len(labels) + 2.0)
    fig, ax = plt.subplots(figsize=(size + 1, size))
    im = ax.imshow(shown, cmap="Blues", vmin=0, vmax=1 if normalize else None)
    ax.set_xticks(range(len(labels)), [str(label) for label in labels], rotation=35, ha="right")
    ax.set_yticks(range(len(labels)), [str(label) for label in labels])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    for i in range(len(labels)):
        for j in range(len(labels)):
            value = shown[i, j]
            text = f"{value:.2f}" if normalize else f"{int(value)}"
            ax.text(j, i, text, ha="center", va="center", fontsize=8, color="white" if value > 0.6 else "#222222")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_per_class_f1(per_class: dict, path: str | Path, title: str) -> None:
    """Horizontal bar chart of per-class F1 for multi-label tasks."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = list(per_class)
    f1s = [per_class[n]["f1"] for n in names]
    fig, ax = plt.subplots(figsize=(7, 0.35 * len(names) + 1.5))
    ax.barh(names, f1s, color="#3b6ea8")
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xlabel("F1")
    ax.set_title(title)
    ax.grid(axis="x", alpha=0.3)
    for i, v in enumerate(f1s):
        ax.text(min(v + 0.01, 0.93), i, f"{v:.2f}", va="center", fontsize=8)
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)
