"""Evaluation of a trained analyser, baselines and a feature/model ablation."""

from __future__ import annotations

import time

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from .evaluation import classification_metrics, multilabel_metrics, rating_metrics
from .features import SentimentFeatures, char_tfidf, word_tfidf
from .models import ReviewAnalyzer, make_logreg
from .rules import keyword_departments
from .taxonomy import DEPARTMENTS, FEEDBACK_TYPES, ISSUE_KEYS


def stars_to_feedback(stars: int) -> str:
    """The naive mapping a star-only system would use."""
    return "negative" if stars <= 2 else "positive" if stars >= 4 else "mixed"


def evaluate_analyzer(model: ReviewAnalyzer, df: pd.DataFrame) -> dict:
    """Score every task the dataset has labels for."""
    stars = df["stars_given"].tolist() if "stars_given" in df else None
    results = model.analyze_batch(df["text"].tolist(), stars)
    metrics: dict = {"n": len(df)}

    if "rating" in df:
        y_pred = [r["rating"]["predicted"] for r in results]
        metrics["rating"] = rating_metrics(df["rating"].astype(int), y_pred)
        if stars is not None:
            true_gap = (df["rating"].astype(int) - df["stars_given"].astype(int)).abs() >= model.discrepancy_threshold
            flagged = np.asarray([bool(r["rating"]["discrepancy"]) for r in results])
            tp = int((flagged & true_gap.to_numpy()).sum())
            metrics["discrepancy"] = {
                "true_mismatches": int(true_gap.sum()),
                "flagged": int(flagged.sum()),
                "precision": tp / max(int(flagged.sum()), 1),
                "recall": tp / max(int(true_gap.sum()), 1),
            }
    if "feedback_type" in df:
        y_pred = [r["feedback_type"]["label"] for r in results]
        metrics["feedback_type"] = classification_metrics(df["feedback_type"], y_pred, FEEDBACK_TYPES)
    if "departments" in df:
        y_pred = [[d["department"] for d in r["departments"]] for r in results]
        metrics["departments"] = multilabel_metrics(df["departments"], y_pred, DEPARTMENTS)
    if "primary_department" in df:
        y_pred = [r["primary_department"] for r in results]
        metrics["primary_department"] = classification_metrics(df["primary_department"], y_pred, DEPARTMENTS)
    if "issues" in df:
        y_pred = [[i["issue"] for i in r["issues"]] for r in results]
        metrics["issues"] = multilabel_metrics(df["issues"], y_pred, ISSUE_KEYS)
    return metrics


def star_baselines(df: pd.DataFrame) -> dict:
    """How well does the attached star rating describe the text?"""
    if "stars_given" not in df:
        return {}
    out: dict = {}
    stars = df["stars_given"].astype(int)
    if "rating" in df:
        out["rating"] = rating_metrics(df["rating"].astype(int), stars)
    if "feedback_type" in df:
        out["feedback_type"] = classification_metrics(df["feedback_type"], stars.map(stars_to_feedback), FEEDBACK_TYPES)
    return out


def issue_mode_comparison(model: ReviewAnalyzer, datasets: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Rules vs. statistical model vs. hybrid for issue extraction."""
    rows = []
    original = model.issue_mode
    try:
        for mode in ("rules", "model", "hybrid"):
            model.issue_mode = mode
            for name, df in datasets.items():
                if "issues" not in df:
                    continue
                res = model.analyze_batch(df["text"].tolist())
                m = multilabel_metrics(df["issues"], [[i["issue"] for i in r["issues"]] for r in res], ISSUE_KEYS)
                rows.append(
                    {
                        "dataset": name,
                        "method": mode,
                        "micro_precision": m["micro_precision"],
                        "micro_recall": m["micro_recall"],
                        "micro_f1": m["micro_f1"],
                        "macro_f1": m["macro_f1"],
                    }
                )
    finally:
        model.issue_mode = original
    return pd.DataFrame(rows)


def department_comparison(model: ReviewAnalyzer, datasets: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Keyword baseline vs. classifier vs. classifier + aspect model."""
    rows = []
    original = model.aspect_department_threshold
    try:
        for name, df in datasets.items():
            if "departments" not in df:
                continue
            kw = [keyword_departments(t) for t in df["text"]]
            m = multilabel_metrics(df["departments"], kw, DEPARTMENTS)
            rows.append({"dataset": name, "method": "keyword lexicon", **_ml_summary(m)})
            for label, thr in (("classifier", None), ("classifier + aspects", original or 0.9)):
                model.aspect_department_threshold = thr
                res = model.analyze_batch(df["text"].tolist())
                pred = [[d["department"] for d in r["departments"]] for r in res]
                m = multilabel_metrics(df["departments"], pred, DEPARTMENTS)
                rows.append({"dataset": name, "method": label, **_ml_summary(m)})
    finally:
        model.aspect_department_threshold = original
    return pd.DataFrame(rows)


def consistency_comparison(model: ReviewAnalyzer, datasets: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Feedback-type macro-F1 with and without the consistency rules."""
    rows = []
    original = model.consistency_rules
    try:
        for name, df in datasets.items():
            if "feedback_type" not in df:
                continue
            for label, flag in (("classifier only", False), ("classifier + consistency rules", True)):
                model.consistency_rules = flag
                res = model.analyze_batch(df["text"].tolist())
                m = classification_metrics(df["feedback_type"], [r["feedback_type"]["label"] for r in res], FEEDBACK_TYPES)
                rows.append({"dataset": name, "method": label, "accuracy": m["accuracy"], "macro_f1": m["macro_f1"]})
    finally:
        model.consistency_rules = original
    return pd.DataFrame(rows)


def _ml_summary(m: dict) -> dict:
    return {
        "micro_precision": m["micro_precision"],
        "micro_recall": m["micro_recall"],
        "micro_f1": m["micro_f1"],
        "macro_f1": m["macro_f1"],
        "subset_accuracy": m["subset_accuracy"],
    }


# ---------------------------------------------------------------------------
# Ablation: which features / classifiers matter for rating and feedback type?
# ---------------------------------------------------------------------------

ABLATION_CONFIGS = [
    # name, feature blocks, classifier factory
    ("Sentiment lexicon features + LogReg", ("sent",), lambda: make_logreg(4.0)),
    ("Word TF-IDF + Complement NB", ("word",), lambda: ComplementNB(alpha=0.3)),
    ("Word TF-IDF + LogReg", ("word",), lambda: make_logreg(4.0)),
    ("Word+Char TF-IDF + LogReg", ("word", "char"), lambda: make_logreg(4.0)),
    ("Word+Char TF-IDF + Sentiment + LinearSVC", ("word", "char", "sent"), lambda: LinearSVC(C=0.5)),
    ("Word+Char TF-IDF + Sentiment + LogReg (final)", ("word", "char", "sent"), lambda: make_logreg(4.0)),
]


def ablation(train: pd.DataFrame, eval_sets: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Train each configuration on ``train`` and score rating + feedback type."""
    texts = train["text"].tolist()
    extractors = {
        "word": word_tfidf().fit(texts),
        "char": char_tfidf().fit(texts),
        "sent": Pipeline([("extract", SentimentFeatures()), ("scale", StandardScaler())]).fit(texts),
    }

    def blocks(frame: pd.DataFrame) -> dict:
        t = frame["text"].tolist()
        return {k: sp.csr_matrix(e.transform(t)) for k, e in extractors.items()}

    train_blocks = blocks(train)
    eval_blocks = {name: blocks(df) for name, df in eval_sets.items()}
    rows = []
    for name, parts, factory in ABLATION_CONFIGS:
        X_train = sp.hstack([train_blocks[p] for p in parts]).tocsr()
        row: dict = {"configuration": name}
        start = time.perf_counter()
        for task in ("rating", "feedback_type"):
            clf = factory().fit(X_train, train[task])
            for set_name, df in eval_sets.items():
                X = sp.hstack([eval_blocks[set_name][p] for p in parts]).tocsr()
                pred = clf.predict(X)
                if task == "rating":
                    m = rating_metrics(df["rating"].astype(int), pred)
                    row[f"{set_name} rating acc"] = m["accuracy"]
                    row[f"{set_name} rating MAE"] = m["mae"]
                    row[f"{set_name} rating QWK"] = m["qwk"]
                else:
                    m = classification_metrics(df["feedback_type"], pred, FEEDBACK_TYPES)
                    row[f"{set_name} feedback macro-F1"] = m["macro_f1"]
        row["train+predict seconds"] = time.perf_counter() - start
        rows.append(row)
    return pd.DataFrame(rows)

