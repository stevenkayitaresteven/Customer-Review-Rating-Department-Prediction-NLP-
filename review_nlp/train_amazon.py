"""Train and evaluate the review analyser on Amazon customer reviews.

This is the training run of the project report. The pipeline:

1. **Data**: a reproducible sample of Amazon Reviews 2023 (download on first
   use), cleaned as planned in the progress report (markup stripped, empty and
   duplicate reviews removed). The hand-labelled evaluation reviews
   (``data/gold_amazon.jsonl``) are held out before anything else happens.
2. **Labels**: the star rating is the customer's own; department, issue and
   feedback-type labels are derived from the text by labelling functions
   (:mod:`review_nlp.data.weak_labels`).
3. **Split**: stratified by stars into train (70 %), validation (10 %) and
   test (20 %).
4. **Baselines** on the validation split, then **cross-validated tuning** of
   the rating and feedback heads (regularisation and class weighting, macro-F1)
   and a **stemming** check, all on the training split.
5. **Final model** fitted on train + validation with the chosen settings.
6. **Evaluation**: rating against the real stars on the test split; every task
   against the hand labels; text-derived rating vs. stars; mixed-review error
   analysis; and a comparison of training data (synthetic, Amazon, both).
7. **Report**: ``<reports_dir>/TRAINING_REPORT.md``, ``metrics.json`` and figures.
"""

from __future__ import annotations

import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.dummy import DummyClassifier
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score

from .data.amazon import DEFAULT_GOLD_PATH, DEFAULT_SAMPLE_PATH, download_sample, load_amazon_reviews, load_gold_amazon
from .data.generator import generate_dataset
from .data.io import load_reviews, split_labels
from .data.weak_labels import add_derived_labels, derive_clause_labels, derive_labels
from .evaluation import (
    classification_metrics,
    multilabel_metrics,
    plot_confusion_matrix,
    plot_cv_curves,
    plot_difference_bars,
    plot_grouped_bars,
    plot_per_class_f1,
    rating_metrics,
)
from .experiments import consistency_comparison, department_comparison, evaluate_analyzer, issue_mode_comparison, stars_to_feedback
from .models import ReviewAnalyzer, make_logreg, regularization_grid, segments_to_clauses
from .taxonomy import DEPARTMENTS, FEEDBACK_TYPES, ISSUE_KEYS, ISSUES_BY_KEY
from .train import DEFAULT_GOLD_SETS, split_train_test

#: Settings shared by every model trained on Amazon data.
AMAZON_MODEL_DEFAULTS = dict(sentiment_weight=0.5, tol=1e-3, multilabel_solver="lbfgs", multilabel_tol=1e-4)
RATING_CS = (0.5, 1.0, 2.0, 4.0, 8.0)
FEEDBACK_CS = (0.5, 1.0, 2.0, 4.0, 8.0)
CLASS_WEIGHTS = (None, "balanced")

#: Scores of the first version of the labelling functions on the gold set,
#: before one revision made from training-pool reviews (kept for the report).
WEAK_LABELS_V0 = {
    "feedback_accuracy": 0.819,
    "feedback_macro_f1": 0.773,
    "primary_accuracy": 0.650,
    "departments_micro_f1": 0.786,
    "issues_micro_f1": 0.326,
    "issues_micro_precision": 0.789,
    "issues_micro_recall": 0.205,
}


def _logger(verbose: bool):
    start = time.perf_counter()

    def log(*parts):
        if verbose:
            print(f"[{time.perf_counter() - start:7.1f}s]", *parts, flush=True)

    return log


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------


def prepare_amazon_data(
    sample_path: str = DEFAULT_SAMPLE_PATH,
    gold_path: str = DEFAULT_GOLD_PATH,
    seed: int = 42,
    download: bool = True,
    log=print,
    max_reviews: int | None = None,
) -> dict:
    """Load (or download) the sample, hold out the gold reviews, derive labels and split."""
    if not Path(sample_path).exists():
        if not download:
            raise FileNotFoundError(f"{sample_path} not found; run `python -m review_nlp download-amazon`")
        log(f"{sample_path} not found: downloading the Amazon Reviews 2023 sample ...")
        download_sample(sample_path, log=log)
    reviews = load_amazon_reviews(sample_path)
    gold = load_gold_amazon(gold_path, reviews)
    pool = reviews[~reviews["review_id"].isin(gold["review_id"])].reset_index(drop=True)
    if max_reviews is not None and len(pool) > max_reviews:  # quick runs / tests
        pool = pool.sample(n=max_reviews, random_state=seed).reset_index(drop=True)
    log(f"Amazon sample: {len(reviews):,} clean reviews; {len(gold)} held out as hand-labelled gold; {len(pool):,} for training/testing")
    log("Deriving department / issue / feedback labels from the text ...")
    pool = add_derived_labels(pool)
    train_all, test = split_train_test(pool, test_size=0.2, seed=seed)
    train, val = split_train_test(train_all, test_size=0.125, seed=seed)
    stats_path = Path(sample_path).with_suffix(".stats.json")
    cleaning = json.loads(stats_path.read_text()) if stats_path.exists() else {}
    return {"reviews": reviews, "pool": pool, "gold": gold, "train": train, "val": val, "test": test, "train_all": train_all, "cleaning": cleaning}


def describe_data(data: dict) -> dict:
    pool, gold = data["pool"], data["gold"]
    words = pool["text"].str.split().str.len()
    cleaning = data["cleaning"]
    totals = {k: int(sum(v.get(k, 0) for v in cleaning.values())) for k in ("raw", "empty", "invalid_rating", "duplicates", "clean", "sampled")}
    return {
        "categories": sorted(pool["category"].unique().tolist()) if "category" in pool else [],
        "per_category": pool["category"].value_counts().to_dict() if "category" in pool else {},
        "cleaning": totals,
        "cleaning_per_category": cleaning,
        "n_pool": len(pool),
        "n_gold": len(gold),
        "split": {"train": len(data["train"]), "validation": len(data["val"]), "test": len(data["test"])},
        "stars": pool["rating"].value_counts(normalize=True).sort_index().round(4).to_dict(),
        "words": {"median": float(words.median()), "mean": round(float(words.mean()), 1), "p90": float(words.quantile(0.9))},
        "derived_feedback": pool["feedback_type"].value_counts(normalize=True).round(4).to_dict(),
        "derived_departments": pool["departments"].explode().value_counts().to_dict(),
        "derived_primary": pool["primary_department"].value_counts().to_dict(),
        "derived_issues": pool["issues"].explode().dropna().value_counts().to_dict(),
        "gold_feedback": gold["feedback_type"].value_counts().to_dict(),
        "gold_primary": gold["primary_department"].value_counts().to_dict(),
        "gold_departments": gold["departments"].explode().value_counts().to_dict(),
        "gold_issues": gold["issues"].explode().dropna().value_counts().to_dict(),
        "gold_pools": gold["pool"].value_counts().to_dict() if "pool" in gold else {},
    }


def weak_label_quality(gold: pd.DataFrame) -> dict:
    """How well the labelling functions alone reproduce the hand labels."""
    labels = [derive_labels(t, s) for t, s in zip(gold["text"], gold["stars_given"])]
    fb = classification_metrics(gold["feedback_type"], [x["feedback_type"] for x in labels], FEEDBACK_TYPES)
    prim = classification_metrics(gold["primary_department"], [x["primary_department"] for x in labels], DEPARTMENTS)
    depts = multilabel_metrics(gold["departments"], [x["departments"] for x in labels], DEPARTMENTS)
    issues = multilabel_metrics(gold["issues"], [x["issues"] for x in labels], ISSUE_KEYS)
    stars_fb = classification_metrics(gold["feedback_type"], gold["stars_given"].map(stars_to_feedback), FEEDBACK_TYPES)
    return {
        "feedback_type": fb,
        "primary_department": prim,
        "departments": depts,
        "issues": issues,
        "stars_only_feedback": stars_fb,
        "v0": WEAK_LABELS_V0,
    }


# ---------------------------------------------------------------------------
# Baselines and tuning
# ---------------------------------------------------------------------------


def _blocks(model: ReviewAnalyzer, texts) -> dict:
    texts = [str(t) for t in texts]
    union = model.text_features_
    parts = dict(union.transformer_list)
    return {
        "word": sp.csr_matrix(parts["word"].transform(texts)),
        "char": sp.csr_matrix(parts["char"].transform(texts)),
        "sent": sp.csr_matrix(model.sentiment_features_.transform(texts)),
    }


def validation_baselines(train: pd.DataFrame, val: pd.DataFrame, log=print) -> pd.DataFrame:
    """Majority class, lexicon only, word TF-IDF, word+char, word+char+sentiment (default C) on validation."""
    feats = ReviewAnalyzer(**AMAZON_MODEL_DEFAULTS)
    feats.fit_features(train["text"])
    btr, bva = _blocks(feats, train["text"]), _blocks(feats, val["text"])
    w = AMAZON_MODEL_DEFAULTS["sentiment_weight"]
    configs = [
        ("Majority class", None),
        ("Sentiment lexicon features only", lambda b: b["sent"]),
        ("Word TF-IDF", lambda b: b["word"]),
        ("Word + char TF-IDF", lambda b: sp.hstack([b["word"], b["char"]]).tocsr()),
        ("Word + char TF-IDF + sentiment (shared representation)", lambda b: sp.hstack([b["word"], b["char"], w * b["sent"]]).tocsr()),
    ]
    rows = []
    for name, make in configs:
        row = {"model": name}
        t0 = time.perf_counter()
        for task, y_tr, y_va in (
            ("rating", train["rating"].astype(int), val["rating"].astype(int)),
            ("feedback", train["feedback_type"], val["feedback_type"]),
        ):
            if make is None:
                clf = DummyClassifier(strategy="most_frequent").fit(np.zeros((len(y_tr), 1)), y_tr)
                pred = clf.predict(np.zeros((len(y_va), 1)))
            else:
                clf = make_logreg(1.0, tol=1e-3).fit(make(btr), y_tr)
                pred = clf.predict(make(bva))
            if task == "rating":
                m = rating_metrics(y_va, pred)
                row.update({"rating accuracy": m["accuracy"], "rating macro-F1": m["macro_f1"], "rating MAE": m["mae"]})
            else:
                m = classification_metrics(y_va, pred, FEEDBACK_TYPES)
                row.update({"feedback accuracy": m["accuracy"], "feedback macro-F1": m["macro_f1"]})
        row["seconds"] = round(time.perf_counter() - t0, 1)
        rows.append(row)
        log(f"  baseline: {name}: rating macro-F1 {row['rating macro-F1']:.3f}, feedback macro-F1 {row['feedback macro-F1']:.3f}")
    return pd.DataFrame(rows)


def _features_for_cv(texts, stem: bool) -> sp.csr_matrix:
    model = ReviewAnalyzer(**AMAZON_MODEL_DEFAULTS, stem=stem)
    _, X_full = model.fit_features(texts)
    return X_full


def tune_heads(train: pd.DataFrame, cv_rows: int, seed: int, n_jobs: int = -1, log=print) -> dict:
    """Grid search (stratified 3-fold CV, macro-F1) over C and class weighting for the rating and feedback heads.

    The TF-IDF vocabulary is fitted once on the CV subsample (not per fold), a
    small, documented shortcut that keeps the search affordable.
    """
    sub = train.sample(n=min(cv_rows, len(train)), random_state=seed) if len(train) > cv_rows else train
    X = _features_for_cv(sub["text"], stem=False)
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)
    out: dict = {"n_rows": len(sub), "folds": 3}
    for head, y, Cs in (("rating", sub["rating"].astype(int), RATING_CS), ("feedback", sub["feedback_type"], FEEDBACK_CS)):
        grid = {**regularization_grid(Cs), "class_weight": list(CLASS_WEIGHTS)}
        search = GridSearchCV(make_logreg(1.0, tol=1e-3), grid, scoring="f1_macro", cv=cv, n_jobs=n_jobs)
        t0 = time.perf_counter()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            search.fit(X, y)
        res = pd.DataFrame(search.cv_results_)
        reg_key = "param_alpha" if "param_alpha" in res else "param_C"
        res["C"] = 1.0 / res[reg_key].astype(float) if reg_key == "param_alpha" else res[reg_key].astype(float)
        res["class_weight"] = res["param_class_weight"].map(lambda v: "balanced" if v == "balanced" else "none")
        table = res[["C", "class_weight", "mean_test_score", "std_test_score"]].rename(
            columns={"mean_test_score": "cv_macro_f1", "std_test_score": "cv_std"}
        )
        best = table.iloc[int(np.argmax(table["cv_macro_f1"].to_numpy()))]
        out[head] = {
            "best_C": float(best["C"]),
            "best_class_weight": None if best["class_weight"] == "none" else "balanced",
            "best_cv_macro_f1": float(best["cv_macro_f1"]),
            "table": table.sort_values(["class_weight", "C"]).to_dict(orient="records"),
            "seconds": round(time.perf_counter() - t0, 1),
        }
        log(f"  CV {head}: best C={best['C']:g}, class_weight={best['class_weight']}, macro-F1={best['cv_macro_f1']:.3f}")

    # Stemming: same subsample, best settings, stemmed vs. unstemmed word features.
    stem_rows = []
    for stem in (False, True):
        Xs = X if not stem else _features_for_cv(sub["text"], stem=True)
        row = {"stemming": "Snowball stemming" if stem else "no stemming"}
        for head, y in (("rating", sub["rating"].astype(int)), ("feedback", sub["feedback_type"])):
            clf = make_logreg(out[head]["best_C"], class_weight=out[head]["best_class_weight"], tol=1e-3)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                scores = cross_val_score(clf, Xs, y, scoring="f1_macro", cv=cv, n_jobs=n_jobs)
            row[f"{head} cv macro-F1"] = float(scores.mean())
        stem_rows.append(row)
        log(f"  stemming={stem}: rating {row['rating cv macro-F1']:.3f}, feedback {row['feedback cv macro-F1']:.3f}")
    out["stemming"] = stem_rows
    gain = sum(stem_rows[1][k] - stem_rows[0][k] for k in ("rating cv macro-F1", "feedback cv macro-F1")) / 2
    out["use_stemming"] = bool(gain > 0.002)
    return out


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------


def build_amazon_model(tuning: dict) -> ReviewAnalyzer:
    return ReviewAnalyzer(
        **AMAZON_MODEL_DEFAULTS,
        C_rating=tuning["rating"]["best_C"],
        rating_class_weight=tuning["rating"]["best_class_weight"],
        C_feedback=tuning["feedback"]["best_C"],
        feedback_class_weight=tuning["feedback"]["best_class_weight"],
        stem=tuning.get("use_stemming", False),
    )


def fit_amazon_model(model: ReviewAnalyzer, frame: pd.DataFrame, seed: int, extra_clauses=None) -> ReviewAnalyzer:
    clauses, labels = derive_clause_labels(frame["text"], max_per_class=15000, seed=seed)
    if extra_clauses:
        clauses, labels = clauses + list(extra_clauses[0]), labels + list(extra_clauses[1])
    return model.fit(frame, clause_texts=clauses, clause_labels=labels)


def synthetic_frame(n: int, seed: int) -> pd.DataFrame:
    df = generate_dataset(n, seed=seed)
    for col in ("departments", "issues"):
        df[col] = df[col].apply(split_labels)
    return df


# ---------------------------------------------------------------------------
# Analyses
# ---------------------------------------------------------------------------


def text_vs_stars(model: ReviewAnalyzer, test: pd.DataFrame, n_examples: int = 4) -> dict:
    """Compare the rating read from the text with the stars the customer gave."""
    res = model.analyze_batch(test["text"].tolist(), test["rating"].astype(int).tolist())
    stars = test["rating"].astype(int).to_numpy()
    pred = np.asarray([r["rating"]["predicted"] for r in res])
    expected = np.asarray([r["rating"]["expected"] for r in res])
    diff = pred - stars
    flagged = np.asarray([bool(r["rating"]["discrepancy"]) for r in res])
    cm = pd.crosstab(pd.Series(stars, name="stars"), pd.Series(pred, name="text")).reindex(index=range(1, 6), columns=range(1, 6), fill_value=0)
    examples = []
    order = np.argsort(-np.abs(expected - stars))
    for i in order[: 60]:
        if len(examples) >= n_examples:
            break
        text = " ".join(str(test["text"].iloc[i]).split())
        if len(text.split()) > 40:
            continue
        examples.append(
            {"review_id": test["review_id"].iloc[i], "stars": int(stars[i]), "text_rating": int(pred[i]), "expected": round(float(expected[i]), 2), "excerpt": text[:220]}
        )
    by_feedback = {}
    for fb in FEEDBACK_TYPES:
        mask = (test["feedback_type"] == fb).to_numpy()
        if mask.any():
            m = rating_metrics(stars[mask], pred[mask])
            by_feedback[fb] = {"n": int(mask.sum()), "accuracy": m["accuracy"], "mae": m["mae"], "within_one": m["within_one"]}
    return {
        "n": int(len(stars)),
        "exact_agreement": float(np.mean(diff == 0)),
        "within_one": float(np.mean(np.abs(diff) <= 1)),
        "flagged_share": float(flagged.mean()),
        "text_lower_than_stars": float(np.mean(diff <= -2)),
        "text_higher_than_stars": float(np.mean(diff >= 2)),
        "mean_expected_minus_stars": float(np.mean(expected - stars)),
        "confusion": cm.to_numpy().tolist(),
        "examples": examples,
        "by_derived_feedback": by_feedback,
    }


def mixed_error_analysis(model: ReviewAnalyzer, gold: pd.DataFrame) -> dict:
    """Where do mixed reviews go wrong on the hand-labelled set?"""
    res = model.analyze_batch(gold["text"].tolist(), gold["stars_given"].tolist())
    pred = [r["feedback_type"]["label"] for r in res]
    raw = [r["feedback_type"].get("model_label", r["feedback_type"]["label"]) for r in res]
    gold_fb = gold["feedback_type"].tolist()
    rows = []
    for i, (t, p, r0) in enumerate(zip(gold_fb, pred, raw)):
        if t == "mixed" or p == "mixed":
            rows.append(
                {
                    "review_id": gold["review_id"].iloc[i],
                    "stars": int(gold["stars_given"].iloc[i]),
                    "gold": t,
                    "predicted": p,
                    "classifier_before_rules": r0,
                    "predicted_rating": res[i]["rating"]["predicted"],
                    "issues": "|".join(x["issue"] for x in res[i]["issues"]),
                    "excerpt": " ".join(str(gold["text"].iloc[i]).split())[:160],
                }
            )
    table = pd.DataFrame(rows)
    mixed = table[table["gold"] == "mixed"] if len(table) else table
    star_map = gold["stars_given"].map(stars_to_feedback)
    return {
        "n_gold_mixed": int(sum(t == "mixed" for t in gold_fb)),
        "mixed_recall": float(np.mean(mixed["predicted"] == "mixed")) if len(mixed) else None,
        "mixed_precision": float(np.mean(table[table["predicted"] == "mixed"]["gold"] == "mixed")) if len(table) else None,
        "mixed_predicted_as": mixed["predicted"].value_counts().to_dict() if len(mixed) else {},
        "mixed_by_stars": mixed["stars"].value_counts().sort_index().to_dict() if len(mixed) else {},
        "stars_rule_mixed_recall": float(np.mean(star_map[gold["feedback_type"] == "mixed"] == "mixed")),
        "rules_changed": int(sum(a != b for a, b in zip(pred, raw))),
        "rules_fixed": int(sum(a != b and a == t for a, b, t in zip(pred, raw, gold_fb))),
        "rules_broke": int(sum(a != b and b == t for a, b, t in zip(pred, raw, gold_fb))),
        "errors": table[table["gold"] != table["predicted"]].head(12).to_dict(orient="records") if len(table) else [],
    }


def summary_scores(m: dict) -> dict:
    out = {}
    if "rating" in m:
        out.update({"rating_acc": m["rating"]["accuracy"], "rating_macro_f1": m["rating"]["macro_f1"], "rating_mae": m["rating"]["mae"]})
    if "feedback_type" in m:
        out.update({"feedback_acc": m["feedback_type"]["accuracy"], "feedback_macro_f1": m["feedback_type"]["macro_f1"]})
    if "departments" in m:
        out["departments_micro_f1"] = m["departments"]["micro_f1"]
    if "primary_department" in m:
        out["primary_acc"] = m["primary_department"]["accuracy"]
    if "issues" in m:
        out.update({"issues_micro_f1": m["issues"]["micro_f1"], "issues_micro_precision": m["issues"]["micro_precision"], "issues_micro_recall": m["issues"]["micro_recall"]})
    return out


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------


def train_amazon(
    sample_path: str = DEFAULT_SAMPLE_PATH,
    gold_path: str = DEFAULT_GOLD_PATH,
    model_path: str = "models/review_analyzer.joblib",
    reports_dir: str = "reports",
    seed: int = 42,
    cv_rows: int = 12000,
    n_synthetic: int = 8000,
    compare_training_data: bool = True,
    download: bool = True,
    verbose: bool = True,
    max_reviews: int | None = None,
) -> dict:
    """Run the whole Amazon training pipeline; returns the metrics written to ``metrics.json``."""
    log = _logger(verbose)
    t0 = time.perf_counter()
    reports = Path(reports_dir)
    figures = reports / "figures"
    figures.mkdir(parents=True, exist_ok=True)

    data = prepare_amazon_data(sample_path, gold_path, seed, download, log, max_reviews=max_reviews)
    train, val, test, train_all, gold = data["train"], data["val"], data["test"], data["train_all"], data["gold"]
    metrics: dict = {"data": describe_data(data)}
    log(f"Split: {len(train):,} train / {len(val):,} validation / {len(test):,} test")

    log("Scoring the labelling functions against the hand labels ...")
    metrics["weak_labels"] = weak_label_quality(gold)

    log("Baselines on the validation split ...")
    baselines = validation_baselines(train, val, log)
    metrics["baselines"] = baselines.to_dict(orient="records")

    log(f"Cross-validated tuning on {min(cv_rows, len(train)):,} training reviews ...")
    tuning = tune_heads(train, cv_rows, seed, log=log)
    metrics["tuning"] = tuning

    log(f"Fitting the final model on train + validation ({len(train_all):,} reviews) ...")
    t_fit = time.perf_counter()
    model = fit_amazon_model(build_amazon_model(tuning), train_all, seed)
    fit_seconds = time.perf_counter() - t_fit
    model.save(model_path)
    log(f"Saved model to {model_path} ({fit_seconds:.0f} s to fit)")

    eval_sets = {"amazon_test": test.drop(columns=["stars_given"], errors="ignore"), "gold_amazon": gold}
    for name, path in DEFAULT_GOLD_SETS.items():
        if Path(path).exists():
            eval_sets[name] = load_reviews(path)
    log("Evaluating ...")
    for name, frame in eval_sets.items():
        metrics[name] = evaluate_analyzer(model, frame)
        log(f"  [{name}] {', '.join(f'{k}={v:.3f}' for k, v in summary_scores(metrics[name]).items())}")
    metrics["gold_amazon"]["by_pool"] = {
        pool: summary_scores(evaluate_analyzer(model, gold[gold["pool"] == pool]))
        for pool in sorted(gold["pool"].unique())
    }

    log("Text-derived rating vs. stars ...")
    metrics["text_vs_stars"] = text_vs_stars(model, test)
    log("Mixed-review error analysis ...")
    metrics["mixed_analysis"] = mixed_error_analysis(model, gold)

    gold_sets = {k: v for k, v in eval_sets.items() if k != "amazon_test"}
    log("Comparisons on the hand-labelled sets ...")
    issue_table = issue_mode_comparison(model, gold_sets)
    dept_table = department_comparison(model, gold_sets)
    consistency_table = consistency_comparison(model, gold_sets)

    comparison = []
    if compare_training_data:
        log("Training-data comparison: synthetic only, Amazon only, Amazon + synthetic ...")
        synth = synthetic_frame(n_synthetic, seed)
        synth_model = ReviewAnalyzer().fit(synth)
        combined = pd.concat([train_all, synth.assign(rating=np.nan)], ignore_index=True)
        combined_model = fit_amazon_model(build_amazon_model(tuning), combined, seed, extra_clauses=segments_to_clauses(synth["segments"]))
        for label, m in (("Synthetic only", synth_model), ("Amazon only (final)", model), ("Amazon + synthetic", combined_model)):
            row = {"training data": label}
            for name, frame in eval_sets.items():
                scores = summary_scores(metrics[name] if m is model else evaluate_analyzer(m, frame))
                row.update({f"{name} {k}": v for k, v in scores.items()})
            comparison.append(row)
            log(f"  {label}: done")

    metrics["comparisons"] = {
        "issues": issue_table.to_dict(orient="records"),
        "departments": dept_table.to_dict(orient="records"),
        "consistency": consistency_table.to_dict(orient="records"),
        "training_data": comparison,
    }
    metrics["model"] = {
        "path": model_path,
        "fit_seconds": round(fit_seconds, 1),
        "n_features_text": int(model.text_features_.transform(["x"]).shape[1]),
        "settings": {
            k: getattr(model, k)
            for k in ("C_rating", "rating_class_weight", "C_feedback", "feedback_class_weight", "C_department", "C_issue", "sentiment_weight", "stem", "issue_mode")
        },
    }
    metrics["config"] = {
        "seed": seed, "cv_rows": cv_rows, "sample_path": sample_path, "gold_path": gold_path,
        "n_synthetic": n_synthetic, "max_reviews": max_reviews,
    }

    log("Writing figures and report ...")
    write_figures(metrics, figures)
    write_gold_predictions(model, gold_sets, reports)
    metrics["runtime_seconds"] = round(time.perf_counter() - t0, 1)
    (reports / "metrics.json").write_text(json.dumps(metrics, indent=2, default=_json_default))
    from .report import render_training_report

    (reports / "TRAINING_REPORT.md").write_text(render_training_report(metrics))
    log(f"Done: {reports / 'TRAINING_REPORT.md'} ({metrics['runtime_seconds']:.0f} s)")
    return metrics


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    return str(o)


def write_gold_predictions(model: ReviewAnalyzer, gold_sets: dict, reports: Path) -> None:
    """Per-review predictions for the hand-labelled sets (no Amazon review text: ids only)."""
    for name, frame in gold_sets.items():
        stars = frame["stars_given"].tolist() if "stars_given" in frame else None
        rows = []
        for (_, row), pred in zip(frame.iterrows(), model.analyze_batch(frame["text"].tolist(), stars)):
            flat = ReviewAnalyzer.flatten(pred)
            if name == "gold_amazon":
                flat.pop("text")
                flat.pop("issue_evidence")
                flat = {"review_id": row["review_id"], "category": row.get("category"), **flat}
            flat.update(
                true_rating=row.get("rating"),
                true_feedback_type=row.get("feedback_type"),
                true_departments="|".join(row.get("departments", [])),
                true_primary_department=row.get("primary_department"),
                true_issues="|".join(row.get("issues", [])),
            )
            rows.append(flat)
        pd.DataFrame(rows).to_csv(reports / f"{name}_predictions.csv", index=False)


def write_figures(metrics: dict, out: Path) -> None:
    try:
        import matplotlib  # noqa: F401
    except ImportError:
        return
    test = metrics["amazon_test"]
    plot_confusion_matrix(test["rating"]["confusion_matrix"], [1, 2, 3, 4, 5], out / "rating_confusion_amazon_test.png",
                          "Rating from text vs. customer stars (Amazon test)", xlabel="Predicted from text", ylabel="Customer stars")
    gold = metrics["gold_amazon"]
    fb = gold["feedback_type"]
    plot_confusion_matrix(fb["confusion_matrix"], fb["labels"], out / "feedback_confusion_gold_amazon.png", "Feedback type (Amazon gold, hand labels)")
    pdm = gold["primary_department"]
    present = [i for i, row in enumerate(pdm["confusion_matrix"]) if sum(row) > 0 or sum(r[i] for r in pdm["confusion_matrix"]) > 0]
    cm = [[pdm["confusion_matrix"][i][j] for j in present] for i in present]
    plot_confusion_matrix(cm, [pdm["labels"][i] for i in present], out / "primary_department_confusion_gold_amazon.png", "Primary department (Amazon gold)")
    plot_per_class_f1({k: v for k, v in gold["departments"]["per_class"].items()}, out / "department_f1_gold_amazon.png", "Department F1 (Amazon gold)")
    issues = {ISSUES_BY_KEY[k].label: v for k, v in gold["issues"]["per_class"].items() if v["support"] > 0}
    plot_per_class_f1(issues, out / "issue_f1_gold_amazon.png", "Issue F1 (Amazon gold, issues present)")
    tuning = metrics["tuning"]
    for head, title in (("rating", "Rating head: 3-fold CV macro-F1"), ("feedback", "Feedback head: 3-fold CV macro-F1")):
        table = pd.DataFrame(tuning[head]["table"])
        Cs = sorted(table["C"].unique())  # the grid actually searched (the constants may have changed since)
        curves = {f"class_weight={cw}": table[table["class_weight"] == cw].sort_values("C")["cv_macro_f1"].tolist() for cw in ("none", "balanced")}
        plot_cv_curves(Cs, curves, out / f"cv_{head}.png", title, "macro-F1")
    tvs = metrics["text_vs_stars"]
    cm = np.asarray(tvs["confusion"], dtype=float)  # rows: stars 1-5, columns: rating read from the text 1-5
    diffs = list(range(-4, 5))
    shares = [sum(cm[i, j] for i in range(5) for j in range(5) if j - i == d) / cm.sum() for d in diffs]
    plot_difference_bars(diffs, shares, out / "text_vs_stars.png", "Rating read from the text minus the stars (Amazon test)",
                         "text rating − customer stars")
    comp = metrics["comparisons"]["training_data"]
    if comp:
        cats = ["Feedback macro-F1", "Departments micro-F1", "Primary dept. acc.", "Issues micro-F1"]
        keys = ["gold_amazon feedback_macro_f1", "gold_amazon departments_micro_f1", "gold_amazon primary_acc", "gold_amazon issues_micro_f1"]
        series = {row["training data"]: [row.get(k, np.nan) for k in keys] for row in comp}
        plot_grouped_bars(cats, series, out / "training_data_comparison.png", "Scores on the Amazon gold set by training data", "score")
