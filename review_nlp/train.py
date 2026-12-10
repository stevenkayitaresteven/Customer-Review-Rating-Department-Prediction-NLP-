"""End-to-end training: data -> model -> evaluation -> report."""

from __future__ import annotations

import json
import time
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from .data.generator import generate_dataset
from .data.io import load_reviews, save_reviews, split_labels
from .evaluation import plot_confusion_matrix, plot_per_class_f1
from .experiments import (
    ablation,
    consistency_comparison,
    department_comparison,
    evaluate_analyzer,
    issue_mode_comparison,
    star_baselines,
)
from .models import ReviewAnalyzer
from .taxonomy import ISSUES_BY_KEY

DEFAULT_GOLD_SETS = {"gold_dev": "data/gold_dev.jsonl", "gold_holdout": "data/gold_holdout.jsonl"}


def _prepare(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for col in ("departments", "issues"):
        if col in df:
            df[col] = df[col].apply(split_labels)
    return df


def load_or_generate(data_path: str | None, n_synthetic: int, seed: int, save_to: str | None) -> pd.DataFrame:
    if data_path:
        return load_reviews(data_path)
    df = _prepare(generate_dataset(n_synthetic, seed=seed))
    if save_to:
        save_reviews(df, save_to)
    return df


def split_train_test(df: pd.DataFrame, test_size: float = 0.2, seed: int = 42) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The train/test split used by every training entry point (stratified by rating when possible)."""
    stratify = df["rating"] if "rating" in df and df["rating"].notna().all() else None
    train, test = train_test_split(df, test_size=test_size, random_state=seed, stratify=stratify)
    return train.reset_index(drop=True), test.reset_index(drop=True)


def train_model(
    data_path: str | None = None,
    n_synthetic: int = 8000,
    seed: int = 42,
    test_size: float = 0.2,
    model_path: str | None = "models/review_analyzer.joblib",
) -> ReviewAnalyzer:
    """Fit the analyser on the same training split as :func:`train_and_evaluate`, without
    the evaluation and report. Used by the demo when no saved model is available."""
    df = load_or_generate(data_path, n_synthetic, seed, save_to=None)
    train, _ = split_train_test(df, test_size=test_size, seed=seed)
    model = ReviewAnalyzer().fit(train)
    if model_path:
        model.save(model_path)
    return model


def train_and_evaluate(
    data_path: str | None = None,
    n_synthetic: int = 8000,
    seed: int = 42,
    test_size: float = 0.2,
    gold_paths: dict[str, str] | None = None,
    model_path: str = "models/review_analyzer.joblib",
    reports_dir: str = "reports",
    run_ablation: bool = True,
    save_data_to: str | None = "data/synthetic_reviews.csv",
    verbose: bool = True,
) -> dict:
    """Train the analyser, evaluate it and write a Markdown report.

    Returns the metrics dictionary that is also written to
    ``<reports_dir>/metrics.json``.
    """
    log = print if verbose else (lambda *a, **k: None)
    t0 = time.perf_counter()
    df = load_or_generate(data_path, n_synthetic, seed, save_data_to)
    train, test = split_train_test(df, test_size=test_size, seed=seed)
    log(f"Data: {len(train)} train / {len(test)} test reviews")

    eval_sets = {"test": test}
    if gold_paths is None:
        gold_paths = DEFAULT_GOLD_SETS
    for name, path in gold_paths.items():
        if path and Path(path).exists():
            eval_sets[name] = load_reviews(path)
            log(f"{name}: {len(eval_sets[name])} hand-labelled reviews")

    log("Training ReviewAnalyzer ...")
    model = ReviewAnalyzer().fit(train)
    model.save(model_path)
    log(f"Saved model to {model_path}")

    metrics: dict = {"config": {"n_train": len(train), "n_test": len(test), "seed": seed, "data": data_path or "synthetic"}}
    for name, frame in eval_sets.items():
        metrics[name] = evaluate_analyzer(model, frame)
        metrics[name]["stars_baseline"] = star_baselines(frame)
        log(f"[{name}] " + _one_line(metrics[name]))

    issue_table = issue_mode_comparison(model, eval_sets)
    consistency_table = consistency_comparison(model, eval_sets)
    dept_table = department_comparison(model, eval_sets)
    ablation_table = None
    if run_ablation and {"rating", "feedback_type"} <= set(train.columns):
        log("Running ablation ...")
        ablation_table = ablation(train, eval_sets)

    reports = Path(reports_dir)
    reports.mkdir(parents=True, exist_ok=True)
    _write_figures(metrics, list(eval_sets), reports / "figures")
    for name, frame in eval_sets.items():
        if name == "test":
            continue
        preds = model.analyze_batch(
            frame["text"].tolist(), frame["stars_given"].tolist() if "stars_given" in frame else None
        )
        rows = []
        for (_, row), pred in zip(frame.iterrows(), preds):
            flat = ReviewAnalyzer.flatten(pred)
            flat.update(
                true_rating=row.get("rating"),
                true_feedback_type=row.get("feedback_type"),
                true_departments="|".join(row.get("departments", [])),
                true_primary_department=row.get("primary_department"),
                true_issues="|".join(row.get("issues", [])),
            )
            rows.append(flat)
        pd.DataFrame(rows).to_csv(reports / f"{name}_predictions.csv", index=False)

    metrics["comparisons"] = {
        "issues": issue_table.to_dict(orient="records"),
        "departments": dept_table.to_dict(orient="records"),
        "consistency": consistency_table.to_dict(orient="records"),
        "ablation": None if ablation_table is None else ablation_table.to_dict(orient="records"),
    }
    metrics["runtime_seconds"] = round(time.perf_counter() - t0, 1)
    (reports / "metrics.json").write_text(json.dumps(metrics, indent=2, default=str))
    (reports / "REPORT.md").write_text(
        render_report(metrics, list(eval_sets), issue_table, dept_table, consistency_table, ablation_table)
    )
    log(f"Report written to {reports / 'REPORT.md'} ({metrics['runtime_seconds']} s)")
    return metrics


def _one_line(m: dict) -> str:
    parts = []
    if "rating" in m:
        parts.append(f"rating acc={m['rating']['accuracy']:.3f} MAE={m['rating']['mae']:.3f}")
    if "feedback_type" in m:
        parts.append(f"feedback F1={m['feedback_type']['macro_f1']:.3f}")
    if "departments" in m:
        parts.append(f"departments micro-F1={m['departments']['micro_f1']:.3f}")
    if "primary_department" in m:
        parts.append(f"primary acc={m['primary_department']['accuracy']:.3f}")
    if "issues" in m:
        parts.append(f"issues micro-F1={m['issues']['micro_f1']:.3f}")
    return " | ".join(parts)


def _write_figures(metrics: dict, names: list[str], out: Path) -> None:
    try:
        import matplotlib  # noqa: F401
    except ImportError:  # plots are optional
        return
    for name in names:
        m = metrics.get(name)
        if not m:
            continue
        if "rating" in m:
            plot_confusion_matrix(m["rating"]["confusion_matrix"], m["rating"]["labels"], out / f"{name}_rating_confusion.png", f"Rating ({name})")
        if "feedback_type" in m:
            fb = m["feedback_type"]
            plot_confusion_matrix(fb["confusion_matrix"], fb["labels"], out / f"{name}_feedback_confusion.png", f"Feedback type ({name})")
        if "primary_department" in m:
            pd_ = m["primary_department"]
            plot_confusion_matrix(pd_["confusion_matrix"], pd_["labels"], out / f"{name}_primary_department_confusion.png", f"Primary department ({name})")
        if "departments" in m:
            plot_per_class_f1(m["departments"]["per_class"], out / f"{name}_department_f1.png", f"Department F1 ({name})")
        if "issues" in m:
            per_class = {ISSUES_BY_KEY[k].label: v for k, v in m["issues"]["per_class"].items() if v["support"] > 0}
            plot_per_class_f1(per_class, out / f"{name}_issue_f1.png", f"Issue F1 ({name}, issues with support > 0)")


# ---------------------------------------------------------------------------
# Markdown report
# ---------------------------------------------------------------------------


def _md_table(df: pd.DataFrame, floatfmt: str = "{:.3f}") -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, row in df.iterrows():
        cells = [floatfmt.format(v) if isinstance(v, float) else str(v) for v in row]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def render_report(metrics: dict, sets: list[str], issue_table, dept_table, consistency_table, ablation_table) -> str:
    out = ["# Evaluation report", ""]
    cfg = metrics["config"]
    out.append(
        f"Trained on **{cfg['n_train']}** reviews ({cfg['data']} data, seed {cfg['seed']}). Evaluation sets:"
    )
    out.append("")
    out.append(f"* `test`: held-out split of the same (synthetic) distribution, {cfg['n_test']} reviews.")
    out.append(
        "* `gold_dev`: hand-written, hand-labelled reviews whose wording is not in the training templates. "
        "It was used for error analysis while developing the rules and lexicon, so its scores are optimistic."
    )
    out.append(
        "* `gold_holdout`: a second hand-written set that was written after development and never used "
        "for tuning: **the most honest estimate of real-world performance**."
    )
    out.append("")
    out.append("## Headline metrics")
    out.append("")
    rows = []
    for s in sets:
        m = metrics[s]
        rows.append(
            {
                "set": s,
                "n": m["n"],
                "rating acc": m.get("rating", {}).get("accuracy", float("nan")),
                "rating ±1 acc": m.get("rating", {}).get("within_one", float("nan")),
                "rating MAE": m.get("rating", {}).get("mae", float("nan")),
                "rating QWK": m.get("rating", {}).get("qwk", float("nan")),
                "feedback macro-F1": m.get("feedback_type", {}).get("macro_f1", float("nan")),
                "dept micro-F1": m.get("departments", {}).get("micro_f1", float("nan")),
                "primary dept acc": m.get("primary_department", {}).get("accuracy", float("nan")),
                "issue micro-F1": m.get("issues", {}).get("micro_f1", float("nan")),
            }
        )
    out.append(_md_table(pd.DataFrame(rows)))
    out.append("")

    out.append("## Text vs. stars: why read the review?")
    out.append("")
    out.append(
        "A star rating is one number per review. Mapping stars to feedback type (1-2 = negative, "
        "3 = mixed, 4-5 = positive) is what a star-only system can do; reading the text separates genuinely "
        "mixed reviews (a 4-star review with a delivery complaint, a 2-star review that praises the product)."
    )
    out.append("")
    rows = []
    for s in sets:
        base = metrics[s].get("stars_baseline", {})
        if base.get("feedback_type"):
            rows.append({"set": s, "method": "stars -> feedback type", "feedback macro-F1": base["feedback_type"]["macro_f1"]})
            rows.append({"set": s, "method": "text model", "feedback macro-F1": metrics[s]["feedback_type"]["macro_f1"]})
    if rows:
        out.append(_md_table(pd.DataFrame(rows)))
        out.append("")
    disc = [(s, metrics[s]["discrepancy"]) for s in sets if "discrepancy" in metrics[s]]
    if disc:
        out.append(
            "Star/text discrepancy flag (fires when |stars given − text-derived rating| ≥ 2). "
            "The synthetic data contains deliberate mismatches (a customer clicking 5 stars on a complaint); "
            "the hand-written sets have few or none, so any flag there is a false alarm."
        )
        out.append("")
        out.append(
            _md_table(
                pd.DataFrame(
                    [{"set": s, "true mismatches": d["true_mismatches"], "flagged": d["flagged"], "precision": d["precision"], "recall": d["recall"]} for s, d in disc]
                )
            )
        )
        out.append("")

    out.append("## Feedback type: consistency rules")
    out.append("")
    out.append(
        "The classifier's label is post-processed with two logical constraints: a review that raises an issue "
        "is not purely *positive*, and a *negative* review that clearly praises an untroubled department is *mixed*."
    )
    out.append("")
    out.append(_md_table(consistency_table))
    out.append("")
    out.append("## Issue extraction: rules vs. model vs. hybrid")
    out.append("")
    out.append(_md_table(issue_table))
    out.append("")
    out.append("## Department detection")
    out.append("")
    out.append(_md_table(dept_table))
    out.append("")
    if ablation_table is not None:
        out.append("## Ablation: features and classifiers (rating & feedback type)")
        out.append("")
        out.append(_md_table(ablation_table))
        out.append("")

    for s in sets:
        m = metrics[s]
        out.append(f"## Per-class detail ({s})")
        out.append("")
        if "feedback_type" in m:
            rep = m["feedback_type"]["report"]
            out.append("**Feedback type**")
            out.append("")
            out.append(
                _md_table(
                    pd.DataFrame(
                        [{"class": c, "precision": rep[c]["precision"], "recall": rep[c]["recall"], "f1": rep[c]["f1-score"], "support": int(rep[c]["support"])} for c in m["feedback_type"]["labels"]]
                    )
                )
            )
            out.append("")
        for key, title in (("departments", "Departments"), ("issues", "Issues")):
            if key in m:
                per = m[key]["per_class"]
                rows = [{"class": c, **v} for c, v in per.items() if v["support"] > 0]
                out.append(f"**{title}** (classes with support > 0)")
                out.append("")
                out.append(_md_table(pd.DataFrame(rows)))
                out.append("")
    out.append("Figures (confusion matrices, per-class F1) are in [`figures/`](figures/).")
    out.append("")
    return "\n".join(out)
