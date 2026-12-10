"""Command-line interface: ``python -m review_nlp <command> ...``."""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

DEFAULT_MODEL = "models/review_analyzer.joblib"


def _load_model(path: str):
    from .models import ReviewAnalyzer

    if not Path(path).exists():
        sys.exit(f"Model not found at {path}. Train one first: python -m review_nlp train")
    return ReviewAnalyzer.load(path)


def _stars(n: int | None) -> str:
    return "" if n is None else "★" * n + "☆" * (5 - n)


def format_result(result: dict) -> str:
    """Human-readable rendering of :meth:`ReviewAnalyzer.analyze` output."""
    r = result["rating"]
    lines = [f'Review: "{result["text"]}"', ""]
    rating_line = f"Text-derived rating : {_stars(r['predicted'])} {r['predicted']}/5 (expected {r['expected']})"
    if r.get("stars_given") is not None:
        rating_line += f" | customer gave {r['stars_given']}/5"
        if r.get("discrepancy"):
            rating_line += "  <-- DISCREPANCY"
    lines.append(rating_line)
    fb = result["feedback_type"]
    fb_line = f"Feedback type       : {fb['label']}"
    if fb.get("model_label"):
        fb_line += f" (classifier said {fb['model_label']}; adjusted by consistency rules)"
    lines.append(fb_line)
    lines.append(f"Overall sentiment   : {result['sentiment']['compound']:+.2f}")
    lines.append(f"Primary department  : {result['primary_department']}")
    lines.append("Departments         :")
    for d in result["departments"]:
        sent = "   n/a" if d["sentiment"] is None else f"{d['sentiment']:+.2f}"
        issues = f"  issues: {', '.join(d['issues'])}" if d["issues"] else ""
        lines.append(f"    {d['department']:<20} p={d['probability']:.2f}  sentiment {sent}{issues}")
    lines.append("Issues              :" + ("" if result["issues"] else " none"))
    for i in result["issues"]:
        lines.append(
            f"    - {i['label']} [{i['department']}] conf={i['confidence']:.2f} ({'+'.join(i['source'])})"
            f'\n        evidence: "{i["evidence"]}"'
        )
    lines.append("Aspects (clause-level):")
    for a in result["aspects"]:
        mark = "+" if a["sentiment"] >= 0.05 else "-" if a["sentiment"] <= -0.05 else "·"
        lines.append(f"    {mark} {a['department']:<20} {a['sentiment']:+.2f}  {a['clause']}")
    return "\n".join(lines)


def cmd_generate(args) -> None:
    from .data.generator import generate_dataset
    from .data.io import save_reviews

    df = generate_dataset(args.n, seed=args.seed)
    save_reviews(df, args.out)
    print(f"Wrote {len(df)} reviews to {args.out}")


def cmd_download_amazon(args) -> None:
    from .data.amazon import download_sample

    download_sample(args.out, categories=args.categories, per_category=args.per_category, scan_lines=args.scan_lines, seed=args.seed)


def cmd_train(args) -> None:
    from .train_amazon import train_amazon

    train_amazon(
        sample_path=args.sample,
        gold_path=args.gold,
        model_path=args.model,
        reports_dir=args.reports,
        seed=args.seed,
        cv_rows=args.cv_rows,
        n_synthetic=args.n_synthetic,
        compare_training_data=not args.no_compare,
        download=not args.no_download,
        max_reviews=args.max_reviews,
    )


def cmd_train_synthetic(args) -> None:
    from .train import train_and_evaluate

    train_and_evaluate(
        data_path=args.data,
        n_synthetic=args.n,
        seed=args.seed,
        model_path=args.model,
        reports_dir=args.reports,
        run_ablation=not args.no_ablation,
        save_data_to=None if args.data else args.save_data,
    )


def cmd_evaluate(args) -> None:
    from .data.io import load_reviews
    from .experiments import evaluate_analyzer

    model = _load_model(args.model)
    metrics = evaluate_analyzer(model, load_reviews(args.data, text_column=args.text_column))
    summary = {}
    for task, m in metrics.items():
        if isinstance(m, dict):
            summary[task] = {k: round(v, 4) for k, v in m.items() if isinstance(v, (int, float))}
    print(json.dumps(summary, indent=2))


def cmd_predict(args) -> None:
    model = _load_model(args.model)
    text = " ".join(args.text) if args.text else sys.stdin.read()
    result = model.analyze(text.strip(), stars_given=args.stars)
    print(json.dumps(result, indent=2, ensure_ascii=False) if args.json else format_result(result))


def cmd_batch(args) -> None:
    import pandas as pd

    from .data.io import load_reviews
    from .models import ReviewAnalyzer

    model = _load_model(args.model)
    df = load_reviews(args.input, text_column=args.text_column)
    stars = df[args.stars_column].tolist() if args.stars_column and args.stars_column in df else None
    results = model.analyze_batch(df["text"].tolist(), stars)
    out = pd.DataFrame([ReviewAnalyzer.flatten(r) for r in results])
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.output, index=False)
    print(f"Wrote {len(out)} predictions to {args.output}")
    print(out["primary_department"].value_counts().rename("primary department").to_string())


def cmd_demo(args) -> None:
    from .demo import launch

    launch(args.model, host=args.host, port=args.port, share=args.share)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m review_nlp",
        description="Customer review NLP: text-derived rating, departments, feedback type and issues.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("generate", help="generate a synthetic labelled dataset")
    p.add_argument("--n", type=int, default=8000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", default="data/synthetic_reviews.csv")
    p.set_defaults(func=cmd_generate)

    from .data.amazon import DEFAULT_CATEGORIES, DEFAULT_GOLD_PATH, DEFAULT_SAMPLE_PATH

    p = sub.add_parser("download-amazon", help="download the Amazon Reviews 2023 sample used for training")
    p.add_argument("--out", default=DEFAULT_SAMPLE_PATH)
    p.add_argument("--categories", nargs="+", default=list(DEFAULT_CATEGORIES))
    p.add_argument("--per-category", type=int, default=5000)
    p.add_argument("--scan-lines", type=int, default=60000, help="reviews streamed per category before sampling")
    p.add_argument("--seed", type=int, default=42)
    p.set_defaults(func=cmd_download_amazon)

    p = sub.add_parser("train", help="train on Amazon reviews, evaluate, write reports/TRAINING_REPORT.md")
    p.add_argument("--sample", default=DEFAULT_SAMPLE_PATH, help="Amazon sample CSV (downloaded if missing)")
    p.add_argument("--gold", default=DEFAULT_GOLD_PATH, help="hand-labelled Amazon evaluation labels")
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--reports", default="reports")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--cv-rows", type=int, default=12000, help="training reviews used for cross-validated tuning")
    p.add_argument("--n-synthetic", type=int, default=8000, help="synthetic reviews for the training-data comparison")
    p.add_argument("--no-compare", action="store_true", help="skip the synthetic / combined training-data comparison")
    p.add_argument("--no-download", action="store_true", help="fail instead of downloading a missing sample")
    p.add_argument("--max-reviews", type=int, default=None, help="use only this many reviews (quick runs)")
    p.set_defaults(func=cmd_train)

    p = sub.add_parser("train-synthetic", help="first prototype: train on generated synthetic reviews")
    p.add_argument("--data", help="labelled CSV/JSONL; omit to generate synthetic data")
    p.add_argument("--n", type=int, default=8000, help="synthetic reviews to generate")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--model", default="models/review_analyzer_synthetic.joblib")
    p.add_argument("--reports", default="reports/synthetic_prototype")
    p.add_argument("--save-data", default="data/synthetic_reviews.csv")
    p.add_argument("--no-ablation", action="store_true", help="skip the feature/classifier ablation")
    p.set_defaults(func=cmd_train_synthetic)

    p = sub.add_parser("evaluate", help="score a trained model on a labelled file")
    p.add_argument("--data", required=True)
    p.add_argument("--text-column", default="text")
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.set_defaults(func=cmd_evaluate)

    p = sub.add_parser("predict", help="analyse one review (argument or stdin)")
    p.add_argument("text", nargs="*")
    p.add_argument("--stars", type=int, help="star rating attached to the review, to check for discrepancies")
    p.add_argument("--json", action="store_true", help="print the raw JSON result")
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.set_defaults(func=cmd_predict)

    p = sub.add_parser("batch", help="analyse every review in a CSV/JSONL file")
    p.add_argument("--input", required=True)
    p.add_argument("--output", default="predictions.csv")
    p.add_argument("--text-column", default="text")
    p.add_argument("--stars-column", default="stars_given")
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.set_defaults(func=cmd_batch)

    p = sub.add_parser("demo", help="web demo: type a review and see the analysis (needs gradio)")
    add_demo_arguments(p)
    p.set_defaults(func=cmd_demo)
    return parser


def add_demo_arguments(parser: argparse.ArgumentParser) -> None:
    """Options shared by `review-nlp demo` and `python app.py`."""
    parser.add_argument("--model", default=DEFAULT_MODEL, help="saved model (trained automatically if missing)")
    parser.add_argument("--host", default=None, help="interface to bind, e.g. 0.0.0.0 (default 127.0.0.1)")
    parser.add_argument("--port", type=int, default=None, help="port to serve on (default 7860)")
    parser.add_argument("--share", action="store_true", help="also create a temporary public gradio.live link")


def main(argv: list[str] | None = None) -> None:
    warnings.filterwarnings("ignore", category=UserWarning)
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
