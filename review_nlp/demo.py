"""Interactive web demo: type a customer review and see what the model reads in it.

Run it with ``review-nlp demo`` (or ``python app.py``) and open the URL it
prints. The page shows the four outputs of :class:`~review_nlp.models.ReviewAnalyzer`:

* **rating** - a 1-5 star rating predicted from the text alone;
* **department** - the department to route the review to, plus every
  department the text mentions;
* **feedback type** - positive, negative or mixed;
* **issues** - the specific problems raised, each highlighted in the text.

The view logic (:func:`analyze_view`) is plain Python, so it can be tested
without Gradio; only :func:`build_demo` and :func:`launch` need the optional
``gradio`` dependency (``pip install -e ".[demo]"``).
"""

from __future__ import annotations

import argparse
import html
import json
from pathlib import Path
from typing import Callable, Sequence

import pandas as pd

from .models import ReviewAnalyzer
from .taxonomy import DEPARTMENTS, GENERAL, ISSUES

DEFAULT_MODEL = "models/review_analyzer.joblib"
METRICS_PATH = Path(__file__).resolve().parent.parent / "reports" / "metrics.json"

NOT_GIVEN = "not given"
STAR_CHOICES = [NOT_GIVEN, "1", "2", "3", "4", "5"]

#: (review, stars the customer gave) pairs shown under the input box.
EXAMPLES: list[list[str]] = [
    [
        "The product is excellent, but delivery was late and customer service took a long time to respond",
        "5",
    ],
    ["Absolutely love this blender! It works great, it's quiet and it arrived two days early.", "5"],
    ["I was charged twice for my order and nobody from support has replied to my emails in a week.", "1"],
    [
        "The jacket fits well and looks nice, but the package arrived torn and the zipper broke after two days.",
        "3",
    ],
    ["The app keeps crashing at checkout, so I couldn't even pay. Very frustrating.", "2"],
    [
        "I returned the shoes a month ago and I'm still waiting for my refund. The return process was a nightmare.",
        "1",
    ],
    ["Wrong item delivered: I ordered a blue kettle and got a toaster. The courier was friendly though.", NOT_GIVEN],
    ["Five stars for the sound quality, but the headphones stopped charging after a week.", "5"],
]

DEPARTMENT_COLORS: dict[str, str] = {
    "Product": "#f59e0b",
    "Delivery": "#3b82f6",
    "Customer Service": "#a855f7",
    "Billing & Payments": "#10b981",
    "Returns & Refunds": "#ec4899",
    "Website & App": "#06b6d4",
    GENERAL: "#9ca3af",
}
SENTIMENT_COLORS = {"positive": "#22c55e", "negative": "#ef4444", "neutral": "#9ca3af"}


def issue_tag(label: str, department: str) -> str:
    """Category name used for an issue span in the highlighted text."""
    return f"{label} → {department}"


def clause_tag(department: str, polarity: str) -> str:
    """Category name used for a clause span in the clause-by-clause view."""
    return f"{department} · {polarity}"


ISSUE_COLOR_MAP = {issue_tag(i.label, i.department): DEPARTMENT_COLORS[i.department] for i in ISSUES}
CLAUSE_COLOR_MAP = {
    clause_tag(d, pol): color
    for d in (*DEPARTMENTS, GENERAL)
    for pol, color in SENTIMENT_COLORS.items()
}

ISSUE_COLUMNS = ["Issue", "Department", "Confidence", "Found by", "Evidence"]
DEPARTMENT_COLUMNS = ["Department", "Probability", "Sentiment", "Issues", "Route here"]


# ---------------------------------------------------------------- model
def load_model(path: str | Path = DEFAULT_MODEL, train_if_missing: bool = True, log: Callable = print) -> ReviewAnalyzer:
    """Load the saved analyser, or train one on the Amazon reviews if there is none.

    A model pickled by an incompatible scikit-learn version is retrained too,
    so the demo works on a fresh clone (``models/`` is not committed).
    """
    path = Path(path)
    if path.exists():
        try:
            return ReviewAnalyzer.load(path)
        except Exception as exc:  # noqa: BLE001 - any unpickling failure means "retrain"
            if not train_if_missing:
                raise
            log(f"Could not load {path} ({type(exc).__name__}: {exc}); training a new model instead.")
    elif not train_if_missing:
        raise FileNotFoundError(f"Model not found at {path}. Train one first: python -m review_nlp train")
    else:
        log(f"No trained model at {path}; training one on the Amazon reviews (downloads the sample if needed; takes a while) ...")
    from .train_amazon import train_amazon

    # Keep the committed reports/ untouched: a model trained on demand writes its report next to it.
    train_amazon(model_path=str(path), reports_dir=str(path.parent / "training_report"), compare_training_data=False)
    model = ReviewAnalyzer.load(path)
    log(f"Saved the new model to {path}")
    return model


def parse_stars(value) -> int | None:
    """Radio value -> star count (``None`` when the customer's stars are unknown)."""
    if value is None or str(value).strip().lower() in ("", NOT_GIVEN):
        return None
    stars = int(value)
    if not 1 <= stars <= 5:
        raise ValueError(f"stars must be between 1 and 5, got {stars}")
    return stars


# ---------------------------------------------------------------- views
def highlight_spans(
    text: str, spans: Sequence[tuple[str, str]], sequential: bool = False
) -> list[tuple[str, str | None]]:
    """Turn ``(substring, category)`` pairs into Gradio ``HighlightedText`` segments.

    The segments cover ``text`` exactly, in order; unlabelled stretches get
    ``None``. Overlapping spans are merged and their categories joined with
    " + ". With ``sequential=True`` each substring is searched for after the
    previous one (right for clauses, which come in reading order).
    """
    lower = text.lower()
    found: list[list] = []
    cursor = 0
    for sub, category in spans:
        sub = sub.strip()
        if not sub:
            continue
        start = lower.find(sub.lower(), cursor if sequential else 0)
        if start < 0 and sequential:
            start = lower.find(sub.lower())
        if start < 0:
            continue
        end = start + len(sub)
        if sequential:
            cursor = end
        found.append([start, end, [category]])
    found.sort(key=lambda f: (f[0], -f[1]))

    merged: list[list] = []
    for start, end, categories in found:
        if merged and start < merged[-1][1]:
            prev = merged[-1]
            prev[1] = max(prev[1], end)
            prev[2].extend(c for c in categories if c not in prev[2])
        else:
            merged.append([start, end, list(categories)])

    segments: list[tuple[str, str | None]] = []
    pos = 0
    for start, end, categories in merged:
        if start > pos:
            segments.append((text[pos:start], None))
        segments.append((text[start:end], " + ".join(categories)))
        pos = end
    if pos < len(text):
        segments.append((text[pos:], None))
    return segments


def _polarity(score: float | None) -> str:
    if score is None:
        return "neutral"
    return "positive" if score >= 0.05 else "negative" if score <= -0.05 else "neutral"


def _stars(n: int) -> str:
    return "★" * n + "☆" * (5 - n)


def _pct(p: float) -> str:
    return f"{100 * p:.0f}%"


def _chip(text: str, color: str, big: bool = False) -> str:
    return (
        f'<span class="rv-chip{" rv-chip-big" if big else ""}" style="border-color:{color};color:{color};background:{color}1a">'
        f"{html.escape(text)}</span>"
    )


def summary_html(result: dict) -> str:
    """At-a-glance card with the four predictions (rating, feedback type, department, issues)."""
    rating = result["rating"]
    fb = result["feedback_type"]
    esc = html.escape

    # Rating
    rating_tile = '<div class="rv-kicker">Rating from text</div>'
    if rating.get("predicted") is not None:
        rating_tile += (
            f'<div class="rv-stars" aria-label="{rating["predicted"]} out of 5 stars">{_stars(rating["predicted"])}</div>'
            f'<div class="rv-big">{rating["predicted"]} / 5</div>'
            f'<div class="rv-sub">expected value {rating["expected"]:.2f} stars</div>'
        )
    if rating.get("stars_given") is not None:
        rating_tile += f'<div class="rv-sub">customer gave {_stars(rating["stars_given"])} ({rating["stars_given"]})</div>'

    # Feedback type
    label = fb.get("label") or "unknown"
    confidence = fb.get("probabilities", {}).get(fb.get("model_label") or label)
    feedback_tile = (
        '<div class="rv-kicker">Feedback type</div>'
        f'<span class="rv-badge rv-{esc(label)}">{esc(label)}</span>'
    )
    if fb.get("model_label"):
        feedback_tile += (
            f'<div class="rv-sub">classifier said “{esc(fb["model_label"])}”; '
            "adjusted to agree with the issues found</div>"
        )
    elif confidence is not None:
        feedback_tile += f'<div class="rv-sub">confidence {_pct(confidence)}</div>'
    feedback_tile += f'<div class="rv-sub">sentiment score {result["sentiment"]["compound"]:+.2f}</div>'

    # Department
    primary = result.get("primary_department")
    others = [d["department"] for d in result["departments"] if d["department"] != primary]
    dept_tile = '<div class="rv-kicker">Route to department</div>'
    if primary:
        dept_tile += _chip(primary, DEPARTMENT_COLORS.get(primary, DEPARTMENT_COLORS[GENERAL]), big=True)
    else:
        dept_tile += '<div class="rv-big">—</div><div class="rv-sub">no specific department detected</div>'
    if others:
        dept_tile += '<div class="rv-sub">also mentioned: ' + ", ".join(esc(d) for d in others) + "</div>"

    # Issues
    issues_tile = '<div class="rv-kicker">Issues raised</div>'
    if result["issues"]:
        issues_tile += "".join(
            _chip(i["label"], DEPARTMENT_COLORS.get(i["department"], DEPARTMENT_COLORS[GENERAL]))
            for i in result["issues"]
        )
    else:
        issues_tile += '<div class="rv-sub">no specific issues detected</div>'

    parts = [
        '<div class="rv-grid">',
        *(f'<div class="rv-tile">{t}</div>' for t in (rating_tile, feedback_tile, dept_tile, issues_tile)),
        "</div>",
    ]
    if rating.get("discrepancy"):
        parts.append(f'<div class="rv-alert"><b>Star/text mismatch.</b> {esc(rating.get("note", ""))}</div>')
    if len(result["text"].split()) < 4:
        parts.append(
            '<div class="rv-note">Very short review: there is little text for the model to read, '
            "so treat these predictions with caution.</div>"
        )
    return "\n".join(parts)


EMPTY_HTML = '<div class="rv-empty">Type or paste a review on the left (or pick an example) to see the analysis.</div>'


def _rating_label(result: dict) -> dict[str, float] | None:
    probs = result["rating"].get("probabilities") or {}
    if not probs:
        return None
    return {f"{k} star{'s' if int(k) != 1 else ''}": float(p) for k, p in probs.items()}


def _feedback_label(result: dict) -> dict[str, float] | None:
    """Classifier probabilities (the summary card shows the final label when rules adjusted it)."""
    probs = result["feedback_type"].get("probabilities") or {}
    return {k: float(p) for k, p in probs.items()} or None


def issues_table(result: dict) -> pd.DataFrame:
    rows = [
        [i["label"], i["department"], _pct(i["confidence"]), " + ".join(i["source"]), i["evidence"]]
        for i in result["issues"]
    ]
    return pd.DataFrame(rows, columns=ISSUE_COLUMNS)


def departments_table(result: dict) -> pd.DataFrame:
    labels = {i.key: i.label for i in ISSUES}
    primary = result.get("primary_department")
    rows = [
        [
            d["department"],
            _pct(d["probability"]),
            "n/a" if d["sentiment"] is None else f"{d['sentiment']:+.2f}",
            ", ".join(labels.get(k, k) for k in d["issues"]),
            "✔" if d["department"] == primary else "",
        ]
        for d in result["departments"]
    ]
    return pd.DataFrame(rows, columns=DEPARTMENT_COLUMNS)


def analyze_view(model: ReviewAnalyzer, text: str | None, stars=None) -> dict:
    """Everything the page shows for one review, as plain Python values.

    Keys: ``summary`` (HTML), ``rating`` and ``feedback`` (label ->
    probability dicts for ``gr.Label``), ``issue_spans`` and ``clause_spans``
    (``gr.HighlightedText`` segments), ``issues`` and ``departments``
    (DataFrames) and ``result`` (the raw :meth:`ReviewAnalyzer.analyze` dict).
    """
    text = (text or "").strip()
    if not text:
        return {
            "summary": EMPTY_HTML,
            "rating": None,
            "feedback": None,
            "issue_spans": [],
            "clause_spans": [],
            "issues": pd.DataFrame(columns=ISSUE_COLUMNS),
            "departments": pd.DataFrame(columns=DEPARTMENT_COLUMNS),
            "result": {},
        }
    result = model.analyze(text, stars_given=parse_stars(stars))
    issue_spans = highlight_spans(text, [(i["evidence"], issue_tag(i["label"], i["department"])) for i in result["issues"]])
    clause_spans = highlight_spans(
        text,
        [(a["clause"], clause_tag(a["department"], _polarity(a["sentiment"]))) for a in result["aspects"]],
        sequential=True,
    )
    return {
        "summary": summary_html(result),
        "rating": _rating_label(result),
        "feedback": _feedback_label(result),
        "issue_spans": issue_spans,
        "clause_spans": clause_spans,
        "issues": issues_table(result),
        "departments": departments_table(result),
        "result": json.loads(json.dumps(result, default=str)),
    }


VIEW_KEYS = ("summary", "rating", "feedback", "issue_spans", "issues", "departments", "clause_spans", "result")


def model_card_markdown(metrics_path: str | Path = METRICS_PATH) -> str:
    """Short 'how it works / how good is it' note, using the committed report when present."""
    text = (
        "**How it works.** Trained on Amazon customer reviews (Amazon Reviews 2023, 8 product "
        "categories). Word and character TF-IDF n-grams plus lexicon sentiment features feed "
        "logistic-regression heads for the rating, feedback type and departments. Issues come from "
        "hand-written rules combined with a multi-label classifier, and a clause-level model decides "
        "which department each part of the review talks about."
    )
    try:
        metrics = json.loads(Path(metrics_path).read_text())
        if "gold_amazon" in metrics:
            m, what = metrics["gold_amazon"], f"{metrics['gold_amazon']['n']} hand-labelled Amazon reviews kept out of training"
        else:  # reports written by the synthetic prototype
            m, what = metrics["gold_holdout"], f"{metrics['gold_holdout']['n']} hand-labelled reviews never used during development"
        text += (
            f"\n\n**How good is it?** On {what}: "
            f"exact star {m['rating']['accuracy']:.0%}, within one star {m['rating']['within_one']:.0%}, "
            f"feedback type macro-F1 {m['feedback_type']['macro_f1']:.2f}, "
            f"routing department {m['primary_department']['accuracy']:.0%}, "
            f"issue micro-F1 {m['issues']['micro_f1']:.2f}."
        )
    except (OSError, KeyError, TypeError, ValueError):
        pass
    return text + (
        " Department, issue and feedback labels for training were derived automatically from the text, "
        "so expect mistakes on unusual wording (see reports/TRAINING_REPORT.md for the evaluation)."
    )


# ---------------------------------------------------------------- Gradio app
CSS = """
.rv-grid {display:grid; grid-template-columns:repeat(auto-fit, minmax(240px, 1fr)); gap:12px;}
.rv-tile {border:1px solid var(--border-color-primary); border-radius:12px; padding:14px 16px;
          background:var(--block-background-fill);}
.rv-kicker {font-size:12px; letter-spacing:.06em; text-transform:uppercase; font-weight:600;
            color:var(--body-text-color-subdued); margin-bottom:8px;}
.rv-stars {font-size:28px; color:#f59e0b; letter-spacing:2px; line-height:1.1;}
.rv-big {font-size:22px; font-weight:700; margin-top:2px;}
.rv-sub {font-size:13px; color:var(--body-text-color-subdued); margin-top:6px;}
.rv-badge {display:inline-block; padding:4px 14px; border-radius:999px; font-weight:700; font-size:18px;
           text-transform:capitalize;}
.rv-positive {background:rgba(34,197,94,.15); color:#16a34a;}
.rv-negative {background:rgba(239,68,68,.15); color:#dc2626;}
.rv-mixed {background:rgba(245,158,11,.18); color:#d97706;}
.rv-chip {display:inline-block; margin:2px 6px 4px 0; padding:2px 10px; border-radius:999px; font-size:13px;
          font-weight:600; border:1px solid;}
.rv-chip-big {font-size:17px; padding:4px 14px;}
.rv-alert {margin-top:12px; padding:10px 14px; border-radius:10px; background:rgba(239,68,68,.10);
           border:1px solid rgba(239,68,68,.45);}
.rv-note {margin-top:12px; padding:10px 14px; border-radius:10px; background:rgba(59,130,246,.08);
          border:1px solid rgba(59,130,246,.35); font-size:14px;}
.rv-empty {padding:36px 20px; text-align:center; color:var(--body-text-color-subdued);
           border:1px dashed var(--border-color-primary); border-radius:12px;}
"""

HEADER = """
# Customer Review Analyzer
Type or paste a customer review. The model reads the **text**, not the star rating, and predicts
the **rating** (1–5 stars), the **department** that should act, the **feedback type**
(positive / negative / mixed) and the specific **issues** raised, highlighting the words behind each one.
Results update as you type.
"""


def _require_gradio():
    try:
        import gradio as gr
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise SystemExit(
            "The demo needs Gradio. Install it with:  pip install \"gradio>=6.0\"   "
            "(or pip install -e \".[demo]\")"
        ) from exc
    return gr


def build_demo(model: ReviewAnalyzer, examples: Sequence[Sequence[str]] = EXAMPLES):
    """Build the Gradio ``Blocks`` app around a trained analyser (not launched)."""
    gr = _require_gradio()

    def run(text, stars):
        view = analyze_view(model, text, stars)
        return tuple(view[k] for k in VIEW_KEYS)

    with gr.Blocks(title="Customer Review Analyzer", analytics_enabled=False) as demo:
        gr.Markdown(HEADER)
        with gr.Row(equal_height=False):
            with gr.Column(scale=5, min_width=320):
                review = gr.Textbox(
                    label="Customer review",
                    lines=6,
                    max_lines=20,
                    placeholder="e.g. The product is excellent, but delivery was late and customer "
                    "service took a long time to respond",
                    autofocus=True,
                )
                stars = gr.Radio(
                    STAR_CHOICES,
                    value=NOT_GIVEN,
                    label="Stars the customer gave (optional)",
                    info="Only used to flag reviews whose text disagrees with their stars.",
                )
                with gr.Row():
                    clear_btn = gr.Button("Clear", variant="secondary")
                    analyze_btn = gr.Button("Analyze", variant="primary")
                gr.Examples(examples, inputs=[review, stars], label="Try an example", examples_per_page=8)
                gr.Markdown(model_card_markdown())
            with gr.Column(scale=7, min_width=420):
                summary = gr.HTML(EMPTY_HTML)
                with gr.Row():
                    rating = gr.Label(label="Rating from text (probabilities)", num_top_classes=5)
                    feedback = gr.Label(label="Feedback-type classifier (probabilities)", num_top_classes=3)
                issue_spans = gr.HighlightedText(
                    label="Issues highlighted in the review",
                    color_map=ISSUE_COLOR_MAP,
                    combine_adjacent=False,
                    show_legend=False,
                )
                issues = gr.Dataframe(
                    value=pd.DataFrame(columns=ISSUE_COLUMNS),
                    label="Issues",
                    interactive=False,
                    wrap=True,
                    column_widths=["16%", "15%", "16%", "13%", "40%"],
                )
                departments = gr.Dataframe(
                    value=pd.DataFrame(columns=DEPARTMENT_COLUMNS),
                    label="Departments mentioned",
                    interactive=False,
                    wrap=True,
                    column_widths=["20%", "18%", "14%", "33%", "15%"],
                )
                with gr.Accordion("Clause-by-clause reading (department and sentiment of each part)", open=False):
                    clause_spans = gr.HighlightedText(
                        label="Clauses", color_map=CLAUSE_COLOR_MAP, combine_adjacent=False, show_legend=False
                    )
                with gr.Accordion("Raw model output (JSON)", open=False):
                    raw = gr.JSON(label="ReviewAnalyzer.analyze(...)")

        outputs = [summary, rating, feedback, issue_spans, issues, departments, clause_spans, raw]
        inputs = [review, stars]
        # Live updates while typing (and when an example fills the inputs); the
        # button re-runs the same analysis on demand.
        for event in (review.change, stars.change):
            event(run, inputs, outputs, trigger_mode="always_last", show_progress="hidden", queue=False)
        analyze_btn.click(run, inputs, outputs, api_name="analyze")
        clear_btn.click(lambda: ("", NOT_GIVEN), None, inputs, queue=False)
    return demo


def launch(
    model_path: str | Path = DEFAULT_MODEL,
    host: str | None = None,
    port: int | None = None,
    share: bool = False,
    **launch_kwargs,
):
    """Load (or train) the model, build the app and serve it."""
    gr = _require_gradio()
    model = load_model(model_path)
    demo = build_demo(model)
    return demo.launch(
        server_name=host,
        server_port=port,
        share=share,
        theme=gr.themes.Soft(primary_hue="indigo"),
        css=CSS,
        **launch_kwargs,
    )


def main(argv: list[str] | None = None) -> None:
    from .cli import add_demo_arguments

    parser = argparse.ArgumentParser(description="Customer review analyzer web demo")
    add_demo_arguments(parser)
    args = parser.parse_args(argv)
    launch(args.model, host=args.host, port=args.port, share=args.share)


if __name__ == "__main__":
    main()
