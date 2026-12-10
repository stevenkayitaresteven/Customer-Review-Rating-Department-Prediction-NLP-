"""Build the final project report (HTML) from reports/metrics.json; print it to PDF with print.js.

Usage, from the repository root (print.js needs Node.js with the ``playwright`` package and Chromium)::

    python docs/final_report/build.py . reports/metrics.json /tmp/final_report.html reports/figures docs/final_report/extra.json
    node docs/final_report/print.js /tmp/final_report.html "$PWD/docs/Final_Project_Report.pdf"

Tables and most numbers come from the metrics file. The commentary paragraphs and the example output
in ``extra.json`` were written for the current training run: check them again after retraining.
The HTML links its images by absolute path, so write it outside the repository.
"""

from __future__ import annotations

import html
import json
import sys
from pathlib import Path

REPO = Path(sys.argv[1])
METRICS = Path(sys.argv[2]) if len(sys.argv) > 2 else REPO / "reports" / "metrics.json"
OUT = Path(sys.argv[3]) if len(sys.argv) > 3 else REPO / "docs" / "final_report" / "final_report.html"
FIG = Path(sys.argv[4]) if len(sys.argv) > 4 else METRICS.parent / "figures"
EXTRA = json.loads(Path(sys.argv[5]).read_text()) if len(sys.argv) > 5 else {}

m = json.loads(METRICS.read_text())
d, wl, tune, t, g, tvs, mix = m["data"], m["weak_labels"], m["tuning"], m["amazon_test"], m["gold_amazon"], m["text_vs_stars"], m["mixed_analysis"]
s = m["model"]["settings"]
comp = m["comparisons"]


def e(x) -> str:
    return html.escape(str(x))


def f3(x) -> str:
    return "–" if x is None else f"{x:.3f}"


def f2(x) -> str:
    return "–" if x is None else f"{x:.2f}"


def pct(x, digits=1) -> str:
    return "–" if x is None else f"{100 * x:.{digits}f}%"


def table(headers, rows, num_cols=(), cls="") -> str:
    th = "".join(f'<th class="num">{e(h)}</th>' if i in num_cols else f"<th>{e(h)}</th>" for i, h in enumerate(headers))
    body = []
    for r in rows:
        cells = []
        for i, v in enumerate(r):
            klass = "num" if i in num_cols else ""
            if isinstance(v, tuple):  # (text, extra class)
                v, extra = v
                klass = f"{klass} {extra}".strip()
            cells.append(f'<td class="{klass}">{v}</td>' if klass else f"<td>{v}</td>")
        body.append("<tr>" + "".join(cells) + "</tr>")
    return f'<table class="{cls}"><thead><tr>{th}</tr></thead><tbody>{"".join(body)}</tbody></table>'


def fig(name, caption, width="100%") -> str:
    src = (FIG / name).resolve().as_uri()
    return f'<figure><img src="{src}" style="width:{width}"><figcaption>{caption}</figcaption></figure>'


def rel(path: str) -> str:
    return (REPO / path).resolve().as_uri()


cats = ", ".join(c.replace("_", " ").replace(" and ", " & ") for c in d["categories"])
c = d["cleaning"]
split = d["split"]
base = {b["model"]: b for b in m["baselines"]}
base_rows = [
    [e(b["model"]), f3(b["rating accuracy"]), f3(b["rating macro-F1"]), f3(b["rating MAE"]), f3(b["feedback accuracy"]), f3(b["feedback macro-F1"])]
    for b in m["baselines"]
]
best_base = m["baselines"][-1]

parts: list[str] = []
P = parts.append

# --------------------------------------------------------------------------- title page
STAGES_DONE, STAGES_TOTAL = 5, 5
bar = "".join(f'<span class="{"done" if k < STAGES_DONE else ""}"></span>' for k in range(STAGES_TOTAL))
P(f"""
<section class="cover">
 <div class="band top"></div>
 <div class="inner">
  <div class="cv-inst">Kyungdong University, Global Campus</div>
  <div class="cv-dept">Artificial Intelligence</div>
  <div class="cv-rule"></div>
  <div class="cv-accent"></div>
  <h1 class="cv-title">Customer Review Rating &amp;<br>Department Prediction (NLP)</h1>
  <div class="cv-details">
   <div class="cv-field"><div class="cv-label">Student</div><div class="cv-value">Kayitare Steven</div></div>
   <div class="cv-field"><div class="cv-label">Team member</div><div class="cv-value">IGIRANEZA Justin</div></div>
   <div class="cv-field"><div class="cv-label">Dataset</div><div class="cv-value">Amazon Customer Reviews</div>
     <div class="cv-sub">Amazon Reviews 2023 release, {len(d['categories'])} product categories</div></div>
   <div class="cv-field"><div class="cv-label">Report date</div><div class="cv-value">{e(EXTRA.get('date', 'December 10, 2026'))}</div></div>
   <div class="cv-field wide"><div class="cv-label">Status</div><div class="cv-value">Complete – {STAGES_DONE} of {STAGES_TOTAL} stages completed</div>
     <div class="cv-bar">{bar}</div></div>
  </div>
 </div>
 <div class="band bottom"></div>
</section>
""")

# --------------------------------------------------------------------------- 1 overview
P(f"""
<h2>1. Project Overview</h2>
<p>This project built a Natural Language Processing (NLP) system that reads the text of a customer review instead of
trusting only the star rating attached to it. For every review the finished system (1) predicts a text-derived rating
from 1 to 5 stars, (2) identifies the departments involved and the primary department that should act, (3) classifies
the feedback as positive, negative or mixed and (4) extracts the specific issues raised, each with the words that
support it. The models were trained on Amazon customer reviews, as planned in the progress report, and are served by a
small web application that stores every analysed review in a MySQL database.</p>
<p><b>Motivation.</b> A star rating is a blunt summary. A review such as “The product is excellent, but delivery was late
and customer service took a long time to respond” mixes praise with complaints, and a single number hides which team
should act. Reading the text lets a business route problems to Delivery or Customer Service and see what customers
actually experienced.</p>

<h2>2. Objectives and Outcome</h2>
{table(["Objective", "How it was met", f"Result on {g['n']} hand-labelled Amazon reviews"], [
    ["<b>Rating prediction</b> (1–5 from text alone)", "Multinomial logistic regression on TF-IDF + sentiment features, trained on the customers' stars",
     f"accuracy {f3(g['rating']['accuracy'])}, MAE {f3(g['rating']['mae'])} stars, {pct(g['rating']['within_one'], 0)} within one star"],
    ["<b>Department prediction</b>", "One-vs-rest logistic regression + clause-level aspect model; primary-department policy",
     f"departments micro-F1 {f3(g['departments']['micro_f1'])}; primary department accuracy {f3(g['primary_department']['accuracy'])}"],
    ["<b>Feedback type</b> (positive / negative / mixed)", "Logistic regression + consistency rules",
     f"accuracy {f3(g['feedback_type']['accuracy'])}, macro-F1 {f3(g['feedback_type']['macro_f1'])}"],
    ["<b>Issue extraction</b>", "Negation-aware rule engine combined with a multi-label classifier, with evidence",
     f"micro precision {f2(g['issues']['micro_precision'])}, recall {f2(g['issues']['micro_recall'])}, F1 {f2(g['issues']['micro_f1'])}"],
])}
""")

# --------------------------------------------------------------------------- 3 progress
stages = ["Data<br>Collection", "Data<br>Preprocessing", "Model<br>Selection", "Training &amp;<br>Tuning", "Evaluation &amp;<br>Dept. Mapping"]
boxes = '<div class="arrow">&#10140;</div>'.join(f'<div class="stage"><div class="box">{x}</div><div class="lbl">Completed</div></div>' for x in stages)
P(f"""
<h2>3. Progress at a Glance</h2>
<div class="stages">{boxes}</div>
<div class="progress"><span></span></div>
<div class="progress-label">5 of 5 stages completed</div>
{table(["Stage", "Status", "Summary"], [
    ["Data collection", "Completed", f"{d['cleaning']['sampled']:,} Amazon reviews sampled from {len(d['categories'])} categories (review text + star rating); {d['n_gold']} labelled by hand for evaluation."],
    ["Data preprocessing", "Completed", "Markup cleaning, empty / duplicate / invalid reviews removed, lower-casing, tokenisation, stop words, negation marking, stemming tested."],
    ["Model selection", "Completed", "One shared TF-IDF + sentiment representation; logistic-regression heads; rules for issues; clause-level aspect model."],
    ["Training &amp; tuning", "Completed", f"Train / validation / test split, baselines, {tune['folds']}-fold cross-validated tuning of C and class weighting, final fit on {split['train'] + split['validation']:,} reviews."],
    ["Evaluation &amp; mapping", "Completed", "Accuracy, macro-F1, MAE, precision / recall / F1, confusion matrices, text-vs-stars analysis, mixed-review error analysis, web app with MySQL storage."],
])}
""")

# --------------------------------------------------------------------------- 4 data
gp = d["gold_pools"]
P(f"""
<h2>4. Data</h2>
<h3>4.1 Data Collection</h3>
<p>The progress report selected the <b>Amazon Customer Reviews Dataset</b> because it pairs real customer feedback with
a star rating. The original AWS release of that dataset is no longer distributed, so the project uses its successor,
<b>Amazon Reviews 2023</b> (McAuley Lab, UC San Diego), which has the same content: review text and the 1–5 star rating.
The first 60,000 reviews of each of {len(d['categories'])} categories were streamed ({cats}); after cleaning, 5,000 per
category were drawn at random (seed 42), giving {d['cleaning']['sampled']:,} reviews.</p>
{table(["Stars", "1", "2", "3", "4", "5"], [["Share of reviews"] + [pct(d['stars'][k]) for k in ["1", "2", "3", "4", "5"]]], num_cols=(1, 2, 3, 4, 5))}
<p>The stars are heavily skewed towards 5, the class imbalance the progress report anticipated (Section 8). Reviews have a
median of {d['words']['median']:.0f} words (90th percentile {d['words']['p90']:.0f}).</p>

<h3>4.2 Data Preprocessing</h3>
{table(["Step", "What was done"], [
    ["Missing / duplicate handling", f"{c['empty']:,} empty reviews, {c['invalid_rating']:,} invalid ratings and {c['duplicates']:,} duplicate review texts removed from {c['raw']:,} streamed reviews."],
    ["Cleaning", "HTML markup and entities stripped (<code>&lt;br /&gt;</code>, <code>&amp;amp;</code>), URLs and numbers replaced by placeholders, whitespace normalised."],
    ["Normalisation", "Lower-casing; contractions expanded (<code>didn't</code> → <code>did not</code>)."],
    ["Tokenisation", "Word tokens for word n-grams; character n-grams (2–5) for robustness to typos."],
    ["Stop-word removal", "Common words dropped, but negations and contrast words (<i>not, never, but, however</i>) kept, since they change the meaning."],
    ["Negation marking", "Words after a negation are marked (<code>not late</code> → <code>not not_late</code>), so “not good” and “good” are different features."],
    ["Stemming / lemmatisation", f"Snowball stemming implemented and tested by cross-validation; it did not help (rating CV macro-F1 {f3(tune['stemming'][0]['rating cv macro-F1'])} without vs. {f3(tune['stemming'][1]['rating cv macro-F1'])} with), so the final model does not stem."],
])}

<h3>4.3 Labels Derived from the Review Content</h3>
<p>As the progress report planned, department, issue and feedback-type labels are not part of the Amazon data, so they
were derived from the review content by labelling functions: the negation-aware issue rules, service vocabulary for each
department, and the stars checked against clause-level sentiment for the feedback type. The rating is learned directly
from the customer's stars. To check how far these derived labels can be trusted, <b>{d['n_gold']} Amazon reviews were set
aside before training and labelled by hand for all four tasks</b> ({gp.get('random', 0)} random, {gp.get('service', 0)}
mentioning a service department, {gp.get('complaint', 0)} complaints). The labelling functions were revised once, using
only low-star <i>training</i> reviews they had missed:</p>
""")
v0 = wl["v0"]
P(table(
    ["Labelling functions", "Feedback macro-F1", "Departments micro-F1", "Primary dept. acc.", "Issues P / R / F1"],
    [
        ["First version", f3(v0["feedback_macro_f1"]), f3(v0["departments_micro_f1"]), f3(v0["primary_accuracy"]),
         f"{v0['issues_micro_precision']:.2f} / {v0['issues_micro_recall']:.2f} / {v0['issues_micro_f1']:.2f}"],
        ["Revised (used for training)", f3(wl["feedback_type"]["macro_f1"]), f3(wl["departments"]["micro_f1"]), f3(wl["primary_department"]["accuracy"]),
         f"{wl['issues']['micro_precision']:.2f} / {wl['issues']['micro_recall']:.2f} / {wl['issues']['micro_f1']:.2f}"],
    ],
    num_cols=(1, 2, 3, 4),
))
P("""<p class="note">The hand labels were written by one annotator, the AI assistant that built the system, following written
labelling rules; they have not yet been checked by a second, human annotator.</p>""")
P(table(
    ["Derived feedback type", "Share of training reviews"], [[k, pct(v)] for k, v in d["derived_feedback"].items()], num_cols=(1,),
    cls="keep",
))

# --------------------------------------------------------------------------- 5 models
P(f"""
<h2>5. Model</h2>
<p>All tasks share one representation of the review, as selected in the progress report: word TF-IDF (1–2-grams over
the negation-marked tokens) + character TF-IDF (2–5-grams), {m['model']['n_features_text']:,} sparse features in total,
plus 16 lexicon sentiment features (overall sentiment, counts of strongly positive and negative clauses, spread of clause
sentiment, contrast words). The clause features are what separate mixed reviews: their overall score is close to zero,
like a neutral review, but they contain both strongly positive and strongly negative clauses.</p>
{table(["Task", "Type", "Model", "Output"], [
    ["Rating prediction", "Multi-class (5)", f"Multinomial logistic regression, C = {s['C_rating']:g}, class weight {s['rating_class_weight'] or 'none'}", "1–5 stars, probabilities, expected rating, star/text mismatch flag"],
    ["Feedback type", "Multi-class (3)", f"Logistic regression, C = {s['C_feedback']:g}, class weight {s['feedback_class_weight'] or 'none'}, + consistency rules", "Positive / Negative / Mixed"],
    ["Department prediction", "Multi-label", f"One-vs-rest logistic regression (C = {s['C_department']:g}) + clause-level aspect model", "All departments involved + primary department"],
    ["Issue extraction", "Multi-label", f"208 negation-aware rules ∪ one-vs-rest logistic regression (C = {s['C_issue']:g})", "Issues with confidence and evidence clause"],
])}
<p>The <b>primary department</b> is the department with the strongest complaint (issue confidence plus negativity of its
clauses). Customer Service is demoted when another department also has a complaint, because customers usually contact
support <i>because of</i> a problem elsewhere.</p>
""")

# --------------------------------------------------------------------------- 6 training
rt, fb = tune["rating"], tune["feedback"]
P(f"""
<h2>6. Training and Tuning</h2>
<h3>6.1 Split</h3>
<p>The {d['n_pool']:,} reviews left after setting aside the hand-labelled set were split, stratified by stars, into
{split['train']:,} training, {split['validation']:,} validation and {split['test']:,} test reviews. The test reviews and
the hand-labelled reviews were never used to train the models or to choose hyperparameters.</p>
<h3>6.2 Baselines (validation split)</h3>
<p>Each feature set was tried with logistic regression (C = 1); rating is scored against the stars, feedback type
against the derived labels. Combining word and character TF-IDF with the sentiment features is best on both tasks.</p>
{table(["Features", "Rating acc.", "Rating macro-F1", "Rating MAE", "Feedback acc.", "Feedback macro-F1"], base_rows, num_cols=(1, 2, 3, 4, 5))}
<h3>6.3 Cross-validated tuning</h3>
<p>The progress report planned cross-validation to tune the models and class weighting against imbalance. A grid
search with stratified {tune['folds']}-fold cross-validation on {tune['n_rows']:,} training reviews, scored by macro-F1, chose
<b>C = {rt['best_C']:g} with balanced class weights</b> for the rating head (CV macro-F1 {f3(rt['best_cv_macro_f1'])}) and
<b>C = {fb['best_C']:g} with balanced class weights</b> for the feedback head (CV macro-F1 {f3(fb['best_cv_macro_f1'])}).
Balanced weights (inverse class frequency) beat unweighted training at every C, because without them the rare 2-, 3- and
4-star classes are almost never predicted.</p>
<div class="fig-row">{fig('cv_rating.png', 'Rating head: CV macro-F1 by C')}{fig('cv_feedback.png', 'Feedback head: CV macro-F1 by C')}</div>
<p>The final model was then fitted on training + validation ({split['train'] + split['validation']:,} reviews) in
{m['model']['fit_seconds']:.0f} seconds on a 4-core CPU.</p>
""")

# --------------------------------------------------------------------------- 7 evaluation
r = t["rating"]
P(f"""
<h2>7. Evaluation</h2>
<h3>7.1 Rating from text (Amazon test split, {r['n']:,} reviews)</h3>
<p>Planned metrics: accuracy, macro-F1 and mean absolute error. The text-only rating reaches <b>accuracy {f3(r['accuracy'])}</b>,
<b>macro-F1 {f3(r['macro_f1'])}</b> and <b>MAE {f3(r['mae'])}</b> stars; {pct(r['within_one'])} of predictions are within one
star and the quadratic weighted kappa is {f3(r['qwk'])}. For comparison, always predicting 5 stars gives macro-F1
{f3(base['Majority class']['rating macro-F1'])} and MAE {f3(base['Majority class']['rating MAE'])} on the validation split.</p>
<div class="fig-row">{fig('rating_confusion_amazon_test.png', 'Rating confusion matrix (rows sum to 1)')}{fig('text_vs_stars.png', 'Text-derived rating against the stars')}</div>
<h3>7.2 Comparing the text-derived rating with the stars</h3>
<p>The text-derived rating equals the customer's stars for {pct(tvs['exact_agreement'])} of test reviews and is within one star
for {pct(tvs['within_one'])}. For {pct(tvs['flagged_share'])} it differs by two stars or more and the review is flagged as a
mismatch: the text reads more negative than the stars in {pct(tvs['text_lower_than_stars'])} of reviews and more positive in
{pct(tvs['text_higher_than_stars'])}. Rating errors concentrate on mixed reviews, which the plan identified as the hard case:</p>
{table(["Derived feedback type", "Reviews", "Accuracy", "MAE", "Within one star"],
       [[k, v["n"], f3(v["accuracy"]), f3(v["mae"]), pct(v["within_one"])] for k, v in tvs["by_derived_feedback"].items()], num_cols=(1, 2, 3, 4))}
""")
if tvs["examples"]:
    P("<p>Largest gaps between text and stars (short excerpts):</p>")
    P(table(["Stars", "Text rating", "Review excerpt"], [[x["stars"], x["text_rating"], e(x["excerpt"])] for x in tvs["examples"][:5]], num_cols=(0, 1)))

P(f"""
<h3>7.3 All four tasks against the hand labels ({g['n']} Amazon reviews)</h3>
<p>Precision, recall and F1 per class, as planned. The right-hand column scores the labelling functions themselves; note
that for feedback type they also read the stars, which the model never sees.</p>
{table(["Task", "Metric", "Model (text only)", "Labelling functions"], [
    ["Rating", "accuracy / MAE", f"{f3(g['rating']['accuracy'])} / {f3(g['rating']['mae'])}", "– (target = stars)"],
    ["Feedback type", "accuracy / macro-F1", f"{f3(g['feedback_type']['accuracy'])} / {f3(g['feedback_type']['macro_f1'])}", f"{f3(wl['feedback_type']['accuracy'])} / {f3(wl['feedback_type']['macro_f1'])} (uses stars)"],
    ["Departments", "micro-F1 / macro-F1", f"{f3(g['departments']['micro_f1'])} / {f3(g['departments']['macro_f1'])}", f"{f3(wl['departments']['micro_f1'])} / {f3(wl['departments']['macro_f1'])}"],
    ["Primary department", "accuracy", f3(g['primary_department']['accuracy']), f3(wl['primary_department']['accuracy'])],
    ["Issues", "micro P / R / F1", f"{f2(g['issues']['micro_precision'])} / {f2(g['issues']['micro_recall'])} / {f2(g['issues']['micro_f1'])}",
     f"{f2(wl['issues']['micro_precision'])} / {f2(wl['issues']['micro_recall'])} / {f2(wl['issues']['micro_f1'])}"],
], num_cols=())}
<p><b>Feedback type is where the text model falls short.</b> The labelling functions decide the feedback type partly from
the stars, and a rule that uses <i>only</i> the stars (1–2 negative, 3 mixed, 4–5 positive) reaches macro-F1
{f3(wl['stars_only_feedback']['macro_f1'])} on the hand labels, above the text model's {f3(g['feedback_type']['macro_f1'])}.
The text model's value is that it needs no stars and that it finds mixed reviews the stars hide (Section 8). For the primary
department the model ({f3(g['primary_department']['accuracy'])}) is also below the labelling functions it learned from
({f3(wl['primary_department']['accuracy'])}).</p>
""")
fr = g["feedback_type"]["report"]
P(table(["Feedback type", "Precision", "Recall", "F1", "Support"],
        [[k, f3(fr[k]["precision"]), f3(fr[k]["recall"]), f3(fr[k]["f1-score"]), int(fr[k]["support"])] for k in ["positive", "negative", "mixed"] if k in fr],
        num_cols=(1, 2, 3, 4)))
P(f'<div class="fig-row">{fig("feedback_confusion_gold_amazon.png", "Feedback type confusion (hand labels)")}{fig("primary_department_confusion_gold_amazon.png", "Primary department confusion (hand labels)")}</div>')
P(table(["Department", "Precision", "Recall", "F1", "Support"],
        [[k, f3(v["precision"]), f3(v["recall"]), f3(v["f1"]), v["support"]] for k, v in g["departments"]["per_class"].items() if v["support"] > 0],
        num_cols=(1, 2, 3, 4)))
P(f'<div class="fig-row">{fig("department_f1_gold_amazon.png", "Department F1 (hand labels)")}{fig("issue_f1_gold_amazon.png", "Issue F1 (hand labels)")}</div>')

# --------------------------------------------------------------------------- 8 error analysis
P(f"""
<h2>8. Error Analysis: Mixed Reviews</h2>
<p>The hand-labelled set contains {mix['n_gold_mixed']} mixed reviews. The model recovers {pct(mix['mixed_recall'], 0)} of them
(precision {pct(mix['mixed_precision'], 0)}), against {pct(mix['stars_rule_mixed_recall'], 0)} for the stars-only rule
“3 stars = mixed”. Their stars range across the whole scale
({', '.join(f'{k}★: {v}' for k, v in mix['mixed_by_stars'].items())}), which is why the stars alone cannot express them.
The mixed reviews the model missed were predicted as {', '.join(f'{k} ({v})' for k, v in mix['mixed_predicted_as'].items() if k != 'mixed')}.
The consistency rules changed {mix['rules_changed']} feedback predictions on this set: {mix['rules_fixed']} fixed, {mix['rules_broke']} broken.</p>
""")
if mix["errors"]:
    P(table(["Stars", "Hand label", "Predicted", "Issues found", "Review excerpt"],
            [[x["stars"], x["gold"], x["predicted"], e(x["issues"] or "–"), e(x["excerpt"])] for x in mix["errors"][:6]], num_cols=(0,)))
for para in EXTRA.get("error_analysis", []):
    P(f"<p>{para}</p>")

# component comparisons
issue_rows = [[e(x["method"]), f2(x["micro_precision"]), f2(x["micro_recall"]), f2(x["micro_f1"])] for x in comp["issues"] if x["dataset"] == "gold_amazon"]
dept_rows = [[e(x["method"]), f3(x["micro_f1"]), f3(x["macro_f1"])] for x in comp["departments"] if x["dataset"] == "gold_amazon"]
P(f"""
<h3>8.1 Which components help? (hand-labelled Amazon reviews)</h3>
<div class="fig-row"><div style="flex:1">{table(["Issue extraction", "Micro-P", "Micro-R", "Micro-F1"], issue_rows, num_cols=(1, 2, 3))}</div>
<div style="flex:1">{table(["Departments", "Micro-F1", "Macro-F1"], dept_rows, num_cols=(1, 2))}</div></div>
""")
for para in EXTRA.get("components", []):
    P(f"<p>{para}</p>")

if comp["training_data"]:
    rows = []
    keys = [("amazon_test rating_macro_f1", "Amazon test: rating macro-F1"), ("amazon_test rating_mae", "Amazon test: rating MAE"),
            ("gold_amazon feedback_macro_f1", "Hand-labelled Amazon: feedback macro-F1"), ("gold_amazon departments_micro_f1", "Hand-labelled Amazon: departments micro-F1"),
            ("gold_amazon primary_acc", "Hand-labelled Amazon: primary dept. acc."), ("gold_amazon issues_micro_f1", "Hand-labelled Amazon: issues micro-F1")]
    for k, label in keys:
        rows.append([label] + [f3(row.get(k)) for row in comp["training_data"]])
    P(f"""<div class="keep"><h3>8.2 Which training data?</h3>
<p>The first prototype was trained on generated (synthetic) reviews. The same architecture was trained three ways:</p>
{table(["Metric"] + [row['training data'] for row in comp['training_data']], rows, num_cols=(1, 2, 3))}</div>""")
    for para in EXTRA.get("training_data", []):
        P(f"<p>{para}</p>")

# --------------------------------------------------------------------------- 9 system
WEB_FIG = (
    f'<figure><img src="{rel("docs/web_app.png")}" style="width:66%"><figcaption>The web app after analysing the example review '
    "from the proposal; the analysis is saved in MySQL. At first the page shows only the round cursor button, which opens into the review box.</figcaption></figure>"
    if (REPO / "docs/web_app.png").exists() else ""
)
P(f"""
<h2>9. Demo System: Web App with MySQL Storage</h2>
<p>The final step of the plan was a demo. The web page starts with a single cursor button; clicking it opens a review
box, and pressing Analyze sends the review to the backend, which runs the trained model and stores the review and the four
predictions in a MySQL database. The page then shows the predictions in a table. The API also accepts the stars the customer
gave and lists the stored reviews.</p>
{WEB_FIG}
<div class="arch">
 <div class="node"><b>Frontend</b>HTML / CSS / JavaScript page: a cursor button that opens a review box, then a result table</div>
 <div class="link"><span>&#8644;</span>JSON over HTTP</div>
 <div class="node"><b>Backend (FastAPI)</b>POST /api/reviews analyses and stores; GET /api/reviews, /api/stats, /api/health</div>
 <div class="link"><span>&#8644;</span>analyze()</div>
 <div class="node"><b>Trained model</b>ReviewAnalyzer (scikit-learn), loaded once at start-up</div>
 <div class="link"><span>&#8644;</span>SQLAlchemy</div>
 <div class="node db"><b>MySQL database</b>review_analyses, review_departments, review_issues</div>
</div>
<p>Database credentials are read from a file the user chooses (<code>python -m backend --db-config &lt;file&gt;</code>), never from
the code, and the backend creates the tables on start-up. Each analysis is stored as one row in <code>review_analyses</code> (text,
stars, predicted rating, mismatch flag, feedback type, primary department, departments, issues, full JSON result) plus one row per
department and per issue, so the data can be queried directly, for example the number of late-delivery complaints per week.</p>
""")

# expected vs actual output
ex = EXTRA.get("example")
if ex:
    P(f"""<div class="keep"><h3>9.1 Expected output vs. actual output</h3>
<p>The progress report listed the output expected for the example review from the proposal. The finished system gives:</p>
{table(["Field", "Expected (progress report)", "Actual output of the final model"], [
    ["Review", "“The product is excellent, but delivery was late and customer service took a long time to respond.”", "(same review, 5 stars given)"],
    ["Text-derived rating", "Predicted by the model (1–5 stars)", e(ex['rating'])],
    ["Department", "Delivery / Customer Service", e(ex['department'])],
    ["Feedback", "Mixed", e(ex['feedback'])],
    ["Issues", "Late delivery, slow response", e(ex['issues'])],
])}""")
    for para in ex.get("notes", []):
        P(f"<p>{para}</p>")
    P("</div>")

# --------------------------------------------------------------------------- 10 plan vs delivered
P(f"""
<h2>10. Planned Work vs. Delivered</h2>
{table(["Next step (progress report)", "Delivered", "Status"], [
    ["Train baseline models", f"Five baselines on the validation split, from majority class to the full feature set (Section 6.2).", "Done"],
    ["Hyperparameter tuning", f"Stratified {tune['folds']}-fold CV over C and class weighting, plus a stemming test (Section 6.3).", "Done"],
    ["Build department and feedback labels", "Labelling functions for departments, issues, feedback type and primary department; checked against 160 hand-labelled reviews (Section 4.3).", "Done"],
    ["Evaluation", "Accuracy, macro-F1, MAE, precision / recall / F1 per class and confusion matrices on unseen data (Section 7).", "Done"],
    ["Error analysis", "Mixed-review analysis, text vs. stars, component and training-data comparisons (Section 8).", "Done"],
    ["Demo and final report", "Web app with MySQL storage, Gradio demo, command-line tool, training report and this report (Section 9).", "Done"],
])}

<h2>11. Challenges and How They Were Handled</h2>
<ul>
<li><b>No ready-made department labels.</b> Labels were derived with labelling functions and their quality measured on 160
hand-labelled reviews; the models learn from them and the hand labels show where they fall short (issue recall).</li>
<li><b>Mixed reviews.</b> Clause-level sentiment features, a clause-level department model and consistency rules; still
the hardest class (Section 8).</li>
<li><b>Class imbalance.</b> Most reviews have 5 stars. Balanced class weights were chosen by cross-validation and macro-F1
is reported next to accuracy, so the rare classes count.</li>
<li><b>Dataset availability.</b> The original AWS release is no longer distributed; Amazon Reviews 2023 provides the same
kind of data, and the download step is scripted so the run can be repeated.</li>
</ul>
""")
for para in EXTRA.get("limitations_intro", []):
    P(f"<p>{para}</p>")
P(f"""
<h2>12. Limitations and Future Work</h2>
<ul>
<li>Department, issue and feedback labels for training are derived automatically, so the models inherit the blind spots of
the labelling functions, above all issues they do not recognise.</li>
<li>Amazon product reviews rarely discuss customer service, returns or the website, so those departments have few training
and evaluation examples.</li>
<li>The hand-labelled set has one annotator; a second annotator would allow an agreement measure.</li>
<li>The aspect model gives each clause one department. A clause that names two (“Great quality blender and a fair price”)
is credited to one of them only, here Billing &amp; Payments rather than Product, so that review's primary department is wrong.</li>
<li>The rating head can be over-confident at the extremes: the example review of Section 9.1 is rated 1 star although its
expected value is 2.65 and 3 stars has almost as much probability.</li>
<li>Next steps: label more real reviews; fine-tune a transformer encoder (e.g. DistilBERT) as a multi-task model and compare
it with these baselines on the same hand-labelled set; treat the rating as ordinal.</li>
</ul>

<h2>13. Conclusion</h2>
<p>All five stages are complete. The system reads a review's text and returns a text-derived rating, the departments
involved and the one that should act, the feedback type and the specific issues with their evidence. Trained on Amazon
reviews, it predicts the star rating within one star for {pct(r['within_one'], 0)} of unseen reviews and flags reviews whose
text and stars disagree; on hand-labelled reviews it routes {pct(g['primary_department']['accuracy'], 0)} of them to the right
department. Every review typed into the web app is analysed and stored in MySQL.</p>
<p>The weakest parts are the feedback type, where a rule using only the stars still scores higher than the text model on the
hand labels, and issue recall: the system finds {f2(g['issues']['micro_recall'])} of the issues annotated by hand, at a precision of
{f2(g['issues']['micro_precision'])}. Both trace back to the labels being derived automatically, so more hand-labelled reviews are
the most useful next step.</p>
<p class="note">Code, training report (<code>reports/TRAINING_REPORT.md</code>) and metrics: github.com/stevenkayitaresteven/Customer-Review-Rating-Department-Prediction-NLP-</p>
""")

css = (Path(__file__).parent / "style.css").read_text()
OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">
<title>Final Project Report – Customer Review Rating &amp; Department Prediction (NLP)</title>
<style>{css}</style></head><body>{''.join(parts)}</body></html>""")
print(OUT)
