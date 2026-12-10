# Customer Review Rating & Department Prediction (NLP)

An NLP system that **reads the text of a customer review** instead of trusting only the star rating
attached to it. For every review it:

1. **predicts a text-derived rating** from 1 to 5 stars, and flags reviews whose stars disagree with
   what the customer actually wrote;
2. **identifies the departments involved**: Product, Delivery, Customer Service, Billing & Payments,
   Returns & Refunds, Website & App. It also picks the **primary department** that should act;
3. **classifies the feedback type** as positive, negative or mixed;
4. **extracts the specific issues** raised (late delivery, slow response, hidden fees, ...), each with the
   clause that mentions it as evidence.

It uses text preprocessing, TF-IDF features, lexicon-based (aspect-level) sentiment analysis and
supervised classification (scikit-learn), plus a negation-aware rule engine.

```text
$ python -m review_nlp predict "The product is excellent, but delivery was late and customer service took a long time to respond." --stars 5

Text-derived rating : ★★★☆☆ 3/5 (expected 2.15) | customer gave 5/5  <-- DISCREPANCY
Feedback type       : mixed
Overall sentiment   : -0.65
Primary department  : Delivery
Departments         :
    Customer Service     p=1.00  sentiment -0.42  issues: slow_response
    Delivery             p=0.99  sentiment -0.36  issues: late_delivery
    Product              p=0.95  sentiment +0.64
Issues              :
    - Slow response [Customer Service] conf=0.97 (model+rules)
        evidence: "customer service took a long time to respond"
    - Late delivery [Delivery] conf=0.95 (model+rules)
        evidence: "delivery was late"
Aspects (clause-level):
    + Product              +0.64  The product is excellent
    - Delivery             -0.36  delivery was late
    - Customer Service     -0.42  customer service took a long time to respond
```

The five stars hide two complaints. The text shows that Delivery should act first, with Customer
Service close behind, and the Product team gets praise.

## Interactive demo

Type a review and see the four predictions update as you type: the rating from the text, the
feedback type, the department to route it to and the issues raised, with the words behind each issue
highlighted.

![Web demo analysing the review "The product is excellent, but delivery was late and customer service took a long time to respond" with 5 stars given: 3/5 from the text, mixed feedback, routed to Delivery, issues Slow response and Late delivery, and a star/text mismatch warning](docs/demo.png)

```bash
pip install -r requirements.txt
```

```bash
python -m review_nlp demo
```

Then open http://127.0.0.1:7860. `python app.py` does the same. If there is no trained model in
`models/` yet, the demo trains one first, which takes a few minutes. Options:

- `--model PATH` loads a different saved model.
- `--port 8080` and `--host 0.0.0.0` change where it listens.
- `--share` also prints a temporary public `gradio.live` link you can send to someone.

Under the input box you can also set the stars the customer gave, which turns on the star/text mismatch
warning, and pick one of the example reviews. Two collapsible panels show the clause-by-clause reading
(department and sentiment of each part of the review) and the raw JSON from `ReviewAnalyzer.analyze`.
The demo is built with [Gradio](https://www.gradio.app/), and `app.py` also works as the entry point of a
Hugging Face Space.

---

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
```

```bash
pip install -r requirements.txt
```

Train the model. This generates 8,000 labelled reviews, trains, evaluates and writes `reports/REPORT.md`. It takes a few minutes on a laptop CPU; add `--no-ablation` to skip the slowest part.

```bash
python -m review_nlp train
```

Analyse one review:

```bash
python -m review_nlp predict "Box arrived crushed and I'm still waiting for my refund." --stars 4
```

Print the full JSON result instead:

```bash
python -m review_nlp predict "The app keeps logging me out at checkout." --json
```

Analyse a CSV or JSONL file. The `--text-column` and `--stars-column` flags are optional:

```bash
python -m review_nlp batch --input my_reviews.csv --text-column review --stars-column stars --output predictions.csv
```

Score a trained model on any labelled file:

```bash
python -m review_nlp evaluate --data data/gold_holdout.jsonl
```

From Python:

```python
from review_nlp import ReviewAnalyzer

model = ReviewAnalyzer.load("models/review_analyzer.joblib")
result = model.analyze("Great blender, but it took three weeks to arrive.", stars_given=5)
result["rating"]["predicted"], result["primary_department"], [i["label"] for i in result["issues"]]
# (3, 'Delivery', ['Late delivery'])
```

`pip install -e .` also installs a `review-nlp` command that works like `python -m review_nlp`.

---

## How it works

```text
                     ┌──────────────── word TF-IDF (1-2 grams, negation-marked) ─┐
raw review ─ clean ─►├──────────────── char TF-IDF (2-5 grams, typo-robust) ─────┼─► X_text ─► department head  (multi-label)
                     │                                                           │        └─► issue head       (multi-label) ─┐
                     └─ lexicon sentiment features (16 dense) ───────────────────┴─► X_full ─► rating head      (1-5)          │
                                                                                          └─► feedback head    (pos/neg/mixed) │
clauses ─► aspect model (department per clause) + clause sentiment ─► aspect breakdown, primary department, evidence           │
negation-aware regex rules (19 issues) ───────────────────────────────────────────────────────────────► hybrid issue list ◄────┘
```

| Stage | Module | What it does |
|---|---|---|
| Preprocessing | `preprocessing.py` | Unicode/whitespace normalisation, URLs/numbers → placeholders, contraction expansion (`didn't` → `did not`), **negation marking** (`not late` → `not not_late`), stop-word removal that keeps negations and contrast words, and a **clause splitter** that cuts on `but / however / although` and on `and` + new subject. |
| Sentiment | `sentiment.py` | A self-contained VADER-style analyser: valence lexicon tuned to customer service ("took forever", "on hold", "hidden fees", "stopped working"), boosters/dampeners ("extremely", "a bit"), negation flipping, the *but*-rule and exclamation emphasis. It scores whole reviews and individual clauses. |
| Features | `features.py` | Word and character TF-IDF plus 16 sentiment features: overall compound, positive and negative clause counts, min/max/spread of clause sentiment, contrast markers and so on. The clause counts make *mixed* reviews separable: their overall score is near zero, like a neutral review, but they contain both strongly positive and strongly negative clauses. |
| Rating | `models.py` | Multinomial logistic regression over TF-IDF + sentiment. It returns the argmax rating, the full distribution and an expected rating. If `stars_given` is supplied and the two differ by ≥ 2 stars, the review is flagged as a **discrepancy**. |
| Feedback type | `models.py` | Logistic regression, followed by two **consistency rules**: a review that raises an issue is not purely positive, and a "negative" review that clearly praises an untroubled department is mixed. |
| Departments | `models.py` | One-vs-rest logistic regression (multi-label). The result is united with the departments of detected issues and with confident clause-level aspects. |
| Issues | `rules.py`, `models.py` | **Hybrid** extraction. About 180 hand-written, negation-aware regular expressions with veto patterns: "the reset *link* doesn't work" is not a defective product, and "the return *label* never arrived" is not a lost parcel. Their high precision is combined with a one-vs-rest classifier that catches paraphrases the rules miss. Every issue gets an evidence clause. |
| Aspects & primary department | `models.py` | A clause classifier assigns each clause to a department (or `General`) and the lexicon scores its sentiment. The primary department is the one with the highest *concern*: issue confidence plus negativity. **Customer Service is demoted when another department also has a complaint**, because people usually contact support *because of* a problem elsewhere. Near-ties go to the department mentioned first. |

All heads share one TF-IDF representation, so training is a single pass over the data.

### Taxonomy

| Department | Issues |
|---|---|
| Product | poor quality · defective product · not as described |
| Delivery | late delivery · damaged package · lost package · wrong/missing item |
| Customer Service | slow response · rude staff · unresolved issue |
| Billing & Payments | overcharged · hidden fees · payment failure |
| Returns & Refunds | refund delay · difficult return process · refund denied |
| Website & App | app/website crash · checkout problem · login problem |

To change the taxonomy, edit `review_nlp/taxonomy.py`, then the matching rules and generator templates.

---

## Data

Public review datasets (Amazon, Yelp, ...) have a star rating but **no department or issue labels**, so
there is nothing to train or score objectives 2-4 against. This project therefore uses three data sources.

1. **Synthetic training data** (`review_nlp/data/generator.py`). Reviews are composed from about 250
   clause templates. Each clause is about one department and carries a known polarity, strength and
   issue, so every review gets ground truth for all four tasks plus clause-level annotations for the
   aspect model. To stop the models from memorising strings, the generator adds:
   - typos and lower-casing;
   - filler sentences, and openers and closers that are only sometimes present;
   - shuffled complaint order;
   - negated phrases ("delivery was not late at all", "no hidden fees");
   - soft complaints ("my only gripe is ...");
   - product-aware templates (no "the dress overheats");
   - ±1 rating noise;
   - a separate `stars_given` that disagrees with the text 10% of the time.
2. **`data/gold_dev.jsonl`**: 64 hand-written, hand-labelled reviews in wording that is not in the
   templates. I used them for error analysis while developing the rules and lexicon, so their scores
   are optimistic.
3. **`data/gold_holdout.jsonl`**: 50 more hand-written reviews, written *after* development and scored
   once. No model or rule was tuned on them. **These are the numbers to quote.**

### Using your own data

`python -m review_nlp train --data my_labelled.csv` trains on any CSV or JSONL with a `text` column and
whichever of these labels you have:

| column | example |
|---|---|
| `rating` | `2` |
| `stars_given` | `5` (optional, used for discrepancy flags) |
| `feedback_type` | `mixed` |
| `departments` | `Delivery\|Customer Service` (pipe-separated, or a JSON list) |
| `primary_department` | `Delivery` |
| `issues` | `late_delivery\|slow_response` |

Heads without labels degrade gracefully. If you only have text and star ratings, put the stars in the
`rating` column and the rating head trains on them. Departments then fall back to the keyword lexicon plus issue departments, and issues come from the
rule engine. The aspect model falls back to keywords when the data has no clause annotations.

---

## Results

Full report: [`reports/REPORT.md`](reports/REPORT.md) (confusion matrices and per-class F1 plots in
[`reports/figures/`](reports/figures/)). Reproduce with `python -m review_nlp train` (seed 42).

| set | n | rating acc | rating ±1 | rating MAE | QWK | feedback macro-F1 | dept micro-F1 | primary dept acc | issue micro-F1 |
|---|---|---|---|---|---|---|---|---|---|
| synthetic test | 1600 | 0.846 | 0.989 | 0.168 | 0.952 | 0.988 | 0.997 | 0.858 | 0.972 |
| gold dev (used for error analysis) | 64 | 0.625 | 0.984 | 0.391 | 0.902 | 0.922 | 0.918 | 0.891 | 0.955 |
| **gold holdout (untouched)** | 50 | **0.560** | **0.960** | **0.520** | **0.803** | **0.875** | **0.832** | **0.780** | **0.642** |

What the numbers say:

- **Rating.** An exact star is hard: even humans disagree about whether a complaint is a 1 or a 2. On
  the holdout, 96% of predictions are within one star.
- **Text vs. stars.** Mapping stars to feedback type (1-2 negative, 3 mixed, 4-5 positive) cannot
  express "great product, terrible delivery". The text model beats that mapping on every set, including
  the holdout, where the holdout's stars are exactly correct.
- **Synthetic vs. hand-written.** The gap between them is the cost of training on templates. The
  ablation in the report makes this visible. On the synthetic test set, TF-IDF n-grams win (rating
  accuracy 0.84 vs 0.64 for sentiment features alone). On the holdout set the **16 lexicon sentiment
  features alone generalise best** for rating (0.70 vs 0.54), because n-grams learn template wording.
  With real labelled reviews this gap should close. Until then, the sentiment features are what keep
  the model honest.
- **Issue extraction.** The rules are precise but brittle: 0.95 F1 on the dev set they were written
  against, 0.41 on the holdout. The statistical model generalises better (0.61). The **hybrid** is the
  best on both hand-written sets (0.64 on holdout), so it is the default. On the synthetic test set the
  model alone is slightly better (0.985 vs 0.972).
- **Consistency rules.** These are the feedback-type constraints described above. They help on the dev
  set (+0.04 F1) and cost one review on the holdout set. I report this rather than re-tune on holdout.

Typical failure modes on the holdout set:

- Complaints with no negative words: "got three different answers from three different agents"
  is predicted 4 stars.
- Positive stories that contain complaint vocabulary: "the courier ... even **waited** while I checked
  it. Top service." is predicted 1 star.
- Issue paraphrases outside the rule set and templates.

---

## Project structure

```text
review_nlp/
  taxonomy.py        departments, issues, department keywords
  preprocessing.py   normalisation, contractions, negation marking, clause splitting
  sentiment.py       VADER-style lexicon sentiment analyser (domain lexicon)
  features.py        TF-IDF pipelines + dense sentiment features
  rules.py           negation-aware issue rules + keyword department detection
  models.py          ReviewAnalyzer: shared features, task heads, aspects, primary department
  evaluation.py      metrics (accuracy, macro-F1, MAE, QWK, multi-label P/R/F1) and plots
  experiments.py     evaluation runner, star baselines, rules-vs-model, ablation
  train.py           end-to-end training + Markdown report
  cli.py             `python -m review_nlp {generate,train,evaluate,predict,batch,demo}`
  demo.py            Gradio web demo (type a review, see the analysis)
  data/generator.py  synthetic labelled review generator
  data/io.py         CSV/JSONL loading with list-valued label columns
data/
  gold_dev.jsonl       64 hand-labelled reviews (development)
  gold_holdout.jsonl   50 hand-labelled reviews (final, untouched)
reports/             REPORT.md, metrics.json, per-set predictions, figures
docs/demo.png        screenshot of the web demo
app.py               web demo launcher (`python app.py`, Hugging Face Spaces entry point)
tests/               pytest suite (unit, model, CLI, demo and doctests)
```

## Tests

```bash
pip install pytest && python -m pytest
```

The suite covers every issue rule plus negated and out-of-scope cases, the sentiment rules, the
generator's label consistency, the spec example end to end, save/load, batch vs. single prediction, the
CLI, the demo's view logic, and the module doctests.

## Limitations and next steps

- **Real labelled data** is the biggest lever. Label a few hundred real reviews with departments and
  issues (the generator's taxonomy and the rule engine make good pre-annotations). Then retrain with
  `--data`.
- **Transformers.** Fine-tune a pretrained encoder such as DistilBERT or DeBERTa with PyTorch and Hugging
  Face as a multi-task model: a rating head, a feedback head and two multi-label sigmoid heads. Do it
  first on the synthetic data, then on real data, and compare against these baselines using the same
  `evaluate` command. Contextual embeddings should fix most failures that the bag-of-words models and the
  lexicon miss, such as negated complaints, sarcasm and complaints without sentiment words.
- **Aspect-based sentiment.** Replace the clause splitter and clause classifier with a span-extraction
  ABSA model, so that one clause can carry several aspects.
- **Ordinal regression.** Treat rating as ordinal rather than nominal, for example with cumulative-link
  models or CORAL. This penalises 1-vs-5 errors more than 4-vs-5.
- **Calibration and thresholds.** Calibrate the multi-label heads and tune per-class thresholds on real
  validation data.
- **Multilingual support.** Every component is currently English-only.

## License

MIT, see [LICENSE](LICENSE).
