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

It is trained on **Amazon customer reviews** (Amazon Reviews 2023) and uses text preprocessing, TF-IDF
features, lexicon-based (aspect-level) sentiment analysis and supervised classification (scikit-learn),
plus a negation-aware rule engine. A small web app stores every analysed review in **MySQL**.

```text
$ python -m review_nlp predict "The product is excellent, but delivery was late and customer service took a long time to respond." --stars 5

Text-derived rating : ★☆☆☆☆ 1/5 (expected 2.649) | customer gave 5/5  <-- DISCREPANCY
Feedback type       : mixed
Overall sentiment   : -0.65
Primary department  : Delivery
Departments         :
    Delivery             p=1.00  sentiment -0.36  issues: late_delivery
    Customer Service     p=1.00  sentiment -0.42  issues: slow_response
    Product              p=0.48  sentiment +0.64
Issues              :
    - Late delivery [Delivery] conf=0.55 (rules)
        evidence: "delivery was late"
    - Slow response [Customer Service] conf=0.50 (rules)
        evidence: "customer service took a long time to respond"
Aspects (clause-level):
    + Product              +0.64  The product is excellent
    - Delivery             -0.36  delivery was late
    - Customer Service     -0.42  customer service took a long time to respond
```

The five stars hide two complaints. The text shows that Delivery should act first, with Customer
Service close behind, and the Product team gets praise. The rating model is torn between 1 star (35%)
and 3 stars (28%), which is why the expected rating (2.6) is shown next to the most likely one.

## Web app: type a review, store the analysis in MySQL

A small web app does the four predictions for a review you type and **saves every analysis in a MySQL
database**: the frontend is a plain HTML/JS page (`frontend/`), the backend a FastAPI service
(`backend/`) that loads the trained model and writes to MySQL with SQLAlchemy.

The page is deliberately minimal. At first it shows only a cursor button in the middle of the screen;
click it and it opens into a review box with an **Analyze** button on its right. Press Analyze (or
Enter) and the four predictions appear in a table, and the analysis is saved in MySQL. The API still
takes the stars the customer gave (`stars` in `POST /api/reviews`) and lists what is stored
(`GET /api/reviews`, `GET /api/stats`).

<p>
  <img src="docs/web_app_start.png" width="38%" alt="The web app at first: a single teal cursor button in the middle of an empty page">
  <img src="docs/web_app.png" width="52%" alt="The web app after a review: the review box with the Analyze button, and a result table with rating 1/5, departments Delivery, Customer Service and Product, feedback Mixed, issues Late delivery and Slow response, saved to MySQL">
</p>

### 1. Install

```bash
python -m venv .venv && source .venv/bin/activate
```

```bash
pip install -r requirements.txt
```

### 2. Train the model on the Amazon reviews

This downloads the Amazon review sample on first use (about 440,000 reviews are streamed from the
public Amazon Reviews 2023 files; 40,000 are kept), derives the training labels, tunes and trains the
model and writes [`reports/TRAINING_REPORT.md`](reports/TRAINING_REPORT.md). It takes roughly half an
hour on a 4-core laptop; `--no-compare` skips the slowest optional experiment.

```bash
python -m review_nlp train
```

### 3. Point the backend at your MySQL database

**a. Create a MySQL user for the app (once).** Skip this if you already have a MySQL user and password
you want to use. On Ubuntu, install the server if needed (`sudo apt install mysql-server`) and open the
MySQL shell as the administrator:

```bash
sudo mysql
```

If that answers `ERROR 1045 (28000): Access denied for user 'root'@'localhost' (using password: NO)`,
your MySQL root account has a password. On Ubuntu and Debian, log in with the system's maintenance
account instead, which needs no MySQL password:

```bash
sudo mysql --defaults-file=/etc/mysql/debian.cnf
```

At the `mysql>` prompt, run these lines, replacing `YOUR_PASSWORD` with a password of your own. Many
Ubuntu installs check passwords: use at least 8 characters with a capital letter, a lower-case letter,
a digit and a symbol, and no spaces or quotes.

```sql
CREATE DATABASE IF NOT EXISTS review_nlp CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci;
CREATE USER 'review_app'@'localhost' IDENTIFIED BY 'YOUR_PASSWORD';
GRANT ALL PRIVILEGES ON review_nlp.* TO 'review_app'@'localhost';
EXIT;
```

`ERROR 1819 (HY000): Your password does not satisfy the current policy requirements` means the password
is too simple, and the `ERROR 1410` that then follows on the `GRANT` line only means the user was not
created: run the `CREATE USER` and `GRANT` lines again with a stronger password.

**b. Write that user and password in a credentials file.** Copy the template, then open the copy in a
text editor:

```bash
cp db_credentials.example.env db_credentials.env
```

```bash
nano db_credentials.env
```

Replace the example user and password with your own (the password you chose in step a), save, and
close the editor (in nano: Ctrl+O, Enter, Ctrl+X). These lines belong in the file; typing them in the terminal does not change it.

```text
MYSQL_HOST=localhost
MYSQL_PORT=3306
MYSQL_USER=review_app
MYSQL_PASSWORD=YOUR_PASSWORD
MYSQL_DATABASE=review_nlp
```

The backend refuses to start while the file still has the template's `your_mysql_user` or
`your_mysql_password`. `db_credentials.env` and every other `*.env` file are git-ignored, so the
password is never committed.
The file can also be JSON (`{"host": ..., "user": ...}`, optionally nested under a key such as
`"mysql"`) or INI (`[mysql]` section, the format of `~/.my.cnf`), and common key spellings are accepted
(`DB_HOST`, `host`, `DB_USER`, `username`, `DB_PASSWORD`, `DB_NAME`, ...). A single SQLAlchemy URL in
`DATABASE_URL` works too.

### 4. Start the backend

```bash
python -m backend --db-config db_credentials.env
```

Then open http://127.0.0.1:8000. Without `--db-config` the backend reads the file named in the
`REVIEW_DB_CONFIG` environment variable, then `db_credentials.env`. It creates the database (if the user
may) and the tables on start-up; `--no-create-database` turns that off. `--model`, `--host` and
`--port` work as usual. The tables are described in [`sql/schema.sql`](sql/schema.sql):

| Table | One row per | Main columns |
|---|---|---|
| `review_analyses` | analysed review | review text, stars given, predicted and expected rating, star/text discrepancy, feedback type, sentiment, primary department, departments, issues, model version, full analysis (JSON), time |
| `review_departments` | department of a review | department, probability, sentiment, primary flag |
| `review_issues` | issue of a review | issue, department, confidence, how it was found, evidence |

API (interactive docs at `/docs`):

| Method and path | What it does |
|---|---|
| `POST /api/reviews` with `{"text": "...", "stars": 5}` | analyses the review, stores it, returns the analysis and its id (`stars` is optional) |
| `GET /api/reviews?limit=20&offset=0` | the latest stored reviews |
| `GET /api/reviews/{id}` | one stored review with its full analysis |
| `GET /api/stats` | number of reviews, average predicted rating, counts by feedback type and primary department, top issues |
| `GET /api/health` | model and database status |

## Gradio demo (no database)

The earlier interactive demo still works and updates as you type:

```bash
python -m review_nlp demo
```

Then open http://127.0.0.1:7860 (`python app.py` does the same; `--share` prints a temporary public link).

---

## Command line and Python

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

From Python:

```python
from review_nlp import ReviewAnalyzer

model = ReviewAnalyzer.load("models/review_analyzer.joblib")
result = model.analyze("Great blender, but it took three weeks to arrive.", stars_given=5)
result["rating"]["predicted"], result["primary_department"], [i["label"] for i in result["issues"]]
```

`pip install -e ".[backend,demo]"` also installs a `review-nlp` command that works like `python -m review_nlp`.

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
| Issues | `rules.py`, `models.py` | **Hybrid** extraction. 208 hand-written, negation-aware regular expressions with veto patterns: "the reset *link* doesn't work" is not a defective product, and "the return *label* never arrived" is not a lost parcel. Their high precision is combined with a one-vs-rest classifier that catches paraphrases the rules miss. Every issue gets an evidence clause. |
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

**Training data: Amazon customer reviews**, the dataset chosen in the progress report. The original AWS
release (*Amazon Customer Reviews Dataset*) is no longer distributed, so the project uses its successor,
[Amazon Reviews 2023](https://amazon-reviews-2023.github.io/) from the McAuley Lab (UC San Diego), with
the same content: review text plus the customer's 1–5 stars. `python -m review_nlp download-amazon`
(run automatically by `train`) streams the first 60,000 reviews of 8 categories (Appliances, Cell
Phones & Accessories, Clothing/Shoes/Jewelry, Electronics, Gift Cards, Home & Kitchen, Software,
Subscription Boxes), cleans them (markup removed; empty, invalid and duplicate reviews dropped, as
planned in the progress report) and keeps 5,000 per category. The reviews are not committed; only their
ids are (`data/gold_amazon.jsonl`).

Amazon reviews have stars but **no department, issue or feedback-type labels**, so:

- **Rating** is learned from the customer's stars: the model reads only the text, and the stars are the
  target.
- **Departments, issues, feedback type and primary department** are derived from the review by labelling
  functions (`review_nlp/data/weak_labels.py`): the issue rules, service vocabulary per department, and
  the stars checked against clause-level sentiment for the feedback type. The models then learn from these
  derived labels.
- **`data/gold_amazon.jsonl`**: 160 Amazon reviews held out before training and **labelled by hand for
  all four tasks** (60 random, 60 that mention a service department, 40 complaints), to measure how far
  the derived labels and the models can be trusted. The labels were written by the AI assistant that
  built the system, with one annotator only; a second human annotator would make them stronger.
- **`data/gold_dev.jsonl`, `data/gold_holdout.jsonl`**: 114 short hand-written service reviews from the
  first prototype, still reported as a transfer test.
- **Synthetic reviews** (`review_nlp/data/generator.py`): the first prototype was trained on generated
  reviews. They remain in the training report as a comparison (`python -m review_nlp train-synthetic`
  retrains that prototype).

### Using your own labelled data

`python -m review_nlp train-synthetic --data my_labelled.csv` trains on any CSV or JSONL with a `text`
column and whichever of these labels you have:

| column | example |
|---|---|
| `rating` | `2` |
| `stars_given` | `5` (optional, used for discrepancy flags) |
| `feedback_type` | `mixed` |
| `departments` | `Delivery\|Customer Service` (pipe-separated, or a JSON list) |
| `primary_department` | `Delivery` |
| `issues` | `late_delivery\|slow_response` |

---

## Results

Final project report (PDF, 11 pages): [`docs/Final_Project_Report.pdf`](docs/Final_Project_Report.pdf).
Presentation (PowerPoint, 7 slides, with speaker notes): [`docs/Project_Presentation.pptx`](docs/Project_Presentation.pptx).
Training report: [`reports/TRAINING_REPORT.md`](reports/TRAINING_REPORT.md), with confusion matrices,
cross-validation curves and per-class plots in [`reports/figures/`](reports/figures/) and every number in
`reports/metrics.json`. Reproduce with `python -m review_nlp train` (seed 42).

**Amazon test split** (7,952 reviews; the rating is predicted from the text and compared with the
customer's stars): accuracy 0.650, macro-F1 0.446, mean absolute error 0.53 stars, within one star 0.887,
quadratic weighted kappa 0.707.

**Hand-labelled sets** (all four tasks; the Amazon gold set is not used to train the models or choose hyperparameters):

| set | n | rating acc | rating macro-F1 | rating MAE | within ±1 | feedback macro-F1 | dept micro-F1 | primary dept acc | issue micro-F1 |
|---|---|---|---|---|---|---|---|---|---|
| **Amazon reviews, labelled by hand** | **160** | **0.594** | **0.436** | **0.588** | **0.869** | **0.720** | **0.854** | **0.669** | **0.532** |
| hand-written service reviews (prototype holdout) | 50 | 0.560 | 0.505 | 0.620 | 0.900 | 0.775 | 0.667 | 0.520 | 0.407 |

What the numbers say:

- **Rating.** The model is within one star of the customer 87–89% of the time. The largest group of
  misses is 5-star reviews whose text reads as 4 stars (28% of misses), then 4 read as 5 (12%). Where the
  text and the stars are 2+ stars apart (11% of the test set), the review is flagged; in 7.5% the text
  reads worse than the stars.
- **Text features matter.** On validation, word + character TF-IDF with sentiment features beats word
  TF-IDF alone (rating macro-F1 0.453 vs 0.391; feedback 0.737 vs 0.689) and the majority baseline
  (0.158 / 0.279).
- **Feedback type is the weakest point.** The labelling functions used for training read the stars, and
  a rule that uses *only* the stars (1–2 negative, 3 mixed, 4–5 positive) scores 0.771 macro-F1 on the
  gold set, above the text model's 0.720. The model over-predicts *mixed* (recall 77%, precision 46%):
  a 5-star review with sizing advice reads as mixed to it.
- **Departments** reach 0.854 micro-F1. Picking the single *primary* department is harder (0.669),
  below the labelling functions' 0.713.
- **Issues** are precise but miss many mentions (precision 0.81, recall 0.40). The hand-written rules
  do most of the work; the learned issue classifier adds little (recall 0.16 on its own).
- **Training data.** The first prototype, trained on synthetic reviews only, has twice the rating error
  on Amazon (MAE 1.05 vs 0.53) and much lower feedback macro-F1 (0.53 vs 0.72). It still does better on
  the short hand-written holdout (primary department 0.78 vs 0.52), whose style it was built to match.

---

## Project structure

```text
review_nlp/
  taxonomy.py         departments, issues, department keywords
  preprocessing.py    cleaning, contractions, negation marking, stemming, clause splitting
  sentiment.py        VADER-style lexicon sentiment analyser (domain lexicon)
  features.py         TF-IDF pipelines + dense sentiment features
  rules.py            negation-aware issue rules + keyword department detection
  models.py           ReviewAnalyzer: shared features, task heads, aspects, primary department
  evaluation.py       metrics (accuracy, macro-F1, MAE, QWK, multi-label P/R/F1) and plots
  experiments.py      evaluation runner, star baselines, rules-vs-model comparisons
  train_amazon.py     Amazon pipeline: labels, baselines, CV tuning, training, evaluation, report
  report.py           writes reports/TRAINING_REPORT.md from the metrics
  train.py            first prototype: training on synthetic reviews
  cli.py              `python -m review_nlp {download-amazon,train,train-synthetic,evaluate,predict,batch,demo,generate}`
  demo.py             Gradio demo
  data/amazon.py      Amazon Reviews 2023 download, cleaning, loading, gold-set join
  data/weak_labels.py labelling functions for departments, issues, feedback type
  data/generator.py   synthetic labelled review generator
backend/
  config.py           reads the MySQL credentials file (.env / JSON / INI)
  db.py               SQLAlchemy tables and the ReviewStore
  app.py              FastAPI app: analyse + store, list, stats, health; serves the frontend
frontend/             index.html, style.css, app.js (no build step)
sql/schema.sql        MySQL schema, for reference (the backend creates it)
data/
  gold_amazon.jsonl   160 hand-labelled Amazon reviews (ids and labels only)
  gold_dev.jsonl, gold_holdout.jsonl   hand-written service reviews from the prototype
reports/              TRAINING_REPORT.md, metrics.json, predictions, figures
docs/                 web app screenshots, Final_Project_Report.pdf and its builder (final_report/), Project_Presentation.pptx
tests/                pytest suite
```

## Tests

```bash
python -m pytest
```

The suite covers every issue rule plus negated and out-of-scope cases, the sentiment rules, Amazon
cleaning and loading, the labelling functions, the committed gold labels, the generator's label
consistency, the spec example end to end, save/load, batch vs. single prediction, the CLI, the demo's
view logic, the credentials-file parser, the database store and the API (on an in-memory SQLite
database, so no MySQL server is needed), and the module doctests.

## Limitations and next steps

- **Derived labels.** Department, issue and feedback labels for training come from labelling functions,
  so the models inherit their blind spots (they miss many issues). Hand-labelling a few hundred more
  Amazon reviews and training on them directly is the biggest lever.
- **Few service reviews.** Amazon product reviews rarely talk about customer service, returns or the
  website, so those departments have little real training data.
- **Transformers.** Fine-tune a pretrained encoder such as DistilBERT or DeBERTa with PyTorch and Hugging
  Face as a multi-task model (rating head, feedback head, two multi-label sigmoid heads) and compare it
  with these baselines on the same hand-labelled set. Contextual embeddings should help with negated
  complaints, sarcasm and complaints without sentiment words.
- **Ordinal regression.** Treat rating as ordinal rather than nominal (cumulative-link models or CORAL),
  so 1-vs-5 errors cost more than 4-vs-5.
- **Aspect-based sentiment.** Replace the clause splitter and clause classifier with a span-extraction
  ABSA model, so that one clause can carry several aspects.
- **Multilingual support.** Every component is currently English-only.

## License

MIT, see [LICENSE](LICENSE).
