"""Amazon customer reviews: download a reproducible sample, load and clean it.

Two public releases of Amazon review data are supported:

* **Amazon Reviews 2023** (McAuley Lab, UC San Diego): one JSON object per
  line with ``rating``, ``title``, ``text``, ``asin``, ``user_id``,
  ``timestamp``... This is the release :func:`download_sample` fetches.
* **Amazon Customer Reviews Dataset** (the original AWS release, tab-separated
  ``amazon_reviews_us_*.tsv``): ``star_rating``, ``review_headline``,
  ``review_body``... AWS stopped distributing it in 2023, but local copies
  load with :func:`load_amazon_reviews` all the same.

Both are reduced to the columns the rest of the package uses: ``text`` and
``rating`` (the customer's 1-5 stars), plus ``review_id``, ``category`` and
``title``. Cleaning follows the preprocessing plan of the project: strip HTML
markup, drop empty reviews and drop duplicated reviews.

Department, issue and feedback-type labels are not part of the data; see
:mod:`review_nlp.data.weak_labels` for how they are derived from the text.
"""

from __future__ import annotations

import gzip
import hashlib
import io
import json
import random
import urllib.request
from pathlib import Path
from typing import Callable, Iterable, Iterator

import pandas as pd

from ..preprocessing import clean_markup

BASE_URL = "https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/raw/review_categories/{category}.jsonl.gz"

#: Categories sampled by default: product categories where delivery, billing,
#: returns, customer-service and app/website problems all come up.
DEFAULT_CATEGORIES: tuple[str, ...] = (
    "Electronics",
    "Home_and_Kitchen",
    "Clothing_Shoes_and_Jewelry",
    "Cell_Phones_and_Accessories",
    "Appliances",
    "Software",
    "Subscription_Boxes",
    "Gift_Cards",
)

DEFAULT_SAMPLE_PATH = "data/amazon/amazon_reviews_sample.csv"

# AWS "Amazon Customer Reviews Dataset" column -> our column
_AWS_COLUMNS = {
    "review_body": "text",
    "review_headline": "title",
    "star_rating": "rating",
    "product_category": "category",
    "review_id": "review_id",
}


def review_hash(*parts) -> str:
    """Stable, anonymous review id (no raw user ids are stored)."""
    return hashlib.sha1("|".join(str(p) for p in parts).encode("utf-8")).hexdigest()[:16]


def _iter_jsonl(lines: Iterable[bytes | str]) -> Iterator[dict]:
    for line in lines:
        line = line.strip()
        if line:
            yield json.loads(line)


def stream_category(category: str, max_lines: int, url_template: str = BASE_URL, timeout: int = 60) -> Iterator[dict]:
    """Yield the first ``max_lines`` reviews of one category file, streaming (no full download)."""
    url = url_template.format(category=category)
    request = urllib.request.Request(url, headers={"User-Agent": "review-nlp/1.0 (research sample)"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        with gzip.GzipFile(fileobj=response) as gz:
            for i, record in enumerate(_iter_jsonl(gz)):
                if i >= max_lines:
                    break
                yield record


def _records_to_frame(records: Iterable[dict], category: str | None = None) -> pd.DataFrame:
    rows = []
    for r in records:
        cat = category or r.get("category") or r.get("main_category") or ""
        rows.append(
            {
                "review_id": review_hash(cat, r.get("user_id"), r.get("asin"), r.get("timestamp")),
                "category": cat,
                "title": r.get("title", ""),
                "text": r.get("text", ""),
                "rating": r.get("rating"),
                "verified_purchase": r.get("verified_purchase"),
                "helpful_vote": r.get("helpful_vote"),
                "timestamp": r.get("timestamp"),
            }
        )
    return pd.DataFrame(rows)


def clean_reviews(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Strip markup, drop empty and duplicated reviews and invalid ratings.

    Returns the cleaned frame and counts of what was removed (for the report).
    """
    stats = {"raw": len(df)}
    df = df.copy()
    df["text"] = df["text"].fillna("").astype(str).map(clean_markup)
    df["title"] = df.get("title", pd.Series([""] * len(df), index=df.index)).fillna("").astype(str).map(clean_markup)
    empty = df["text"].str.strip().str.len() == 0
    stats["empty"] = int(empty.sum())
    df = df[~empty]
    df["rating"] = pd.to_numeric(df["rating"], errors="coerce")
    bad = ~df["rating"].isin([1, 2, 3, 4, 5])
    stats["invalid_rating"] = int(bad.sum())
    df = df[~bad]
    df["rating"] = df["rating"].astype(int)
    dup = df["text"].str.lower().str.strip().duplicated(keep="first")
    stats["duplicates"] = int(dup.sum())
    df = df[~dup]
    if "review_id" in df:
        df = df.drop_duplicates("review_id")
    stats["clean"] = len(df)
    return df.reset_index(drop=True), stats


def download_sample(
    out_path: str | Path = DEFAULT_SAMPLE_PATH,
    categories: Iterable[str] = DEFAULT_CATEGORIES,
    per_category: int = 5000,
    scan_lines: int = 60000,
    seed: int = 42,
    url_template: str = BASE_URL,
    log: Callable = print,
) -> pd.DataFrame:
    """Download a reproducible sample of Amazon Reviews 2023.

    For each category the first ``scan_lines`` reviews are streamed, cleaned
    (see :func:`clean_reviews`), and ``per_category`` of them are drawn at
    random with ``seed``. The result is written to ``out_path`` (CSV) and
    returned. Re-running with the same arguments gives the same sample.
    """
    frames, all_stats = [], {}
    rng = random.Random(seed)
    for category in categories:
        log(f"  {category}: streaming up to {scan_lines:,} reviews ...")
        frame = _records_to_frame(stream_category(category, scan_lines, url_template), category)
        frame, stats = clean_reviews(frame)
        if len(frame) > per_category:
            keep = sorted(rng.sample(range(len(frame)), per_category))
            frame = frame.iloc[keep]
        stats["sampled"] = len(frame)
        all_stats[category] = stats
        frames.append(frame)
    df = pd.concat(frames, ignore_index=True)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    (out_path.with_suffix(".stats.json")).write_text(json.dumps(all_stats, indent=2))
    log(f"Wrote {len(df):,} reviews from {len(all_stats)} categories to {out_path}")
    return df


def _open_text(path: Path):
    if path.suffix == ".gz":
        return io.TextIOWrapper(gzip.open(path, "rb"), encoding="utf-8")
    return open(path, encoding="utf-8")


def load_amazon_reviews(path: str | Path, clean: bool = True) -> pd.DataFrame:
    """Load Amazon reviews from our sample CSV, a 2023 JSONL(.gz) file or an AWS TSV(.gz) file."""
    path = Path(path)
    name = path.name.lower()
    if name.endswith((".jsonl", ".jsonl.gz", ".json", ".json.gz")):
        with _open_text(path) as fh:
            category = name.split(".")[0]
            df = _records_to_frame(_iter_jsonl(fh), category)
    elif name.endswith((".tsv", ".tsv.gz")):
        df = pd.read_csv(path, sep="\t", quoting=3, on_bad_lines="skip", dtype=str)
        df = df.rename(columns=_AWS_COLUMNS)
        if "review_id" not in df:
            df["review_id"] = [review_hash(name, i) for i in range(len(df))]
    else:
        df = pd.read_csv(path, dtype={"review_id": str})
    missing = {"text", "rating"} - set(df.columns)
    if missing:
        raise ValueError(f"{path} has no {sorted(missing)} column(s); columns are {list(df.columns)}")
    if clean:
        df, _ = clean_reviews(df)
    return df


DEFAULT_GOLD_PATH = "data/gold_amazon.jsonl"


def load_gold_amazon(gold_path: str | Path = DEFAULT_GOLD_PATH, sample: str | Path | pd.DataFrame = DEFAULT_SAMPLE_PATH) -> pd.DataFrame:
    """Hand-labelled Amazon reviews, with their text joined from the downloaded sample.

    The repository stores only review ids and labels (``data/gold_amazon.jsonl``);
    the review text comes from the sample written by :func:`download_sample`.
    """
    gold = pd.read_json(gold_path, lines=True, dtype={"review_id": str})
    reviews = sample if isinstance(sample, pd.DataFrame) else load_amazon_reviews(sample)
    texts = reviews.drop_duplicates("review_id").set_index("review_id")["text"]
    missing = sorted(set(gold["review_id"]) - set(texts.index))
    if missing:
        raise ValueError(
            f"{len(missing)} gold review(s) are not in the Amazon sample (e.g. {missing[0]}); "
            "re-create it with `python -m review_nlp download-amazon`"
        )
    gold.insert(1, "text", gold["review_id"].map(texts))
    return gold
