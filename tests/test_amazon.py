"""Amazon loading/cleaning and the rules that derive training labels from review text.

All reviews here are invented; the real Amazon text is downloaded, never committed.
"""

import gzip
import json

import pandas as pd
import pytest

from review_nlp.data.amazon import clean_reviews, load_amazon_reviews, load_gold_amazon, review_hash
from review_nlp.data.weak_labels import (
    add_derived_labels,
    derive_clause_department,
    derive_clause_labels,
    derive_labels,
)


def _raw(rows):
    return pd.DataFrame(rows, columns=["review_id", "text", "rating"])


def test_clean_reviews_drops_empty_duplicate_and_invalid():
    df = _raw(
        [
            ("a", "Works great<br />Love it", 5),
            ("b", "   ", 4),  # empty
            ("c", "WORKS GREAT\nlove it", 5),  # same text as "a" once markup is gone, case ignored
            ("d", "Broke after a week", 9),  # invalid rating
            ("e", "Arrived late", "2"),  # rating as text is fine
        ]
    )
    clean, stats = clean_reviews(df)
    assert stats == {"raw": 5, "empty": 1, "invalid_rating": 1, "duplicates": 1, "clean": 2}
    assert list(clean["review_id"]) == ["a", "e"]
    assert clean.loc[0, "text"] == "Works great\nLove it"
    assert clean["rating"].tolist() == [5, 2]


def test_review_hash_is_stable_and_short():
    assert review_hash("Electronics", "u1", "B0", 1) == review_hash("Electronics", "u1", "B0", 1)
    assert review_hash("Electronics", "u1", "B0", 1) != review_hash("Electronics", "u2", "B0", 1)
    assert len(review_hash("x")) == 16


def test_load_amazon_reviews_from_2023_jsonl(tmp_path):
    path = tmp_path / "Gift_Cards.jsonl.gz"
    records = [
        {"rating": 5.0, "title": "Nice", "text": "Easy gift", "user_id": "u1", "asin": "A", "timestamp": 1},
        {"rating": 1.0, "title": "Bad", "text": "Card had no balance", "user_id": "u2", "asin": "A", "timestamp": 2},
    ]
    with gzip.open(path, "wt") as fh:
        fh.write("\n".join(json.dumps(r) for r in records))
    df = load_amazon_reviews(path)
    assert df["category"].unique().tolist() == ["gift_cards"]
    assert df["rating"].tolist() == [5, 1]
    assert df["review_id"].str.len().eq(16).all()


def test_load_amazon_reviews_requires_text_and_rating(tmp_path):
    path = tmp_path / "x.csv"
    pd.DataFrame({"body": ["hi"]}).to_csv(path, index=False)
    with pytest.raises(ValueError, match="text"):
        load_amazon_reviews(path)


def test_load_gold_amazon_joins_text_by_id(tmp_path):
    gold = tmp_path / "gold.jsonl"
    gold.write_text(json.dumps({"review_id": "r1", "rating": 2, "feedback_type": "negative"}) + "\n")
    sample = _raw([("r1", "The box was crushed", 2), ("r2", "Fine", 4)])
    out = load_gold_amazon(gold, sample)
    assert out.loc[0, "text"] == "The box was crushed"
    assert list(out.columns[:2]) == ["review_id", "text"]

    with pytest.raises(ValueError, match="not in the Amazon sample"):
        load_gold_amazon(gold, sample[sample["review_id"] != "r1"])


def test_committed_gold_labels_are_valid():
    from review_nlp.taxonomy import DEPARTMENTS, ISSUE_KEYS

    gold = pd.read_json("data/gold_amazon.jsonl", lines=True, dtype={"review_id": str})
    assert len(gold) == 160 and gold["review_id"].is_unique
    assert "text" not in gold.columns  # only ids and labels are committed
    assert set(gold["feedback_type"]) == {"positive", "negative", "mixed"}
    assert gold["rating"].between(1, 5).all()
    assert set(gold["primary_department"]) <= set(DEPARTMENTS)
    for depts, primary, issues in zip(gold["departments"], gold["primary_department"], gold["issues"]):
        assert set(depts) <= set(DEPARTMENTS) and primary in depts
        assert set(issues) <= set(ISSUE_KEYS)


@pytest.mark.parametrize(
    "text, stars, feedback, primary, issue",
    [
        ("Love it, works perfectly and looks great.", 5, "positive", "Product", None),
        ("Stopped working after two days. Total junk.", 1, "negative", "Product", "defective_product"),
        ("Great headphones but the package arrived a week late.", 4, "mixed", "Delivery", "late_delivery"),
        ("The app keeps crashing every time I open it.", 2, "negative", "Website & App", "app_crash"),
    ],
)
def test_derive_labels(text, stars, feedback, primary, issue):
    labels = derive_labels(text, stars)
    assert labels["feedback_type"] == feedback
    assert labels["primary_department"] == primary
    assert labels["primary_department"] in labels["departments"]
    if issue:
        assert issue in labels["issues"]
    else:
        assert labels["issues"] == []


def test_three_stars_is_mixed():
    assert derive_labels("It is okay.", 3)["feedback_type"] == "mixed"


def test_derive_clause_department():
    assert derive_clause_department("the package arrived a week late") == "Delivery"
    assert derive_clause_department("the fabric is soft") == "Product"
    assert derive_clause_department("I was charged twice") == "Billing & Payments"
    assert derive_clause_department("thank you so much") == "General"


def test_derive_clause_labels_caps_each_class():
    texts = ["The fabric is soft. The package arrived late."] * 5
    clauses, labels = derive_clause_labels(texts, max_per_class=2)
    assert len(clauses) == len(labels)
    assert max(labels.count(d) for d in set(labels)) <= 2
    assert {"Product", "Delivery"} <= set(labels)


def test_add_derived_labels_keeps_rows_and_marks_source():
    df = _raw([("a", "Works great", 5), ("b", "Arrived broken", 1)])
    out = add_derived_labels(df)
    assert len(out) == 2 and (out["label_source"] == "derived").all()
    assert {"feedback_type", "departments", "primary_department", "issues"} <= set(out.columns)
    assert "rating" in out and out["rating"].tolist() == [5, 1]
