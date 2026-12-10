import json

from review_nlp.data.generator import ReviewGenerator, generate_dataset
from review_nlp.data.io import load_reviews, save_reviews
from review_nlp.taxonomy import CUSTOMER_SERVICE, DEPARTMENTS, FEEDBACK_TYPES, GENERAL, issue_department


def test_generation_is_deterministic():
    a = generate_dataset(50, seed=7)
    b = generate_dataset(50, seed=7)
    assert a.equals(b)
    assert not a.equals(generate_dataset(50, seed=8))


def test_labels_are_internally_consistent():
    df = generate_dataset(800, seed=3)
    for _, row in df.iterrows():
        departments = row.departments.split("|")
        issues = [i for i in row.issues.split("|") if i]
        segments = json.loads(row.segments)
        assert 1 <= row.rating <= 5 and 1 <= row.stars_given <= 5
        assert row.feedback_type in FEEDBACK_TYPES
        assert set(departments) <= set(DEPARTMENTS)
        assert row.primary_department in departments
        assert all(issue_department(i) in departments for i in issues)
        polarities = {s["polarity"] for s in segments if s["department"] != GENERAL}
        if row.feedback_type == "positive":
            assert polarities == {"positive"} and not issues
        elif row.feedback_type == "negative":
            assert polarities == {"negative"} and issues
        else:
            assert polarities == {"positive", "negative"}


def test_customer_service_is_demoted_as_primary_when_another_department_complains():
    df = generate_dataset(1500, seed=11)
    for _, row in df.iterrows():
        issues = [i for i in row.issues.split("|") if i]
        other = {issue_department(i) for i in issues} - {CUSTOMER_SERVICE}
        if other:
            assert row.primary_department != CUSTOMER_SERVICE


def test_star_mismatches_exist_but_are_rare():
    df = generate_dataset(2000, seed=5)
    mismatch = ((df.rating - df.stars_given).abs() >= 2).mean()
    assert 0.03 < mismatch < 0.2


def test_templates_respect_product_category():
    gen = ReviewGenerator(seed=0)
    for _ in range(300):
        text = gen._choose(["elec::the {product} overheats", "the {product} is bad"], "dress")
        assert "overheats" not in text


def test_round_trip_csv(tmp_path):
    df = generate_dataset(20, seed=1)
    path = tmp_path / "reviews.csv"
    save_reviews(df, path)
    loaded = load_reviews(path)
    assert isinstance(loaded.loc[0, "departments"], list)
    assert loaded["text"].tolist() == df["text"].tolist()
