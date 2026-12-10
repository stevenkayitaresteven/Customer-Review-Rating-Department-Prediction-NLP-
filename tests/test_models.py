import numpy as np
import pytest

from review_nlp.data.io import load_reviews
from review_nlp.experiments import evaluate_analyzer
from review_nlp.models import ReviewAnalyzer, make_logreg
from review_nlp.taxonomy import DEPARTMENTS, FEEDBACK_TYPES, ISSUE_KEYS

from .conftest import SPEC_EXAMPLE


def test_make_logreg_regularisation_is_version_proof():
    clf = make_logreg(C=4.0)
    params = clf.get_params()
    assert params.get("alpha") == pytest.approx(0.25) or params.get("C") == pytest.approx(4.0)


def test_output_schema(trained_model):
    result = trained_model.analyze(SPEC_EXAMPLE, stars_given=5)
    assert set(result) >= {"rating", "feedback_type", "sentiment", "departments", "primary_department", "issues", "aspects"}
    rating = result["rating"]
    assert rating["predicted"] in {1, 2, 3, 4, 5}
    assert sum(rating["probabilities"].values()) == pytest.approx(1.0, abs=1e-3)
    assert result["feedback_type"]["label"] in FEEDBACK_TYPES
    assert all(d["department"] in DEPARTMENTS for d in result["departments"])
    assert all(i["issue"] in ISSUE_KEYS for i in result["issues"])
    assert result["primary_department"] in {d["department"] for d in result["departments"]}


def test_spec_example(trained_model):
    """The motivating example from the project brief."""
    result = trained_model.analyze(SPEC_EXAMPLE, stars_given=5)
    departments = {d["department"] for d in result["departments"]}
    issues = {i["issue"]: i for i in result["issues"]}
    assert {"Delivery", "Customer Service"} <= departments
    assert {"late_delivery", "slow_response"} <= set(issues)
    assert issues["late_delivery"]["evidence"] == "delivery was late"
    assert result["feedback_type"]["label"] == "mixed"
    assert result["rating"]["predicted"] <= 3
    assert result["rating"]["discrepancy"] is True
    assert result["primary_department"] in {"Delivery", "Customer Service"}
    aspect_by_clause = {a["clause"]: a for a in result["aspects"]}
    assert aspect_by_clause["The product is excellent"]["department"] == "Product"
    assert aspect_by_clause["The product is excellent"]["sentiment"] > 0
    assert aspect_by_clause["delivery was late"]["sentiment"] < 0


def test_clear_positive_and_negative_reviews(trained_model):
    pos = trained_model.analyze("Absolutely love this blender, works perfectly. Delivery was super fast!")
    neg = trained_model.analyze("The package never arrived and support ignored my emails. Avoid this store!")
    assert pos["rating"]["predicted"] >= 4 and pos["feedback_type"]["label"] == "positive"
    assert not pos["issues"]
    assert neg["rating"]["predicted"] <= 2 and neg["feedback_type"]["label"] == "negative"
    assert neg["primary_department"] == "Delivery"  # support complaint is secondary to the lost parcel


def test_batch_matches_single(trained_model):
    texts = [SPEC_EXAMPLE, "The app keeps crashing at checkout."]
    batch = trained_model.analyze_batch(texts)
    single = [trained_model.analyze(t) for t in texts]
    for b, s in zip(batch, single):
        assert b["rating"] == s["rating"]
        assert b["issues"] == s["issues"]


def test_issue_modes(trained_model):
    text = "My card was declined twice and then I was charged twice."
    original = trained_model.issue_mode
    try:
        trained_model.issue_mode = "rules"
        rules = {i["issue"] for i in trained_model.analyze(text)["issues"]}
        trained_model.issue_mode = "hybrid"
        hybrid = {i["issue"] for i in trained_model.analyze(text)["issues"]}
    finally:
        trained_model.issue_mode = original
    assert {"payment_failure", "overcharged"} <= rules <= hybrid


def test_save_and_load_round_trip(trained_model, saved_model):
    loaded = ReviewAnalyzer.load(saved_model)
    a = trained_model.analyze(SPEC_EXAMPLE)
    b = loaded.analyze(SPEC_EXAMPLE)
    assert a["rating"] == b["rating"] and a["issues"] == b["issues"]


def test_flatten(trained_model):
    flat = ReviewAnalyzer.flatten(trained_model.analyze(SPEC_EXAMPLE, stars_given=5))
    assert flat["rating_discrepancy"] is True
    assert "late_delivery" in flat["issues"].split("|")


def test_evaluate_on_gold_dev_set(trained_model):
    gold = load_reviews("data/gold_dev.jsonl")
    metrics = evaluate_analyzer(trained_model, gold)
    # Loose floors: a model trained on 1.5k synthetic reviews must still be far above chance.
    assert metrics["rating"]["within_one"] > 0.8
    assert metrics["feedback_type"]["macro_f1"] > 0.6
    assert metrics["departments"]["micro_f1"] > 0.7
    assert metrics["issues"]["micro_f1"] > 0.6


def test_fit_without_optional_labels(small_dataset):
    model = ReviewAnalyzer().fit(small_dataset[["text", "rating"]].head(300))
    result = model.analyze("Delivery was late and the box was crushed.")
    assert result["rating"]["predicted"] in {1, 2, 3, 4, 5}
    assert result["feedback_type"]["label"] is None
    # Issues still come from the rule engine, departments from keywords + issues.
    assert {"late_delivery", "damaged_package"} <= {i["issue"] for i in result["issues"]}
    assert "Delivery" in {d["department"] for d in result["departments"]}
    assert np.isfinite(result["sentiment"]["compound"])
