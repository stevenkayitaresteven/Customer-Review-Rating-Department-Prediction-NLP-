import pytest

from review_nlp.rules import RuleBasedIssueExtractor, keyword_departments
from review_nlp.taxonomy import ISSUE_KEYS


@pytest.fixture(scope="module")
def extractor():
    return RuleBasedIssueExtractor()


@pytest.mark.parametrize(
    "text, expected",
    [
        ("Delivery was three days late.", {"late_delivery"}),
        ("The box arrived completely crushed.", {"damaged_package"}),
        ("The package never arrived.", {"lost_package"}),
        ("They sent me the wrong size.", {"wrong_item"}),
        ("Customer service took 5 days to respond.", {"slow_response"}),
        ("The agent was rude and hung up on me.", {"rude_staff"}),
        ("Support could not solve my problem.", {"unresolved_issue"}),
        ("I was charged twice for one order.", {"overcharged"}),
        ("There were hidden fees at checkout.", {"hidden_fees"}),
        ("My card was declined three times.", {"payment_failure"}),
        ("Still waiting for my refund after 3 weeks.", {"refund_delay"}),
        ("The return process is a nightmare.", {"difficult_return"}),
        ("They refused to give me a refund.", {"refund_denied"}),
        ("The app keeps crashing.", {"app_crash"}),
        ("The promo code would not apply at checkout.", {"checkout_problem"}),
        ("I couldn't log into my account.", {"login_problem"}),
        ("It stopped working after two days.", {"defective_product"}),
        ("The fabric feels cheap and flimsy.", {"poor_quality"}),
        ("It looks nothing like the pictures.", {"not_as_described"}),
    ],
)
def test_each_issue_has_a_working_rule(extractor, text, expected):
    assert {m.issue for m in extractor.extract(text)} == expected


def test_every_issue_is_covered_by_the_parametrized_cases():
    covered = {
        "late_delivery", "damaged_package", "lost_package", "wrong_item", "slow_response", "rude_staff",
        "unresolved_issue", "overcharged", "hidden_fees", "payment_failure", "refund_delay",
        "difficult_return", "refund_denied", "app_crash", "checkout_problem", "login_problem",
        "defective_product", "poor_quality", "not_as_described",
    }
    assert covered == set(ISSUE_KEYS)


@pytest.mark.parametrize(
    "text",
    [
        "Delivery was not late at all.",
        "There were no hidden fees, which was nice.",
        "The agent was never rude.",
        "Shipping was not slow.",
        "The password reset link doesn't work.",  # a website problem, not a defective product
    ],
)
def test_negated_or_out_of_scope_mentions_do_not_fire(extractor, text):
    issues = {m.issue for m in extractor.extract(text)}
    assert "late_delivery" not in issues
    assert "hidden_fees" not in issues
    assert "rude_staff" not in issues
    assert "defective_product" not in issues


def test_return_label_never_arriving_is_not_a_lost_parcel(extractor):
    issues = {m.issue for m in extractor.extract("The return label never arrived.")}
    assert issues == {"difficult_return"}


def test_evidence_is_the_matching_clause(extractor):
    matches = extractor.extract(
        "The product is excellent, but delivery was late and customer service took a long time to respond."
    )
    evidence = {m.issue: m.evidence for m in matches}
    assert evidence == {
        "late_delivery": "delivery was late",
        "slow_response": "customer service took a long time to respond",
    }


def test_keyword_departments():
    depts = keyword_departments("The courier lost my parcel and the refund is still pending.")
    assert depts == ["Delivery", "Returns & Refunds"]
