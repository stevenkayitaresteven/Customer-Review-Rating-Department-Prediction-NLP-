import pytest

from review_nlp.sentiment import LexiconSentimentAnalyzer


@pytest.fixture(scope="module")
def sia():
    return LexiconSentimentAnalyzer()


def compound(sia, text):
    return sia.polarity_scores(text).compound


def test_polarity_direction(sia):
    assert compound(sia, "Absolutely love it, excellent quality!") > 0.5
    assert compound(sia, "Terrible service, the worst experience ever.") < -0.5
    assert compound(sia, "I ordered it on Monday.") == 0


def test_negation_flips(sia):
    assert compound(sia, "Delivery was late.") < 0 < compound(sia, "Delivery was not late at all.")
    assert compound(sia, "There were no hidden fees.") > 0


def test_boosters_and_dampeners(sia):
    base = compound(sia, "delivery was late")
    assert compound(sia, "delivery was extremely late") < base < compound(sia, "delivery was a bit late")


def test_domain_phrases(sia):
    assert compound(sia, "support took forever to reply") < -0.3
    assert compound(sia, "the package never arrived") < -0.3
    assert compound(sia, "returning it was hassle free") > 0.3


def test_but_rule_weights_second_clause(sia):
    assert compound(sia, "The price is good but the quality is terrible.") < 0
    assert compound(sia, "The quality is terrible but the price is good.") > compound(
        sia, "The price is good but the quality is terrible."
    )


def test_clause_scores(sia):
    scores = dict(sia.clause_scores("The product is excellent, but delivery was late."))
    assert scores["The product is excellent"] > 0
    assert scores["delivery was late"] < 0
