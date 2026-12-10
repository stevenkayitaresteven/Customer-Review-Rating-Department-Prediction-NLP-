from review_nlp.preprocessing import (
    expand_contractions,
    mark_negation,
    normalize,
    preprocess,
    split_clauses,
    tokenize,
)


def test_normalize_replaces_numbers_urls_and_case():
    assert normalize("It took 3 WEEKS, see https://x.y/z") == "it took num weeks, see url"


def test_expand_contractions():
    assert expand_contractions("didn't won't can't it's dont") == "did not will not can not it do not"


def test_tokenize_keeps_punctuation():
    assert tokenize("late, but fine!") == ["late", ",", "but", "fine", "!"]


def test_negation_scope_stops_at_punctuation_and_contrast():
    tokens = ["not", "good", "at", "all", "but", "great"]
    assert mark_negation(tokens) == ["not", "not_good", "not_at", "not_all", "but", "great"]


def test_preprocess_marks_negation_and_drops_stopwords():
    out = preprocess("The delivery wasn't late.")
    assert "not_late" in out.split()
    assert "the" not in out.split()


def test_split_clauses_on_contrast_and_new_subject():
    clauses = split_clauses(
        "The product is excellent, but delivery was late and customer service took a long time to respond."
    )
    assert clauses == [
        "The product is excellent",
        "delivery was late",
        "customer service took a long time to respond",
    ]


def test_split_clauses_keeps_coordinated_adjectives_together():
    assert split_clauses("The agent was fast and friendly.") == ["The agent was fast and friendly"]
