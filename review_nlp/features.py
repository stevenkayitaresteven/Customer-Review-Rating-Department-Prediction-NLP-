"""Feature extraction: TF-IDF n-grams plus dense sentiment features."""

from __future__ import annotations

import math
import re

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import StandardScaler

from .preprocessing import TextPreprocessor, normalize
from .sentiment import get_analyzer

_CONTRAST_RE = re.compile(r"\b(but|however|although|though|whereas|yet|except)\b")

SENTIMENT_FEATURE_NAMES: tuple[str, ...] = (
    "compound",
    "pos",
    "neg",
    "n_clauses",
    "n_pos_clauses",
    "n_neg_clauses",
    "frac_pos_clauses",
    "frac_neg_clauses",
    "min_clause",
    "max_clause",
    "mean_clause",
    "clause_spread",
    "has_pos_and_neg",
    "has_contrast",
    "n_exclaim",
    "log_n_words",
)


def sentiment_feature_vector(text: str, threshold: float = 0.05) -> list[float]:
    """Hand-crafted features that summarise the review's sentiment profile.

    Clause-level counts are what make *mixed* reviews separable: a review with
    one strongly positive and one strongly negative clause has a compound
    score near zero, just like a neutral one, but very different clause counts.
    """
    analyzer = get_analyzer()
    overall = analyzer.polarity_scores(text)
    clause_scores = [s for _, s in analyzer.clause_scores(text)] or [overall.compound]
    n = len(clause_scores)
    n_pos = sum(s >= threshold for s in clause_scores)
    n_neg = sum(s <= -threshold for s in clause_scores)
    clean = normalize(text)
    return [
        overall.compound,
        overall.pos,
        overall.neg,
        float(n),
        float(n_pos),
        float(n_neg),
        n_pos / n,
        n_neg / n,
        min(clause_scores),
        max(clause_scores),
        float(np.mean(clause_scores)),
        max(clause_scores) - min(clause_scores),
        float(n_pos > 0 and n_neg > 0),
        float(bool(_CONTRAST_RE.search(clean))),
        float(min(clean.count("!"), 5)),
        math.log1p(len(clean.split())),
    ]


class SentimentFeatures(BaseEstimator, TransformerMixin):
    """Dense lexicon-sentiment features for a list of raw texts."""

    def fit(self, X, y=None):  # noqa: N803
        return self

    def transform(self, X):  # noqa: N803
        return np.asarray([sentiment_feature_vector(x) for x in X], dtype=float)

    def get_feature_names_out(self, input_features=None):
        return np.asarray([f"sent__{n}" for n in SENTIMENT_FEATURE_NAMES], dtype=object)


def word_tfidf(
    max_features: int = 30000, ngram_range: tuple[int, int] = (1, 2), min_df: int = 2, stem: bool = False
) -> Pipeline:
    """Word n-gram TF-IDF over preprocessed (negation-marked, optionally stemmed) text."""
    return Pipeline(
        [
            ("clean", TextPreprocessor(stem=stem)),
            (
                "tfidf",
                TfidfVectorizer(
                    ngram_range=ngram_range,
                    min_df=min_df,
                    max_df=0.95,
                    max_features=max_features,
                    sublinear_tf=True,
                    token_pattern=r"(?u)\b\w+\b",
                ),
            ),
        ]
    )


def char_tfidf(max_features: int = 40000, ngram_range: tuple[int, int] = (2, 5), min_df: int = 3) -> Pipeline:
    """Character n-gram TF-IDF: robust to typos and morphology ("deliver",
    "delivery", "delivered")."""
    return Pipeline(
        [
            ("clean", TextPreprocessor(remove_stopwords=False, negation=False)),
            (
                "tfidf",
                TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=ngram_range,
                    min_df=min_df,
                    max_features=max_features,
                    sublinear_tf=True,
                ),
            ),
        ]
    )


def build_features(
    *, use_chars: bool = True, use_sentiment: bool = True, sentiment_weight: float = 1.0, stem: bool = False
) -> FeatureUnion:
    """Assemble the feature extractor used by the classifiers."""
    parts: list[tuple[str, object]] = [("word", word_tfidf(stem=stem))]
    weights = {"word": 1.0}
    if use_chars:
        parts.append(("char", char_tfidf()))
        weights["char"] = 1.0
    if use_sentiment:
        parts.append(("sentiment", Pipeline([("extract", SentimentFeatures()), ("scale", StandardScaler())])))
        weights["sentiment"] = sentiment_weight
    return FeatureUnion(parts, transformer_weights=weights)
