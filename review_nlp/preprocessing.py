"""Text preprocessing: normalisation, contractions, tokenisation, negation
marking, stop-word removal and clause splitting.

Everything here is dependency-free (only ``re`` and ``unicodedata``) so the
same code runs at training and at inference time.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Iterable

from sklearn.base import BaseEstimator, TransformerMixin

# ---------------------------------------------------------------------------
# Lexical resources
# ---------------------------------------------------------------------------

_CONTRACTIONS: dict[str, str] = {
    "won't": "will not",
    "can't": "can not",
    "cannot": "can not",
    "shan't": "shall not",
    "ain't": "is not",
    "let's": "let us",
    "y'all": "you all",
    # Common apostrophe-less spellings.
    "dont": "do not",
    "didnt": "did not",
    "doesnt": "does not",
    "isnt": "is not",
    "wasnt": "was not",
    "werent": "were not",
    "arent": "are not",
    "cant": "can not",
    "couldnt": "could not",
    "wouldnt": "would not",
    "shouldnt": "should not",
    "wont": "will not",
    "havent": "have not",
    "hasnt": "has not",
    "hadnt": "had not",
    "im": "i am",
    "ive": "i have",
}

_SUFFIX_CONTRACTIONS: tuple[tuple[str, str], ...] = (
    (r"n't\b", " not"),
    (r"'re\b", " are"),
    (r"'m\b", " am"),
    (r"'ve\b", " have"),
    (r"'ll\b", " will"),
    (r"'d\b", " would"),
    (r"'s\b", ""),  # "it's" -> "it", possessives -> stem; "is" is a stop word anyway
)

NEGATIONS: frozenset[str] = frozenset(
    {"not", "no", "never", "nothing", "nobody", "none", "nor", "neither", "without", "hardly", "barely"}
)

#: Words that end a negation scope and mark a change of opinion.
CONTRAST_WORDS: frozenset[str] = frozenset({"but", "however", "although", "though", "whereas", "except"})

_SCOPE_PUNCT: frozenset[str] = frozenset({".", ",", "!", "?", ";", ":"})

#: Conservative English stop-word list. Negations, contrast words, intensity
#: words and particles that change meaning ("hung up", "fell apart",
#: "on hold", "logged out") are deliberately *not* included.
STOPWORDS: frozenset[str] = frozenset(
    """
    a an the and or if then else of at by for with about into through during to from in
    is am are was were be been being have has had having do does did doing
    i me my myself we our ours ourselves you your yours yourself yourselves he him his himself
    she her hers herself it its itself they them their theirs themselves
    what which who whom this that these those here there when where why how
    as until both each other such own same than s t just can will would should could
    shall may might must also
    """.split()
)

_URL_RE = re.compile(r"(https?://\S+|www\.\S+)")
_EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")
_NUM_RE = re.compile(r"\d+(?:[.,]\d+)?")
_TOKEN_RE = re.compile(r"[a-z]+(?:'[a-z]+)?|[!?.,;:]")
_WS_RE = re.compile(r"\s+")


# ---------------------------------------------------------------------------
# Normalisation and tokenisation
# ---------------------------------------------------------------------------


def normalize(text: str) -> str:
    """Unicode-normalise, lower-case and clean a raw review string.

    URLs, e-mail addresses and numbers are replaced by placeholder tokens so
    that "2 weeks" and "3 weeks" share the feature ``num weeks``.
    """
    if not isinstance(text, str):
        text = "" if text is None else str(text)
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("’", "'").replace("‘", "'").replace("`", "'")
    text = text.lower()
    text = _URL_RE.sub(" url ", text)
    text = _EMAIL_RE.sub(" email ", text)
    text = _NUM_RE.sub(" num ", text)
    return _WS_RE.sub(" ", text).strip()


def expand_contractions(text: str) -> str:
    """Expand English contractions (``didn't`` -> ``did not``).

    Expects lower-cased input (see :func:`normalize`).
    """

    def _replace_word(match: re.Match[str]) -> str:
        word = match.group(0)
        return _CONTRACTIONS.get(word, word)

    text = re.sub(r"[a-z]+(?:'[a-z]+)?", _replace_word, text)
    for pattern, repl in _SUFFIX_CONTRACTIONS:
        text = re.sub(pattern, repl, text)
    return text


def tokenize(text: str) -> list[str]:
    """Split normalised text into word and punctuation tokens."""
    return _TOKEN_RE.findall(text)


def mark_negation(tokens: Iterable[str], window: int = 3) -> list[str]:
    """Prefix tokens that follow a negation with ``not_``.

    The scope ends at punctuation, at a contrast word or after ``window``
    tokens. This is the classic Das & Chen / Pang et al. trick that lets a
    bag-of-words model tell "good" from "not good".

    >>> mark_negation(["was", "not", "late", "at", "all", ".", "great"])
    ['was', 'not', 'not_late', 'not_at', 'not_all', '.', 'great']
    """
    out: list[str] = []
    remaining = 0
    for tok in tokens:
        if tok in _SCOPE_PUNCT or tok in CONTRAST_WORDS:
            remaining = 0
            out.append(tok)
        elif tok in NEGATIONS:
            remaining = window
            out.append(tok)
        elif remaining > 0:
            out.append(f"not_{tok}")
            remaining -= 1
        else:
            out.append(tok)
    return out


def preprocess(text: str, *, remove_stopwords: bool = True, negation: bool = True) -> str:
    """Full cleaning pipeline used in front of the TF-IDF vectorisers."""
    tokens = tokenize(expand_contractions(normalize(text)))
    if negation:
        tokens = mark_negation(tokens)
    tokens = [t for t in tokens if t not in _SCOPE_PUNCT]
    if remove_stopwords:
        tokens = [t for t in tokens if t not in STOPWORDS]
    return " ".join(tokens)


class TextPreprocessor(BaseEstimator, TransformerMixin):
    """scikit-learn wrapper around :func:`preprocess`."""

    def __init__(self, remove_stopwords: bool = True, negation: bool = True):
        self.remove_stopwords = remove_stopwords
        self.negation = negation

    def fit(self, X, y=None):  # noqa: N803 - sklearn naming
        return self

    def transform(self, X):  # noqa: N803 - sklearn naming
        return [preprocess(x, remove_stopwords=self.remove_stopwords, negation=self.negation) for x in X]


# ---------------------------------------------------------------------------
# Clause splitting (used for aspect-level analysis and evidence spans)
# ---------------------------------------------------------------------------

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?;])\s+|\s*\n+\s*")
_CONTRAST_SPLIT_RE = re.compile(
    r"\s*,?\s*\b(?:but|however|although|though|whereas|even though|except that)\b\s*,?\s*"
    r"|\s*,\s*yet\b\s*",
    re.IGNORECASE,
)
# Split on "and" only when it starts a new clause with its own subject,
# e.g. "delivery was late and customer service never replied", but not
# "fast and friendly".
_AND_SPLIT_RE = re.compile(
    r"\s*,?\s+(?:and|plus|also)\s+(?=(?:the|my|our|their|its|it|they|i|we|then|also|on top|there|nobody|no one|nothing|everything|"
    r"customer|support|delivery|shipping|refund|return|returning|checkout|payment|billing|app|"
    r"website|site|staff|agent|courier|package|parcel|price|quality|product|item|order)\b)",
    re.IGNORECASE,
)
_STRIP_CHARS = " \t\n.,;:!?-–—\"'()"


def split_clauses(text: str) -> list[str]:
    """Split a review into opinion clauses, keeping the original casing.

    >>> split_clauses("The product is excellent, but delivery was late and "
    ...               "customer service took a long time to respond.")
    ['The product is excellent', 'delivery was late', 'customer service took a long time to respond']
    """
    if not isinstance(text, str):
        return []
    text = unicodedata.normalize("NFKC", text).replace("’", "'")
    clauses: list[str] = []
    for sentence in _SENTENCE_SPLIT_RE.split(text):
        for part in _CONTRAST_SPLIT_RE.split(sentence):
            for clause in _AND_SPLIT_RE.split(part):
                clause = clause.strip(_STRIP_CHARS)
                if len(clause) >= 3 and re.search(r"[A-Za-z]", clause):
                    clauses.append(clause)
    return clauses
