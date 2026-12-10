"""Derive department, issue and feedback-type labels from review content.

Real review datasets such as Amazon's only carry the customer's star rating.
The labels the other three tasks need are derived from the text with
labelling functions (weak supervision); the classifiers trained on them then
generalise beyond the exact patterns that produced them.

Labelling functions
-------------------
* **Issues**: the negation-aware rule engine (:mod:`review_nlp.rules`).
* **Departments**: the departments of the issues found, plus departments whose
  service-specific vocabulary appears (patterns below, deliberately stricter
  than :data:`~review_nlp.taxonomy.DEPARTMENT_KEYWORDS` so that product nouns
  such as "SD card" or "box fan" do not count). ``Product`` is added when the
  product itself is described, and is the default when nothing else is found,
  because every review in the data is a product review.
* **Feedback type**: the star rating checked against clause-level sentiment.
  4-5 stars is *positive* unless the text also complains (an issue, or a
  clearly negative clause), 1-2 stars is *negative* unless it also praises
  something clearly, and 3 stars is *mixed*.
* **Primary department**: the department of the main complaint, with Customer
  Service demoted when another department also has a complaint (the same
  policy as the synthetic data and :class:`~review_nlp.models.ReviewAnalyzer`).

These labels are noisy by construction; the hand-labelled evaluation sets
measure how far a model trained on them can be trusted.
"""

from __future__ import annotations

import re

import pandas as pd

from ..preprocessing import expand_contractions, normalize, split_clauses
from ..rules import RuleBasedIssueExtractor
from ..sentiment import get_analyzer
from ..taxonomy import (
    BILLING,
    CUSTOMER_SERVICE,
    DELIVERY,
    DEPARTMENTS,
    GENERAL,
    ISSUES_BY_KEY,
    PRODUCT,
    RETURNS,
    WEBSITE,
)

#: Service-specific vocabulary per department, matched on normalised text.
DEPARTMENT_PATTERNS: dict[str, re.Pattern[str]] = {
    dept: re.compile(pattern)
    for dept, pattern in {
        PRODUCT: (
            r"\b(quality|works?|worked|working|broke|broken|design|size|sizes|sized|fits?|fitting|material|"
            r"battery|sound|screen|comfortable|sturdy|flimsy|durable|cheaply made|well made|defective|"
            r"product|products|item|items|color|colour|looks|feels|stopped working|easy to use|instructions|"
            r"love it|loved it|like it|liked it|nice|cute|pretty|beautiful|gorgeous|fun|perfect|perfectly|"
            r"game|games|toy|toys|fabric|soft|great buy|easy to (?:install|set up|clean))\b"
        ),
        DELIVERY: (
            r"\b(shipping|shipped|ships|shipment|delivery|delivered|deliver|arrived|arrive|arrives|arrival|"
            r"courier|carrier|ups|fedex|usps|tracking|in transit|on time|came quickly|came fast|"
            r"package (?:was|came|arrived)|box was (?:damaged|crushed|open|opened|torn))\b"
        ),
        CUSTOMER_SERVICE: (
            r"\b(customer service|customer support|support team|tech support|technical support|"
            r"representative|rep|agent|contacted|contact the seller|contacted the seller|seller responded|"
            r"seller replied|no response|never responded|never replied|got back to me|emailed|called them|"
            r"chat support|on hold|helpful seller|warranty claim)\b"
        ),
        BILLING: (
            r"\b(price|prices|priced|pricing|overpriced|expensive|pricey|value for (?:the )?money|"
            r"worth the money|worth every penny|not worth|charged me|was charged|were charged|got charged|"
            r"charged twice|charge me|billing|billed|payment|paid|refund my card|subscription fee|fees?|cost|costs|"
            r"bargain|(?:great|good|nice|fantastic|amazing|excellent|a) deal|affordable|inexpensive|cheaper)\b"
        ),
        RETURNS: (
            r"\b(return|returns|returned|returning|refund|refunds|refunded|money back|exchange|exchanged|"
            r"return window|return label|send it back|sent it back|sending it back)\b"
        ),
        WEBSITE: (
            r"\b(app|apps|website|web site|webpage|online store|login|log in|logging in|sign in|signing in|password|"
            r"(?:my|your|our|the|amazon|online) account|checkout|check out page|shopping cart|crash|crashes|crashed|"
            r"crashing|bug|bugs|buggy|glitch|glitchy|download|downloaded|downloading|redeem|redeemed|redemption)\b"
        ),
    }.items()
}

_extractor = RuleBasedIssueExtractor()


def _clean(text: str) -> str:
    return expand_contractions(normalize(text))


def derive_departments(text: str, issues: list[str]) -> list[str]:
    """Departments mentioned in ``text`` (taxonomy order)."""
    clean = _clean(text)
    found = {ISSUES_BY_KEY[i].department for i in issues}
    found |= {d for d, pattern in DEPARTMENT_PATTERNS.items() if d != PRODUCT and pattern.search(clean)}
    if not found or DEPARTMENT_PATTERNS[PRODUCT].search(clean):
        found.add(PRODUCT)
    return [d for d in DEPARTMENTS if d in found]


def derive_feedback_type(text: str, stars: int, issues: list[str], strong: float = 0.4) -> str:
    """Feedback type from the star rating, checked against clause sentiment."""
    scores = [s for _, s in get_analyzer().clause_scores(text)] or [get_analyzer().polarity_scores(text).compound]
    praises = any(s >= strong for s in scores)
    complains = bool(issues) or any(s <= -strong for s in scores)
    if stars >= 4:
        return "mixed" if complains else "positive"
    if stars <= 2:
        return "mixed" if praises and not issues else "negative"
    return "mixed"


def derive_primary_department(text: str, departments: list[str], issue_matches) -> str:
    """Department of the main complaint (CS demoted when another department also has one)."""
    if issue_matches:
        lower = text.lower()
        ordered = sorted(issue_matches, key=lambda m: (lower.find(m.evidence.lower()) % (len(lower) + 1)))
        depts = [m.department for m in ordered]
        non_cs = [d for d in depts if d != CUSTOMER_SERVICE]
        return (non_cs or depts)[0]
    return PRODUCT if PRODUCT in departments else departments[0]


def derive_labels(text: str, stars: int) -> dict:
    """All derived labels for one review."""
    matches = _extractor.extract(text)
    issues = [m.issue for m in matches]
    departments = derive_departments(text, issues)
    return {
        "issues": issues,
        "departments": departments,
        "feedback_type": derive_feedback_type(text, int(stars), issues),
        "primary_department": derive_primary_department(text, departments, matches),
    }


def derive_clause_department(clause: str) -> str | None:
    """Department a single clause is about, for training the aspect model.

    An issue found by the rules decides; otherwise exactly one matching
    service department; otherwise ``Product`` for product vocabulary and
    ``General`` for clauses without department vocabulary. Clauses that name
    several service departments are ambiguous and return ``None``.
    """
    matches = _extractor.extract(clause)
    if matches:
        return matches[0].department
    clean = _clean(clause)
    service = [d for d in DEPARTMENTS if d != PRODUCT and DEPARTMENT_PATTERNS[d].search(clean)]
    if len(service) == 1:
        return service[0]
    if service:
        return None
    return PRODUCT if DEPARTMENT_PATTERNS[PRODUCT].search(clean) else GENERAL


def derive_clause_labels(texts, max_per_class: int | None = 20000, seed: int = 0) -> tuple[list[str], list[str]]:
    """(clause, department) pairs from whole reviews, capped per class for balance."""
    import random

    by_class: dict[str, list[str]] = {}
    for text in texts:
        for clause in split_clauses(str(text)):
            if len(clause.split()) < 2:
                continue
            dept = derive_clause_department(clause)
            if dept is not None:
                by_class.setdefault(dept, []).append(clause)
    rng = random.Random(seed)
    clauses: list[str] = []
    labels: list[str] = []
    for dept in sorted(by_class):
        items = by_class[dept]
        if max_per_class is not None and len(items) > max_per_class:
            items = rng.sample(items, max_per_class)
        clauses += items
        labels += [dept] * len(items)
    return clauses, labels


def add_derived_labels(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of ``df`` (``text`` + ``rating``) with derived label columns."""
    labels = [derive_labels(t, r) for t, r in zip(df["text"].astype(str), df["rating"].astype(int))]
    out = df.copy()
    for key in ("feedback_type", "departments", "primary_department", "issues"):
        out[key] = [lab[key] for lab in labels]
    out["label_source"] = "derived"
    return out


__all__ = [
    "DEPARTMENT_PATTERNS",
    "add_derived_labels",
    "derive_clause_department",
    "derive_clause_labels",
    "derive_departments",
    "derive_feedback_type",
    "derive_labels",
    "derive_primary_department",
]

# Silence "imported but unused" for names kept for readers of this module.
_ = (BILLING, DELIVERY, RETURNS, WEBSITE)
