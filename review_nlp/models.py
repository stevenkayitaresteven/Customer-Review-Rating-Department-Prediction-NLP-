r"""The trained review analyser.

Architecture (one shared representation, several task heads)::

    raw text
      |-- word TF-IDF (1-2 grams, negation-marked) --+
      |-- char TF-IDF (2-5 grams)                  --+--> X_text ----------> department head (multi-label)
      |                                              |                  \--> issue head (multi-label) --+
      |-- lexicon sentiment features ---------------+--> X_full --------> rating head (1-5)            |
                                                                    \--> feedback-type head            |
    clauses -> aspect model (department per clause) + clause sentiment                                 |
            -> aspect breakdown, primary department, evidence for issues  <-- rule-based extractor ---+

All heads are (one-vs-rest) logistic regressions: fast, well calibrated
enough to threshold, and easy to inspect.
"""

from __future__ import annotations

import inspect
import json
import warnings
from collections import defaultdict
from pathlib import Path
from typing import Iterable, Sequence

import joblib
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import MultiLabelBinarizer, StandardScaler

from . import __version__
from .features import SentimentFeatures, build_features, char_tfidf, word_tfidf
from .preprocessing import split_clauses
from .rules import RuleBasedIssueExtractor, keyword_departments
from .sentiment import get_analyzer
from .taxonomy import CUSTOMER_SERVICE, DEPARTMENTS, GENERAL, ISSUE_KEYS, ISSUES_BY_KEY

_LR_PARAMS = inspect.signature(LogisticRegression).parameters


def make_logreg(
    C: float = 1.0, class_weight=None, max_iter: int = 3000, solver: str = "lbfgs", tol: float = 1e-4
) -> LogisticRegression:
    """Version-proof L2 logistic regression.

    scikit-learn 1.10 replaced ``C`` with ``alpha = 1 / C``; older releases
    only know ``C``. ``solver="liblinear"`` is much faster for the binary
    one-vs-rest heads on large sparse inputs.
    """
    kwargs = dict(class_weight=class_weight, max_iter=max_iter, solver=solver, tol=tol)
    if "alpha" in _LR_PARAMS:
        return LogisticRegression(alpha=1.0 / C, **kwargs)
    return LogisticRegression(C=C, **kwargs)


def regularization_grid(Cs) -> dict:
    """Grid-search values for the regularisation parameter of this scikit-learn version."""
    if "alpha" in _LR_PARAMS:
        return {"alpha": [1.0 / c for c in Cs]}
    return {"C": list(Cs)}


def _labels(value) -> list[str]:
    if isinstance(value, str):
        return [v for v in value.split("|") if v]
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return []
    return list(value)


def segments_to_clauses(segments_column: Iterable) -> tuple[list[str], list[str]]:
    """Flatten generator ``segments`` into (clause, department) training pairs."""
    clauses: list[str] = []
    labels: list[str] = []
    for raw in segments_column:
        if raw is None or (isinstance(raw, float) and np.isnan(raw)):
            continue
        segments = json.loads(raw) if isinstance(raw, str) else raw
        for seg in segments:
            clauses.append(seg["text"])
            labels.append(seg["department"])
    return clauses, labels


class ReviewAnalyzer:
    """Predict rating, feedback type, departments, issues and aspects for reviews."""

    def __init__(
        self,
        C_rating: float = 1.0,
        C_feedback: float = 4.0,
        C_department: float = 8.0,
        C_issue: float = 8.0,
        C_aspect: float = 8.0,
        sentiment_weight: float = 2.0,
        department_threshold: float = 0.5,
        aspect_department_threshold: float | None = 0.9,
        issue_threshold: float = 0.5,
        issue_mode: str = "hybrid",
        discrepancy_threshold: int = 2,
        primary_margin: float = 0.5,
        consistency_rules: bool = True,
        rating_class_weight: str | dict | None = None,
        feedback_class_weight: str | dict | None = None,
        stem: bool = False,
        tol: float = 1e-4,
        multilabel_solver: str = "lbfgs",
        multilabel_tol: float = 1e-4,
    ):
        if issue_mode not in {"hybrid", "model", "rules"}:
            raise ValueError("issue_mode must be 'hybrid', 'model' or 'rules'")
        self.C_rating = C_rating
        self.C_feedback = C_feedback
        self.C_department = C_department
        self.C_issue = C_issue
        self.C_aspect = C_aspect
        self.sentiment_weight = sentiment_weight
        self.department_threshold = department_threshold
        self.aspect_department_threshold = aspect_department_threshold
        self.issue_threshold = issue_threshold
        self.issue_mode = issue_mode
        self.discrepancy_threshold = discrepancy_threshold
        self.primary_margin = primary_margin
        self.consistency_rules = consistency_rules
        self.rating_class_weight = rating_class_weight
        self.feedback_class_weight = feedback_class_weight
        self.stem = stem
        self.tol = tol
        self.multilabel_solver = multilabel_solver
        self.multilabel_tol = multilabel_tol
        self.rules_ = RuleBasedIssueExtractor()
        self.version = __version__

    # ------------------------------------------------------------------ fit
    def fit(self, df: pd.DataFrame, clause_texts: Sequence[str] | None = None, clause_labels: Sequence[str] | None = None):
        """Train every head for which ``df`` has labels.

        ``df`` needs a ``text`` column; ``rating``, ``feedback_type``,
        ``departments`` and ``issues`` are optional (rows with a missing
        ``rating`` / ``feedback_type`` are left out of that head). The aspect model is
        trained from ``segments`` (generator output) or from the explicit
        ``clause_texts`` / ``clause_labels``; without either it falls back to
        keyword matching.
        """
        texts = df["text"].astype(str).tolist()
        X_text, X_full = self.fit_features(texts)

        self.rating_clf_ = None
        if "rating" in df and df["rating"].notna().any():
            mask = df["rating"].notna().to_numpy()
            self.rating_clf_ = make_logreg(self.C_rating, class_weight=self.rating_class_weight, tol=self.tol).fit(
                X_full[mask], df.loc[mask, "rating"].astype(int)
            )

        self.feedback_clf_ = None
        if "feedback_type" in df and df["feedback_type"].notna().any():
            mask = df["feedback_type"].notna().to_numpy()
            self.feedback_clf_ = make_logreg(self.C_feedback, class_weight=self.feedback_class_weight, tol=self.tol).fit(
                X_full[mask], df.loc[mask, "feedback_type"]
            )

        self.department_mlb_ = MultiLabelBinarizer(classes=list(DEPARTMENTS))
        self.department_clf_ = None
        if "departments" in df:
            Y = self.department_mlb_.fit_transform(df["departments"].apply(_labels))
            self.department_clf_ = OneVsRestClassifier(self._binary_logreg(self.C_department)).fit(X_text, Y)
        else:
            self.department_mlb_.fit([])

        self.issue_mlb_ = MultiLabelBinarizer(classes=list(ISSUE_KEYS))
        self.issue_clf_ = None
        if "issues" in df:
            Y = self.issue_mlb_.fit_transform(df["issues"].apply(_labels))
            with warnings.catch_warnings():  # issues that never occur in the training data are always predicted absent
                warnings.filterwarnings("ignore", message="Label not .* is present in all training examples")
                self.issue_clf_ = OneVsRestClassifier(self._binary_logreg(self.C_issue)).fit(X_text, Y)
        else:
            self.issue_mlb_.fit([])

        if clause_texts is None and "segments" in df:
            clause_texts, clause_labels = segments_to_clauses(df["segments"])
        self.aspect_clf_ = None
        if clause_texts:
            self.aspect_clf_ = Pipeline(
                [
                    ("features", FeatureUnion([("word", word_tfidf(min_df=1)), ("char", char_tfidf(min_df=2))])),
                    ("clf", make_logreg(self.C_aspect, tol=self.tol)),
                ]
            ).fit(list(clause_texts), list(clause_labels))
        return self

    def _binary_logreg(self, C: float) -> LogisticRegression:
        # The one-vs-rest heads see rare positives; a loose tolerance stops them early and they
        # under-predict (issue micro-F1 0.21 at tol=1e-3 vs 0.31 at 1e-4 on 8k Amazon reviews).
        tol = getattr(self, "multilabel_tol", getattr(self, "tol", 1e-4))
        return make_logreg(C, solver=getattr(self, "multilabel_solver", "lbfgs"), tol=tol)

    # ------------------------------------------------------------- features
    def fit_features(self, texts: Sequence[str]):
        """Fit the shared representation on ``texts`` and return ``(X_text, X_full)``."""
        texts = [str(t) for t in texts]
        self.text_features_ = build_features(use_sentiment=False, stem=getattr(self, "stem", False)).fit(texts)
        self.sentiment_features_ = Pipeline([("extract", SentimentFeatures()), ("scale", StandardScaler())]).fit(texts)
        return self._featurize(texts)

    def _featurize(self, texts: Sequence[str]):
        X_text = self.text_features_.transform(texts)
        X_sent = self.sentiment_features_.transform(texts) * self.sentiment_weight
        X_full = sp.hstack([X_text, sp.csr_matrix(X_sent)]).tocsr()
        return sp.csr_matrix(X_text), X_full

    # -------------------------------------------------------- task methods
    def predict_rating_proba(self, texts: Sequence[str]) -> np.ndarray:
        _, X_full = self._featurize(texts)
        return self.rating_clf_.predict_proba(X_full)

    def predict_rating(self, texts: Sequence[str]) -> np.ndarray:
        _, X_full = self._featurize(texts)
        return self.rating_clf_.predict(X_full)

    def predict_feedback_type(self, texts: Sequence[str]) -> np.ndarray:
        _, X_full = self._featurize(texts)
        return self.feedback_clf_.predict(X_full)

    def predict_department_proba(self, texts: Sequence[str]) -> np.ndarray:
        X_text, _ = self._featurize(texts)
        return self.department_clf_.predict_proba(X_text)

    def predict_issue_proba(self, texts: Sequence[str]) -> np.ndarray:
        X_text, _ = self._featurize(texts)
        return self.issue_clf_.predict_proba(X_text)

    def predict_aspects(self, clauses: Sequence[str]) -> list[tuple[str, float]]:
        """Department (or ``General``) and confidence for each clause."""
        if not clauses:
            return []
        if self.aspect_clf_ is not None:
            proba = self.aspect_clf_.predict_proba(list(clauses))
            classes = self.aspect_clf_.classes_
            idx = proba.argmax(axis=1)
            return [(str(classes[i]), float(proba[k, i])) for k, i in enumerate(idx)]
        out = []
        for clause in clauses:
            depts = keyword_departments(clause)
            out.append((depts[0], 0.5) if depts else (GENERAL, 0.5))
        return out

    # ---------------------------------------------------------- full analysis
    def analyze(self, text: str, stars_given: int | None = None) -> dict:
        """Analyse one review; see :meth:`analyze_batch` for the output format."""
        return self.analyze_batch([text], None if stars_given is None else [stars_given])[0]

    def analyze_batch(self, texts: Sequence[str], stars_given: Sequence[int | None] | None = None) -> list[dict]:
        """Analyse many reviews at once.

        Each result is a dict with ``rating``, ``feedback_type``,
        ``sentiment``, ``departments``, ``primary_department``, ``issues`` and
        ``aspects`` (clause-level breakdown).
        """
        texts = [str(t) for t in texts]
        if stars_given is None:
            stars_given = [None] * len(texts)
        X_text, X_full = self._featurize(texts)
        analyzer = get_analyzer()

        rating_proba = self.rating_clf_.predict_proba(X_full) if self.rating_clf_ is not None else None
        feedback_proba = self.feedback_clf_.predict_proba(X_full) if self.feedback_clf_ is not None else None
        dept_proba = self.department_clf_.predict_proba(X_text) if self.department_clf_ is not None else None
        issue_proba = self.issue_clf_.predict_proba(X_text) if self.issue_clf_ is not None else None

        all_clauses = [split_clauses(t) or [t] for t in texts]
        flat = [c for clauses in all_clauses for c in clauses]
        flat_aspects = self.predict_aspects(flat)
        flat_issue_proba = (
            self.issue_clf_.predict_proba(self.text_features_.transform(flat))
            if self.issue_clf_ is not None and flat
            else None
        )

        results: list[dict] = []
        offset = 0
        for i, text in enumerate(texts):
            clauses = all_clauses[i]
            n = len(clauses)
            aspects = []
            for k, clause in enumerate(clauses):
                dept, conf = flat_aspects[offset + k]
                aspects.append(
                    {
                        "clause": clause,
                        "department": dept,
                        "department_confidence": round(conf, 4),
                        "sentiment": analyzer.polarity_scores(clause).compound,
                    }
                )
            clause_issue_proba = flat_issue_proba[offset : offset + n] if flat_issue_proba is not None else None
            offset += n

            result: dict = {"text": text}
            result["sentiment"] = analyzer.polarity_scores(text).as_dict()
            result["rating"] = self._rating_block(rating_proba[i] if rating_proba is not None else None, stars_given[i])
            result["feedback_type"] = self._feedback_block(feedback_proba[i] if feedback_proba is not None else None)
            result["issues"] = self._issue_block(
                text, clauses, issue_proba[i] if issue_proba is not None else None, clause_issue_proba
            )
            result["departments"] = self._department_block(
                text, dept_proba[i] if dept_proba is not None else None, aspects, result["issues"]
            )
            result["primary_department"] = self._primary_department(result["departments"], aspects, result["issues"])
            result["aspects"] = aspects
            if self.consistency_rules:
                self._make_consistent(result)
            results.append(result)
        return results

    # -------------------------------------------------------------- helpers
    def _rating_block(self, proba: np.ndarray | None, stars: int | None) -> dict:
        block: dict = {"stars_given": None if stars is None or pd.isna(stars) else int(stars)}
        if proba is None:
            block.update(predicted=None, expected=None, probabilities={})
            return block
        classes = [int(c) for c in self.rating_clf_.classes_]
        predicted = classes[int(np.argmax(proba))]
        expected = float(np.dot(proba, classes))
        block.update(
            predicted=predicted,
            expected=round(expected, 3),
            probabilities={c: round(float(p), 4) for c, p in zip(classes, proba)},
        )
        discrepancy = block["stars_given"] is not None and abs(block["stars_given"] - predicted) >= self.discrepancy_threshold
        block["discrepancy"] = bool(discrepancy)
        if discrepancy:
            block["note"] = (
                f"The text reads like a {predicted}-star review, but the customer gave {block['stars_given']} stars."
            )
        return block

    @staticmethod
    def _make_consistent(result: dict) -> None:
        """Small logical constraints between the heads.

        * A review that raises an issue is not purely positive -> ``mixed``.
        * A "negative" review that clearly praises a department with no
          complaint -> ``mixed``.
        """
        fb = result["feedback_type"]
        label = fb.get("label")
        if label is None:
            return
        issue_depts = {i["department"] for i in result["issues"]}
        new = label
        if label == "positive" and result["issues"]:
            new = "mixed"
        elif label == "negative" and any(
            a["department"] not in issue_depts and a["department"] != GENERAL and a["sentiment"] >= 0.4
            for a in result["aspects"]
        ):
            new = "mixed"
        if new != label:
            fb["model_label"] = label
            fb["label"] = new

    def _feedback_block(self, proba: np.ndarray | None) -> dict:
        if proba is None:
            return {"label": None, "probabilities": {}}
        classes = [str(c) for c in self.feedback_clf_.classes_]
        return {
            "label": classes[int(np.argmax(proba))],
            "probabilities": {c: round(float(p), 4) for c, p in zip(classes, proba)},
        }

    def _issue_block(self, text: str, clauses: list[str], proba, clause_proba) -> list[dict]:
        classes = list(self.issue_mlb_.classes_)
        model_p = {k: float(proba[j]) for j, k in enumerate(classes)} if proba is not None else {}
        issues: dict[str, dict] = {}
        if self.issue_mode != "rules":
            for key, p in model_p.items():
                if p >= self.issue_threshold:
                    issues[key] = {"confidence": p, "source": ["model"]}
        if self.issue_mode != "model":
            for match in self.rules_.extract(text):
                p = model_p.get(match.issue, 0.0)
                entry = issues.setdefault(match.issue, {"confidence": p, "source": []})
                entry["source"].append("rules")
                entry["evidence"] = match.evidence
                entry["confidence"] = 0.5 + 0.5 * p  # a rule hit is worth at least 0.5
        out = []
        for key, entry in issues.items():
            evidence = entry.get("evidence")
            if evidence is None:  # model-only issue: point at the clause the model likes best
                if clause_proba is not None and key in classes:
                    evidence = clauses[int(np.argmax(clause_proba[:, classes.index(key)]))]
                else:
                    evidence = text
            issue = ISSUES_BY_KEY[key]
            out.append(
                {
                    "issue": key,
                    "label": issue.label,
                    "department": issue.department,
                    "confidence": round(entry["confidence"], 4),
                    "source": entry["source"],
                    "evidence": evidence,
                }
            )
        return sorted(out, key=lambda d: -d["confidence"])

    def _department_block(self, text: str, proba, aspects: list[dict], issues: list[dict]) -> list[dict]:
        clause_sent: dict[str, list[float]] = defaultdict(list)
        for a in aspects:
            if a["department"] != GENERAL:
                clause_sent[a["department"]].append(a["sentiment"])
        issue_depts = {i["department"] for i in issues}
        aspect_depts = (
            {a["department"] for a in aspects if a["department_confidence"] >= self.aspect_department_threshold}
            if self.aspect_department_threshold is not None
            else set()
        )
        if proba is None:
            proba = np.asarray([0.9 if d in keyword_departments(text) else 0.0 for d in DEPARTMENTS])
        chosen = []
        for j, dept in enumerate(self.department_mlb_.classes_):
            p = float(proba[j])
            if p >= self.department_threshold or dept in issue_depts or dept in aspect_depts:
                chosen.append((dept, p))
        if not chosen:  # every review is about at least one department
            j = int(np.argmax(proba))
            chosen.append((self.department_mlb_.classes_[j], float(proba[j])))
        out = []
        for dept, p in sorted(chosen, key=lambda t: -t[1]):
            scores = clause_sent.get(dept)
            out.append(
                {
                    "department": dept,
                    "probability": round(p, 4),
                    "sentiment": round(float(np.mean(scores)), 4) if scores else None,
                    "issues": [i["issue"] for i in issues if i["department"] == dept],
                }
            )
        return out

    def _primary_department(self, departments: list[dict], aspects: list[dict], issues: list[dict]) -> str | None:
        """The department that most needs to act (same policy as the labels).

        * Concern score = summed confidence of the department's issues plus
          how negative its clauses are.
        * Customer Service is demoted when another department also has a
          concern: support complaints are usually a symptom of a root cause
          elsewhere ("I emailed four times about my refund").
        * Among departments whose concern is within ``primary_margin`` of the
          top one, the first mentioned wins.
        * Without any concern, the same logic is applied to praise.
        """
        if not departments:
            return None
        concern: dict[str, float] = defaultdict(float)
        praise: dict[str, float] = defaultdict(float)
        first_seen: dict[str, int] = {}
        for k, a in enumerate(aspects):
            dept = a["department"]
            if dept == GENERAL:
                continue
            first_seen.setdefault(dept, k)
            concern[dept] += max(0.0, -a["sentiment"])
            praise[dept] += max(0.0, a["sentiment"])
        clause_index = {a["clause"]: k for k, a in enumerate(aspects)}
        for issue in issues:
            concern[issue["department"]] += issue["confidence"]
            k = clause_index.get(issue["evidence"])
            if k is not None:
                first_seen[issue["department"]] = min(first_seen.get(issue["department"], k), k)
        candidates = [d["department"] for d in departments]

        def pick(scores: dict[str, float]) -> str | None:
            pool = [d for d in candidates if scores[d] > 0.05]
            if not pool:
                return None
            if len(pool) > 1 and CUSTOMER_SERVICE in pool:
                pool.remove(CUSTOMER_SERVICE)
            best = max(scores[d] for d in pool)
            near = [d for d in pool if scores[d] >= best - self.primary_margin]
            return min(near, key=lambda d: first_seen.get(d, len(aspects)))

        return pick(concern) or pick(praise) or candidates[0]

    # ------------------------------------------------------------ utilities
    @staticmethod
    def flatten(result: dict) -> dict:
        """One-row summary of :meth:`analyze` output (for CSV export)."""
        return {
            "text": result["text"],
            "predicted_rating": result["rating"].get("predicted"),
            "expected_rating": result["rating"].get("expected"),
            "stars_given": result["rating"].get("stars_given"),
            "rating_discrepancy": result["rating"].get("discrepancy"),
            "feedback_type": result["feedback_type"].get("label"),
            "sentiment_compound": result["sentiment"]["compound"],
            "departments": "|".join(d["department"] for d in result["departments"]),
            "primary_department": result["primary_department"],
            "issues": "|".join(i["issue"] for i in result["issues"]),
            "issue_labels": "; ".join(i["label"] for i in result["issues"]),
            "issue_evidence": " || ".join(i["evidence"] for i in result["issues"]),
        }

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path, compress=3)

    @staticmethod
    def load(path: str | Path) -> "ReviewAnalyzer":
        model = joblib.load(path)
        if not isinstance(model, ReviewAnalyzer):
            raise TypeError(f"{path} does not contain a ReviewAnalyzer")
        return model
