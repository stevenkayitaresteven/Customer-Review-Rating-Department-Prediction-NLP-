"""MySQL storage for analysed reviews (SQLAlchemy ORM, PyMySQL driver).

Three tables (created automatically, see also ``sql/schema.sql``):

* ``review_analyses``: one row per review typed in the frontend, with
  the text, the stars the customer gave (optional) and the model's outputs.
  The complete analysis is also kept as JSON.
* ``review_departments``: one row per department the review was routed to.
* ``review_issues``: one row per extracted issue, with its evidence span.

The two child tables make questions such as "how many late-delivery
complaints this week?" a plain SQL query.
"""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from typing import Any

from sqlalchemy import (
    JSON,
    BigInteger,
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    SmallInteger,
    String,
    Text,
    create_engine,
    func,
    select,
    text,
)
from sqlalchemy.engine import URL, Engine
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, relationship, sessionmaker

# BIGINT autoincrement is not supported by SQLite (used in the tests).
_ID = BigInteger().with_variant(Integer(), "sqlite")


def _utcnow() -> datetime:
    # Whole seconds: MySQL DATETIME rounds fractions, so the saved row would differ from what we return.
    return datetime.now(timezone.utc).replace(tzinfo=None, microsecond=0)


class Base(DeclarativeBase):
    pass


class ReviewAnalysis(Base):
    __tablename__ = "review_analyses"

    id: Mapped[int] = mapped_column(_ID, primary_key=True, autoincrement=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=_utcnow, index=True)
    review_text: Mapped[str] = mapped_column(Text)
    stars_given: Mapped[int | None] = mapped_column(SmallInteger, nullable=True)
    predicted_rating: Mapped[int | None] = mapped_column(SmallInteger, nullable=True)
    expected_rating: Mapped[float | None] = mapped_column(Float, nullable=True)
    rating_discrepancy: Mapped[bool] = mapped_column(Boolean, default=False)
    feedback_type: Mapped[str | None] = mapped_column(String(16), nullable=True, index=True)
    sentiment_compound: Mapped[float | None] = mapped_column(Float, nullable=True)
    primary_department: Mapped[str | None] = mapped_column(String(40), nullable=True, index=True)
    departments: Mapped[str] = mapped_column(String(255), default="")
    issues: Mapped[str] = mapped_column(String(512), default="")
    model_version: Mapped[str | None] = mapped_column(String(32), nullable=True)
    analysis: Mapped[dict[str, Any]] = mapped_column(JSON)

    department_rows: Mapped[list["ReviewDepartment"]] = relationship(
        back_populates="review", cascade="all, delete-orphan", order_by="ReviewDepartment.id"
    )
    issue_rows: Mapped[list["ReviewIssue"]] = relationship(
        back_populates="review", cascade="all, delete-orphan", order_by="ReviewIssue.id"
    )

    def summary(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "created_at": self.created_at.isoformat(timespec="seconds") + "Z",
            "review_text": self.review_text,
            "stars_given": self.stars_given,
            "predicted_rating": self.predicted_rating,
            "expected_rating": self.expected_rating,
            "rating_discrepancy": self.rating_discrepancy,
            "feedback_type": self.feedback_type,
            "sentiment_compound": self.sentiment_compound,
            "primary_department": self.primary_department,
            "departments": [d for d in self.departments.split("|") if d],
            "issues": [
                {"issue": i.issue_key, "label": i.label, "department": i.department, "confidence": i.confidence, "evidence": i.evidence}
                for i in self.issue_rows
            ],
        }


class ReviewDepartment(Base):
    __tablename__ = "review_departments"

    id: Mapped[int] = mapped_column(_ID, primary_key=True, autoincrement=True)
    analysis_id: Mapped[int] = mapped_column(ForeignKey("review_analyses.id", ondelete="CASCADE"), index=True)
    department: Mapped[str] = mapped_column(String(40), index=True)
    probability: Mapped[float | None] = mapped_column(Float, nullable=True)
    sentiment: Mapped[float | None] = mapped_column(Float, nullable=True)
    is_primary: Mapped[bool] = mapped_column(Boolean, default=False)

    review: Mapped[ReviewAnalysis] = relationship(back_populates="department_rows")


class ReviewIssue(Base):
    __tablename__ = "review_issues"

    id: Mapped[int] = mapped_column(_ID, primary_key=True, autoincrement=True)
    analysis_id: Mapped[int] = mapped_column(ForeignKey("review_analyses.id", ondelete="CASCADE"), index=True)
    issue_key: Mapped[str] = mapped_column(String(40), index=True)
    label: Mapped[str] = mapped_column(String(80))
    department: Mapped[str] = mapped_column(String(40))
    confidence: Mapped[float | None] = mapped_column(Float, nullable=True)
    source: Mapped[str] = mapped_column(String(40), default="")
    evidence: Mapped[str | None] = mapped_column(Text, nullable=True)

    review: Mapped[ReviewAnalysis] = relationship(back_populates="issue_rows")


# ---------------------------------------------------------------------------
# Store
# ---------------------------------------------------------------------------

_SAFE_DB_NAME = re.compile(r"^[A-Za-z0-9_$]{1,64}$")


def _json_safe(value: Any) -> Any:
    """Round-trip through JSON so numpy scalars and int keys become plain JSON."""
    return json.loads(json.dumps(value, default=lambda o: o.item() if hasattr(o, "item") else str(o)))


def ensure_mysql_database(url: URL) -> bool:
    """Create the MySQL database named in ``url`` if it does not exist yet.

    Returns ``True`` when it was created. Needs the CREATE privilege; without
    it the error is raised and the database has to be created by an admin.
    """
    if not url.drivername.startswith("mysql") or not url.database:
        return False
    if not _SAFE_DB_NAME.match(url.database):
        raise ValueError(f"Unsafe database name: {url.database!r}")
    probe = create_engine(url, pool_pre_ping=True)
    try:
        with probe.connect():
            return False
    except OperationalError as exc:
        error_code = (getattr(exc.orig, "args", None) or [None])[0]
        if error_code != 1049:  # 1049 = Unknown database; anything else is a real problem
            raise
    finally:
        probe.dispose()
    # URL.set(database=None) would keep the database ("None" means unchanged), so rebuild the URL without it.
    server_url = URL.create(url.drivername, username=url.username, password=url.password, host=url.host, port=url.port, query=url.query)
    server = create_engine(server_url)
    try:
        with server.begin() as conn:
            conn.execute(text(f"CREATE DATABASE IF NOT EXISTS `{url.database}` CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci"))
    finally:
        server.dispose()
    return True


class ReviewStore:
    """Save analyses and read them back."""

    def __init__(self, url: str | URL | Engine, create: bool = True):
        if isinstance(url, Engine):
            self.engine = url
        else:
            self.engine = create_engine(url, pool_pre_ping=True, pool_recycle=3600)
        self._session = sessionmaker(self.engine, expire_on_commit=False)
        if create:
            self.create_tables()

    @classmethod
    def from_config(cls, config, create_database: bool = True) -> "ReviewStore":
        url = config.sqlalchemy_url()
        if create_database:
            ensure_mysql_database(url)
        return cls(url)

    def create_tables(self) -> None:
        Base.metadata.create_all(self.engine)

    def describe(self) -> str:
        return self.engine.url.render_as_string(hide_password=True)

    # ------------------------------------------------------------- writing
    def save(self, analysis: dict[str, Any], model_version: str | None = None) -> dict[str, Any]:
        """Store one :meth:`ReviewAnalyzer.analyze` result; returns the stored summary."""
        analysis = _json_safe(analysis)
        rating = analysis.get("rating", {})
        feedback = analysis.get("feedback_type", {})
        departments = analysis.get("departments", [])
        issues = analysis.get("issues", [])
        primary = analysis.get("primary_department")
        row = ReviewAnalysis(
            review_text=analysis["text"],
            stars_given=rating.get("stars_given"),
            predicted_rating=rating.get("predicted"),
            expected_rating=rating.get("expected"),
            rating_discrepancy=bool(rating.get("discrepancy", False)),
            feedback_type=feedback.get("label"),
            sentiment_compound=(analysis.get("sentiment") or {}).get("compound"),
            primary_department=primary,
            departments="|".join(d["department"] for d in departments)[:255],
            issues="|".join(i["issue"] for i in issues)[:512],
            model_version=model_version,
            analysis=analysis,
        )
        row.department_rows = [
            ReviewDepartment(
                department=d["department"],
                probability=d.get("probability"),
                sentiment=d.get("sentiment"),
                is_primary=d["department"] == primary,
            )
            for d in departments
        ]
        row.issue_rows = [
            ReviewIssue(
                issue_key=i["issue"],
                label=i["label"],
                department=i["department"],
                confidence=i.get("confidence"),
                source="+".join(i.get("source", [])),
                evidence=i.get("evidence"),
            )
            for i in issues
        ]
        with self._session() as session, session.begin():
            session.add(row)
            session.flush()
            return row.summary()

    # ------------------------------------------------------------- reading
    def recent(self, limit: int = 20, offset: int = 0) -> list[dict[str, Any]]:
        with self._session() as session:
            rows = session.scalars(
                select(ReviewAnalysis).order_by(ReviewAnalysis.id.desc()).limit(limit).offset(offset)
            ).all()
            return [r.summary() for r in rows]

    def get(self, review_id: int) -> dict[str, Any] | None:
        with self._session() as session:
            row = session.get(ReviewAnalysis, review_id)
            if row is None:
                return None
            return {**row.summary(), "model_version": row.model_version, "analysis": row.analysis}

    def count(self) -> int:
        with self._session() as session:
            return int(session.scalar(select(func.count()).select_from(ReviewAnalysis)) or 0)

    def stats(self) -> dict[str, Any]:
        """Totals for the dashboard strip of the frontend."""
        with self._session() as session:
            total = int(session.scalar(select(func.count()).select_from(ReviewAnalysis)) or 0)
            avg = session.scalar(select(func.avg(ReviewAnalysis.predicted_rating)))
            by_feedback = dict(
                session.execute(
                    select(ReviewAnalysis.feedback_type, func.count()).group_by(ReviewAnalysis.feedback_type)
                ).all()
            )
            by_primary = dict(
                session.execute(
                    select(ReviewAnalysis.primary_department, func.count()).group_by(ReviewAnalysis.primary_department)
                ).all()
            )
            top_issues = [
                {"issue": key, "label": label, "count": int(n)}
                for key, label, n in session.execute(
                    select(ReviewIssue.issue_key, ReviewIssue.label, func.count().label("n"))
                    .group_by(ReviewIssue.issue_key, ReviewIssue.label)
                    .order_by(text("n DESC"))
                    .limit(10)
                ).all()
            ]
        return {
            "total_reviews": total,
            "average_predicted_rating": None if avg is None else round(float(avg), 2),
            "by_feedback_type": {str(k): int(v) for k, v in by_feedback.items()},
            "by_primary_department": {str(k): int(v) for k, v in by_primary.items()},
            "top_issues": top_issues,
        }
