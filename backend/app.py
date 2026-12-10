"""FastAPI backend: analyse a review with the trained model and store it in MySQL.

Endpoints
---------
``GET  /``                  the frontend (``frontend/index.html``)
``POST /api/reviews``       analyse ``{"text": ..., "stars": 1-5 | null}``, save it, return the analysis
``GET  /api/reviews``       most recent saved reviews (``?limit=20&offset=0``)
``GET  /api/reviews/{id}``  one saved review with its full analysis
``GET  /api/stats``         totals by feedback type, primary department and issue
``GET  /api/health``        model and database status
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator
from sqlalchemy.exc import SQLAlchemyError

from review_nlp.models import ReviewAnalyzer

from .db import ReviewStore

log = logging.getLogger("review_backend")

FRONTEND_DIR = Path(__file__).resolve().parent.parent / "frontend"
MAX_REVIEW_CHARS = 5000


class ReviewIn(BaseModel):
    text: str = Field(..., min_length=1, max_length=MAX_REVIEW_CHARS, description="The review as the customer wrote it.")
    stars: int | None = Field(None, ge=1, le=5, description="Stars the customer gave, if known.")

    @field_validator("text")
    @classmethod
    def not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("the review is empty")
        return value.strip()


def create_app(model: ReviewAnalyzer, store: ReviewStore) -> FastAPI:
    """Build the API around an already loaded model and an open store."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        log.info("Database: %s (%d reviews stored)", store.describe(), store.count())
        yield
        store.engine.dispose()

    app = FastAPI(
        title="Customer Review Analyzer",
        description="Rating, department, feedback type and issues for customer reviews, stored in MySQL.",
        version=getattr(model, "version", "1"),
        lifespan=lifespan,
    )
    app.state.model = model
    app.state.store = store

    @app.post("/api/reviews", status_code=201)
    async def analyze_and_store(review: ReviewIn) -> dict[str, Any]:
        analysis = await run_in_threadpool(model.analyze, review.text, review.stars)
        try:
            saved = await run_in_threadpool(store.save, analysis, getattr(model, "version", None))
        except SQLAlchemyError as exc:
            log.exception("Could not save the review")
            raise HTTPException(status_code=503, detail=f"The analysis worked but saving to the database failed: {exc.__class__.__name__}") from exc
        return {"id": saved["id"], "created_at": saved["created_at"], "analysis": _public(analysis)}

    @app.get("/api/reviews")
    async def list_reviews(limit: int = Query(20, ge=1, le=200), offset: int = Query(0, ge=0)) -> dict[str, Any]:
        items = await run_in_threadpool(store.recent, limit, offset)
        return {"items": items, "limit": limit, "offset": offset}

    @app.get("/api/reviews/{review_id}")
    async def get_review(review_id: int) -> dict[str, Any]:
        item = await run_in_threadpool(store.get, review_id)
        if item is None:
            raise HTTPException(status_code=404, detail="No saved review with that id")
        return item

    @app.get("/api/stats")
    async def stats() -> dict[str, Any]:
        return await run_in_threadpool(store.stats)

    @app.get("/api/health")
    async def health() -> dict[str, Any]:
        try:
            stored = await run_in_threadpool(store.count)
            db_status = "ok"
        except SQLAlchemyError as exc:
            stored, db_status = None, f"error: {exc.__class__.__name__}"
        return {
            "status": "ok" if db_status == "ok" else "degraded",
            "model_version": getattr(model, "version", None),
            "database": store.describe(),
            "database_status": db_status,
            "stored_reviews": stored,
        }

    if FRONTEND_DIR.is_dir():
        app.mount("/static", StaticFiles(directory=FRONTEND_DIR), name="static")

        @app.get("/", include_in_schema=False)
        async def index() -> FileResponse:
            return FileResponse(FRONTEND_DIR / "index.html")

    return app


def _public(analysis: dict[str, Any]) -> dict[str, Any]:
    """The analysis as returned to the browser (JSON-safe, without repeated text)."""
    from .db import _json_safe

    out = _json_safe(analysis)
    out.pop("text", None)
    return out
