"""Load and save review datasets (CSV or JSON Lines).

Expected columns (only ``text`` is mandatory):

=====================  =====================================================
``text``               the review text
``rating``             1-5 rating implied by the text (training target)
``stars_given``        the star rating attached to the review (optional)
``feedback_type``      positive / negative / mixed
``departments``        list, or pipe-separated string ("Product|Delivery")
``primary_department`` single department
``issues``             list, or pipe-separated issue keys
=====================  =====================================================
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

LIST_COLUMNS = ("departments", "issues")


def split_labels(value) -> list[str]:
    """Turn ``"a|b"``, ``["a", "b"]`` or NaN into a clean list."""
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        return [str(v).strip() for v in value if str(v).strip()]
    if isinstance(value, float) and pd.isna(value):
        return []
    return [v.strip() for v in str(value).split("|") if v.strip()]


def load_reviews(path: str | Path, text_column: str = "text") -> pd.DataFrame:
    """Read a CSV / JSONL file and normalise the label columns."""
    path = Path(path)
    if path.suffix in {".jsonl", ".json"}:
        df = pd.read_json(path, lines=path.suffix == ".jsonl")
    else:
        df = pd.read_csv(path)
    if text_column != "text":
        df = df.rename(columns={text_column: "text"})
    if "text" not in df.columns:
        raise ValueError(f"{path} has no '{text_column}' column; found {list(df.columns)}")
    df = df[df["text"].notna()].copy()
    df["text"] = df["text"].astype(str)
    for col in LIST_COLUMNS:
        if col in df.columns:
            df[col] = df[col].apply(split_labels)
    for col in ("rating", "stars_given"):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").astype("Int64")
    return df.reset_index(drop=True)


def save_reviews(df: pd.DataFrame, path: str | Path) -> None:
    """Write a dataset; list columns are pipe-joined for CSV."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    out = df.copy()
    if path.suffix == ".jsonl":
        out.to_json(path, orient="records", lines=True, force_ascii=False)
        return
    for col in LIST_COLUMNS:
        if col in out.columns:
            out[col] = out[col].apply(lambda v: "|".join(v) if isinstance(v, (list, tuple)) else v)
    out.to_csv(path, index=False)
