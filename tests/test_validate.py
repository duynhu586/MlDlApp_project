"""Unit tests for Pandera raw dataset validation."""

from __future__ import annotations

import pandas as pd
import pandera.pandas as pa
import pytest

from src.validate import validate_dataframe

ALLOWED = ["business", "entertainment", "politics", "sport", "tech"]


def _valid_df(n: int = 10) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "category": [ALLOWED[i % len(ALLOWED)] for i in range(n)],
            "text": [f"Sample news article body number {i} about topic." for i in range(n)],
        }
    )


def test_validate_dataframe_passes_valid_data() -> None:
    df = _valid_df(12)
    summary = validate_dataframe(df, allowed_categories=ALLOWED, min_rows=5)
    assert summary["status"] == "PASSED"
    assert summary["row_count"] == 12


def test_validate_dataframe_rejects_unknown_label() -> None:
    df = _valid_df(10)
    df.loc[0, "category"] = "unknown_topic"
    with pytest.raises(pa.errors.SchemaErrors):
        validate_dataframe(df, allowed_categories=ALLOWED, min_rows=5)


def test_validate_dataframe_rejects_empty_text() -> None:
    df = _valid_df(10)
    df.loc[3, "text"] = "   "
    with pytest.raises(pa.errors.SchemaErrors):
        validate_dataframe(df, allowed_categories=ALLOWED, min_rows=5)


def test_validate_dataframe_rejects_missing_values() -> None:
    df = _valid_df(10)
    df.loc[2, "text"] = None
    with pytest.raises(pa.errors.SchemaErrors):
        validate_dataframe(df, allowed_categories=ALLOWED, min_rows=5)
