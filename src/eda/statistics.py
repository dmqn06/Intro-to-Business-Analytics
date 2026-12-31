"""Reusable descriptive-statistics helpers for the bank churn EDA project."""

from typing import Optional, Sequence

import pandas as pd


def _require_columns(df: pd.DataFrame, columns: Sequence[str]) -> None:
    missing = [column for column in columns if column not in df.columns]
    if missing:
        raise ValueError(f"DataFrame is missing required columns: {missing}")


def numeric_summary(
    df: pd.DataFrame,
    columns: Optional[Sequence[str]] = None,
) -> pd.DataFrame:
    """Return descriptive statistics for selected numeric columns."""
    if columns is None:
        selected = df.select_dtypes(include="number")
    else:
        _require_columns(df, columns)
        selected = df[list(columns)].select_dtypes(include="number")

    if selected.empty:
        raise ValueError("No numeric columns were selected.")

    return selected.describe().T


def categorical_summary(
    df: pd.DataFrame,
    columns: Sequence[str],
    include_missing: bool = True,
) -> pd.DataFrame:
    """Return count, unique-value count, and most frequent value per column."""
    _require_columns(df, columns)
    rows = []

    for column in columns:
        values = df[column]
        counts = values.value_counts(dropna=not include_missing)
        top_value = counts.index[0] if not counts.empty else None
        top_count = int(counts.iloc[0]) if not counts.empty else 0

        rows.append({
            "column": column,
            "count": int(values.count()),
            "missing": int(values.isna().sum()),
            "unique": int(values.nunique(dropna=True)),
            "top": top_value,
            "top_frequency": top_count,
        })

    return pd.DataFrame(rows)


def churn_rate_by_group(
    df: pd.DataFrame,
    group_col: str,
    churn_col: str = "churn",
    min_group_size: int = 1,
) -> pd.DataFrame:
    """Calculate customer count and churn rate for each group.

    Assumes churn is encoded as 1 for churned and 0 for retained.
    """
    _require_columns(df, [group_col, churn_col])

    result = (
        df.groupby(group_col, dropna=False)[churn_col]
        .agg(customers="size", churn_rate="mean")
        .reset_index()
    )
    result = result.loc[result["customers"] >= min_group_size].copy()
    result["churn_rate_pct"] = result["churn_rate"] * 100
    return result.sort_values("churn_rate", ascending=False).reset_index(drop=True)


def missing_value_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Return missing count and percentage for every column."""
    result = pd.DataFrame({
        "missing_count": df.isna().sum(),
        "missing_percentage": df.isna().mean() * 100,
    })
    return result.sort_values(
        "missing_count", ascending=False
    ).reset_index(names="column")
