"""Reusable rule-based customer segmentation helpers.

These are descriptive EDA segments, not a trained prediction model.
The default rule order is priority-based: the first matching rule wins.
"""

from typing import Optional

import pandas as pd


REQUIRED_SEGMENT_COLUMNS = [
    "active_member",
    "products_number",
    "balance",
    "tenure",
]


def segment_customer(row: pd.Series) -> str:
    """Assign one descriptive segment using the project's priority rules."""
    missing = [column for column in REQUIRED_SEGMENT_COLUMNS if column not in row.index]
    if missing:
        raise ValueError(f"Customer row is missing required columns: {missing}")

    if row["active_member"] == 0:
        return "Inactive Customers"
    if row["products_number"] >= 3:
        return "Multi-product Customers"
    if row["balance"] == 0:
        return "Zero-balance Customers"
    if row["tenure"] >= 7:
        return "Long-tenure Customers"
    return "Other Active Customers"


def add_customer_segment(
    df: pd.DataFrame,
    output_col: str = "customer_segment",
) -> pd.DataFrame:
    """Return a copy of df with a rule-based customer segment column."""
    missing = [column for column in REQUIRED_SEGMENT_COLUMNS if column not in df.columns]
    if missing:
        raise ValueError(f"DataFrame is missing required columns: {missing}")

    result = df.copy()
    result[output_col] = result.apply(segment_customer, axis=1)
    return result


def summarize_segments(
    df: pd.DataFrame,
    segment_col: str = "customer_segment",
    churn_col: str = "churn",
    customer_id_col: Optional[str] = "customer_id",
) -> pd.DataFrame:
    """Summarize customer count and churn rate for each segment."""
    required = [segment_col, churn_col]
    if customer_id_col is not None and customer_id_col in df.columns:
        required.append(customer_id_col)

    missing = [column for column in required if column not in df.columns]
    if missing:
        raise ValueError(f"DataFrame is missing required columns: {missing}")

    count_col = customer_id_col if customer_id_col in df.columns else churn_col
    result = (
        df.groupby(segment_col, dropna=False)
        .agg(
            customers=(count_col, "count"),
            churned=(churn_col, "sum"),
            churn_rate=(churn_col, "mean"),
        )
        .reset_index()
    )
    result["churn_rate_pct"] = result["churn_rate"] * 100
    return result.sort_values(
        "churn_rate", ascending=False
    ).reset_index(drop=True)
