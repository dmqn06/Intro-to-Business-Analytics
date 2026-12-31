"""Reusable visualization helpers for the bank customer churn EDA project.

All plotting functions return ``(fig, axes)`` and optionally save a PNG image.
The functions expect a pandas DataFrame and do not modify the input data.
"""

from pathlib import Path
from typing import Optional, Sequence, Union

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


PathLike = Union[str, Path]


def _save_figure(fig, save_path: Optional[PathLike], dpi: int = 300) -> None:
    """Save a figure when ``save_path`` is provided."""
    if save_path is None:
        return

    output_path = Path(save_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=dpi, bbox_inches="tight", facecolor="white")


def _require_columns(df: pd.DataFrame, columns: Sequence[str]) -> None:
    """Raise a readable error when required columns are missing."""
    missing = [column for column in columns if column not in df.columns]
    if missing:
        raise ValueError(f"DataFrame is missing required columns: {missing}")


def plot_churn_distribution(
    df: pd.DataFrame,
    churn_col: str = "churn",
    save_path: Optional[PathLike] = None,
    dpi: int = 300,
):
    """Plot customer counts and proportions for retained/churned customers."""
    _require_columns(df, [churn_col])

    labels = {0: "Retained", 1: "Churned"}
    status = df[churn_col].map(labels).fillna(df[churn_col].astype(str))
    counts = status.value_counts().reindex(["Retained", "Churned"]).dropna()

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].bar(counts.index, counts.values)
    axes[0].set_title("Customer Count by Churn Status")
    axes[0].set_ylabel("Customers")
    for index, value in enumerate(counts.values):
        axes[0].text(index, value, f"{value:,}", ha="center", va="bottom")

    axes[1].pie(
        counts.values,
        labels=counts.index,
        autopct="%1.1f%%",
        startangle=90,
    )
    axes[1].set_title("Customer Distribution")

    fig.tight_layout()
    _save_figure(fig, save_path, dpi)
    return fig, axes


def plot_churn_rate_by_attributes(
    df: pd.DataFrame,
    attributes: Sequence[str] = (
        "country", "gender", "products_number", "active_member"
    ),
    churn_col: str = "churn",
    min_group_size: int = 30,
    save_path: Optional[PathLike] = None,
    dpi: int = 300,
):
    """Plot churn rate (%) for selected categorical/account attributes."""
    _require_columns(df, [churn_col])
    columns = [column for column in attributes if column in df.columns]
    if not columns:
        raise ValueError("None of the requested attribute columns exist in df.")

    ncols = 2
    nrows = (len(columns) + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(13, 4.5 * nrows), squeeze=False)
    flat_axes = axes.flatten()

    for ax, column in zip(flat_axes, columns):
        summary = (
            df.groupby(column, dropna=False)[churn_col]
            .agg(customers="size", churn_rate="mean")
            .reset_index()
        )
        summary = summary.loc[summary["customers"] >= min_group_size].copy()
        summary["churn_rate_pct"] = summary["churn_rate"] * 100

        labels = summary[column].astype("string").fillna("Missing").tolist()
        bars = ax.bar(labels, summary["churn_rate_pct"])
        ax.set_title(f"Churn Rate by {column}")
        ax.set_ylabel("Churn rate (%)")
        ax.tick_params(axis="x", rotation=20)
        ax.bar_label(bars, fmt="%.1f%%", padding=2)

    for ax in flat_axes[len(columns):]:
        ax.set_visible(False)

    fig.tight_layout()
    _save_figure(fig, save_path, dpi)
    return fig, axes


def plot_behavior_metrics_by_churn(
    df: pd.DataFrame,
    metrics: Sequence[str] = (
        "tx_count_12m", "net_spending", "app_logins_12m", "ticket_count_12m"
    ),
    churn_col: str = "churn",
    save_path: Optional[PathLike] = None,
    dpi: int = 300,
):
    """Compare selected behavioral metrics across churn classes with boxplots."""
    _require_columns(df, [churn_col])
    columns = [column for column in metrics if column in df.columns]
    if not columns:
        raise ValueError("None of the requested behavioral metric columns exist in df.")

    ncols = 2
    nrows = (len(columns) + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(13, 4.5 * nrows), squeeze=False)
    flat_axes = axes.flatten()

    for ax, column in zip(flat_axes, columns):
        sns.boxplot(data=df, x=churn_col, y=column, ax=ax)
        ax.set_title(f"{column} by Churn Status")
        ax.set_xlabel(f"{churn_col} (0 = Retained, 1 = Churned)")

    for ax in flat_axes[len(columns):]:
        ax.set_visible(False)

    fig.tight_layout()
    _save_figure(fig, save_path, dpi)
    return fig, axes


def plot_transaction_channel_share_by_churn(
    df: pd.DataFrame,
    channel_columns: Sequence[str] = (
        "mobile_app_tx_share",
        "internet_banking_tx_share",
        "atm_tx_share",
        "branch_tx_share",
    ),
    churn_col: str = "churn",
    save_path: Optional[PathLike] = None,
    dpi: int = 300,
):
    """Plot mean transaction-channel shares for retained and churned customers."""
    _require_columns(df, [churn_col])
    columns = [column for column in channel_columns if column in df.columns]
    if not columns:
        raise ValueError("No recognized transaction-channel share columns found.")

    summary = (
        df.groupby(churn_col)[columns]
        .mean()
        .T
        .rename(columns={0: "Retained", 1: "Churned"})
    )

    ax = summary.plot(kind="bar", figsize=(11, 5))
    fig = ax.get_figure()
    ax.set_title("Average Transaction Channel Share by Churn Status")
    ax.set_ylabel("Average transaction share")
    ax.set_xlabel("Channel")
    ax.tick_params(axis="x", rotation=25)
    fig.tight_layout()

    _save_figure(fig, save_path, dpi)
    return fig, ax


def plot_rfm_segment_analysis(
    rfm_summary: pd.DataFrame,
    segment_col: str = "RFM_segment",
    customer_count_col: str = "customers",
    churn_rate_col: str = "churn_rate_pct",
    save_path: Optional[PathLike] = None,
    dpi: int = 300,
):
    """Plot customer counts and churn rates by RFM segment.

    ``rfm_summary`` must contain one row per segment and a churn-rate column
    expressed as a percentage (0-100).
    """
    _require_columns(
        rfm_summary,
        [segment_col, customer_count_col, churn_rate_col],
    )

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    segment_labels = rfm_summary[segment_col].astype("string").fillna("Missing").tolist()
    axes[0].bar(segment_labels, rfm_summary[customer_count_col])
    axes[0].set_title("Customers by RFM Segment")
    axes[0].set_ylabel("Customers")
    axes[0].tick_params(axis="x", rotation=20)

    axes[1].bar(segment_labels, rfm_summary[churn_rate_col])
    axes[1].set_title("Churn Rate by RFM Segment")
    axes[1].set_ylabel("Churn rate (%)")
    axes[1].tick_params(axis="x", rotation=20)

    fig.tight_layout()
    _save_figure(fig, save_path, dpi)
    return fig, axes
