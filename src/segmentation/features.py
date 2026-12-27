from pathlib import Path

import numpy as np
import pandas as pd

ID = "customer_id"
ALL_FEATURES = ["recency_days", "monthly_transactions", "monthly_net_spending",
            "monthly_app_logins", "monthly_tickets", "digital_share", "transaction_trend"]


FEATURES = [name for name in ALL_FEATURES if name != "monthly_tickets"]


def load_clean(folder=Path("data/processed")):
    names = ["bank_churn_clean", "transactions", "monthly_app_usage", "support_tickets"]
    paths = [folder / f"{name}.parquet" for name in names]
    missing = [p.name for p in paths if not p.exists()]
    if missing:
        raise FileNotFoundError(f"Awaiting Module 3 clean data in {folder}: {missing}")
    return prepare(*(pd.read_parquet(p) for p in paths))


def prepare(customers, tx, usage, tickets):
    base = customers.set_index(ID, verify_integrity=True)
    if base.index.hasnans or not base.churn.isin([0, 1]).all():
        raise ValueError("Invalid customer ID or churn")
    for table in (usage, tx, tickets):
        if not table[ID].isin(base.index).all():
            raise ValueError("Unknown customer")
    panel = usage.set_index([ID, "month"], verify_integrity=True)
    dates = pd.to_datetime(tx.transaction_timestamp)
    if not dates.dt.year.eq(2025).all():
        raise ValueError("Transactions outside observation window")
    months = pd.PeriodIndex(usage.month, freq="M")
    if not (months.year == 2025).all() or usage.app_login_count.isna().any():
        raise ValueError("Invalid app usage panel")
    exposure = panel.groupby(level=0).size()
    if not exposure.index.sort_values().equals(base.index.sort_values()):
        raise ValueError("Missing customer usage")
    if not pd.to_datetime(tickets.ticket_date).dt.year.eq(2025).all():
        raise ValueError("Tickets outside observation window")
    tx = tx.loc[~tx.is_suspected_duplicate].copy()
    dates = dates.loc[tx.index]
    events = tx.assign(month=dates.dt.strftime("%Y-%m"))
    if not pd.MultiIndex.from_frame(events[[ID, "month"]]).isin(panel.index).all():
        raise ValueError("Transaction outside eligible months")
    active = events[events.transaction_type != "refund"]
    counts = active.groupby([ID, "month"]).size().reindex(panel.index, fill_value=0)
    # Compare Q4 eligible months with earlier months.
    recent = counts.index.get_level_values("month") >= "2025-10"
    trend = counts[recent].groupby(level=0).mean() - counts[~recent].groupby(level=0).mean()
    spend = events[events.transaction_type.isin(["purchase", "refund"])]
    digital = active.transaction_channel.isin(["Mobile App", "Internet Banking"])
    out = pd.DataFrame(index=base.index)
    out["recency_days"] = base.recency_days
    if not out.recency_days.between(0, 365).all():
        raise ValueError("Invalid shared recency")
    out["monthly_transactions"] = counts.groupby(level=0).mean()
    out["monthly_net_spending"] = spend.groupby(ID).transaction_amount.sum().reindex(
        base.index, fill_value=0).round(2) / exposure
    out["monthly_app_logins"] = panel.app_login_count.groupby(level=0).mean()
    out["monthly_tickets"] = tickets.groupby(ID).size().reindex(base.index, fill_value=0) / exposure
    out["digital_share"] = digital.groupby(active[ID]).mean().reindex(base.index, fill_value=0)
    out["transaction_trend"] = trend.reindex(base.index).fillna(0)
    if not np.isfinite(out).all().all() or (out[ALL_FEATURES[:-1]] < 0).any().any():
        raise ValueError("Invalid behavioral aggregates")
    return base.drop(columns=ALL_FEATURES, errors="ignore").join(out)
