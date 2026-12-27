from .features import FEATURES


def summarize(customers, labels):
    groups = customers.groupby(labels)
    profile = groups[FEATURES + ["age", "balance", "products_number", "tenure"]].median()
    profile["customers"] = groups.size()
    profile["share"] = profile.customers / len(customers)
    profile["churn_rate"] = groups.churn.mean()
    profile["churn_gap_pp"] = 100 * (profile.churn_rate - customers.churn.mean())
    return profile.rename_axis("segment_id")
