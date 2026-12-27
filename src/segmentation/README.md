# Customer segmentation (Module 5B)

Run from the repository root using Python 3.12 and the shared requirements.
Run tests with python -m unittest src.segmentation.test_segmentation.

Module 3 v1.0-clean is available in data/processed. The four raw synthetic feeds
exist but contain intentional errors. Training requires bank_churn_clean.parquet
and the cleaned transactions, monthly_app_usage and support_tickets parquet
tables. Check the final aggregate definitions against features.py before training.

Run notebooks/04_segmentation/01_customer_segmentation.ipynb to compare
K-Means solutions and profile customers. Use independent integration.
Churn is for descriptive comparisons only. The 2025 histories were simulated
conditional on static churn labels, so these comparisons cannot establish
future performance or the causal impact of a retention offer.

## Handoff

The executed notebook regenerates the three files in models. Its last cell
writes the artifacts. Review cluster IDs and persona text before retraining.
Use Python 3.12, scikit-learn 1.10.0, pandas 2.3.3, NumPy 2.5.5 and joblib 1.6.0
for this model. Classification owns the remaining churn settings and metrics.

    import joblib, pandas as pd
    model = joblib.load("models/segmentation_pipeline.joblib")
    rows = pd.read_csv("models/sample_customers.csv")
    segment_id = int(model.predict(rows[model.feature_names_in_].iloc[:1])[0])

Manifest limits follow the data dictionary. Missing min or max means no
fixed limit on that side. Recency accepts 0 to 365 days, including fractions.

Look up str(segment_id) in the manifest segments. Supply the six customer
aggregates from load_clean()[FEATURES] before scaling. Recency and frequency
exclude refunds and flagged near-duplicates. Use this definition for lookup.

| ID | Persona | Customers | Observed churn |
|---|---|---:|---:|
| 0 | Occasional digital | 3657 | 24.67% |
| 1 | Frequent digital | 4329 | 14.07% |
| 2 | Low-app | 2014 | 26.12% |

Overall churn was 20.37%. Silhouette of 0.243 suggests overlapping groups.
Use these profiles to test channel-specific outreach.

## Feature and algorithm comparison

Run python -m src.segmentation.benchmark from the repository root to reproduce
notebooks/04_segmentation/benchmark.csv. Use all 10,000 customers and fix K at
three to isolate the choice of inputs and algorithm. Exclude churn and ID.
Use the existing behavioral transformations and standardize the five Kaggle
attributes (balance, salary, age, product count, credit score). Hybrid combines
both blocks. Selected drops monthly ticket frequency because all three original
groups have median zero. Ward uses the highest-silhouette K-Means feature set.

Silhouette uses all rows here. Stability is mean adjusted Rand agreement
between the full partition and refits on three 80% subsets with preprocessing
held fixed. The notebook instead varies initialization seeds. Higher is better
except for Davies-Bouldin (DB). CH denotes Calinski-Harabasz.

| Inputs / method | Silhouette | DB | CH | Stability | Smallest share |
|---|---:|---:|---:|---:|---:|
| Kaggle / K-Means | 0.208 | 1.781 | 2142 | 0.999 | 21.67% |
| Original / K-Means | 0.205 | 1.646 | 2711 | 0.969 | 19.96% |
| Hybrid / K-Means | 0.113 | 2.368 | 1372 | 0.982 | 22.23% |
| RFM / K-Means | 0.288 | 1.177 | 6778 | 0.981 | 25.35% |
| Selected / K-Means | 0.243 | 1.439 | 3476 | 0.966 | 20.14% |
| RFM / Ward | 0.288 | 1.101 | 5730 | 0.285 | 9.30% |

RFM gives clear activity tiers (median recency 2.45, 7.36 and 37.10 days), but splits
the 1,996 original low-app customers across all three groups (329, 723, 944).
The Kaggle groups have similar median digital shares (75-76%). Hybrid retains
the channel distinction but has the weakest separation. Ward is unstable.

The final model uses Selected. Its six inputs preserve 9,930 of 10,000
original assignments with stable persona IDs. Ticket frequency remains in
benchmark preparation only. Monthly rates include eligible zero-activity months.
Recency uses the shared fractional recency_days without truncation.
Digital share counts app and web transactions before rounding. The sum of
the two rounded channel shares can differ by up to 0.0001. Trend compares average monthly
frequency in Q4 against previous eligible months. Use zero for missing prior
history and 365 days for no activity. Refresh model, manifest and sample together.
