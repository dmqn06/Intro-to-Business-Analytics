import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from .evaluate import compare
from .export import export
from .features import ALL_FEATURES, FEATURES, load_clean, prepare
from .profile import summarize
from .train import pipeline


class SegmentationTest(unittest.TestCase):
    def test_behavior(self):
        base = pd.DataFrame(dict(customer_id=[1, 2], churn=[0, 1], recency_days=[10.75, 365]))
        usage = pd.DataFrame(dict(customer_id=[1, 1, 2], month=["2025-09", "2025-12", "2025-12"],
                                  app_login_count=[2, 0, 0]))
        tx = pd.DataFrame(dict(customer_id=[1]*3, transaction_amount=[20, 500, -5],
                               transaction_timestamp=["2025-12-20", "2025-12-21", "2025-12-31"],
                               transaction_type=["purchase", "deposit", "refund"],
                               transaction_channel=["Mobile App", "Branch", "Branch"]))
        tx = pd.concat([tx, tx.iloc[[0]]], ignore_index=True)
        tx["is_suspected_duplicate"] = [False]*3 + [True]
        tickets = pd.DataFrame(dict(customer_id=[1], ticket_date=["2025-12-01"]))
        data = prepare(base, tx, usage, tickets)
        np.testing.assert_allclose(data[ALL_FEATURES], [[10.75, 1, 7.5, 1, .5, .5, 2],
                                                    [365, 0, 0, 0, 0, 0, 0]])
        with self.assertRaises(ValueError):
            prepare(base, tx, usage, tickets.assign(ticket_date="2026-01-01"))
        tx.loc[0, "transaction_timestamp"] = "2026-01-01"
        with self.assertRaises(ValueError):
            prepare(base, tx, usage, tickets)

    def test_clean_contract(self):
        data = load_clean()
        shared = pd.read_parquet("data/processed/bank_churn_clean.parquet").set_index("customer_id")
        shared = shared.loc[data.index]
        months = shared.eligible_months_2025
        pd.testing.assert_series_equal(data.recency_days, shared.recency_days)
        for feature, total in [("monthly_transactions", "tx_count_12m"),
                               ("monthly_net_spending", "net_spending"),
                               ("monthly_app_logins", "app_logins_12m"),
                               ("monthly_tickets", "ticket_count_12m")]:
            np.testing.assert_allclose(data[feature], shared[total] / months)
        trend = shared.tx_count_q4 / 3 - shared.tx_count_q1q3 / (months - 3)
        np.testing.assert_allclose(data.transaction_trend, trend.where(months > 3, 0))
        # Each shared channel fraction is rounded to four decimals.
        np.testing.assert_allclose(data.digital_share,
                                   shared.mobile_app_tx_share + shared.internet_banking_tx_share,
                                   atol=0.0001, rtol=1e-12)

    def test_handoff(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            with self.assertRaises(FileNotFoundError):
                load_clean(folder)
            template = shutil.copy("models/model_manifest.template.json", folder)
            rng = np.random.default_rng(42)
            data = pd.DataFrame(rng.random((200, len(FEATURES))), columns=FEATURES)
            data.index.name = "customer_id"
            for item in json.loads(Path(template).read_text())["features"]:
                data[item["name"]] = 1
            data["churn"] = rng.integers(2, size=len(data))
            self.assertNotIn("monthly_tickets", FEATURES)
            x = data[FEATURES]
            self.assertTrue(np.isfinite(compare(x, [2, 3])).all().all())
            model = pipeline(3).fit(x)
            labels = model.predict(x)
            stats = summarize(data, labels)
            self.assertAlmostEqual(stats.share @ stats.churn_rate, data.churn.mean())
            personas = {str(i): dict(persona_name=str(i), description="test",
                                     recommended_action="test") for i in range(3)}
            export(model, data, personas, folder)
            manifest = json.loads((folder / "model_manifest.json").read_text())
            fields = {f["name"]: f for f in manifest["features"]}
            self.assertEqual(fields["recency_days"]["min"], 0)
            self.assertEqual(fields["recency_days"]["max"], 365)
            self.assertEqual(fields["monthly_app_logins"]["max"], 200)
            self.assertNotIn("max", fields["monthly_transactions"])
            self.assertNotIn("min", fields["transaction_trend"])
            sample = pd.read_csv(folder / "sample_customers.csv", index_col="customer_id")
            self.assertEqual(len(sample), 150)
            self.assertNotIn("churn", sample)
            self.assertEqual(set(model.predict(sample)), set(range(3)))
            subprocess.run([sys.executable, "-c", """
import joblib, pandas as pd, numpy as np
m = joblib.load('segmentation_pipeline.joblib')
x = pd.read_csv('sample_customers.csv')
assert m.predict(x.iloc[:1])[0] == m.predict(x)[0]
np.testing.assert_array_equal(m.predict(x), """ + str(labels[sample.index].tolist()) + ")"],
                           cwd=folder, check=True)
