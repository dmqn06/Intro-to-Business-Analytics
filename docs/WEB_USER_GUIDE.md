# Web Workbench User Guide (Non-Technical Edition)

Welcome to the **Digital Bank — Retention Workbench** (**Live App:** https://intro-to-business-analytics.streamlit.app/). This guide explains how to read every screen and chart in plain English — no data science, machine learning, or coding background required.

> **First-load tip:** Because the API runs on Render's free tier, it sleeps after 15 minutes of inactivity. If you are the first visitor after an idle window, allow **~45–60 seconds** for the backend to wake up (or click **Refresh Live Data** in the left sidebar once it loads).

---

## The Big Picture (15-Second Summary)

This web application helps retail banking teams answer **three everyday business questions**:

1. **Who is likely to leave the bank, and why?** *(Tab 1 — Customer Lookup & What-If)*
2. **Across our portfolio, whom should retention teams call first to protect the most deposits?** *(Tab 2 — Segment Strategy & Portfolio)*
3. **Is our prediction system still reliable today, or have customer habits shifted enough to require retraining?** *(Tab 3 & Tab 4 — Monitoring & Governance)*

### Traffic-Light Color Rules (Used Everywhere)
- **Green (`Low` / `OK`):** Healthy account or stable model performance — no urgent action needed.
- **Amber (`Medium` / `WARNING`):** Watch closely — moderate risk or early behavioral shift detected.
- **Red (`High` / `RETRAIN REQUIRED`):** Immediate attention needed — high likelihood of leaving or significant model drift.

> **Sidebar tip:** First-time visitors only need the **4 main tabs** across the top of the screen. You do **not** need to open `API Connection Settings` unless you are pointing the app to a different backend server.

---

## Reading Each Tab (Left to Right)

### Tab 1 — `Customer Lookup & What-If`
*For relationship managers and customer-care staff preparing for a retention call.*

1. **Filter & Select an Account (Top Row):**
   - Filter by **Risk Tier** (`High`, `Medium`, `Low`), **Market** (`France`, `Germany`, `Spain`), or **Customer Persona**.
   - Pick an account from **`Select Customer Account`** — accounts are automatically sorted from highest to lowest churn risk.
2. **Customer Snapshot & Risk Gauge (`Current Churn Risk`):**
   - The dial shows the estimated **probability that the customer will leave (0%–100%)**.
   - **`Decision Cutoff = 28%`:** The bank's operating threshold. Any account at or above **28%** is flagged **`Churn`** (needs retention outreach); below **28%** is marked **`Retain`**. Accounts above **65%** are highlighted as **High Risk (Red)**.
3. **Assessment Card (`Baseline Customer Assessment`):**
   - **Customer Persona & Retention Playbook:** Identifies the customer's behavioral profile (`C0`, `C1`, or `C2`) and recommends a tailored retention offer.
   - **Top Model Attributions (Exact LightGBM TreeSHAP):** Shows *why* the model gave that score:
     - **Red `+` items** push churn risk **up** (e.g., holding 3+ complex products, inactive account status).
     - **Green `-` items** pull churn risk **down** (e.g., consistent app logins or active engagement).
     - Larger `log-odds` magnitudes indicate stronger influence on this individual customer's score.
4. **What-If Retention Intervention Simulator:**
   - Click one of the quick-action buttons (**`Re-activate Account`**, **`Optimize to 2 Products`**, **`Boost Q4 Mobile Usage`**) or expand **`Customize Individual Behavioral & Account Parameters`** to test custom changes.
   - A before-and-after banner immediately shows how the predicted risk score changes.
   - *Important note:* This simulator reflects **model sensitivity to correlated historical patterns** (2025 data), not a guaranteed causal outcome in live banking operations.

---

### Tab 2 — `Segment Strategy & Portfolio`
*For branch leads and retention marketing teams allocating outreach budgets.*

1. **Executive KPI Row (Top 4 Cards):**
   - **`Lookup Portfolio`:** Total accounts loaded in the 3-segment bank lookup sample (`150` accounts).
   - **`High-Risk Accounts`:** Count and share of customers above the `65%` high-risk cutoff.
   - **`Churn-Flagged Balance`:** Gross EUR deposits held by accounts flagged at or above the `28%` cutoff.
   - **`Mean Churn Risk`:** Average churn probability across the loaded portfolio.
2. **Behavioral Customer Personas (`C0`, `C1`, `C2`):**
   - Groups customers into 3 behavioral segments based on transaction frequency, spending, digital channel mix, and app engagement:
     - **`C0` — Occasional digital customers** *(Elevated Churn Cohort)*
     - **`C1` — Frequent digital customers** *(Low Churn Cohort)*
     - **`C2` — Low-app customers** *(Elevated Churn Cohort)*
   - Each card summarizes segment size, average risk, flagged deposit exposure, and the segment's dedicated **Retention Playbook**.
   - *Note:* The cohort badge (`Elevated` vs. `Low Churn Cohort`) describes the **segment average**, whereas individual `High / Medium / Low` badges in Tab 1 describe a **single customer**.
3. **Portfolio Visuals (Middle Charts):**
   - **Left (`Risk Tier Mix by Customer Persona`):** Compares how many Low / Medium / High-risk accounts sit in each persona.
   - **Right (`Deposit Exposure vs. Churn Risk`):** Each bubble is one customer (horizontal = churn probability, vertical = deposit balance, size = balance). Focus first on the **top-right corner** — large balances with high churn risk.
4. **Priority Retention Call List & Batch CSV Scoring:**
   - Lists the **Top 15 accounts to call first**, ranked by **`Expected Loss (Bal x Prob, EUR)`** (= Account Balance × Churn Probability). Click **`Export Call List CSV`** to download a spreadsheet for outreach teams.
   - Scroll to **`Batch CSV Scoring`** to upload a new CSV file (up to 500 customer rows) and download scored predictions + segment summaries in one click.

---

### Tab 3 — `Drift & Performance Monitor`
*For operations, analytics, and risk leads checking whether the AI model is still healthy over time.*

> **Plain-English analogy:** Think of an ML model like a GPS map. If real-world customer behavior shifts rapidly (new mobile app, economic shock, competitor promotions), the old map becomes outdated. This tab acts as the **check-engine dashboard** for the model.

1. **Status Banner & 4 Health KPIs:**
   - Displays the latest overall verdict (**`OK`**, **`WARNING`**, or **`RETRAIN REQUIRED`**), the percentage of monitored features that shifted (`Latest Feature Drift`), baseline model accuracy (`ROC-AUC` & `F1`), and live API telemetry count.
2. **Trend Charts (Month 1 → Month 2 → Month 3):**
   - **Left (`Data Drift Share Over Time`):** Tracks what percentage of the 35 customer inputs changed significantly vs. the training baseline:
     - Crossing the **amber line (`25%`)** triggers **`WARNING`**.
     - Crossing the **red line (`40%`)** triggers **`RETRAIN REQUIRED`**.
   - **Right (`Model Performance Over Time`):** Tracks `ROC-AUC` and `F1` when real churn outcomes arrive. Falling below the red dashed line indicates unacceptable accuracy degradation and triggers **`RETRAIN REQUIRED`**.
   - The pre-loaded Q1 2026 demo illustrates a realistic lifecycle: **Month 1 `0% OK` → Month 2 `31.4% WARNING` → Month 3 `62.9% RETRAIN REQUIRED`**.
3. **Run Inspector & `Top Drifted Features` Chart:**
   - Use **`Select Monitoring Run`** to inspect any historical or newly uploaded period.
   - **`Top Drifted Features`** ranks which customer attributes shifted the most. Longer bars mean stronger statistical drift; anything to the right of the red dotted **`alpha = 0.01`** line represents a statistically significant shift rather than random noise.
   - Check **`Open Full Interactive Evidently 0.7.x HTML Report Inline`** to explore detailed per-feature distribution plots or download the standalone HTML audit report.
4. **Live Drift Evaluation Controls (Bottom Section):**
   - **`Run Live Traffic Drift Check`:** Checks accumulated live predictions from Tab 1 / API calls once at least `30` calls have been logged.
   - **`Download Sample Drifted Batch CSV`** + **`Upload New Production CSV Batch`:** Download a ready-to-test drifted CSV, upload it on the right, and click **`Run Evidently Check`** to watch a live monitoring audit execute in real time.

---

### Tab 4 — `Model Card & Governance`
*For executives, auditors, and reviewers checking transparency and operational rules.*

- **`Production Model Card`:** Summarizes the active models (`LightGBM_tuned` + `KMeans k=3`), held-out test scores (`n = 2,000`), and the `0.28` decision threshold.
- **`Automated Retraining Trigger Policy`:** Publishes the exact numeric rules governing `WARNING` and `RETRAIN REQUIRED` alerts.
- **Methodological Limitation Notice:** Transparently discloses that 2025 behavioral histories were backward-conditioned under a hypothetical Q1 2026 forecast horizon for academic/engineering validation.
- **`Inspect Active models/model_manifest.json`:** Expands the full machine-readable contract governing features, personas, and monitoring thresholds.

---

## Plain-English Glossary (6 Key Terms)

| Term on Screen | What It Means in Plain English |
| :--- | :--- |
| **Churn** | A customer closing their account or leaving the bank. |
| **Decision Cutoff (`28%`)** | The alert boundary: accounts at `>= 28%` are flagged for retention outreach. |
| **Persona (`C0` / `C1` / `C2`)** | One of 3 customer lifestyle/behavior groups based on transactions and mobile usage. |
| **Expected Loss (`EUR`)** | Estimated deposit money at risk (`Account Balance × Churn Probability`). |
| **Data Drift** | Incoming customer data no longer looks like the historical data used to train the model. |
| **ROC-AUC / F1 Score** | Model accuracy scores on a `0.0` to `1.0` scale (higher is better). |

---

## 2-Minute Guided Demo (4 Clicks)

Want to experience the full application in two minutes? Follow these four steps:

1. **Tab 1 (`Customer Lookup & What-If`):** Review the top high-risk customer's gauge and red `+` risk drivers, then click **`Optimize to 2 Products`** or **`Re-activate Account`** to see the score update live.
2. **Tab 2 (`Segment Strategy & Portfolio`):** Scan the 3 Persona cards and scroll to the **`Priority Retention Call List`** to see which high-balance accounts should be contacted first.
3. **Tab 3 (`Drift & Performance Monitor`):** Observe the Q1 progression (`OK → WARNING → RETRAIN REQUIRED`), then click **`Download Sample Drifted Batch CSV`**, upload that file on the right, and click **`Run Evidently Check`** to generate a live drift report.
4. **Tab 4 (`Model Card & Governance`):** Review the transparent retraining policy and methodological disclosure.
