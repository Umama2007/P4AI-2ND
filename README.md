# Fine Radar — Detroit Blight Ticket Payment Prediction

An end-to-end `scikit-learn` machine learning project and interactive web dashboard that predicts whether a Detroit blight ticket will be paid on time, helping city officials prioritize tickets that are **least likely to be paid**.

> **Scope note (Post-Hearing Tool):** Fine Radar is framed as a **post-hearing enforcement prioritization tool**. Its main result (**holdout ROC-AUC `0.7820`**, `AP 0.4526`) uses `late_fee` and `disposition`, which are recorded after the hearing — not on Day 0. For **at-issuance (Day-0)** prioritization without those fields, our issuance-time ablation drops to **holdout ROC-AUC `0.6606`** (`AP 0.1384`, a **`-0.1213`** ROC-AUC gap). Both numbers are reported together below.

---

## 1. The Problem

The City of Detroit issues hundreds of thousands of blight violation tickets each year. Only about **7%** of historical tickets are paid on time, creating severe class imbalance. By ranking new tickets from least likely to most likely to be paid (`priority_rank = 1` reviewed first), city staff can focus outreach, payment plans, and enforcement resources where they are needed most.

---

## 2. Project Structure

```text
fine-radar/
├── data/raw/              # Raw CSVs (gitignored — see download instructions below)
├── notebooks/             # Optional EDA notebooks
├── src/fine_radar/
│   ├── data.py            # Loading, merging lat/lon, dropping unlabeled rows, chronological split
│   ├── features.py        # Custom target-free feature engineering & frequency encoder
│   ├── pipeline.py        # Single end-to-end scikit-learn Pipeline builder
│   ├── train.py           # TimeSeriesSplit RandomizedSearchCV, single final evaluation, joblib save
│   ├── evaluate.py        # Metrics table, ROC/PR/CM/calibration/permutation-importance charts & JSON
│   └── predict.py         # Priority-ranked predictions for test.csv
├── tests/                 # pytest suite (features, leakage checks, end-to-end pipeline, joblib reload)
├── app/
│   ├── main.py            # FastAPI backend API & static file server
│   └── static/            # Responsive HTML/CSS/JS frontend with Plotly interactive charts
├── outputs/               # Saved evaluation charts, JSON artifacts, metrics table, predictions.csv
├── models/                # Saved joblib pipelines & training metadata
├── pyproject.toml
├── requirements.txt
├── .gitignore
└── README.md
```

---

## 3. Data Setup

Raw data files are **not committed to git** (ignored via `.gitignore`). Download the four Detroit Blight Ticket Compliance files and place them in `data/raw/`:

- `data/raw/train.csv` (~160,000 labeled historical tickets, 2004–2011; rows with missing `compliance` are dropped)
- `data/raw/test.csv` (unlabeled newer tickets, 2012–2016)
- `data/raw/addresses.csv` (maps `ticket_id` → `address`)
- `data/raw/latlons.csv` (maps `address` → `lat`, `lon`)

**Sources:**
- [Detroit Open Data Portal](https://data.detroitmi.gov/)
- Public course mirror (University of Michigan *Applied Machine Learning in Python*):
  `https://github.com/ycchen00/Applied-Machine-Learning-in-Python` (`train.csv`, `test.csv`, `addresses.csv`, `latlons.csv`)
- Kaggle: [Detroit Blight Ticket Compliance](https://www.kaggle.com/c/detroit-blight-ticket-compliance)

---

## 4. Install & Run Locally

No paid cloud service or hosted-only dependency is required. Run everything locally on your laptop:

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. (Optional) Verify data loading and chronological split
python -m fine_radar.data

# 3. Train, tune with TimeSeriesSplit CV, save models, and run single final evaluation
python -m fine_radar.train

# 4. Generate priority-ranked predictions for test.csv
python -m fine_radar.predict

# 5. Launch the interactive web dashboard
python -m app.main
# Open http://127.0.0.1:8000 in your browser
```

To re-run evaluation charts from the saved models without retraining:

```bash
python -m fine_radar.evaluate
```

To run tests and code quality checks:

```bash
python -m pytest -v
python -m black src app tests
python -m ruff check src app tests
```

---

## 5. Evaluation Design (Leakage-Free)

To simulate real-world future deployment and avoid time-travel bias:

1. **Outcome-leaking columns removed:** Columns only present in `train.csv` that reveal payment outcomes (`payment_amount`, `balance_due`, `payment_date`, `payment_status`, `collection_status`, `compliance_detail`) are explicitly dropped before modeling.
2. **Safe location merge:** `addresses.csv` and `latlons.csv` are merged using `ticket_id` and `address` (no target information).
3. **Unlabeled rows dropped:** Rows where `compliance` is missing (found not responsible) are removed.
4. **Chronological 80/20 split:** Tickets are sorted by `ticket_issued_date`. The **oldest 80%** is used for model selection and hyperparameter tuning; the **newest 20%** is held out and scored **exactly once** at the very end.
5. **Time-aware CV:** `RandomizedSearchCV` uses `sklearn.model_selection.TimeSeriesSplit(n_splits=5)` inside the oldest 80%, so each fold trains on older tickets and validates on newer ones.
6. **Single `Pipeline`:** All imputation, custom feature engineering, target-free encoding, and scaling (linear model only) live inside a single `sklearn.pipeline.Pipeline`, ensuring imputers, encoders, and scalers fit **only** on training folds.
7. **Imbalance-aware metrics:** Because only ~7% of tickets are paid on time, **ROC-AUC** is the primary metric, paired with **Average Precision (PR-AUC)**, **Precision**, **Recall**, and **F1** at a fixed decision threshold chosen from 5-fold `TimeSeriesSplit` out-of-fold predictions on the oldest 80% and applied unchanged to the newest 20%.

---

## 6. Pipeline & Models

A single `Pipeline` (`features` → `preprocess` → `model`):

1. **`BlightFeatureEngineer` (custom stateless transformer):**
   - `days_to_hearing` & `has_hearing_date` (handles missing hearing dates)
   - `issue_year`, `issue_month`, `issue_dayofweek`
   - `fine_amount`, `late_fee`, `discount_amount`, `admin_fee`, `state_fee`, `clean_up_cost`, `judgment_amount`, and computed `total_fee`
   - Geographic coordinates `lat` and `lon`
   - Grouped low-cardinality categoricals (`grafitti_status`, `country_group`, `state_group`)
2. **`ColumnTransformer`:**
   - Numeric: median imputation (`StandardScaler` for `LogisticRegression` only)
   - Low-cardinality categoricals: constant `"missing"` imputation + `OneHotEncoder(handle_unknown="ignore")`
   - High-cardinality categoricals (`agency_name`, `violation_code`, `disposition`, `inspector_name`): constant `"missing"` imputation + target-free `FrequencyEncoder` (`StandardScaler` for `LogisticRegression` only)
3. **Models compared (with `random_state=42`):**
   - `LogisticRegression(class_weight="balanced")` — simple baseline
   - `HistGradientBoostingClassifier` — stronger non-linear model

---

## 7. Interactive Web UI (Why FastAPI + Static Dashboard?)

We chose **FastAPI** serving a lightweight, responsive HTML/CSS/JS frontend with **Plotly.js** instead of Streamlit because:
- It gives complete control over modern dashboard layout, light/dark mode theming, rounded cards, smooth hover states, and clean error handling (never exposing raw stack traces).
- Every interactive chart dynamically adapts to light/dark mode with rich hover tooltips.
- The API (`/api/predict`, `/api/queue`, `/api/overview`, `/api/download/predictions`) cleanly separates serving logic from UI rendering.

### Dashboard Sections
- **Overview:** Headline KPI cards (ROC-AUC, PR-AUC, F1, holdout size, paid rate, high-risk queue count), test-set risk distribution chart, and chronological split timeline.
- **Model Comparison:** Metrics table comparing both models, interactive ROC curve, Precision-Recall curve, Confusion Matrix heatmap with threshold rationale, and Calibration plot — each with plain-English explanations.
- **Feature Insights:** Interactive Top 20 **permutation importance** chart (computed on the held-out set, not impurity importance) and searchable plain-language feature guide.
- **Predict Ticket:** Form with realistic presets, loading spinner, animated probability gauge & progress bar, total fee calculation, and risk tier badge.
- **Priority Queue:** Sortable, searchable, risk-filterable table of `test.csv` predictions with Rank 1 (least likely to be paid) at the top, pagination, and one-click CSV download.

---

## 8. Results Summary

**CV results are the primary evidence** for model selection. The newest 20% holdout (`31,976` tickets, `6.49%` paid on time) was inspected several times during debugging, so it serves as a final check rather than a strictly untouched single-look test.

Each model's decision threshold is the **cutoff that maximized F1 on older tickets** (computed from 5-fold `TimeSeriesSplit` out-of-fold predictions on the oldest 80%, `127,904` tickets) and was **applied unchanged** to the newer 20% holdout:

| Model | CV ROC-AUC | Holdout ROC-AUC | Avg Precision | Precision | Recall | F1 | CV Threshold |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **HistGradientBoosting** *(Winner)* | **0.7930 ± 0.0385** | **0.7820** | **0.4526** | **0.8991** | 0.2746 | **0.4207** | 0.3743 |
| Logistic Regression (balanced) | 0.7714 ± 0.0408 | 0.7577 | 0.2635 | 0.2808 | **0.5010** | 0.3599 | 0.4907 |

- *Threshold shift note:* The older 80% period had a higher paid rate (`7.44%` vs `6.49%` on the newer 20%), which is **consistent with** the higher `HistGradientBoosting` cutoff (`0.3743`) trading lower recall for higher precision (`0.8991`) on the newer holdout.
- *CV variance & time drift:* The `TimeSeriesSplit` ROC-AUC spread is sizable (`± 0.0385` for HGB, `± 0.0408` for Logistic Regression), so report the spread alongside the mean. The holdout ROC-AUC (`0.7820`) sits slightly below the CV mean (`0.7930`), which is expected from time drift.
- *Ranking & precision/recall trade-off:* The model's main value is **ranking**. At the fixed CV cutoff (`0.3743`), it is conservative (**precision `0.8991`, recall `0.2746`**): a city can use it to flag tickets with high confidence of nonpayment, though it misses most paid tickets.
- *Logistic Regression probabilities:* Because `class_weight="balanced"` reweights the rare paid class, `LogisticRegression` probabilities are pushed well above the true ~7% paid rate (calibration curve reaches ~0.8 predicted vs ~0.31 observed). Use its probabilities for **ranking and threshold comparison only**, not as calibrated estimates. Use **`HistGradientBoosting`** for probabilities.
- *Permutation importance note:* Computed on the holdout set **after** model selection, so it is **descriptive reporting only** — not a basis for selecting features. On the holdout, `days_to_hearing` (`0.0037 ± 0.0046`) has an error bar crossing zero, so it is not a reliable standalone signal.
- *Earlier holdout-selected run:* Prior to moving threshold selection into CV, choosing thresholds directly on the holdout gave cutoffs of `0.2398` (HGB, holdout F1 `0.4371`) and `0.6063` (Logistic Regression, holdout F1 `0.3903`). Moving threshold selection to CV folds removed that holdout peek while leaving ranking metrics (`ROC-AUC`, `AP`) unchanged.

`outputs/predictions.csv` contains **61,001** priority-ranked predictions for `test.csv` (probability range `0.0021` to `0.9962`, mean `0.1342`, `priority_rank = 1` least likely to be paid).

### Data Audit: `late_fee` & Zero-Importance Columns

- **`late_fee` & `disposition` (post-hearing model caveat):** Although both columns are present in `test.csv`, presence in the file does not mean they were known at ticket issuance. `late_fee` (10% statutory fee) tracks `disposition` almost one-to-one (`99.6%` of `Responsible by Default` rows have `late_fee > 0` vs `3.2%` of `Responsible by Admission`), and paid-on-time rates differ sharply (`36.24%` when `late_fee == 0` vs `4.15%` when `late_fee > 0`). **The model is a post-hearing model.** `late_fee` and `disposition` are recorded after issuance, so the model **cannot be used on Day 0**. An issuance-time model would need both removed.
- **Issuance-time ablation (`python -m fine_radar.ablation`):** Generated directly by code in [src/fine_radar/ablation.py](src/fine_radar/ablation.py) (run in the same session as `train_and_evaluate` and `generate_predictions`, producing `ablation_results.json` with no hand edits). Using the exact same fixed `HistGradientBoosting` hyperparameters and 5-fold `TimeSeriesSplit` CV cutoff (never tuned on the holdout), dropping `late_fee`, `disposition`, `judgment_amount`, `total_fee` (confirmed to include `late_fee`), and the constant columns (`admin_fee`, `state_fee`, `clean_up_cost`, `grafitti_status`, `country_group`) drops performance from **Holdout ROC-AUC `0.7820` (`AP 0.4526`)** to **`0.6606` (`AP 0.1384`)** — a **`-0.1213` ROC-AUC** (`0.78196 - 0.66065 = 0.12131`; `-0.3142` AP) drop (`CV ROC-AUC 0.6584 ± 0.0516`). At its fixed CV cutoff (`0.6229`), **recall is `0.0188` (~`39` true positives out of `2,076` paid tickets)** and **precision is `0.8864` (~`44` flagged tickets out of `31,976` holdout tickets)** — far too few flagged rows for threshold metrics to be stable; compare the two models using **ROC-AUC and AP** instead. *(Note: `days_to_hearing` and `has_hearing_date` remain in the ablation because `hearing_date` is populated on `99.86%` of train / `96.4%` of test rows with median gaps of 55 / 30 days, though rescheduled hearings could introduce post-issuance updates.)*
- **`judgment_amount` & `clean_up_cost`:** Both are present in `test.csv`. `judgment_amount` is the court-ordered sum of fine and fees (collinear with `total_fee` and includes `late_fee`). `clean_up_cost` is `0.0` for every row in `train.csv` (non-zero only in 298 distinct values in `test.csv`).
- **Zero-importance columns on holdout (`0.0 ± 0.0`):** `admin_fee` (`20.0`), `state_fee` (`10.0`), `clean_up_cost` (`0.0`), and `grafitti_status` (`missing`) are strictly constant in `train.csv` (`nunique = 1`, `isna = 0.0`). `country_group` is virtually constant (`31,967` USA vs `9` NON_USA in holdout; `nunique = 1` in `test.csv`). `judgment_amount` (`43` unique) is collinear with fine/fee columns, and `issue_year` (`3` unique in holdout) does not extrapolate across future years. **Four columns with no variation (`admin_fee`, `state_fee`, `clean_up_cost`, `grafitti_status`) are kept in the saved model for reload compatibility and should be removed in the next retrain.**

---

## 9. Limitations

- **Historical enforcement bias:** Predictions reflect past enforcement patterns, fee schedules, and court dispositions from 2004–2011; policy changes or economic shifts can alter compliance behavior.
- **Time gap:** There is a temporal shift between labeled training tickets (2004–2011) and unlabeled test tickets (2012–2016), including Detroit's 2013–2014 municipal bankruptcy period.
- **Missing records:** Some tickets lack hearing dates or geocoded coordinates, relying on median/constant imputation and missing-date indicators.
- **Class imbalance:** Because ~93% of tickets are unpaid, absolute probabilities remain low for most tickets; the model is best used for **relative prioritization** rather than automated enforcement decisions without human review.
- **Fairness & equity:** Geographic coordinates and violation histories can correlate with neighborhood income. Predictions should guide supportive outreach (e.g., payment plans, reminders) rather than punitive targeting.

