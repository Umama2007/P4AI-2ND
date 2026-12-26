# Fine Radar — Detroit Blight Ticket Payment Prediction

![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.5%2B-F7931E?logo=scikitlearn&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115%2B-009688?logo=fastapi&logoColor=white)
![Plotly.js](https://img.shields.io/badge/Charts-Plotly.js-3F4F75?logo=plotly&logoColor=white)
![Holdout ROC-AUC](https://img.shields.io/badge/Holdout%20ROC--AUC-0.7820-2563EB)
![Avg Precision](https://img.shields.io/badge/Avg%20Precision-0.4526-0EA5E9)

An end-to-end machine learning system and interactive web dashboard that predicts whether a Detroit blight violation ticket will be **paid on time**, helping city teams prioritize follow-up outreach, payment plans, and enforcement resources on tickets **least likely to be paid**.

> **Important Scope Notice (Post-Hearing Tool):** Fine Radar is framed as a **post-hearing enforcement prioritization tool**. Its headline result (**Holdout ROC-AUC `0.7820`**, **Average Precision `0.4526`**) uses `late_fee` and `disposition`, which are recorded *after* the hearing — not on the day a ticket is first written (Day 0). When those post-hearing fields are removed in our **Day-0 issuance-time ablation**, performance drops to **Holdout ROC-AUC `0.6606`** (**AP `0.1384`**, a **`-0.1213`** ROC-AUC gap). Both results are reported transparently side by side below.

---

## At a Glance

Every year, the City of Detroit issues tens of thousands of property blight tickets (for issues such as unmaintained buildings, debris, or code violations). Historically, **only about 7 out of every 100 tickets are paid on time**. Fine Radar analyzes past ticket records to assign each newer ticket a risk score and a **priority rank** (`Rank #1` = least likely to be paid, review first).

| Metric / Fact | Value | What It Means in Plain English |
| :--- | :---: | :--- |
| **Historical Labeled Tickets** | `159,880` | Past tickets where we know whether payment was made on time |
| **Historical On-Time Payment Rate** | `7.44%` (train) / `6.49%` (holdout) | Roughly 93% of tickets go unpaid on time — a heavily skewed problem |
| **Winning Model** | `HistGradientBoosting` | Outperformed the simpler baseline on both past validation and newer tickets |
| **Cross-Validation ROC-AUC** | `0.7930 ± 0.0385` | Ranking score across 5 rolling past-to-future time checks *(primary selection metric)* |
| **Holdout ROC-AUC (Post-Hearing)** | `0.7820` | Ranking score on `31,976` newer tickets (`1.00` = perfect, `0.50` = coin flip) |
| **Holdout Average Precision (PR-AUC)** | `0.4526` | Nearly **7× better** than the `0.0649` random baseline at spotting paid tickets |
| **Day-0 Ablation ROC-AUC** | `0.6606` (`AP 0.1384`) | Ranking score *without* post-hearing fields (`late_fee`, `disposition`, etc.) |
| **Future Tickets Scored** | `61,001` | Unlabeled tickets from `2012–2016` ranked in [`outputs/predictions.csv`](outputs/predictions.csv) |
| **High-Risk Queue (`< 8%` chance paid)** | `35,361` (`57.97%`) | Tickets recommended for first-priority outreach and reminders |
| **Runs 100% Locally** | Yes | Zero paid cloud services or API keys required |

---

## Table of Contents

1. [Why This Project Matters](#1-why-this-project-matters)
2. [How Fine Radar Works (Step by Step)](#2-how-fine-radar-works-step-by-step)
3. [Model Results & Charts (Explained Simply)](#3-model-results--charts-explained-simply)
4. [What Clues Matter Most? (Feature Insights & Data Audit)](#4-what-clues-matter-most-feature-insights--data-audit)
5. [Scored Future Tickets (`predictions.csv`)](#5-scored-future-tickets-predictionscsv)
6. [Interactive Web Dashboard & API](#6-interactive-web-dashboard--api)
7. [Technical Architecture & Evaluation Design](#7-technical-architecture--evaluation-design)
8. [Project Structure](#8-project-structure)
9. [Getting Started (Install & Run Locally)](#9-getting-started-install--run-locally)
10. [Plain-English Glossary](#10-plain-english-glossary)
11. [Limitations, Ethics & Responsible Use](#11-limitations-ethics--responsible-use)
12. [Data Sources & Acknowledgments](#12-data-sources--acknowledgments)

---

## 1. Why This Project Matters

### The Challenge
When a city has limited staff and budget, reviewing every single unpaid ticket with the same urgency is impossible:
- **Over `93%` of tickets are unpaid on time**, so simply treating everything as "likely unpaid" does not help staff decide *where to start*.
- Manual triage is slow and inconsistent across departments and violation types.
- Waiting until a property falls into serious delinquency increases costs for both the city and property owners.

### The Fine Radar Approach
Instead of issuing a rigid "paid" or "unpaid" guess, Fine Radar **ranks every ticket** from lowest to highest likelihood of on-time payment:
- **`priority_rank = 1`** is the ticket the model estimates is *least likely* to be paid on time and should be reviewed first.
- Staff can use the **top of the queue** for proactive, supportive action — payment-plan offers, reminder notices, or targeted follow-up — while lower-risk tickets follow standard schedules.

> **Why not measure simple "accuracy"?**  
> If a lazy model simply guessed *"Nobody ever pays"* for every single ticket, it would be right **93.5% of the time** on the holdout set — yet it would be completely useless! That is why Fine Radar focuses on **ranking quality** (`ROC-AUC` and `Average Precision`) and the balance between **Precision** and **Recall**.

---

## 2. How Fine Radar Works (Step by Step)

```mermaid
flowchart LR
    A["Raw City Records<br/>(Tickets + Locations)"] --> B["Clean & Sort<br/>by Issue Date"]
    B --> C["Time-Based Split<br/>(Oldest 80% / Newest 20%)"]
    C --> D["Engineer Clues<br/>(Fees, Dates, Map Location)"]
    D --> E["Train & Compare<br/>Two ML Models"]
    E --> F["Check on Newer 20%<br/>(Fixed CV Cutoff)"]
    F --> G["Rank 61,001<br/>Future Tickets"]
    G --> H["Interactive<br/>Web Dashboard"]
```

Here is what happens behind the scenes in plain English:

1. **Gather & Connect Records:** Four city data files are joined together so each ticket also carries its property's map coordinates (`latitude` and `longitude`).
2. **Remove Unfair Hints & Unlabeled Cases:** Any columns that directly reveal the payment outcome after the fact (such as `payment_amount` or `balance_due`) are permanently removed. Tickets with no recorded outcome (for example, dismissed/not-responsible cases) are excluded.
3. **Simulate the Real World with Time:** Instead of randomly shuffling tickets (which would let the model peek at future patterns to predict the past), tickets are sorted chronologically:
   - **Oldest 80% (`127,904` tickets, `1988-05-06` to `2009-09-04`):** Used to learn patterns, tune model settings, and pick the decision cutoff. *(Note: the vast majority of records come from 2004–2011, with a small number of earlier-dated entries.)*
   - **Newest 20% (`31,976` tickets, `2009-09-04` to `2011-12-30`):** Held aside to test how well the model generalizes to *future* tickets.
4. **Create Useful Clues (Feature Engineering):** Raw dates, fees, locations, and categories are turned into clean numeric signals — such as days between issue and hearing, total fee, calendar month, owner state (Michigan vs. out-of-state), and how frequently a violation code appears. Everything is learned strictly from the training portion.
5. **Compare Two Models Fairly:**
   - **Logistic Regression (balanced):** A fast, straightforward baseline model that draws a smooth decision boundary.
   - **HistGradientBoosting:** A more flexible tree-based model that discovers complex combinations of clues (for example, a specific fee size paired with a violation type and hearing outcome).
6. **Pick a Fair Decision Cutoff from the Past:** Using 5 rolling past-to-future validation rounds (`TimeSeriesSplit`) inside the oldest 80%, the system chooses the score cutoff that best balances finding paid tickets and avoiding false alarms — then locks that cutoff before scoring the newer 20%.
7. **Rank Unseen Tickets & Serve the Dashboard:** The winning model scores `61,001` newer unlabeled tickets (`2012–2016`), writes [`outputs/predictions.csv`](outputs/predictions.csv), and powers a local interactive dashboard where anyone can inspect charts, filter the queue, or score a custom ticket.

---

## 3. Model Results & Charts (Explained Simply)

**Cross-validation (`CV ROC-AUC`) is the primary evidence** used to choose the winning model. The newest 20% holdout (`31,976` tickets: `2,076` paid on time, `29,900` unpaid) was inspected several times during debugging, so treat it as a realistic final check rather than a strictly untouched single-look test.

### Side-by-Side Comparison

| Model | CV ROC-AUC *(Oldest 80%, 5-fold)* | Holdout ROC-AUC *(Newest 20%)* | Avg Precision *(PR-AUC)* | Precision *(When Predicting Paid)* | Recall *(Paid Tickets Caught)* | F1 Score | Fixed CV Threshold |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **HistGradientBoosting** *(Winner)* | **0.7930 ± 0.0385** | **0.7820** | **0.4526** | **0.8991** (89.9%) | 0.2746 (27.5%) | **0.4207** | `0.3743` |
| Logistic Regression (balanced) | 0.7714 ± 0.0408 | 0.7577 | 0.2635 | 0.2808 (28.1%) | **0.5010** (50.1%) | 0.3599 | `0.4907` |

**Quick interpretation:**
- **Better overall ranking:** `HistGradientBoosting` beats Logistic Regression by **+0.0243 ROC-AUC** and **+0.1891 Average Precision** on the newer 20% holdout.
- **High confidence when flagging paid tickets:** At its locked cutoff (`0.3743`), nearly **9 out of 10** tickets that `HistGradientBoosting` labels as "Paid on time" actually were paid (`89.91%` precision), though it stays conservative and catches `27.46%` of all paid tickets.
- **Expect natural time drift:** The holdout ROC-AUC (`0.7820`) sits slightly below the CV average (`0.7930`), and fold-to-fold variation is meaningful (`± 0.0385` for HGB, `± 0.0408` for Logistic Regression) because enforcement rules and economic conditions shift across years.
- **Paid-rate shift explains the conservative cutoff:** Older tickets had a higher on-time payment rate (`7.44%`) than newer holdout tickets (`6.49%`), which is consistent with the `0.3743` cutoff favoring higher precision over recall on newer data.
- **Transparency note on an earlier run:** Before threshold selection was moved strictly inside cross-validation, picking thresholds directly on the holdout yielded cutoffs of `0.2398` (HGB, holdout F1 `0.4371`) and `0.6063` (Logistic Regression, holdout F1 `0.3903`). Moving cutoff selection into CV removed that holdout peek while leaving ranking scores (`ROC-AUC`, `AP`) unchanged.

---

### Visual Walkthrough of Evaluation Charts

All charts below are generated directly from the saved models by [`src/fine_radar/evaluate.py`](src/fine_radar/evaluate.py) and match the interactive charts inside the web dashboard.

#### A. ROC Curve — *How Well Does the Model Rank Tickets?*
![ROC Curve — Held-Out Newest 20%](outputs/roc_curve.png)

- **How to read it:** The dashed diagonal line represents random guessing (`AUC = 0.50`). The closer a colored line arches toward the **top-left corner**, the better the model separates tickets that get paid from tickets that don't.
- **What it shows:** `HistGradientBoosting` (`AUC = 0.782`) consistently stays above `Logistic Regression` (`AUC = 0.758`), confirming stronger ranking across virtually every operating point.

#### B. Precision-Recall Curve — *Performance When Paid Tickets Are Rare*
![Precision-Recall Curve — Held-Out Newest 20%](outputs/pr_curve.png)

- **How to read it:** Because only **6.5%** of holdout tickets are paid (dashed horizontal line), the Precision-Recall curve zooms in on how accurately a model spots that rare group without drowning staff in false alarms. Higher curves mean better performance.
- **What it shows:** `HistGradientBoosting` achieves **`AP = 0.453`**, substantially ahead of `Logistic Regression` (`AP = 0.263`) — maintaining near-perfect precision across its most confident predictions.

#### C. Confusion Matrix — *Exact Ticket Counts on the Holdout Set*
![Confusion Matrix — HistGradientBoosting (thr=0.374)](outputs/confusion_matrix.png)

Out of **`31,976` real holdout tickets** evaluated at the locked CV threshold of **`0.3743`**:

| Outcome Category | Ticket Count | Plain-English Meaning |
| :--- | :---: | :--- |
| **True Negative** (Actual: Not Paid, Predicted: Not Paid) | `29,836` | Correctly recognized as unpaid / needing attention |
| **False Positive** (Actual: Not Paid, Predicted: Paid) | `64` | Very few false alarms — only 64 unpaid tickets were mistakenly predicted as paid |
| **False Negative** (Actual: Paid, Predicted: Not Paid) | `1,506` | Paid tickets the model stayed cautious about and flagged as unpaid |
| **True Positive** (Actual: Paid, Predicted: Paid) | `570` | Paid tickets correctly identified (`570 / (570 + 64) = 89.9%` precision; `570 / 2,076 = 27.5%` recall) |

#### D. Calibration Plot — *Are the Predicted Percentages Trustworthy?*
![Calibration Plot — Held-Out Newest 20%](outputs/calibration_plot.png)

- **How to read it:** If a model says *"These tickets have a 30% chance of being paid"*, ideally about 30% of them truly are paid — placing dots right along the dashed diagonal line.
- **What it shows:**
  - **`HistGradientBoosting` (dark blue)** hugs the diagonal closely (for its highest bucket, average predicted probability is **`32.1%`** vs. **`31.9%`** actually paid) — making it reliable for probability estimates.
  - **`Logistic Regression (balanced)` (light blue)** sits far below the diagonal (top bucket predicts **`79.3%`** when only **`31.1%`** actually paid). That happens because `class_weight="balanced"` intentionally boosts the rare paid class during training. **Use Logistic Regression for ranking comparison only — use `HistGradientBoosting` for real probabilities.**

---

## 4. What Clues Matter Most? (Feature Insights & Data Audit)

![Top 20 Feature Importances (Permutation Importance on Held-Out Set)](outputs/feature_importance.png)

This chart measures **permutation importance** on the holdout set (up to `12,000` sampled tickets, `5` repeats): we randomly shuffle one column at a time and measure how much the model's `ROC-AUC` drops. A bigger bar means the model relied more heavily on that clue.

> **Descriptive note:** Permutation importance is computed on the holdout set *after* model selection, so it is reported to **explain** what the model uses — never to select features.

### Critical Scope Audit: Post-Hearing vs. Day-0 Issuance-Time Ablation

Even though `late_fee` and `disposition` exist inside `test.csv`, **being in the spreadsheet does not mean they were known the moment an inspector issued the ticket (Day 0):**
- **`late_fee`** (a statutory 10% late fee) tracks `disposition` almost one-to-one: **`99.6%`** of *Responsible by Default* tickets carry `late_fee > 0`, compared with only **`3.2%`** of *Responsible by Admission* tickets. On-time payment rates differ drastically (**`36.24%`** when `late_fee == 0` vs. **`4.15%`** when `late_fee > 0`).
- **`disposition`** records the court/hearing ruling — information that only exists *after* the hearing occurs.

To measure honestly how well the model would perform **on Day 0 (ticket issuance)** without post-hearing information, [`src/fine_radar/ablation.py`](src/fine_radar/ablation.py) trains the exact same `HistGradientBoosting` configuration (same fixed hyperparameters and 5-fold CV cutoff rule, never tuned on the holdout) after dropping **`late_fee`**, **`disposition`**, **`judgment_amount`**, **`total_fee`** (which includes `late_fee`), and the 5 constant/near-constant columns (`admin_fee`, `state_fee`, `clean_up_cost`, `grafitti_status`, `country_group`):

| Model Version | CV ROC-AUC | Holdout ROC-AUC | Holdout AP | CV Threshold | Precision | Recall | F1 Score |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Full Post-Hearing Model** *(Main)* | `0.7930 ± 0.0385` | **`0.7820`** | **`0.4526`** | `0.3743` | `0.8991` | `0.2746` | `0.4207` |
| **Day-0 Issuance-Time Ablation** | `0.6584 ± 0.0516` | **`0.6606`** | **`0.1384`** | `0.6229` | `0.8864`\* | `0.0188`\* | `0.0368`\* |
| **Difference (Ablation − Full)** | `-0.1346` | **`-0.1213`** | **`-0.3142`** | `+0.2486` | — | — | — |

*\*At the ablation's high CV cutoff (`0.6229`), only **~`44` tickets** out of `31,976` are flagged as paid (**~`39` true positives** out of `2,076` paid tickets). With so few flagged tickets, precision/recall/F1 are unstable — compare the two models using **`ROC-AUC` and `AP`** instead. The ablation results are recorded directly in [`outputs/ablation_results.json`](outputs/ablation_results.json) (exact ROC-AUC gap: `0.78196 - 0.66065 = 0.12131`).*

> **Note on `hearing_date` in the ablation:** `days_to_hearing` and `has_hearing_date` remain in the ablation because `hearing_date` is populated on `99.86%` of `train.csv` and `96.4%` of `test.csv` rows (with median gaps of 55 and 30 days respectively), though rescheduled hearings could introduce post-issuance updates.

### Plain-English Guide to the Model's Features

`BlightFeatureEngineer` generates **22 features** total (`15` numeric, `3` low-cardinality categories, `4` high-cardinality categories). Below are the **20 features** reported in [`outputs/feature_importance.csv`](outputs/feature_importance.csv) alongside their exact holdout permutation importance (`mean ± std`), followed by the remaining 2 derived features:

| Rank | Feature (Plain-English Name) | Importance Drop | What It Tells Us & Audit Note |
| :---: | :--- | :---: | :--- |
| 1 | `late_fee` — Late fee ($) | `0.0659 ± 0.0034` | **Strongest signal (post-hearing).** Usually 10% of the fine; strongly tied to default vs. admission. |
| 2 | `fine_amount` — Base fine ($) | `0.0478 ± 0.0030` | Ordinance fine size; different fine levels correlate strongly with payment behavior. |
| 3 | `disposition` — Hearing ruling (freq.) | `0.0279 ± 0.0032` | **Post-hearing.** How common the hearing outcome was in training data (target-free encoding). |
| 4 | `violation_code` — Offense code (freq.) | `0.0135 ± 0.0015` | How common the specific blight ordinance code was (e.g., `9-1-36(a)`, `22-2-88`). |
| 5 | `lat` — Property latitude | `0.0092 ± 0.0018` | North-south property location (merged from `addresses.csv` & `latlons.csv`). |
| 6 | `lon` — Property longitude | `0.0087 ± 0.0015` | East-west property location (captures neighborhood-level patterns). |
| 7 | `issue_month` — Month issued | `0.0044 ± 0.0010` | Calendar month (`1–12`), capturing modest seasonal patterns. |
| 8 | `days_to_hearing` — Issue-to-hearing gap | `0.0037 ± 0.0046` | Days between ticket date and hearing. **Error bar crosses zero** — not a reliable standalone signal. |
| 9 | `inspector_name` — Inspector (freq.) | `0.0030 ± 0.0031` | How frequently the issuing inspector appears in training records. |
| 10 | `agency_name` — City agency (freq.) | `0.0020 ± 0.0006` | Issuing department (e.g., Buildings & Safety vs. Public Works). |
| 11 | `has_hearing_date` — Hearing scheduled? | `0.0018 ± 0.0001` | Yes/No indicator for whether a hearing date was recorded. |
| 12 | `state_group` — Owner state | `0.0007 ± 0.0002` | Grouped into `MI`, `OUT_OF_STATE`, or `missing`. |
| 13 | `discount_amount` — Discount ($) | `0.0002 ± 0.0000` | Any fee reduction recorded on the ticket. |
| 14–20 | `country_group`, `judgment_amount`, `admin_fee`, `state_fee`, `clean_up_cost`, `issue_year`, `grafitti_status` | `0.0000 ± 0.0000` | Zero holdout impact (constant, near-constant, collinear, or non-extrapolating year splits — see notes below). |

**Why those 7 features show `0.0000` holdout importance:**
- **Strictly constant in `train.csv` (`nunique = 1`, zero missing values):** `admin_fee` (`$20`), `state_fee` (`$10`), `clean_up_cost` (`$0` in train; non-zero on `298` distinct values in `test.csv`), and `grafitti_status` (`missing` in train). *These 4 columns remain in the saved model solely for reload compatibility and should be dropped in the next retrain.*
- **Virtually constant:** `country_group` (`31,967` USA vs. `9` NON_USA in holdout; constant in `test.csv`).
- **Redundant / collinear:** `judgment_amount` (`43` unique values) is the court-ordered sum of fines and fees (overlapping with `fine_amount`, `late_fee`, and `total_fee`).
- **Cannot extrapolate forward:** `issue_year` (`3` unique values in holdout) — tree splits learned on earlier years do not generalize to future calendar years.
- **Additional engineered features in the pipeline (not in top 20 table):** `total_fee` (calculated sum of fine + fees − discount) and `issue_dayofweek` (`0 = Monday` to `6 = Sunday`).

---

## 5. Scored Future Tickets (`predictions.csv`)

Running `python -m fine_radar.predict` scores all **`61,001` unlabeled tickets** from `test.csv` (`2012–2016`) using the saved `HistGradientBoosting` pipeline and writes [`outputs/predictions.csv`](outputs/predictions.csv).

- **Predicted probability range:** `0.0021` (`0.21%`) to `0.9962` (`99.62%`)
- **Average predicted chance paid on time:** `13.42%` (median: `7.35%`)

### Risk Tier Breakdown (Used in the Dashboard)

| Risk Tier | Predicted Chance Paid On Time | Ticket Count | Share of Queue | Suggested Action |
| :--- | :---: | :---: | :---: | :--- |
| **High Risk** | `< 8%` | `35,361` | `57.97%` | Prioritize first for payment-plan outreach, reminders, or follow-up |
| **Medium Risk** | `8% – 19.99%` | `18,207` | `29.85%` | Include in standard reminder cycles |
| **Lower Risk** | `≥ 20%` | `7,433` | `12.19%` | Lowest review urgency relative to baseline (~7% historical paid rate) |

*(Percentages sum to `100.01%` due to rounding; `35,361 + 18,207 + 7,433 = 61,001`.)*

### Example Rows from `outputs/predictions.csv`

| Position in Queue | `ticket_id` | Predicted Probability Paid On Time | `priority_rank` | Interpretation |
| :--- | :---: | :---: | :---: | :--- |
| **Highest Priority (Top 3)** | `368685` | `0.002147` (`0.21%`) | `1` | Least likely to be paid — review first |
| | `345067` | `0.002240` (`0.22%`) | `2` | Very high risk of non-payment |
| | `372083` | `0.002351` (`0.24%`) | `3` | Very high risk of non-payment |
| **Lowest Priority (Bottom 3)** | `367307` | `0.983088` (`98.31%`) | `60999` | Very likely to be paid on time |
| | `336454` | `0.985206` (`98.52%`) | `61000` | Very likely to be paid on time |
| | `301665` | `0.996183` (`99.62%`) | `61001` | Most likely to be paid on time |

---

## 6. Interactive Web Dashboard & API

Fine Radar includes a responsive local web application built with **FastAPI**, **HTML/CSS/JS**, and **Plotly.js** (chosen over Streamlit for full control over layout, light/dark mode theming, rounded card design, adaptive interactive hover charts, and clean error messages that never expose raw stack traces).

### Dashboard Sections
- **Overview:** Headline KPI cards (ROC-AUC, PR-AUC, F1, holdout size, paid rate, high-risk queue count), test-set risk distribution chart, and chronological train/holdout split timeline.
- **Model Comparison:** Performance comparison table, interactive ROC curve, Precision-Recall curve, Confusion Matrix heatmap with threshold rationale, and Calibration plot — each paired with plain-English notes.
- **Feature Insights:** Interactive Top 20 permutation importance chart and a searchable, plain-language feature dictionary.
- **Predict Ticket:** Form with realistic presets, live fee total calculation, loading indicator, animated probability gauge, and color-coded risk badge (`High`, `Medium`, or `Lower Risk`).
- **Priority Queue:** Searchable, sortable, risk-filterable table of all `61,001` `test.csv` predictions with pagination and one-click CSV download.

### Backend API Reference

| Method & Endpoint | Purpose |
| :--- | :--- |
| `GET /` | Serves the single-page Fine Radar web dashboard |
| `GET /api/health` | Readiness check for the saved model, metrics, and predictions files |
| `GET /api/overview` | Headline metrics, training metadata, and queue risk-tier counts |
| `GET /api/curves` | ROC and Precision-Recall curve coordinates for both models |
| `GET /api/confusion-matrix` | Winning model confusion matrix counts and threshold explanation |
| `GET /api/calibration` | Calibration curve bin data for both models |
| `GET /api/features` | Top 20 permutation importances with plain-English labels and descriptions |
| `GET /api/options` | Dropdown presets and median defaults for the prediction form (from training data only) |
| `POST /api/predict` | Scores a single custom ticket through the saved `scikit-learn` `Pipeline` |
| `GET /api/queue` | Paginated, searchable, sortable, risk-filtered slice of `predictions.csv` |
| `GET /api/download/predictions` | Downloads the complete `outputs/predictions.csv` file |

---

## 7. Technical Architecture & Evaluation Design

### Seven Leakage-Free Safeguards
Data leakage happens when a model accidentally peeks at future information or payment outcomes during training, inflating scores unrealistically. Fine Radar prevents that by design:

1. **Outcome columns removed:** Six columns present only in `train.csv` that reveal the payment outcome (`payment_amount`, `balance_due`, `payment_date`, `payment_status`, `collection_status`, `compliance_detail`) are dropped immediately after loading.
2. **Target-free location merge:** `addresses.csv` and `latlons.csv` are deduplicated and left-joined strictly on `ticket_id` and `address` (no label information involved).
3. **Unlabeled rows removed:** Rows missing `compliance` (dismissed / not-responsible cases) are dropped before splitting.
4. **Chronological 80/20 split:** Tickets are stably sorted by `ticket_issued_date` (`mergesort`). Training and tuning happen on the oldest 80%; evaluation happens on the newest 20%.
5. **Time-aware cross-validation:** Hyperparameter tuning uses `TimeSeriesSplit(n_splits=5)` inside the oldest 80%, so every validation fold is strictly newer than its training fold.
6. **Single end-to-end `Pipeline`:** Feature extraction, imputation, encoding, and scaling all live inside one `sklearn.pipeline.Pipeline` — guaranteeing that medians, frequencies, and scalers fit *only* on each training fold.
7. **CV-selected decision thresholds:** Probability cutoffs maximizing F1 are computed from out-of-fold `TimeSeriesSplit` predictions on the oldest 80% only, then applied unchanged to the newest 20% holdout.

### Pipeline Structure (`features` → `preprocess` → `model`)

1. **`BlightFeatureEngineer` (custom stateless transformer):** Extracts `days_to_hearing`, `has_hearing_date`, `issue_year`, `issue_month`, `issue_dayofweek`, numeric fee fields, computed `total_fee`, `lat`/`lon`, and grouped low-cardinality labels (`grafitti_status`, `country_group`, `state_group`).
2. **`ColumnTransformer`:**
   - **Numeric features (15):** Median imputation *(+ `StandardScaler` for `LogisticRegression` only)*.
   - **Low-cardinality categoricals (3):** Constant `"missing"` imputation + `OneHotEncoder(handle_unknown="ignore")`.
   - **High-cardinality categoricals (4 — `agency_name`, `violation_code`, `disposition`, `inspector_name`):** Constant `"missing"` imputation + target-free `FrequencyEncoder` (maps unseen categories to `0.0`) *(+ `StandardScaler` for `LogisticRegression` only)*.
3. **Estimators (`random_state=42`, tuned with `RandomizedSearchCV`):**

| Model | Hyperparameter Search & Selected Values | Fit + Search Time |
| :--- | :--- | :---: |
| **`HistGradientBoostingClassifier`** *(Winner)* | `learning_rate=0.1`, `max_iter=180`, `max_leaf_nodes=15`, `min_samples_leaf=20`, `l2_regularization=0.1`, `class_weight=None` | `123.24 s` |
| **`LogisticRegression(class_weight="balanced")`** | `C=5.0`, `max_iter=1000` | `44.82 s` |

Total end-to-end training & evaluation time recorded in [`models/training_metadata.json`](models/training_metadata.json): **`200.77 s` (~3.3 minutes)**.

---

## 8. Project Structure

```text
P4AI-2ND/
├── data/raw/                       # Raw CSV datasets (gitignored — download separately)
├── notebooks/                      # Optional exploratory analysis notebooks
├── src/fine_radar/
│   ├── data.py                     # Safe CSV loading, lat/lon merge, leakage drop, chronological split
│   ├── features.py                 # BlightFeatureEngineer, FrequencyEncoder, plain-English descriptions
│   ├── pipeline.py                 # End-to-end scikit-learn Pipeline builder (logistic & hgb)
│   ├── train.py                    # TimeSeriesSplit search, CV threshold selection, model saving
│   ├── evaluate.py                 # Metrics table, plots (PNG), interactive JSON data, permutation importance
│   ├── ablation.py                 # Day-0 issuance-time ablation (no late_fee / disposition / constants)
│   └── predict.py                  # Scores test.csv and writes priority-ranked outputs/predictions.csv
├── app/
│   ├── main.py                     # FastAPI server, REST API endpoints, validation & safe error handling
│   └── static/                     # Responsive HTML/CSS/JS frontend with Plotly.js & light/dark mode
├── tests/
│   └── test_fine_radar.py          # 9 automated tests (features, leakage checks, pipeline, joblib reload)
├── models/                         # Saved joblib pipelines & training_metadata.json
├── outputs/                        # Evaluation charts (PNG), JSON artifacts, metrics CSV, predictions.csv
├── pyproject.toml                  # Package metadata, pytest, black, and ruff configuration
├── requirements.txt                # Python dependencies
├── .gitignore
└── README.md
```

---

## 9. Getting Started (Install & Run Locally)

### Prerequisites
- **Python 3.10 or newer**
- No paid cloud account, GPU, or API key is required — everything runs locally on a standard laptop.

### Step 1 — Download the Dataset
Raw CSV files are **not** stored in Git (excluded by `.gitignore`). Download these four files and place them in `data/raw/` *(or set the `FINE_RADAR_DATA_DIR` environment variable to point to another folder)*:

- `data/raw/train.csv` — historical labeled blight tickets (`compliance` outcome known)
- `data/raw/test.csv` — unlabeled newer tickets (`2012–2016`)
- `data/raw/addresses.csv` — maps `ticket_id` → `address`
- `data/raw/latlons.csv` — maps `address` → `lat`, `lon`

*(See [Data Sources & Acknowledgments](#12-data-sources--acknowledgments) below for download links.)*

### Step 2 — Install Dependencies & Run

```bash
# 1. Install Python dependencies
pip install -r requirements.txt

# 2. (Optional) Verify data loading and chronological 80/20 split
python -m fine_radar.data

# 3. Train, tune with TimeSeriesSplit CV, save models, and generate all evaluation outputs
python -m fine_radar.train

# 4. Generate priority-ranked predictions for test.csv -> outputs/predictions.csv
python -m fine_radar.predict

# 5. Launch the interactive web dashboard
python -m app.main
# Then open http://127.0.0.1:8000 in your browser
```

### Helpful Optional Commands

```bash
# Run the Day-0 issuance-time ablation experiment (prints metrics to terminal)
python -m fine_radar.ablation

# Regenerate evaluation charts & JSON from already-saved models (no retraining)
python -m fine_radar.evaluate

# Run the automated test suite (9 tests)
python -m pytest -v

# Format & lint code
python -m black src app tests
python -m ruff check src app tests
```

### What the Automated Test Suite Verifies ([`tests/test_fine_radar.py`](tests/test_fine_radar.py))
| Test Area | What It Guarantees |
| :--- | :--- |
| Data cleaning & merging | Missing-label rows are dropped cleanly; `addresses` / `latlons` joins never duplicate ticket rows |
| Feature engineering | Exact `days_to_hearing`, calendar fields, and `total_fee` math; missing hearing dates handled safely |
| Target-free & unseen safety | Features produce identical output regardless of labels; `FrequencyEncoder` maps unseen categories to `0.0` |
| End-to-end pipelines | Both `logistic` and `hgb` pipelines train, score, save, and produce correctly ranked outputs |
| Holdout isolation check | Poisoning holdout values and injecting a holdout-only agency confirms preprocessing fits strictly on the oldest 80% |
| Fresh-process reload | Reloading `models/best_pipeline.joblib` in a clean Python subprocess reproduces `outputs/predictions.csv` within `1e-6` |

---

## 10. Plain-English Glossary

| Term | Simple Explanation |
| :--- | :--- |
| **Class Imbalance** | When one outcome is much rarer than the other (here, only ~7% paid vs. ~93% unpaid). |
| **Data Leakage** | Accidentally giving a model clues it wouldn't really have at decision time (like peeking at the answer sheet or the future). |
| **Holdout Set** | A newer chunk of historical data (`20%`) kept separate from training so we can test how well the model works on unseen future cases. |
| **Cross-Validation (`TimeSeriesSplit`)** | Splitting past data into rolling time windows — always training on earlier tickets and checking on later ones — to measure consistency. |
| **ROC-AUC** | A ranking score from `0.5` (random coin flip) to `1.0` (perfect ordering). It asks: *if we pick one paid ticket and one unpaid ticket, how often does the model rank the paid one higher?* |
| **Average Precision (PR-AUC)** | A stricter ranking score focused specifically on finding a rare group (paid tickets) without too many false alarms. |
| **Threshold (Cutoff)** | The probability line used to turn a percentage score into a Yes/No label (here, `0.3743` for `HistGradientBoosting`). |
| **Precision** | Of all tickets the model predicted as *Paid*, what share actually were paid? (`89.9%` for HGB.) |
| **Recall** | Of all tickets that were *actually Paid*, what share did the model catch? (`27.5%` for HGB.) |
| **F1 Score** | A single balanced score combining Precision and Recall (helpful when neither alone tells the full story). |
| **Calibration** | How well predicted percentages match real-world odds (when the model says `30%`, roughly 3 in 10 actually happen). |
| **Permutation Importance** | Testing which clues matter most by scrambling one column at a time and watching how much performance drops. |
| **Ablation Study** | Deliberately removing selected clues (here, post-hearing fields) and re-running the model to see how much they contributed. |
| **Pipeline** | Bundling data prep, feature creation, and the ML model into one sealed recipe so training and real-world scoring work identically. |

---

## 11. Limitations, Ethics & Responsible Use

- **Post-hearing vs. Day-0 availability:** Because `late_fee` and `disposition` are recorded after a hearing, the headline model (`ROC-AUC 0.7820`) **must not** be deployed for Day-0 issuance decisions. For Day-0 scoring, use an issuance-time model (baseline ablation: `ROC-AUC 0.6606`).
- **Historical enforcement bias:** Patterns learned from past records reflect Detroit's fee schedules, court practices, and enforcement behavior during the training period; policy reforms can shift compliance rates.
- **Time gap & macroeconomic change:** The unlabeled test period (`2012–2016`) follows the training/holdout years — and spans major events including Detroit's 2013–2014 municipal bankruptcy — creating distribution shift.
- **Repeated holdout inspection:** As noted in Section 3, the newest 20% holdout was inspected multiple times during debugging, so `CV ROC-AUC` remains the primary model-selection evidence.
- **Missing records:** Some tickets lack hearing dates or geocoded coordinates and rely on median/constant imputation and missing-value indicators.
- **Class imbalance & human oversight:** Because ~93% of tickets are unpaid, absolute probabilities remain low for most tickets. Use Fine Radar for **relative prioritization with human review**, never as an automated enforcement decision-maker.
- **Fairness & equity:** Location (`lat`/`lon`) and violation histories can correlate with neighborhood income. Rankings should guide **supportive outreach** (reminders, payment plans, flexible resolution options) rather than punitive targeting.

---

## 12. Data Sources & Acknowledgments

- **Detroit Open Data Portal:** [https://data.detroitmi.gov/](https://data.detroitmi.gov/)
- **Course Mirror (University of Michigan — *Applied Machine Learning in Python*):** `https://github.com/ycchen00/Applied-Machine-Learning-in-Python` (`train.csv`, `test.csv`, `addresses.csv`, `latlons.csv`)
- **Kaggle Competition:** [Detroit Blight Ticket Compliance](https://www.kaggle.com/c/detroit-blight-ticket-compliance)
