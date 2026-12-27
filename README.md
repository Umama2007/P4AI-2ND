# Fine Radar — Detroit Blight Ticket Payment Prediction

**An end-to-end machine learning project and interactive web dashboard that helps city teams decide which unpaid property tickets to follow up on first — explained step by step so anyone (technical or not) can understand it.**

![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.5%2B-F7931E?logo=scikitlearn&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115%2B-009688?logo=fastapi&logoColor=white)
![Plotly.js](https://img.shields.io/badge/Charts-Plotly.js-3F4F75?logo=plotly&logoColor=white)
![CI](https://img.shields.io/badge/CI-GitHub%20Actions-2088FF?logo=githubactions&logoColor=white)
![Holdout ROC-AUC](https://img.shields.io/badge/Holdout%20ROC--AUC-0.7820-2563EB)
![Avg Precision](https://img.shields.io/badge/Avg%20Precision-0.4526-0EA5E9)

> **Course:** Programming for AI — Semester 3  
> **Repository:** https://github.com/Umama2007/P4AI-2ND  
> **Built by:** Umama & Aiza Kashif  
> **Runs 100% locally:** No paid cloud account, GPU, or API key required — a single double-click launches the dashboard.

> **Important Honest-Scope Notice (Post-Hearing Tool):** Fine Radar is framed as a **post-hearing prioritization tool**. Our headline score (**Holdout ROC-AUC `0.7820`**, **Average Precision `0.4526`**) uses `late_fee` and `disposition`, which are recorded *after* a court hearing — not the moment an inspector first writes a ticket (Day 0). When we remove those post-hearing fields in our **Day-0 issuance-time ablation**, performance drops to **Holdout ROC-AUC `0.6606`** (**AP `0.1384`**, a **`-0.1213`** ROC-AUC gap). We show **both** results transparently side by side so the project never overstates what it can do.

---

## Table of Contents

1. [What Is This Project? (In Everyday Language)](#1-what-is-this-project-in-everyday-language)
2. [Quick Facts & Key Numbers at a Glance](#2-quick-facts--key-numbers-at-a-glance)
3. [How It Looks — Interactive Dashboard Screenshots](#3-how-it-looks--interactive-dashboard-screenshots)
4. [How a Ticket Travels From Spreadsheet to Priority Rank](#4-how-a-ticket-travels-from-spreadsheet-to-priority-rank)
5. [Where the Data Comes From & How We Keep It Fair](#5-where-the-data-comes-from--how-we-keep-it-fair)
6. [Model Results & Charts (Explained Simply)](#6-model-results--charts-explained-simply)
7. [What Clues Matter Most? (Feature Insights & Day-0 Audit)](#7-what-clues-matter-most-feature-insights--day-0-audit)
8. [The 61,001 Scored Future Tickets (`predictions.csv`)](#8-the-61001-scored-future-tickets-predictionscsv)
9. [The 5 Big Engineering Principles (Explained Simply)](#9-the-5-big-engineering-principles-explained-simply)
10. [How to Run the Project (Step-by-Step)](#10-how-to-run-the-project-step-by-step)
11. [How to Present This Project (Viva & Review Guide)](#11-how-to-present-this-project-viva--review-guide)
12. [Folder Guide (What Every File Does)](#12-folder-guide-what-every-file-does)
13. [Common Questions & Troubleshooting](#13-common-questions--troubleshooting)
14. [Simple Word Glossary](#14-simple-word-glossary)
15. [Limitations, Ethics & Responsible Use](#15-limitations-ethics--responsible-use)
16. [Data Sources & Contributors](#16-data-sources--contributors)

---

## 1. What Is This Project? (In Everyday Language)

Imagine running a **busy city office mailroom** that handles tens of thousands of property violation tickets every year — things like overgrown yards, broken windows, dumped trash, or unsafe buildings (called *blight tickets* in Detroit).

Here is the real-world headache:
- Historically, **only about 7 out of every 100 tickets are paid on time**. The other **93** go unpaid.
- City staff do **not** have enough time or budget to call every single property owner personally.
- If you blindly pick tickets out of a giant pile, you waste effort on cases that would have paid anyway — and delay reaching owners who need a reminder or payment plan.

**Fine Radar acts like a smart sorting desk:**

1. It reads **159,880 past tickets** where we already know whether the owner paid on time.
2. It throws away any "answer-sheet clues" (like `payment_amount` or `balance_due`) so it has to learn honestly from real clues — fine size, violation code, property location, hearing details, and issuing agency.
3. Instead of shuffling old and new tickets together (which would be like studying tomorrow's newspaper to predict yesterday), it **trains only on the oldest 80%** and **checks itself on the newest 20%**.
4. It compares **two different machine learning models** fairly and picks the winner using rolling past-to-future practice rounds (*cross-validation*).
5. It assigns every one of **61,001 newer unlabeled tickets** (`2012–2016`) a probability score and a **priority rank**:
   - **`Rank #1`** = *least likely* to be paid on time → review first for reminders or payment-plan outreach.
   - **`Rank #61,001`** = *most likely* to be paid on time → standard handling.
6. Everything opens inside a **clean, interactive local web dashboard** with charts, search, filters, dark mode, and a live single-ticket calculator.

> **Why not just use simple "Accuracy"?**  
> Imagine a lazy assistant who never reads a single ticket and shouts *"Nobody ever pays!"* every single time. Because 93.5% of holdout tickets were unpaid, that lazy assistant would be **"93.5% accurate"** — and **100% useless**! That is why Fine Radar measures **ranking skill** (`ROC-AUC` and `Average Precision`) plus the honest balance of **Precision** and **Recall**.

---

## 2. Quick Facts & Key Numbers at a Glance

| Question | Answer | What It Means in Plain English |
| :--- | :---: | :--- |
| **How many past tickets did we learn from?** | `159,880` | Real Detroit blight tickets where the payment outcome is known |
| **How many tickets were actually paid on time?** | `7.44%` (train) / `6.49%` (holdout) | Roughly 93 out of 100 go unpaid — a heavily unbalanced problem |
| **How did we split past vs. future?** | Oldest `80%` / Newest `20%` | `127,904` training tickets (`1988–2009`), `31,976` holdout tickets (`2009–2011`) |
| **Which model won?** | **`HistGradientBoosting`** | Beat the simpler `Logistic Regression` baseline on both CV and holdout |
| **CV ROC-AUC (primary selection score)** | **`0.7930 ± 0.0385`** | Average ranking score across 5 rolling past-to-future checks |
| **Holdout ROC-AUC (post-hearing)** | **`0.7820`** | Ranking score on `31,976` newer tickets (`0.50` = coin flip, `1.00` = perfect) |
| **Holdout Average Precision (PR-AUC)** | **`0.4526`** | Nearly **7× better** than random (`0.0649`) at spotting rare paid tickets |
| **Day-0 Ablation ROC-AUC (no post-hearing clues)** | **`0.6606`** (`AP 0.1384`) | Honest baseline if you remove `late_fee`, `disposition`, and constant fields |
| **How many future tickets are ranked?** | **`61,001`** | Unlabeled `2012–2016` tickets saved in [`outputs/predictions.csv`](outputs/predictions.csv) |
| **High-Risk queue (`< 8%` chance paid)** | **`35,361`** (`57.97%`) | Tickets recommended for first-priority reminders & outreach |
| **Automated tests & checks** | **`17` tests + `15` artifact checks** | Verified with `pytest`, `scripts/verify_artifacts.py`, and GitHub Actions CI |

---

## 3. How It Looks — Interactive Dashboard Screenshots

The dashboard runs completely locally at `http://127.0.0.1:8000` (using **FastAPI** + **Plotly.js** + plain HTML/CSS/JS — no heavy build step required). Every screenshot below was captured from the live running app.

### 1. Overview (Main Page — Light Mode)

Opens straight onto a clean summary screen: a clear post-hearing scope banner, a symmetrical 3×2 grid of headline KPI cards (`0.782` ROC-AUC, `0.453` PR-AUC, `0.421` F1, `31,976` holdout tickets, `6.5%` paid rate, `35,361` high-risk tickets), a **Risk Distribution** bar chart for the 61,001 scored tickets, and a visual **Split & Evaluation Timeline** showing the chronological 80/20 divide.

![Fine Radar Overview screen showing KPI cards, Risk Distribution chart, and 80/20 chronological timeline](docs/screenshots/01-overview.png)

---

### 2. Model Comparison & Honest Day-0 Ablation

Shows the winning **`HistGradientBoosting`** model side by side with **`Logistic Regression (balanced)`**, followed immediately by the **Post-Hearing vs. Day-0 Issuance-Time Ablation** table so anyone reviewing the project sees the exact `-0.1213` ROC-AUC gap right inside the app. Below the tables sit interactive **ROC**, **Precision-Recall**, **Confusion Matrix**, and **Calibration** charts with plain-English explanations underneath each card.

![Model Comparison screen with metrics table, Day-0 ablation table, ROC curve, and Precision-Recall curve](docs/screenshots/02-model-comparison.png)

---

### 3. Feature Insights (What Clues Matter Most)

Displays the **Top 20 Feature Importances** bar chart (measured by shuffling one column at a time and watching how much `ROC-AUC` drops, with error bars) plus a searchable **Plain-Language Feature Guide** that explains each column in everyday words while preserving each feature's true rank even while filtering.

![Feature Insights screen showing horizontal permutation importance chart and plain-language feature cards](docs/screenshots/03-feature-insights.png)

---

### 4. Predict Ticket (Single-Ticket Calculator)

Lets anyone enter post-hearing ticket details — or click one-click presets (**Typical Unpaid**, **Early Admission**, **High-Fee Late**) — watch the **Estimated Total Fee** update live as numbers change, and run the saved `scikit-learn` pipeline to get a probability gauge and color-coded risk badge (`High`, `Medium`, or `Lower Risk`). Strict date and number validation prevents crashes from bad inputs.

![Predict Ticket screen with presets, fee fields, live Estimated Total Fee pill, and result panel](docs/screenshots/04-predict-ticket.png)

---

### 5. Priority Queue (All 61,001 Ranked Future Tickets)

A fast, paginated, sortable, and searchable table of every ticket in [`outputs/predictions.csv`](outputs/predictions.csv). Rank **`#1`** (`ticket_id 368685`, **`0.21%`** chance paid on time) appears right at the top. You can search by ticket ID, filter by risk tier (`High`, `Medium`, `Lower`), change rows per page (`20 / 50 / 100`), click **Reset**, or export the entire CSV in one click.

![Priority Queue screen showing top ranked tickets starting at #1 ticket 368685 with risk badges and mini bars](docs/screenshots/05-priority-queue.png)

---

### 6. Dark Mode Support

One click toggles between crisp light mode and eye-friendly dark mode (and remembers your choice in the browser). Every Plotly chart automatically adapts its text, gridlines, and card colors. You can also bookmark direct links to any section with URL hashes like `#comparison`, `#features`, `#predict`, or `#queue` (and `?theme=dark`).

![Fine Radar Overview screen rendered in dark mode with adapted chart colors](docs/screenshots/06-dark-mode-overview.png)

---

## 4. How a Ticket Travels From Spreadsheet to Priority Rank

```mermaid
flowchart LR
    A["4 Raw CSV Files<br/>(Tickets + Addresses<br/>+ Map Coords)"] --> B["Clean & Join<br/>(Drop answer-sheet<br/>columns & blanks)"]
    B --> C["Sort by Issue Date<br/>(Oldest 80% /<br/>Newest 20%)"]
    C --> D["Engineer 22 Clues<br/>(Fees, dates, location,<br/>safe frequencies)"]
    D --> E["Train & Tune 2 Models<br/>(5-fold TimeSeriesSplit<br/>on Oldest 80%)"]
    E --> F["Lock CV Cutoff<br/>& Check Holdout<br/>(Newest 20%)"]
    F --> G["Rank 61,001<br/>Future Tickets<br/>(predictions.csv)"]
    G --> H["Interactive<br/>FastAPI Dashboard<br/>(Charts & Queue)"]
```

**Step by step in simple words:**
1. **Load & join (`src/fine_radar/data.py`):** Reads four raw spreadsheets (`train.csv`, `test.csv`, `addresses.csv`, `latlons.csv`) and attaches each ticket's map coordinates (`lat`, `lon`) without duplicating a single row.
2. **Remove unfair hints & blanks (`data.py`):** Permanently removes 6 columns that directly reveal the payment outcome after the fact, and drops rows where no outcome was recorded (e.g., dismissed/not-responsible tickets).
3. **Split by calendar time (`data.py`):** Sorts tickets stably from oldest to newest (`mergesort`). The **oldest 80%** (`127,904` rows) becomes the study book; the **newest 20%** (`31,976` rows) becomes the future exam.
4. **Build helpful clues (`src/fine_radar/features.py`):** Converts dates into gaps and calendar numbers (`days_to_hearing`, `issue_month`, etc.), sums total fees, groups owner states (`MI`, `OUT_OF_STATE`, `missing`), and counts how common text labels are — *strictly without peeking at outcomes*.
5. **Pack everything into one sealed recipe (`src/fine_radar/pipeline.py`):** Bundles feature creation, missing-value filling, category encoding, optional scaling, and the ML model inside one `scikit-learn` `Pipeline` so training and real-world scoring work identically.
6. **Tune fairly & pick the winner (`src/fine_radar/train.py`):** Tests settings for both `LogisticRegression` and `HistGradientBoosting` using **5 rolling past-to-future folds (`TimeSeriesSplit`)** on the oldest 80% only. Picks the winner by **CV ROC-AUC** and locks each model's decision cutoff (*threshold*) using out-of-fold predictions from the oldest 80%.
7. **Evaluate, audit & save (`evaluate.py` + `ablation.py`):** Generates static charts, interactive JSON data, permutation importances, and runs the honest **Day-0 issuance-time ablation** without post-hearing columns.
8. **Rank future tickets & serve the dashboard (`predict.py` + `app/`):** Scores all `61,001` unlabeled tickets into [`outputs/predictions.csv`](outputs/predictions.csv) and serves them cleanly via FastAPI + Plotly.js.

**Tech Stack:** Python 3.10+ · `pandas` & `numpy` · `scikit-learn` (`Pipeline`, `ColumnTransformer`, `TimeSeriesSplit`, `RandomizedSearchCV`, `HistGradientBoostingClassifier`, `LogisticRegression`) · `joblib` · `matplotlib` (static PNG plots) · **FastAPI** + `uvicorn` + `pydantic` (REST API & validation) · HTML/CSS/JS + **Plotly.js** (interactive dashboard) · `pytest` & `httpx` · GitHub Actions CI.

---

## 5. Where the Data Comes From & How We Keep It Fair

### The 4 Raw Data Files (Not Stored on GitHub — Excluded by `.gitignore`)

| File Name | Everyday Meaning | How Fine Radar Uses It |
| :--- | :--- | :--- |
| **`train.csv`** | Past tickets with known outcomes (`compliance` = `1` paid on time, `0` not paid) | Cleaned, split chronologically into 80% train / 20% holdout |
| **`test.csv`** | Newer unlabeled tickets (`2012–2016`) waiting to be prioritized | Scored and ranked into `outputs/predictions.csv` (`61,001` rows) |
| **`addresses.csv`** | Directory linking each `ticket_id` to its street address | Deduplicated and left-joined onto tickets (target-free) |
| **`latlons.csv`** | Map book linking each street address to `lat` & `lon` coordinates | Deduplicated and left-joined so properties have map positions |

### The 7 Anti-Cheating (Leakage-Free) Safeguards

*Data leakage* happens when a computer accidentally peeks at the answer sheet or the future while studying — producing impressive fake scores that collapse in real life. Fine Radar builds **7 safeguards** directly into code:

1. **Answer-sheet columns deleted immediately:** `payment_amount`, `balance_due`, `payment_date`, `payment_status`, `collection_status`, and `compliance_detail` (present only in `train.csv`) are dropped on load.
2. **Outcome-free location join:** `addresses.csv` and `latlons.csv` are deduplicated and joined strictly on IDs and street addresses — never outcomes.
3. **Unlabeled cases removed cleanly:** Rows missing `compliance` (dismissed / not-responsible rulings) are dropped before splitting.
4. **Calendar-order 80/20 split (no random shuffling):** Tickets are sorted by `ticket_issued_date` (`1988-05-06` → `2009-09-04` train; `2009-09-04` → `2011-12-30` holdout). *(Most tickets are from 2004–2011, with a few earlier-dated entries.)*
5. **Time-aware cross-validation:** Every one of the 5 `TimeSeriesSplit` rounds trains on *earlier* tickets and validates on *later* tickets.
6. **Single sealed `Pipeline`:** Imputers (medians), frequency counts, one-hot encoders, and scalers fit **only** on training rows — proven by an automated poisoning test in [`tests/test_fine_radar.py`](tests/test_fine_radar.py).
7. **Cutoff chosen from the past only:** Probability thresholds maximizing F1 are computed from out-of-fold CV predictions on the oldest 80%, then locked before touching the newest 20% holdout.

---

## 6. Model Results & Charts (Explained Simply)

> **Evaluation Transparency Note:** **CV ROC-AUC** (`TimeSeriesSplit` on the oldest 80%) is the **primary metric** used to choose the winning model. Because the newest 20% holdout (`31,976` tickets: `2,076` paid on time, `29,900` unpaid) was inspected multiple times during debugging, treat it as a realistic final check rather than a strictly untouched single-look test.

### Side-by-Side Model Comparison

| Model | CV ROC-AUC *(Oldest 80%, 5-fold)* | Holdout ROC-AUC *(Newest 20%)* | Avg Precision *(PR-AUC)* | Precision *(When Predicting Paid)* | Recall *(Paid Tickets Caught)* | F1 Score | Fixed CV Threshold | Search + Fit Time |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`HistGradientBoosting`** *(Winner)* | **`0.7930 ± 0.0385`** | **`0.7820`** | **`0.4526`** | **`0.8991`** (89.9%) | `0.2746` (27.5%) | **`0.4207`** | `0.3743` | `123.24 s` |
| `Logistic Regression (balanced)` | `0.7714 ± 0.0408` | `0.7577` | `0.2635` | `0.2808` (28.1%) | **`0.5010`** (50.1%) | `0.3599` | `0.4907` | `44.82 s` |

**Winning hyperparameters (from [`models/training_metadata.json`](models/training_metadata.json), `random_state=42`, total run `200.77 s`):**
- **`HistGradientBoosting`:** `learning_rate=0.1`, `max_iter=180`, `max_leaf_nodes=15`, `min_samples_leaf=20`, `l2_regularization=0.1`, `class_weight=None`
- **`Logistic Regression`:** `C=5.0`, `max_iter=1000`, `class_weight="balanced"`

**What these numbers mean in plain English:**
- **Clear winner on ranking:** `HistGradientBoosting` beats `Logistic Regression` by **`+0.0243` ROC-AUC** and **`+0.1891` Average Precision** on the holdout.
- **High confidence when predicting "Paid":** At its locked cutoff (`0.3743`), nearly **9 out of 10** tickets it labels as "Paid on time" truly were paid (`89.91%` precision), though it stays cautious and catches `27.46%` of all paid tickets.
- **Natural time drift is expected:** Holdout ROC-AUC (`0.7820`) sits slightly below CV mean (`0.7930`), and fold spread is meaningful (`± 0.0385` / `± 0.0408`) because city policies and economic conditions shift year to year.
- **Why the cutoff became conservative:** On-time payment fell from **`7.44%`** (older 80%) to **`6.49%`** (newer 20%), naturally pulling the `0.3743` cutoff toward high precision and lower recall.
- **Earlier-run note:** Before threshold selection was moved strictly inside CV, tuning thresholds directly on the holdout picked `0.2398` (HGB, holdout F1 `0.4371`) and `0.6063` (Logistic, holdout F1 `0.3903`). Moving cutoff selection into CV removed that holdout peek without changing `ROC-AUC` or `AP`.

---

### Visual Walkthrough of the 4 Static Evaluation Charts

These PNG figures are saved directly in `outputs/` by [`src/fine_radar/evaluate.py`](src/fine_radar/evaluate.py).

#### A. ROC Curve — *How Well Does the Model Separate Paid From Unpaid?*
![ROC Curve — Held-Out Newest 20%](outputs/roc_curve.png)

- **How to read it:** The dashed diagonal line is random coin-flip guessing (`AUC = 0.50`). The closer a curve bends toward the **top-left corner**, the better it puts paid tickets ahead of unpaid tickets.
- **What it shows:** `HistGradientBoosting` (`AUC = 0.782`) stays consistently above `Logistic Regression` (`AUC = 0.758`) across virtually every threshold.

#### B. Precision-Recall Curve — *Spotting Rare Paid Tickets Without False Alarms*
![Precision-Recall Curve — Held-Out Newest 20%](outputs/pr_curve.png)

- **How to read it:** Only **6.5%** of holdout tickets were paid (dashed horizontal line). A taller curve further above that baseline means the model spots rare paid tickets cleanly without burying staff in false alarms.
- **What it shows:** `HistGradientBoosting` reaches **`AP = 0.453`** — nearly **7×** the `0.065` random rate — far ahead of `Logistic Regression` (`AP = 0.263`).

#### C. Confusion Matrix — *Exact Ticket Counts at Cutoff `0.3743`*
![Confusion Matrix — HistGradientBoosting (thr=0.374)](outputs/confusion_matrix.png)

On all **`31,976` holdout tickets** scored by `HistGradientBoosting`:

| Category | Tickets | Plain-English Meaning |
| :--- | :---: | :--- |
| **True Negative** (Actual: Unpaid, Predicted: Unpaid) | `29,836` | Correctly recognized as unpaid / needing follow-up |
| **False Positive** (Actual: Unpaid, Predicted: Paid) | `64` | Very rare mistakes — only 64 unpaid tickets mistakenly called "Paid" |
| **False Negative** (Actual: Paid, Predicted: Unpaid) | `1,506` | Paid tickets where the model played it safe and kept them flagged |
| **True Positive** (Actual: Paid, Predicted: Paid) | `570` | Paid tickets spotted cleanly (`570 / (570 + 64) = 89.9%` precision; `570 / 2,076 = 27.5%` recall) |

#### D. Calibration Plot — *Can You Trust the Percentage Numbers?*
![Calibration Plot — Held-Out Newest 20%](outputs/calibration_plot.png)

- **How to read it:** If a model says *"30% chance of payment"*, ideally roughly 30% of those tickets really are paid — putting the dots right on the dashed diagonal line.
- **What it shows:**
  - **`HistGradientBoosting` (dark blue)** hugs the diagonal closely — in its top bucket, predicted chance is **`32.1%`** vs. **`31.9%`** actually paid. **Its percentages are trustworthy.**
  - **`Logistic Regression (balanced)` (light blue)** sits far below the diagonal — in its top bucket, it predicts **`79.3%`** when only **`31.1%`** actually paid (because `class_weight="balanced"` deliberately inflates the rare class during training). **Use it as a ranking baseline only.**

---

## 7. What Clues Matter Most? (Feature Insights & Day-0 Audit)

![Top 20 Feature Importances (Permutation Importance on Held-Out Set)](outputs/feature_importance.png)

We compute **permutation importance** on up to `12,000` holdout tickets (`5` repeats): we shuffle one column at a time (like scrambling one line on every form) and measure how much `ROC-AUC` drops. A taller bar means the model depended more heavily on that clue. *(Note: This is descriptive only — never used to pick features.)*

### Critical Honest Audit: Post-Hearing vs. Day-0 Issuance-Time Ablation

Being present inside `test.csv` does **not** mean a column existed the second an inspector wrote the ticket on Day 0:
- **`late_fee`** (usually 10% of the fine) almost mirrors `disposition`: **`99.6%`** of *Responsible by Default* tickets carry `late_fee > 0`, vs. only **`3.2%`** of *Responsible by Admission*. On-time payment jumps from **`4.15%`** (`late_fee > 0`) to **`36.24%`** (`late_fee == 0`).
- **`disposition`** is the hearing ruling — which only exists *after* a court hearing.

To show honestly what performance looks like **on Day 0**, [`src/fine_radar/ablation.py`](src/fine_radar/ablation.py) trains the exact same `HistGradientBoosting` hyperparameters after dropping **`late_fee`**, **`disposition`**, **`judgment_amount`**, **`total_fee`** (which includes `late_fee`), and the 5 constant/near-constant columns (`admin_fee`, `state_fee`, `clean_up_cost`, `grafitti_status`, `country_group`):

| Model Version | CV ROC-AUC | Holdout ROC-AUC | Holdout AP | CV Threshold | Precision | Recall | F1 Score |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Full Post-Hearing Model** *(Main)* | `0.7930 ± 0.0385` | **`0.7820`** | **`0.4526`** | `0.3743` | `0.8991` | `0.2746` | `0.4207` |
| **Day-0 Issuance-Time Ablation** | `0.6584 ± 0.0516` | **`0.6606`** | **`0.1384`** | `0.6229` | `0.8864`\* | `0.0188`\* | `0.0368`\* |
| **Gap (Ablation − Full)** | **`-0.1346`** | **`-0.1213`** | **`-0.3142`** | `+0.2486` | — | — | — |

*\*At the ablation's high `0.6229` cutoff, only **~`44` tickets** out of `31,976` are flagged as paid (**~`39` true positives** out of `2,076`). With so few flags, precision/recall/F1 swing wildly — compare the two models with **`ROC-AUC` and `AP`** instead (recorded in [`outputs/ablation_results.json`](outputs/ablation_results.json); exact ROC-AUC gap `0.78196 - 0.66065 = 0.12131`).*

> **Note on `hearing_date` in the ablation:** `days_to_hearing` and `has_hearing_date` remain because `hearing_date` is filled on `99.86%` of `train.csv` and `96.4%` of `test.csv` (median gaps of 55 and 30 days), though rescheduled hearings could still introduce minor post-issuance updates.

### Complete Plain-English Feature Dictionary (All 22 Engineered Features)

`BlightFeatureEngineer` builds **`22` features** (`15` numeric, `3` low-cardinality categories, `4` high-cardinality categories). The table below lists the **top 20** from [`outputs/feature_importance.csv`](outputs/feature_importance.csv) plus the remaining 2 derived features:

| Rank | Feature | Holdout Drop (`mean ± std`) | Plain-English Explanation & Audit Note |
| :---: | :--- | :---: | :--- |
| 1 | `late_fee` — Late fee ($) | `0.0659 ± 0.0034` | **Strongest signal (post-hearing).** Statutory 10% late fee strongly linked to default vs. admission. |
| 2 | `fine_amount` — Base fine ($) | `0.0478 ± 0.0030` | Ordinance fine size; different fine tiers show very different payment rates. |
| 3 | `disposition` — Hearing ruling (freq.) | `0.0279 ± 0.0032` | **Post-hearing.** How common that ruling was in training data (target-free frequency encoding). |
| 4 | `violation_code` — Offense code (freq.) | `0.0135 ± 0.0015` | How common the specific blight code is (e.g., `9-1-36(a)`, `22-2-88`). |
| 5 | `lat` — Property latitude | `0.0092 ± 0.0018` | North-south map coordinate joined from `addresses.csv` + `latlons.csv`. |
| 6 | `lon` — Property longitude | `0.0087 ± 0.0015` | East-west map coordinate capturing neighborhood-level compliance patterns. |
| 7 | `issue_month` — Month issued | `0.0044 ± 0.0010` | Calendar month (`1–12`), capturing modest seasonal patterns. |
| 8 | `days_to_hearing` — Issue-to-hearing gap | `0.0037 ± 0.0046` | Days from ticket date to hearing. **Error bar crosses zero** — not a reliable standalone signal. |
| 9 | `inspector_name` — Inspector (freq.) | `0.0030 ± 0.0031` | How often the issuing inspector appears in training data. |
| 10 | `agency_name` — City agency (freq.) | `0.0020 ± 0.0006` | Issuing department (e.g., Buildings & Safety vs. Public Works). |
| 11 | `has_hearing_date` — Hearing scheduled? | `0.0018 ± 0.0001` | `1` if a hearing date was recorded, `0` if missing. |
| 12 | `state_group` — Owner state | `0.0007 ± 0.0002` | Grouped into `MI`, `OUT_OF_STATE`, or `missing`. |
| 13 | `discount_amount` — Discount ($) | `0.0002 ± 0.0000` | Any fee reduction recorded on the ticket. |
| 14–20 | `country_group`, `judgment_amount`, `admin_fee`, `state_fee`, `clean_up_cost`, `issue_year`, `grafitti_status` | `0.0000 ± 0.0000` | Zero holdout impact (constant, near-constant, collinear, or non-extrapolating year splits — explained below). |
| — | `total_fee` & `issue_dayofweek` | *(not in top 20 CSV)* | Calculated total fee (sum of fine + fees − discount) and day of week (`0=Mon` to `6=Sun`). |

**Why those 7 features show `0.0000` holdout importance:**
- **Strictly constant in `train.csv`:** `admin_fee` (`$20`), `state_fee` (`$10`), `clean_up_cost` (`$0` in train; non-zero on `298` distinct values in `test.csv`), and `grafitti_status` (`missing` in train). Retained in the saved model for reload compatibility; safe candidates to drop in the next retrain.
- **Nearly constant:** `country_group` (`31,967` USA vs. `9` NON_USA in holdout; constant in `test.csv`).
- **Redundant / collinear:** `judgment_amount` is simply the sum of the fine and fee columns.
- **Cannot extrapolate forward:** `issue_year` — tree rules learned on `2004–2009` years cannot predict future years like `2012–2016`.

---

## 8. The 61,001 Scored Future Tickets (`predictions.csv`)

[`outputs/predictions.csv`](outputs/predictions.csv) ranks every unlabeled ticket from `test.csv` (`2012–2016`) using the saved `HistGradientBoosting` pipeline:
- **Probability range:** `0.002147` (`0.21%`) to `0.996183` (`99.62%`)
- **Average predicted chance paid on time:** **`13.42%`** (median: **`7.35%`**)

### Risk Tier Breakdown

| Risk Tier | Predicted Chance Paid On Time | Ticket Count | Share of Queue | Recommended Action |
| :--- | :---: | :---: | :---: | :--- |
| **High Risk** | `< 8%` | `35,361` | `57.97%` | Prioritize first for payment-plan offers, reminders, and supportive outreach |
| **Medium Risk** | `8% – 19.99%` | `18,207` | `29.85%` | Include in standard reminder cycles |
| **Lower Risk** | `≥ 20%` | `7,433` | `12.19%` | Lowest urgency relative to ~7% historical compliance |

*(Sum: `35,361 + 18,207 + 7,433 = 61,001`; percentages total `100.01%` due to rounding.)*

### Example Rows (Top 3 & Bottom 3)

| Queue Position | `ticket_id` | Predicted Prob. Paid On Time | `priority_rank` | Interpretation |
| :--- | :---: | :---: | :---: | :--- |
| **Review First (Highest Risk)** | `368685` | `0.002147` (`0.21%`) | `1` | Least likely to be paid on time |
| | `345067` | `0.002240` (`0.22%`) | `2` | Very high risk of non-payment |
| | `372083` | `0.002351` (`0.24%`) | `3` | Very high risk of non-payment |
| **Review Last (Lowest Risk)** | `367307` | `0.983088` (`98.31%`) | `60999` | Very likely to be paid on time |
| | `336454` | `0.985206` (`98.52%`) | `61000` | Very likely to be paid on time |
| | `301665` | `0.996183` (`99.62%`) | `61001` | Most likely to be paid on time |

---

## 9. The 5 Big Engineering Principles (Explained Simply)

| Principle | Everyday Meaning | How Fine Radar Implements It |
| :--- | :--- | :--- |
| **1. Leakage Prevention** | Never let the student peek at the answer key while studying. | 6 outcome columns dropped immediately; `FrequencyEncoder` and imputers fit only inside training folds; verified by an automated poisoning test. |
| **2. Time-Aware Evaluation** | Judge a forecast the way real life works: past predicts future. | Stable chronological 80/20 split by `ticket_issued_date` + 5-fold `TimeSeriesSplit` CV + locked CV thresholds. |
| **3. Reproducibility** | Anyone running the project gets the same trustworthy results. | Fixed `random_state=42`, single `sklearn` `Pipeline`, saved `training_metadata.json`, and `scripts/verify_artifacts.py`. |
| **4. Honest Scope & Calibration** | Tell users what the numbers *really* mean — including limits. | Day-0 ablation reported right beside full scores; calibration chart shows HGB probabilities match reality while Logistic scores do not. |
| **5. Automated Quality Checks** | Catch bugs automatically instead of guessing manually. | **17 `pytest` tests** (core ML + FastAPI API + validation), regex-safe search, HTML escaping, ISO date validation, and GitHub Actions CI. |

---

## 10. How to Run the Project (Step-by-Step)

### Option A — Instant Dashboard & Demo (No Dataset Download Needed!)

All evaluation outputs, charts, and all `61,001` predictions are already saved in `outputs/` and `models/`, so you can launch the dashboard immediately:

1. **Install Python packages (one time):**
   ```powershell
   pip install -r requirements.txt
   ```
2. **Start the dashboard:**
   - **Windows one-click:** Double-click **`start_dashboard.bat`**
   - **Or via terminal (Windows PowerShell):**
     ```powershell
     $env:PYTHONPATH="src;."
     python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
     ```
   - **Or via terminal (macOS / Linux):**
     ```bash
     PYTHONPATH=src:. python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
     ```
3. **Open in your browser:** `http://127.0.0.1:8000`  
   *(Direct section links also work: `#overview`, `#comparison`, `#features`, `#predict`, `#queue`, plus `?theme=dark`.)*

---

### Option B — Full Retrain From Scratch (Using Raw Detroit CSV Files)

Raw CSVs are excluded by `.gitignore`. To reproduce training from scratch, download `train.csv`, `test.csv`, `addresses.csv`, and `latlons.csv` (see [Section 16](#16-data-sources--contributors)) into `data/raw/` (or point `FINE_RADAR_DATA_DIR` to their folder), then run:

```bash
# 1. (Optional) Inspect raw loading and the chronological 80/20 split
python -m fine_radar.data

# 2. Train both models with 5-fold TimeSeriesSplit, lock CV thresholds, and save all charts/JSON
python -m fine_radar.train

# 3. Run the Day-0 issuance-time ablation and save JSON results
python -m fine_radar.ablation --output outputs/ablation_results.json

# 4. Score all 61,001 unlabeled tickets -> outputs/predictions.csv
python -m fine_radar.predict
```

---

### Option C — Verification, Tests & Code Quality Commands

```bash
# Print a clean viva walkthrough directly from saved outputs (works offline)
python scripts/viva_demo.py              # or: overview | ablation | queue

# Verify all 15 committed artifacts and cross-file numerical invariants
python scripts/verify_artifacts.py

# Run all automated tests (17 total; 1 reload test skips cleanly if raw test.csv isn't present)
python -m pytest -v

# Check formatting & linting (installed via requirements.txt)
python -m ruff check src app tests scripts
python -m black --check src app tests scripts
```

### Backend REST API Reference ([`app/main.py`](app/main.py))

| Method & Endpoint | Purpose |
| :--- | :--- |
| `GET /` | Serves the single-page Fine Radar web dashboard |
| `GET /api/health` | Readiness check for model, metrics, predictions, and ablation JSON |
| `GET /api/overview` | Headline metrics, training metadata, and queue risk-tier counts |
| `GET /api/curves` | Downsampled ROC and Precision-Recall curves for both models |
| `GET /api/confusion-matrix` | Winning model confusion matrix counts and CV-threshold note |
| `GET /api/calibration` | 10-bin quantile calibration curve data for both models |
| `GET /api/features` | Top 20 permutation importances with plain-English labels & descriptions |
| `GET /api/ablation` | Day-0 issuance-time ablation comparison payload |
| `GET /api/options` | Training-only dropdown presets and median defaults for the prediction form |
| `POST /api/predict` | Validates ISO dates & bounds, then scores a ticket through the saved `Pipeline` |
| `GET /api/queue` | Paginated, literal-search, sortable, risk-filtered slice of `predictions.csv` |
| `GET /api/download/predictions` | Downloads the complete `outputs/predictions.csv` file |

---

## 11. How to Present This Project (Viva & Review Guide)

Run **`python scripts/viva_demo.py`** in a terminal alongside the open browser dashboard at `http://127.0.0.1:8000`:

| Likely Question | Ready, Honest Answer | Where to Show It |
| :--- | :--- | :--- |
| **Why didn't you report Accuracy?** | `93.5%` of holdout tickets go unpaid — a dummy model guessing *"unpaid"* gets `93.5%` accuracy while finding zero paid tickets. We use `ROC-AUC`, `AP`, `Precision`, `Recall`, and `F1`. | Overview KPIs + Model Comparison |
| **How did you avoid data leakage?** | Dropped 6 outcome columns, joined locations strictly by ID/address, split chronologically 80/20, tuned with `TimeSeriesSplit`, locked thresholds from CV, and sealed preprocessing in one `Pipeline`. | Overview Timeline + `tests/test_fine_radar.py` |
| **Why is `late_fee` the #1 feature?** | In post-hearing records, `99.6%` of *Default* tickets have `late_fee > 0` vs. `3.2%` of *Admission*. It is **not** available on Day 0 — which is why we ran and reported our Day-0 ablation (`0.6606` vs. `0.7820`). | Model Comparison → Day-0 Ablation Table |
| **Which model gives reliable percentages?** | `HistGradientBoosting` (top bucket: `32.1%` predicted vs. `31.9%` observed). `Logistic Regression` uses `class_weight="balanced"`, inflating its probabilities (`79.3%` predicted vs. `31.1%` observed). | Model Comparison → Calibration Plot |
| **What happens if someone enters a bad date or `[` in search?** | Pydantic rejects invalid ISO dates with HTTP `422`, and `/api/queue` uses literal substring search (`regex=False`) so special characters never trigger `500` errors. | `tests/test_api.py` + Predict Ticket |
| **How do we know the numbers match across files?** | `python scripts/verify_artifacts.py` checks 15 outputs and mathematical invariants (`TN+FP+FN+TP == 31,976`, sorted probabilities, contiguous ranks `1..61,001`). | Terminal + `.github/workflows/ci.yml` |

---

## 12. Folder Guide (What Every File Does)

| Folder / File | Plain-English Purpose |
| :--- | :--- |
| **`src/fine_radar/data.py`** | Loads raw CSVs safely, merges addresses/coordinates, deletes leakage columns, and splits chronologically 80/20. |
| **`src/fine_radar/features.py`** | Builds 22 target-free features (`BlightFeatureEngineer`), `FrequencyEncoder` (with `NotFittedError` guard), and plain-English descriptions. |
| **`src/fine_radar/pipeline.py`** | Assembles the sealed end-to-end `scikit-learn` `Pipeline` for both `logistic` and `hgb`. |
| **`src/fine_radar/train.py`** | Runs `TimeSeriesSplit` `RandomizedSearchCV`, locks CV F1 thresholds, saves `models/*.joblib` & `training_metadata.json`. |
| **`src/fine_radar/evaluate.py`** | Computes metrics, permutation importance, 5 static PNG charts, and dashboard JSON payloads. |
| **`src/fine_radar/ablation.py`** | Runs the Day-0 issuance-time ablation (supports `--output` and `--n-splits` CLI flags). |
| **`src/fine_radar/predict.py`** | Scores `test.csv` and saves priority-ranked `outputs/predictions.csv`. |
| **`app/main.py`** | FastAPI server with 12 routes, ISO date validation, regex-safe queue search, and friendly error responses. |
| **`app/static/`** | Responsive dashboard frontend (`index.html`, `styles.css`, `app.js`) with Plotly.js, HTML escaping, hash routing, and dark mode. |
| **`models/`** | Saved pipelines (`.joblib`, gitignored) and tracked `training_metadata.json`. |
| **`outputs/`** | All committed charts (`.png`), metrics/ablation/curve `.json` files, `.csv` tables, and `predictions.csv`. |
| **`scripts/verify_artifacts.py`** | Automatically verifies all 15 artifacts and numerical invariants. |
| **`scripts/viva_demo.py`** | Prints a concise presentation summary directly from saved outputs (no raw CSV needed). |
| **`tests/test_fine_radar.py`** | 12 unit, leakage, edge-case, ablation-isolation, and fresh-process reload tests. |
| **`tests/test_api.py`** | 5 FastAPI integration tests (health, HTML root, data endpoints, queue filtering/regex safety, prediction validation). |
| **`docs/screenshots/`** | 6 live dashboard screenshots embedded in this README. |
| **`.github/workflows/ci.yml`** | GitHub Actions workflow checking artifacts, `pytest`, `ruff`, and `black` on every push/PR. |
| **`start_dashboard.bat`** | One-click Windows launcher that opens `http://127.0.0.1:8000`. |
| **`pyproject.toml` & `requirements.txt`** | Python package metadata, linter/test config, and dependency list. |

---

## 13. Common Questions & Troubleshooting

- **Do I have to download the raw CSVs just to see the project?**  
  **No!** Option A launches the full interactive dashboard, charts, ablation view, and all `61,001` predictions immediately using the committed files in `outputs/` and `models/`.
- **Why is 1 test (`test_saved_model_reloads_in_fresh_process`) skipped when I run `pytest`?**  
  That test reloads `models/best_pipeline.joblib` against the raw `test.csv`. Because raw CSV files are excluded by `.gitignore`, it cleanly skips when `test.csv` is not on your laptop and runs automatically when raw data is present.
- **I see `InconsistentVersionWarning: Trying to unpickle estimator ...` when loading `best_pipeline.joblib`.**  
  That happens if the saved `.joblib` was trained with a newer `scikit-learn` version than the one installed locally. The app still loads and serves all saved charts/predictions; if you want zero warnings, retrain locally once you place the raw CSVs in `data/raw/` (Option B).
- **Port `8000` is already in use!**  
  Run uvicorn on another port, e.g.: `python -m uvicorn app.main:app --host 127.0.0.1 --port 8080`, then open `http://127.0.0.1:8080`.
- **The dashboard looks empty or shows a warning banner.**  
  Make sure you started uvicorn from the repository root (`P4AI 2ND`) and confirm `outputs/metrics.json` exists by running `python scripts/verify_artifacts.py`.
- **Why doesn't the Priority Queue just say "Paid" or "Unpaid"?**  
  Because ~93% of tickets go unpaid, a hard Yes/No label gives staff almost no ordering to work from. Ranking from `0.21%` to `99.62%` lets a team with limited hours always start at the highest-risk tickets first.

---

## 14. Simple Word Glossary

| Word | Simple Explanation |
| :--- | :--- |
| **Blight Ticket** | A city fine given to a property owner for issues like trash, overgrown weeds, or unsafe buildings. |
| **Class Imbalance** | When one outcome is way rarer than the other (here: ~7% paid vs. ~93% unpaid). |
| **Data Leakage** | Accidentally letting a model peek at the answer sheet or future data while training — causing fake high scores. |
| **Chronological Split** | Splitting records by calendar date instead of shuffling, so older tickets train the model and newer tickets test it. |
| **Holdout Set** | A newer slice of historical tickets (`20%`) kept out of training to measure real-world future performance. |
| **Cross-Validation (`TimeSeriesSplit`)** | Running multiple rolling past-to-future practice tests inside the training data to verify consistency. |
| **ROC-AUC** | A ranking score from `0.5` (coin flip) to `1.0` (perfect): *if you pick one paid and one unpaid ticket at random, how often does the model rank the paid one higher?* |
| **Average Precision (PR-AUC)** | A stricter ranking score focused on spotting the rare group (paid tickets) without too many false alarms. |
| **Threshold (Cutoff)** | The line turning a probability percentage into a Yes/No decision (here `0.3743` for `HistGradientBoosting`). |
| **Precision** | Out of all tickets the model called *"Paid"*, what share actually were paid? (`89.9%` for HGB.) |
| **Recall** | Out of all tickets that *actually were Paid*, what share did the model catch? (`27.5%` for HGB.) |
| **F1 Score** | One balanced score blending Precision and Recall. |
| **Calibration** | Whether a model's percentages match real life (if it says `30%`, roughly 3 in 10 really happen). |
| **Permutation Importance** | Measuring how much a clue matters by scrambling that single column and seeing how much `ROC-AUC` drops. |
| **Ablation Study** | Deliberately removing certain clues (here, post-hearing columns) to measure how much they boosted the score. |
| **Frequency Encoding** | Turning text names (like violation codes) into how often they appeared in training data — without ever using payment outcomes. |
| **Pipeline** | Bundling data prep, feature building, and the ML model into one sealed recipe so training and predictions match perfectly. |
| **Priority Rank** | A queue number from `1` to `61,001`, where `#1` is the ticket least likely to be paid on time. |

---

## 15. Limitations, Ethics & Responsible Use

- **Not for Day-0 issuance decisions:** Because `late_fee` and `disposition` are recorded after a hearing, the headline score (`0.7820`) applies **only** to post-hearing prioritization. For Day-0 scoring, use an issuance-time model (our ablation baseline scored `0.6606`).
- **Historical & policy drift:** Past patterns reflect Detroit's fee rules and enforcement behavior during the training years. Legal reforms or payment-assistance programs can shift compliance rates over time.
- **Major real-world gap (`2012–2016`):** The unlabeled test period follows our holdout years and spans Detroit's `2013–2014` municipal bankruptcy, creating real distribution shift.
- **Repeated holdout inspection:** Because the newest `20%` holdout was checked multiple times during development, **`CV ROC-AUC`** remains the primary evidence for selecting the winning model.
- **Missing records:** Tickets lacking hearing dates or map coordinates rely on median/constant imputation and missing-value indicators.
- **Fairness, equity & human review:** Property coordinates (`lat`/`lon`) and violation histories can correlate with neighborhood income. Fine Radar should **never** trigger automated penalties — it should help human staff prioritize **supportive outreach** (friendly reminders, payment plans, flexible resolution options).

---

## 16. Data Sources & Contributors

- **Detroit Open Data Portal:** https://data.detroitmi.gov/
- **Course Mirror (University of Michigan — *Applied Machine Learning in Python*):** `https://github.com/ycchen00/Applied-Machine-Learning-in-Python` (`train.csv`, `test.csv`, `addresses.csv`, `latlons.csv`)
- **Kaggle Competition:** [Detroit Blight Ticket Compliance](https://www.kaggle.com/c/detroit-blight-ticket-compliance)
- **Contributors:** Umama & Aiza Kashif — see `git log` for full commit history.
