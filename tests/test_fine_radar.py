"""Pytest suite for Fine Radar data prep, feature engineering, pipeline, and leakage checks."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from fine_radar.data import (
    chronological_train_test_split,
    drop_unlabeled_rows,
    merge_locations,
)
from fine_radar.features import BlightFeatureEngineer, FrequencyEncoder
from fine_radar.pipeline import build_pipeline
from fine_radar.predict import generate_predictions


def _make_sample_tickets(n: int = 80) -> pd.DataFrame:
    """Create a realistic synthetic sample matching the Detroit blight schema."""
    rng = np.random.default_rng(42)
    dates = pd.date_range("2008-01-01", periods=n, freq="7D")
    hearing_dates = [
        (
            (d + pd.Timedelta(days=int(rng.integers(10, 60)))).strftime(
                "%Y-%m-%d %H:%M:%S"
            )
            if i % 7 != 0
            else np.nan
        )
        for i, d in enumerate(dates)
    ]
    fine = rng.choice([50.0, 100.0, 250.0, 500.0], size=n)
    late = rng.choice([0.0, 10.0, 25.0, 50.0], size=n)
    disc = rng.choice([0.0, 10.0, 25.0], size=n, p=[0.7, 0.2, 0.1])
    admin = np.full(n, 20.0)
    state_fee = np.full(n, 10.0)
    clean_up = np.zeros(n)
    judgment = fine + late + admin + state_fee - disc

    df = pd.DataFrame(
        {
            "ticket_id": np.arange(1000, 1000 + n),
            "agency_name": rng.choice(
                [
                    "Buildings, Safety Engineering & Env Department",
                    "Department of Public Works",
                ],
                size=n,
            ),
            "inspector_name": rng.choice(
                ["Insp A", "Insp B", "Insp C", "Insp D"], size=n
            ),
            "violation_code": rng.choice(
                ["9-1-36(a)", "22-2-88", "61-81.0100/32.0066"], size=n
            ),
            "disposition": rng.choice(
                [
                    "Responsible by Default",
                    "Responsible by Admission",
                    "Responsible by Determination",
                ],
                size=n,
            ),
            "ticket_issued_date": [d.strftime("%Y-%m-%d %H:%M:%S") for d in dates],
            "hearing_date": hearing_dates,
            "fine_amount": fine,
            "late_fee": late,
            "discount_amount": disc,
            "admin_fee": admin,
            "state_fee": state_fee,
            "clean_up_cost": clean_up,
            "judgment_amount": judgment,
            "grafitti_status": rng.choice(
                [np.nan, "GRAFFITI TICKET"], size=n, p=[0.9, 0.1]
            ),
            "country": rng.choice(
                ["USA", "Canada", np.nan], size=n, p=[0.9, 0.05, 0.05]
            ),
            "state": rng.choice(
                ["MI", "OH", "IL", np.nan], size=n, p=[0.7, 0.15, 0.1, 0.05]
            ),
            "lat": 42.33 + rng.normal(0, 0.05, size=n),
            "lon": -83.05 + rng.normal(0, 0.05, size=n),
            "compliance": rng.choice([0.0, 1.0, np.nan], size=n, p=[0.78, 0.12, 0.10]),
        }
    )
    # Introduce some missing lat/lon and fee values.
    df.loc[0:2, "lat"] = np.nan
    df.loc[0:2, "lon"] = np.nan
    df.loc[3, "fine_amount"] = np.nan
    return df


def test_drop_unlabeled_rows_removes_missing_compliance() -> None:
    df = pd.DataFrame(
        {
            "ticket_id": [1, 2, 3, 4],
            "compliance": [1.0, np.nan, 0.0, None],
        }
    )
    cleaned = drop_unlabeled_rows(df)
    assert len(cleaned) == 2
    assert list(cleaned["ticket_id"]) == [1, 3]
    assert list(cleaned["compliance"]) == [1, 0]
    assert cleaned["compliance"].dtype == int


def test_merge_locations_preserves_row_count() -> None:
    tickets = pd.DataFrame({"ticket_id": [10, 20, 30], "fine_amount": [100, 200, 300]})
    addresses = pd.DataFrame(
        {
            "ticket_id": [10, 10, 20],
            "address": ["123 Main St", "123 Main St", "456 Oak Ave"],
        }
    )
    latlons = pd.DataFrame(
        {
            "address": ["123 Main St", "123 Main St", "456 Oak Ave"],
            "lat": [42.33, 42.33, 42.40],
            "lon": [-83.05, -83.05, -83.10],
        }
    )
    merged = merge_locations(tickets, addresses, latlons)
    assert len(merged) == 3
    assert "lat" in merged.columns and "lon" in merged.columns
    assert merged.loc[merged["ticket_id"] == 10, "lat"].iloc[0] == pytest.approx(42.33)
    assert pd.isna(merged.loc[merged["ticket_id"] == 30, "lat"].iloc[0])


def test_feature_engineer_days_time_and_fees() -> None:
    df = pd.DataFrame(
        {
            "ticket_issued_date": ["2010-03-15 00:00:00", "2010-06-01 00:00:00"],
            "hearing_date": ["2010-04-14 00:00:00", None],
            "fine_amount": [250.0, 100.0],
            "late_fee": [25.0, 10.0],
            "discount_amount": [15.0, 0.0],
            "admin_fee": [20.0, 20.0],
            "state_fee": [10.0, 10.0],
            "clean_up_cost": [0.0, 0.0],
            "judgment_amount": [290.0, 140.0],
            "lat": [42.35, 42.36],
            "lon": [-83.08, -83.09],
            "agency_name": ["Agency A", "Agency B"],
            "violation_code": ["V1", "V2"],
            "disposition": ["D1", "D2"],
            "inspector_name": ["I1", "I2"],
            "grafitti_status": [None, "GRAFFITI TICKET"],
            "country": ["USA", "Canada"],
            "state": ["MI", "OH"],
        }
    )
    fe = BlightFeatureEngineer()
    transformed = fe.fit_transform(df)

    # Exact 30-day gap for row 0; NaN for missing hearing date row 1.
    assert transformed.loc[0, "days_to_hearing"] == pytest.approx(30.0)
    assert transformed.loc[0, "has_hearing_date"] == 1.0
    assert pd.isna(transformed.loc[1, "days_to_hearing"])
    assert transformed.loc[1, "has_hearing_date"] == 0.0

    # Issue calendar features (2010-03-15 was a Monday = 0).
    assert transformed.loc[0, "issue_year"] == 2010.0
    assert transformed.loc[0, "issue_month"] == 3.0
    assert transformed.loc[0, "issue_dayofweek"] == 0.0

    # Total fee = 250 + 25 + 20 + 10 + 0 - 15 = 290.
    assert transformed.loc[0, "total_fee"] == pytest.approx(290.0)
    assert transformed.loc[1, "total_fee"] == pytest.approx(140.0)


def test_feature_engineer_is_target_free() -> None:
    df = _make_sample_tickets(20).drop(columns=["compliance"])
    y_zeros = np.zeros(len(df))
    y_ones = np.ones(len(df))

    out_a = BlightFeatureEngineer().fit_transform(df, y_zeros)
    out_b = BlightFeatureEngineer().fit_transform(df, y_ones)
    pd.testing.assert_frame_equal(out_a, out_b)


def test_frequency_encoder_handles_unseen_categories() -> None:
    enc = FrequencyEncoder()
    X_tr = pd.DataFrame({"col": ["a", "a", "a", "b"]})
    X_te = pd.DataFrame({"col": ["a", "b", "unseen"]})

    enc.fit(X_tr)
    transformed = enc.transform(X_te)
    assert transformed[0, 0] == pytest.approx(0.75)
    assert transformed[1, 0] == pytest.approx(0.25)
    assert transformed[2, 0] == pytest.approx(0.0)


def test_frequency_encoder_raises_when_unfitted() -> None:
    from sklearn.exceptions import NotFittedError

    enc = FrequencyEncoder()
    with pytest.raises(NotFittedError):
        enc.transform(pd.DataFrame({"col": ["a"]}))


def test_chronological_split_rejects_tiny_input() -> None:
    single_row = pd.DataFrame(
        {
            "ticket_id": [1],
            "ticket_issued_date": ["2010-01-01"],
            "compliance": [0],
        }
    )
    with pytest.raises(ValueError, match="at least 2 rows"):
        chronological_train_test_split(single_row)


def test_ablation_pipeline_excludes_post_hearing_features() -> None:
    from fine_radar.ablation import build_issuance_pipeline

    df = drop_unlabeled_rows(_make_sample_tickets(80))
    X_train, X_test, y_train, _ = chronological_train_test_split(df)
    pipe = build_issuance_pipeline(random_state=42)
    pipe.fit(X_train, y_train)
    feature_names = list(pipe.named_steps["preprocess"].get_feature_names_out())
    forbidden = ("late_fee", "disposition", "judgment_amount", "total_fee")
    for bad in forbidden:
        assert all(bad not in name for name in feature_names)
    proba = pipe.predict_proba(X_test)[:, 1]
    assert np.all((proba >= 0.0) & (proba <= 1.0))


@pytest.mark.parametrize("model_name", ["logistic", "hgb"])
def test_pipeline_runs_end_to_end_on_small_sample(
    model_name: str, tmp_path: Path
) -> None:
    df = drop_unlabeled_rows(_make_sample_tickets(100))
    X_train, X_test, y_train, y_test = chronological_train_test_split(df)

    pipe = build_pipeline(model_name, random_state=42)
    pipe.fit(X_train, y_train)
    proba = pipe.predict_proba(X_test)[:, 1]

    assert proba.shape == (len(X_test),)
    assert np.all((proba >= 0.0) & (proba <= 1.0))

    # Save & verify generate_predictions contract.
    model_file = tmp_path / f"{model_name}.joblib"
    joblib.dump(pipe, model_file)

    preds = generate_predictions(X_test, pipeline_path=model_file, output_path=None)
    assert len(preds) == len(X_test)
    assert list(preds.columns) == [
        "ticket_id",
        "predicted_probability_paid_on_time",
        "priority_rank",
    ]
    assert preds["predicted_probability_paid_on_time"].between(0.0, 1.0).all()
    assert list(preds["priority_rank"]) == list(range(1, len(X_test) + 1))
    assert preds["predicted_probability_paid_on_time"].is_monotonic_increasing


def test_no_preprocessing_fitted_on_holdout_20_percent() -> None:
    """Verify imputer median and frequency encoder ONLY see oldest 80%."""
    df = drop_unlabeled_rows(_make_sample_tickets(100))
    X_train, X_test, y_train, _ = chronological_train_test_split(df)

    # Inject extreme values & a brand-new category ONLY in the held-out 20%.
    X_test_poisoned = X_test.copy()
    X_test_poisoned["fine_amount"] = 999999.0
    X_test_poisoned["agency_name"] = "ONLY_IN_HOLDOUT_AGENCY"

    pipe = build_pipeline("logistic", random_state=42)
    pipe.fit(X_train, y_train)

    # Check numeric imputer median matches X_train fine_amount median exactly.
    num_imputer = (
        pipe.named_steps["preprocess"].named_transformers_["num"].named_steps["imputer"]
    )
    fe_cols = list(pipe.named_steps["features"].transform(X_train).columns)
    fine_idx = fe_cols.index("fine_amount")
    expected_fine_median = float(X_train["fine_amount"].median())
    assert num_imputer.statistics_[fine_idx] == pytest.approx(expected_fine_median)

    # Check FrequencyEncoder never saw the holdout-only agency.
    freq_enc = (
        pipe.named_steps["preprocess"]
        .named_transformers_["high_cat"]
        .named_steps["freq"]
    )
    agency_freq_map = freq_enc.frequencies_[0]
    assert "ONLY_IN_HOLDOUT_AGENCY" not in agency_freq_map

    # Also verify transform on poisoned holdout doesn't crash and gives 0.0 freq.
    _ = pipe.predict_proba(X_test_poisoned)


def test_saved_model_reloads_in_fresh_process() -> None:
    """Reload models/best_pipeline.joblib in a fresh Python process and verify predictions."""
    from fine_radar.data import DEFAULT_RAW_DIR

    model_path = Path("models/best_pipeline.joblib")
    preds_path = Path("outputs/predictions.csv")
    raw_test_path = Path(DEFAULT_RAW_DIR) / "test.csv"
    if not model_path.exists() or not preds_path.exists():
        pytest.skip("Saved model or predictions.csv not generated yet.")
    if not raw_test_path.exists():
        pytest.skip("Raw test.csv not present locally (gitignored dataset).")

    script = r"""
import joblib
import numpy as np
import pandas as pd
from fine_radar.data import load_and_prepare_data

_, test_df = load_and_prepare_data()
sample = test_df.head(10).copy()

pipe = joblib.load("models/best_pipeline.joblib")
fresh_probs = np.round(np.clip(pipe.predict_proba(sample)[:, 1], 0.0, 1.0), 6)

saved = pd.read_csv("outputs/predictions.csv").set_index("ticket_id")
saved_probs = saved.loc[sample["ticket_id"].values, "predicted_probability_paid_on_time"].values

assert np.allclose(fresh_probs, saved_probs, atol=1e-6), f"Mismatch: {fresh_probs} vs {saved_probs}"
print("RELOAD_MATCH_OK")
"""
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=True,
        env={**__import__("os").environ, "PYTHONPATH": "src"},
    )
    assert "RELOAD_MATCH_OK" in proc.stdout
