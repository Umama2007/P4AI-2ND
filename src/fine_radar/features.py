"""Custom scikit-learn transformers for Detroit blight ticket feature engineering.

All transformers in this module are strictly target-free and fit only on
training fold inputs inside the scikit-learn Pipeline.
"""

from __future__ import annotations

from typing import List

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.exceptions import NotFittedError

# Numeric fee columns kept from raw tickets when present.
FEE_COLUMNS: tuple[str, ...] = (
    "fine_amount",
    "late_fee",
    "discount_amount",
    "admin_fee",
    "state_fee",
    "clean_up_cost",
    "judgment_amount",
)

# Output numeric columns produced by BlightFeatureEngineer.
NUMERIC_FEATURES: list[str] = [
    "days_to_hearing",
    "has_hearing_date",
    "issue_year",
    "issue_month",
    "issue_dayofweek",
    "fine_amount",
    "late_fee",
    "discount_amount",
    "total_fee",
    "admin_fee",
    "state_fee",
    "clean_up_cost",
    "judgment_amount",
    "lat",
    "lon",
]

# Low-cardinality categoricals encoded with OneHotEncoder.
LOW_CARDINALITY_FEATURES: list[str] = [
    "grafitti_status",
    "country_group",
    "state_group",
]

# High-cardinality categoricals encoded with target-free FrequencyEncoder.
HIGH_CARDINALITY_FEATURES: list[str] = [
    "agency_name",
    "violation_code",
    "disposition",
    "inspector_name",
]

# Human-readable labels for charts and UI explanations.
FEATURE_DISPLAY_NAMES: dict[str, str] = {
    "days_to_hearing": "Days between issue & hearing date",
    "has_hearing_date": "Whether a hearing date was scheduled",
    "issue_year": "Year ticket was issued",
    "issue_month": "Month ticket was issued",
    "issue_dayofweek": "Day of week ticket was issued",
    "fine_amount": "Base fine amount ($)",
    "late_fee": "Late fee ($)",
    "discount_amount": "Discount amount ($)",
    "total_fee": "Total calculated fee ($)",
    "admin_fee": "Administrative fee ($)",
    "state_fee": "State fee ($)",
    "clean_up_cost": "Clean-up cost ($)",
    "judgment_amount": "Total judgment amount ($)",
    "lat": "Latitude (property location)",
    "lon": "Longitude (property location)",
    "agency_name": "Issuing city agency (frequency)",
    "violation_code": "Violation code (frequency)",
    "disposition": "Hearing disposition (frequency)",
    "inspector_name": "Issuing inspector (frequency)",
    "grafitti_status": "Graffiti tag status",
    "country_group": "Owner mailing country",
    "state_group": "Owner mailing state (MI vs out-of-state)",
}

# Plain-English descriptions for non-technical city officials.
FEATURE_DESCRIPTIONS: dict[str, str] = {
    "days_to_hearing": (
        "Calendar days between ticket_issued_date and hearing_date. "
        "Note: on the holdout set, this feature's permutation-importance error bar "
        "crosses zero (0.0037 +/- 0.0046), so it is not a reliable standalone signal."
    ),
    "has_hearing_date": (
        "Binary indicator for whether a hearing_date value is recorded on the ticket."
    ),
    "issue_year": (
        "Calendar year extracted from ticket_issued_date. Shows zero holdout permutation "
        "importance because tree splits on past years do not extrapolate to newer years."
    ),
    "issue_month": ("Calendar month (1-12) extracted from ticket_issued_date."),
    "issue_dayofweek": (
        "Day of the week (0 = Monday, 6 = Sunday) extracted from ticket_issued_date."
    ),
    "fine_amount": "Base ordinance fine recorded on the ticket.",
    "late_fee": (
        "Late fee recorded on the ticket (10% of fine_amount for most rows). "
        "Present in both train.csv and test.csv for post-hearing scoring, though "
        "it would not be known at Day-0 ticket issuance."
    ),
    "discount_amount": "Discount amount recorded on the ticket.",
    "total_fee": (
        "Calculated sum of fine, late fee, admin fee, state fee, and clean-up cost "
        "minus discount."
    ),
    "admin_fee": (
        "Administrative fee recorded on the ticket (constant $20 in train.csv and test.csv)."
    ),
    "state_fee": (
        "State surcharge recorded on the ticket (constant $10 in train.csv and test.csv)."
    ),
    "clean_up_cost": (
        "Clean-up charge recorded on the ticket (constant $0 in train.csv; "
        "non-zero on a small subset of test.csv rows)."
    ),
    "judgment_amount": (
        "Total judgment amount recorded on the ticket (collinear with fine and fee components)."
    ),
    "lat": "Latitude coordinate of the cited property (joined via addresses.csv and latlons.csv).",
    "lon": "Longitude coordinate of the cited property (joined via addresses.csv and latlons.csv).",
    "agency_name": (
        "Training-fold frequency of the issuing city agency. Encoded without using the target."
    ),
    "violation_code": (
        "Training-fold frequency of the violation ordinance code. Encoded without using the target."
    ),
    "disposition": (
        "Training-fold frequency of the recorded hearing disposition. Encoded without using the target."
    ),
    "inspector_name": (
        "Training-fold frequency of the issuing inspector name. Encoded without using the target."
    ),
    "grafitti_status": (
        "Indicator for graffiti status (missing for all rows in train.csv)."
    ),
    "country_group": (
        "Grouped owner mailing country (USA, NON_USA, or missing; 99.97% USA in holdout)."
    ),
    "state_group": ("Grouped owner mailing state (MI, OUT_OF_STATE, or missing)."),
}


def humanize_feature_name(raw_name: str) -> str:
    """Convert a pipeline feature name into a plain-language label."""
    # Strip ColumnTransformer prefixes like "num__", "low_cat__", "high_cat__".
    cleaned = raw_name.split("__", 1)[-1]
    if cleaned in FEATURE_DISPLAY_NAMES:
        return FEATURE_DISPLAY_NAMES[cleaned]
    if cleaned.startswith("grafitti_status_"):
        val = cleaned.replace("grafitti_status_", "")
        return f"Graffiti status: {val}"
    if cleaned.startswith("country_group_"):
        val = cleaned.replace("country_group_", "")
        return f"Owner country: {val}"
    if cleaned.startswith("state_group_"):
        val = cleaned.replace("state_group_", "")
        return f"Owner state: {val}"
    return cleaned.replace("_", " ").capitalize()


def describe_feature(raw_name: str) -> str:
    """Return a plain-language description for a pipeline feature name."""
    cleaned = raw_name.split("__", 1)[-1]
    if cleaned in FEATURE_DESCRIPTIONS:
        return FEATURE_DESCRIPTIONS[cleaned]
    for prefix in ("grafitti_status", "country_group", "state_group"):
        if cleaned.startswith(prefix):
            return FEATURE_DESCRIPTIONS[prefix]
    return "Derived feature used by the Fine Radar model."


def _safe_series(df: pd.DataFrame, col: str, default: object = np.nan) -> pd.Series:
    """Return column ``col`` if present, else a default-filled Series."""
    if col in df.columns:
        return df[col]
    return pd.Series(default, index=df.index)


def _to_numeric(series: pd.Series) -> pd.Series:
    """Safely convert a Series to float64 numeric values."""
    return pd.to_numeric(series, errors="coerce").astype("float64")


class BlightFeatureEngineer(BaseEstimator, TransformerMixin):
    """Custom transformer extracting domain features from raw blight tickets.

    Creates:
    - ``days_to_hearing`` and ``has_hearing_date`` from issue and hearing dates
    - ``issue_year``, ``issue_month``, ``issue_dayofweek`` from issue date
    - Numeric fee columns and ``total_fee`` (fine + fees - discount)
    - Geographic coordinates ``lat`` and ``lon``
    - Grouped low-cardinality categoricals and raw high-cardinality categoricals
    """

    def __init__(self) -> None:
        self.feature_names_out_: list[str] = (
            NUMERIC_FEATURES + LOW_CARDINALITY_FEATURES + HIGH_CARDINALITY_FEATURES
        )

    def fit(self, X: pd.DataFrame, y: object = None) -> "BlightFeatureEngineer":
        """No-op fit (stateless, target-free feature extraction)."""
        self.is_fitted_ = True
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Transform raw ticket records into engineered feature columns."""
        if not isinstance(X, pd.DataFrame):
            raise TypeError("BlightFeatureEngineer expects a pandas DataFrame.")

        out = pd.DataFrame(index=X.index)

        # Parse issue and hearing dates safely.
        issue_dt = pd.to_datetime(
            _safe_series(X, "ticket_issued_date", pd.NaT), errors="coerce"
        )
        hearing_dt = pd.to_datetime(
            _safe_series(X, "hearing_date", pd.NaT), errors="coerce"
        )

        # Days between ticket issue date and hearing date (NaN if either is missing).
        days_diff = (hearing_dt - issue_dt).dt.total_seconds() / 86400.0
        out["days_to_hearing"] = days_diff.astype("float64")
        out["has_hearing_date"] = hearing_dt.notna().astype("float64")

        # Calendar features from issue date.
        out["issue_year"] = issue_dt.dt.year.astype("float64")
        out["issue_month"] = issue_dt.dt.month.astype("float64")
        out["issue_dayofweek"] = issue_dt.dt.dayofweek.astype("float64")

        # Fee features (numeric coercion).
        for fee_col in FEE_COLUMNS:
            out[fee_col] = _to_numeric(_safe_series(X, fee_col, np.nan))

        # Total fee: sum positive fee components minus discount when any fee exists.
        if "judgment_amount" in X.columns and out["judgment_amount"].notna().any():
            computed_total = (
                out["fine_amount"].fillna(0.0)
                + out["late_fee"].fillna(0.0)
                + out["admin_fee"].fillna(0.0)
                + out["state_fee"].fillna(0.0)
                + out["clean_up_cost"].fillna(0.0)
                - out["discount_amount"].fillna(0.0)
            )
            any_fee_present = out[list(FEE_COLUMNS)].notna().any(axis=1)
            out["total_fee"] = np.where(any_fee_present, computed_total, np.nan)
        else:
            computed_total = (
                out["fine_amount"].fillna(0.0)
                + out["late_fee"].fillna(0.0)
                - out["discount_amount"].fillna(0.0)
            )
            any_fee_present = (
                out[["fine_amount", "late_fee", "discount_amount"]].notna().any(axis=1)
            )
            out["total_fee"] = np.where(any_fee_present, computed_total, np.nan)

        # Geographic coordinates.
        out["lat"] = _to_numeric(_safe_series(X, "lat", np.nan))
        out["lon"] = _to_numeric(_safe_series(X, "lon", np.nan))

        # Low-cardinality categoricals.
        grafitti = _safe_series(X, "grafitti_status", np.nan).astype("string")
        out["grafitti_status"] = grafitti.fillna("missing").astype(str)

        country = (
            _safe_series(X, "country", np.nan)
            .astype("string")
            .fillna("")
            .str.strip()
            .str.upper()
            .astype(str)
        )
        out["country_group"] = np.where(
            country == "",
            "missing",
            np.where(country == "USA", "USA", "NON_USA"),
        )

        state = (
            _safe_series(X, "state", np.nan)
            .astype("string")
            .fillna("")
            .str.strip()
            .str.upper()
            .astype(str)
        )
        out["state_group"] = np.where(
            state == "",
            "missing",
            np.where(state == "MI", "MI", "OUT_OF_STATE"),
        )

        # High-cardinality categoricals (kept as strings for FrequencyEncoder).
        for col in HIGH_CARDINALITY_FEATURES:
            s = _safe_series(X, col, np.nan).astype("string").str.strip()
            out[col] = s.fillna("missing").replace("", "missing").astype(str)

        return out[self.feature_names_out_]

    def get_feature_names_out(self, input_features: object = None) -> np.ndarray:
        """Return output feature names for scikit-learn compatibility."""
        return np.asarray(self.feature_names_out_, dtype=object)


class FrequencyEncoder(BaseEstimator, TransformerMixin):
    """Target-free frequency encoder for high-cardinality categorical columns.

    Learns normalized category counts strictly during ``fit`` on the training
    fold. Unseen categories at transform time map to ``0.0``.
    """

    def __init__(self) -> None:
        self.frequencies_: List[dict[str, float]] = []
        self.n_features_in_: int = 0

    def fit(self, X: object, y: object = None) -> "FrequencyEncoder":
        """Compute normalized value frequencies for each column."""
        arr = np.asarray(X, dtype=object)
        if arr.ndim == 1:
            arr = arr.reshape(-1, 1)
        self.n_features_in_ = arr.shape[1]
        self.frequencies_ = []

        n_rows = max(arr.shape[0], 1)
        for col_idx in range(self.n_features_in_):
            col = pd.Series(arr[:, col_idx]).fillna("missing").astype(str)
            counts = col.value_counts(dropna=False)
            freq_map = (counts / float(n_rows)).to_dict()
            self.frequencies_.append(freq_map)
        return self

    def transform(self, X: object) -> np.ndarray:
        """Replace categories with their training-fold frequencies."""
        if not self.frequencies_ or self.n_features_in_ <= 0:
            raise NotFittedError(
                "This FrequencyEncoder instance is not fitted yet. "
                "Call 'fit' before using 'transform'."
            )

        arr = np.asarray(X, dtype=object)
        if arr.ndim == 1:
            arr = arr.reshape(-1, 1)

        out = np.zeros((arr.shape[0], self.n_features_in_), dtype=np.float64)
        for col_idx, freq_map in enumerate(self.frequencies_):
            col = pd.Series(arr[:, col_idx]).fillna("missing").astype(str)
            out[:, col_idx] = col.map(freq_map).fillna(0.0).to_numpy(dtype=np.float64)
        return out

    def get_feature_names_out(self, input_features: object = None) -> np.ndarray:
        """Preserve input column names for downstream inspection."""
        if input_features is not None:
            return np.asarray(input_features, dtype=object)
        return np.asarray(
            [f"freq_{i}" for i in range(self.n_features_in_)], dtype=object
        )
