"""Data loading, location merging, target filtering, and time-based splitting."""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Tuple

import pandas as pd

logger = logging.getLogger(__name__)

# Columns present only in train.csv that reveal payment outcome (data leakage).
LEAKAGE_COLUMNS: tuple[str, ...] = (
    "payment_amount",
    "balance_due",
    "payment_date",
    "payment_status",
    "collection_status",
    "compliance_detail",
)

TARGET_COLUMN = "compliance"
DATE_COLUMN = "ticket_issued_date"
ID_COLUMN = "ticket_id"
_EXTERNAL_RAW_DIR = Path(r"D:\fine_radar_data\raw")
DEFAULT_RAW_DIR = Path(
    os.environ.get(
        "FINE_RADAR_DATA_DIR",
        (
            "data/raw"
            if (Path("data/raw") / "train.csv").exists()
            or not _EXTERNAL_RAW_DIR.exists()
            else str(_EXTERNAL_RAW_DIR)
        ),
    )
)
TEST_FRACTION = 0.20


def _read_csv_safe(path: Path) -> pd.DataFrame:
    """Read a CSV file handling encoding quirks present in Detroit Open Data files."""
    try:
        return pd.read_csv(path, low_memory=False)
    except UnicodeDecodeError:
        return pd.read_csv(path, encoding="latin-1", low_memory=False)


def merge_locations(
    tickets: pd.DataFrame,
    addresses: pd.DataFrame,
    latlons: pd.DataFrame,
) -> pd.DataFrame:
    """Merge address and geographic coordinate tables onto ticket rows.

    This join uses only ``ticket_id`` and ``address`` (no label information),
    so it is safe to run prior to train/test splitting.

    Parameters
    ----------
    tickets:
        Ticket records containing ``ticket_id``.
    addresses:
        Mapping table with ``ticket_id`` and ``address``.
    latlons:
        Mapping table with ``address``, ``lat``, and ``lon``.

    Returns
    -------
    pd.DataFrame
        Ticket dataframe enriched with ``lat`` and ``lon`` columns.
    """
    addr_dedup = addresses.drop_duplicates(subset=["ticket_id"], keep="first")
    latlon_dedup = latlons.drop_duplicates(subset=["address"], keep="first")

    merged = tickets.merge(
        addr_dedup[["ticket_id", "address"]],
        on="ticket_id",
        how="left",
    )
    merged = merged.merge(
        latlon_dedup[["address", "lat", "lon"]],
        on="address",
        how="left",
    )
    return merged.drop(columns=["address"], errors="ignore")


def drop_unlabeled_rows(df: pd.DataFrame) -> pd.DataFrame:
    """Drop rows where ``compliance`` is missing (e.g., found not responsible).

    Parameters
    ----------
    df:
        Training dataframe containing the ``compliance`` column.

    Returns
    -------
    pd.DataFrame
        Copy of ``df`` containing only labeled rows with integer ``compliance``.
    """
    if TARGET_COLUMN not in df.columns:
        raise ValueError(f"Expected target column '{TARGET_COLUMN}' in dataframe.")

    labeled = df.dropna(subset=[TARGET_COLUMN]).copy()
    labeled[TARGET_COLUMN] = labeled[TARGET_COLUMN].astype(int)
    dropped = len(df) - len(labeled)
    logger.info("Dropped %d unlabeled rows (%d remaining).", dropped, len(labeled))
    return labeled


def load_raw_tables(
    raw_dir: Path | str = DEFAULT_RAW_DIR,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load train, test, addresses, and latlons CSV files from ``raw_dir``."""
    raw_path = Path(raw_dir)
    required = ["train.csv", "test.csv", "addresses.csv", "latlons.csv"]
    missing = [name for name in required if not (raw_path / name).exists()]
    if missing:
        raise FileNotFoundError(
            f"Missing raw data file(s) in {raw_path.resolve()}: {', '.join(missing)}. "
            "See README.md for download instructions."
        )

    train_df = _read_csv_safe(raw_path / "train.csv")
    test_df = _read_csv_safe(raw_path / "test.csv")
    addresses_df = _read_csv_safe(raw_path / "addresses.csv")
    latlons_df = _read_csv_safe(raw_path / "latlons.csv")
    return train_df, test_df, addresses_df, latlons_df


def load_and_prepare_data(
    raw_dir: Path | str = DEFAULT_RAW_DIR,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Load raw CSVs, merge lat/lon coordinates, and drop unlabeled training rows.

    Returns
    -------
    tuple[pd.DataFrame, pd.DataFrame]
        ``(train_df, test_df)`` ready for chronological splitting and modeling.
        Leakage columns are removed from ``train_df`` so feature sets match ``test_df``.
    """
    train_raw, test_raw, addresses, latlons = load_raw_tables(raw_dir)

    train_merged = merge_locations(train_raw, addresses, latlons)
    test_merged = merge_locations(test_raw, addresses, latlons)

    train_clean = drop_unlabeled_rows(train_merged)

    # Remove outcome-leaking columns not available at prediction time.
    cols_to_drop = [c for c in LEAKAGE_COLUMNS if c in train_clean.columns]
    if cols_to_drop:
        train_clean = train_clean.drop(columns=cols_to_drop)
        logger.info("Removed leakage columns: %s", cols_to_drop)

    # Sort chronologically by ticket_issued_date (stable sort for reproducibility).
    train_clean["_sort_date"] = pd.to_datetime(
        train_clean[DATE_COLUMN], errors="coerce"
    )
    train_clean = (
        train_clean.sort_values(
            by=["_sort_date", ID_COLUMN],
            ascending=[True, True],
            na_position="first",
            kind="mergesort",
        )
        .drop(columns=["_sort_date"])
        .reset_index(drop=True)
    )
    return train_clean, test_merged


def chronological_train_test_split(
    df: pd.DataFrame,
    test_fraction: float = TEST_FRACTION,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Split a chronologically sorted dataframe into oldest 80% and newest 20%.

    Sorting by ``ticket_issued_date`` before splitting ensures the held-out
    test set contains only tickets issued strictly after (or on the boundary of)
    the training tickets, avoiding time-travel bias.

    Parameters
    ----------
    df:
        Prepared training dataframe containing ``compliance`` and
        ``ticket_issued_date``.
    test_fraction:
        Fraction of newest rows to hold out for final evaluation (default 0.20).

    Returns
    -------
    tuple
        ``(X_train, X_test, y_train, y_test)``
    """
    if not 0.0 < test_fraction < 1.0:
        raise ValueError("test_fraction must be between 0 and 1.")

    ordered = df.copy()
    ordered["_sort_date"] = pd.to_datetime(ordered[DATE_COLUMN], errors="coerce")
    ordered = (
        ordered.sort_values(
            by=["_sort_date", ID_COLUMN],
            ascending=[True, True],
            na_position="first",
            kind="mergesort",
        )
        .drop(columns=["_sort_date"])
        .reset_index(drop=True)
    )

    if len(ordered) < 2:
        raise ValueError(
            "Need at least 2 rows to perform a chronological train/test split."
        )

    split_idx = int(len(ordered) * (1.0 - test_fraction))
    if split_idx <= 0 or split_idx >= len(ordered):
        raise ValueError(
            f"Cannot split {len(ordered)} rows with test_fraction={test_fraction}: "
            "both train and holdout sets must be non-empty."
        )
    train_part = ordered.iloc[:split_idx].copy()
    test_part = ordered.iloc[split_idx:].copy()

    feature_cols = [c for c in ordered.columns if c != TARGET_COLUMN]
    X_train = train_part[feature_cols].reset_index(drop=True)
    y_train = train_part[TARGET_COLUMN].astype(int).reset_index(drop=True)
    X_test = test_part[feature_cols].reset_index(drop=True)
    y_test = test_part[TARGET_COLUMN].astype(int).reset_index(drop=True)

    logger.info(
        "Chronological split: train=%d (oldest %.0f%%, pos rate=%.3f), "
        "holdout=%d (newest %.0f%%, pos rate=%.3f).",
        len(X_train),
        (1.0 - test_fraction) * 100,
        y_train.mean(),
        len(X_test),
        test_fraction * 100,
        y_test.mean(),
    )
    return X_train, X_test, y_train, y_test


def main() -> None:
    """CLI entry point to inspect loaded and split data."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    train_df, test_df = load_and_prepare_data()
    X_train, X_test, y_train, y_test = chronological_train_test_split(train_df)
    print(f"Prepared train rows: {len(train_df):,}")
    print(f"Test (unlabeled) rows: {len(test_df):,}")
    print(f"Train split (80%): {len(X_train):,} rows | paid rate: {y_train.mean():.4f}")
    print(f"Holdout split (20%): {len(X_test):,} rows | paid rate: {y_test.mean():.4f}")
    print(
        f"Train date range: {X_train[DATE_COLUMN].min()} -> {X_train[DATE_COLUMN].max()}"
    )
    print(
        f"Holdout date range: {X_test[DATE_COLUMN].min()} -> {X_test[DATE_COLUMN].max()}"
    )


if __name__ == "__main__":
    main()
