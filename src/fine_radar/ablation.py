"""Issuance-time ablation: measures performance without late_fee and disposition.

This script is strictly for diagnostic comparison (not model selection or tuning).
It trains a HistGradientBoostingClassifier on the oldest 80% without post-issuance
fields (``late_fee``, ``disposition``, ``judgment_amount``) or constant columns,
and evaluates it on the same newest 20% holdout used by the main pipeline.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import TimeSeriesSplit, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from fine_radar.data import chronological_train_test_split, load_and_prepare_data
from fine_radar.features import BlightFeatureEngineer, FrequencyEncoder
from fine_radar.pipeline import RANDOM_STATE
from fine_radar.train import select_threshold_from_cv

logger = logging.getLogger(__name__)

# Features known at or before ticket issuance (no late_fee, disposition,
# judgment_amount, total_fee containing late_fee, or constant columns).
ISSUANCE_NUMERIC_FEATURES: list[str] = [
    "days_to_hearing",
    "has_hearing_date",
    "issue_year",
    "issue_month",
    "issue_dayofweek",
    "fine_amount",
    "discount_amount",
    "lat",
    "lon",
]
ISSUANCE_LOW_CAT_FEATURES: list[str] = ["state_group"]
ISSUANCE_HIGH_CAT_FEATURES: list[str] = [
    "agency_name",
    "violation_code",
    "inspector_name",
]


def build_issuance_pipeline(random_state: int = RANDOM_STATE) -> Pipeline:
    """Build an issuance-time HGB Pipeline without late_fee or disposition."""
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                SimpleImputer(strategy="median"),
                ISSUANCE_NUMERIC_FEATURES,
            ),
            (
                "low_cat",
                Pipeline(
                    [
                        (
                            "imputer",
                            SimpleImputer(strategy="constant", fill_value="missing"),
                        ),
                        (
                            "onehot",
                            OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                        ),
                    ]
                ),
                ISSUANCE_LOW_CAT_FEATURES,
            ),
            (
                "high_cat",
                Pipeline(
                    [
                        (
                            "imputer",
                            SimpleImputer(strategy="constant", fill_value="missing"),
                        ),
                        ("freq", FrequencyEncoder()),
                    ]
                ),
                ISSUANCE_HIGH_CAT_FEATURES,
            ),
        ],
        remainder="drop",
    )

    # Fixed hyperparameters matching the main HGB run (never tuned on holdout).
    model = HistGradientBoostingClassifier(
        min_samples_leaf=20,
        max_leaf_nodes=15,
        max_iter=180,
        learning_rate=0.1,
        l2_regularization=0.1,
        class_weight=None,
        random_state=random_state,
    )
    return Pipeline(
        steps=[
            ("features", BlightFeatureEngineer()),
            ("preprocess", preprocessor),
            ("model", model),
        ]
    )


def run_ablation(
    output_json: Path | str | None = None,
    n_splits: int = 5,
    random_state: int = RANDOM_STATE,
) -> dict[str, Any]:
    """Compare issuance-time HGB (no late_fee/disposition) against full model."""
    train_df, _ = load_and_prepare_data()
    X_train, X_test, y_train, y_test = chronological_train_test_split(train_df)

    pipe = build_issuance_pipeline(random_state=random_state)
    tscv = TimeSeriesSplit(n_splits=n_splits)

    cv_scores = cross_val_score(
        pipe, X_train, y_train, cv=tscv, scoring="roc_auc", n_jobs=-1
    )
    cv_thr = select_threshold_from_cv(pipe, X_train, y_train, n_splits=n_splits)

    pipe.fit(X_train, y_train)
    holdout_proba = pipe.predict_proba(X_test)[:, 1]
    holdout_pred = (holdout_proba >= cv_thr).astype(int)
    y_true = np.asarray(y_test, dtype=int)

    result: dict[str, Any] = {
        "model": "HistGradientBoosting (issuance-time ablation)",
        "dropped_features": [
            "late_fee",
            "disposition",
            "judgment_amount",
            "total_fee",
            "admin_fee",
            "state_fee",
            "clean_up_cost",
            "grafitti_status",
            "country_group",
        ],
        "cv_roc_auc_mean": round(float(cv_scores.mean()), 5),
        "cv_roc_auc_std": round(float(cv_scores.std()), 5),
        "cv_threshold": round(float(cv_thr), 4),
        "holdout_roc_auc": round(float(roc_auc_score(y_true, holdout_proba)), 5),
        "holdout_average_precision": round(
            float(average_precision_score(y_true, holdout_proba)), 5
        ),
        "holdout_precision": round(
            float(precision_score(y_true, holdout_pred, zero_division=0)), 5
        ),
        "holdout_recall": round(
            float(recall_score(y_true, holdout_pred, zero_division=0)), 5
        ),
        "holdout_f1": round(float(f1_score(y_true, holdout_pred, zero_division=0)), 5),
    }

    if output_json is not None:
        out_path = Path(output_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
        logger.info("Saved ablation results to %s", out_path)

    return result


def main() -> None:
    """CLI entry point for the issuance-time ablation experiment."""
    parser = argparse.ArgumentParser(
        description=(
            "Run the Day-0 issuance-time ablation without late_fee, disposition, "
            "judgment_amount, total_fee, or constant columns."
        )
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional JSON path to save ablation metrics (e.g., outputs/ablation_results.json).",
    )
    parser.add_argument(
        "--n-splits",
        type=int,
        default=5,
        help="Number of TimeSeriesSplit CV folds on the oldest 80%% (default: 5).",
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    res = run_ablation(output_json=args.output, n_splits=args.n_splits)
    print("\n=== Issuance-Time Ablation (no late_fee / disposition / constants) ===")
    print(
        f"CV ROC-AUC:      {res['cv_roc_auc_mean']:.4f} +/- {res['cv_roc_auc_std']:.4f}"
    )
    print(f"Holdout ROC-AUC: {res['holdout_roc_auc']:.4f}")
    print(f"Holdout AP:      {res['holdout_average_precision']:.4f}")
    print(f"CV Threshold:    {res['cv_threshold']:.4f}")
    print(
        f"Precision={res['holdout_precision']:.4f} | "
        f"Recall={res['holdout_recall']:.4f} | "
        f"F1={res['holdout_f1']:.4f}"
    )
    if args.output is not None:
        print(f"Saved JSON:      {args.output}")


if __name__ == "__main__":
    main()
