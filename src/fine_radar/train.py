"""Model training, time-aware CV hyperparameter search, and single final evaluation."""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit

from fine_radar.data import (
    DATE_COLUMN,
    DEFAULT_RAW_DIR,
    chronological_train_test_split,
    load_and_prepare_data,
)
from fine_radar.evaluate import (
    OUTPUTS_DIR,
    compute_and_save_outputs,
    find_best_f1_threshold,
)
from fine_radar.pipeline import RANDOM_STATE, build_pipeline

logger = logging.getLogger(__name__)

MODELS_DIR = Path("models")


def select_threshold_from_cv(
    estimator: Any,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    n_splits: int = 5,
) -> float:
    """Pick the F1-maximizing threshold from out-of-fold predictions on the 80% only.

    The holdout is never used here. Each fold is trained on older rows and
    predicts newer rows, matching the time-aware CV used for model search.
    """
    tscv = TimeSeriesSplit(n_splits=n_splits)
    oof_proba = np.full(len(y_train), np.nan)
    for train_idx, val_idx in tscv.split(X_train):
        model = clone(estimator)
        model.fit(X_train.iloc[train_idx], y_train.iloc[train_idx])
        oof_proba[val_idx] = model.predict_proba(X_train.iloc[val_idx])[:, 1]

    # The first TimeSeriesSplit chunk is never validated, so drop its NaNs.
    mask = ~np.isnan(oof_proba)
    threshold, _ = find_best_f1_threshold(y_train.to_numpy()[mask], oof_proba[mask])
    return float(threshold)


def get_param_distributions(model_name: str) -> tuple[dict[str, list[Any]], int]:
    """Return compact hyperparameter search space and iteration count."""
    if model_name == "logistic":
        return (
            {
                "model__C": [0.01, 0.05, 0.1, 0.5, 1.0, 5.0, 10.0],
            },
            6,
        )
    if model_name == "hgb":
        return (
            {
                "model__learning_rate": [0.03, 0.05, 0.08, 0.1],
                "model__max_iter": [120, 180, 240],
                "model__max_leaf_nodes": [15, 31, 63],
                "model__min_samples_leaf": [20, 50, 100],
                "model__l2_regularization": [0.0, 0.1, 1.0, 5.0],
                "model__class_weight": [None, "balanced"],
            },
            10,
        )
    raise ValueError(f"Unknown model_name: {model_name}")


def _extract_ui_reference(X_train: pd.DataFrame) -> dict[str, Any]:
    """Collect safe dropdown options & typical defaults from training data only."""

    def top_values(col: str, limit: int = 30) -> list[str]:
        if col not in X_train.columns:
            return []
        vals = (
            X_train[col]
            .dropna()
            .astype(str)
            .str.strip()
            .value_counts()
            .head(limit)
            .index.tolist()
        )
        return vals

    def safe_median(col: str, fallback: float) -> float:
        if col not in X_train.columns:
            return fallback
        num = pd.to_numeric(X_train[col], errors="coerce").dropna()
        return round(float(num.median()), 4) if len(num) else fallback

    return {
        "agencies": top_values("agency_name", 20),
        "dispositions": top_values("disposition", 20),
        "violation_codes": top_values("violation_code", 40),
        "states": ["MI", "OH", "IL", "NY", "CA", "FL", "TX", "OTHER"],
        "defaults": {
            "fine_amount": safe_median("fine_amount", 250.0),
            "late_fee": safe_median("late_fee", 25.0),
            "discount_amount": safe_median("discount_amount", 0.0),
            "admin_fee": safe_median("admin_fee", 20.0),
            "state_fee": safe_median("state_fee", 10.0),
            "clean_up_cost": safe_median("clean_up_cost", 0.0),
            "judgment_amount": safe_median("judgment_amount", 305.0),
            "lat": safe_median("lat", 42.38),
            "lon": safe_median("lon", -83.10),
        },
    }


def train_and_evaluate(
    raw_dir: Path | str = DEFAULT_RAW_DIR,
    models_dir: Path | str = MODELS_DIR,
    outputs_dir: Path | str = OUTPUTS_DIR,
    n_splits: int = 5,
    random_state: int = RANDOM_STATE,
    save_artifacts: bool = True,
    max_perm_samples: int = 12000,
    perm_repeats: int = 5,
) -> dict[str, Any]:
    """Run full time-aware CV training and single held-out evaluation."""
    t0 = time.perf_counter()
    train_df, _ = load_and_prepare_data(raw_dir=raw_dir)
    X_train, X_test, y_train, y_test = chronological_train_test_split(train_df)

    tscv = TimeSeriesSplit(n_splits=n_splits)
    fitted_models: dict[str, Any] = {}
    cv_summary: dict[str, dict[str, Any]] = {}

    for model_name in ("logistic", "hgb"):
        logger.info("Starting RandomizedSearchCV for '%s'...", model_name)
        m_start = time.perf_counter()
        pipe = build_pipeline(model_name, random_state=random_state)
        param_dist, n_iter = get_param_distributions(model_name)

        search = RandomizedSearchCV(
            estimator=pipe,
            param_distributions=param_dist,
            n_iter=n_iter,
            scoring="roc_auc",
            cv=tscv,
            random_state=random_state,
            n_jobs=-1,
            refit=True,
            verbose=1,
        )
        search.fit(X_train, y_train)
        elapsed = time.perf_counter() - m_start

        best_idx = int(search.best_index_)
        cv_mean = float(search.cv_results_["mean_test_score"][best_idx])
        cv_std = float(search.cv_results_["std_test_score"][best_idx])
        clean_params = {
            k: (v.item() if isinstance(v, np.generic) else v)
            for k, v in search.best_params_.items()
        }

        fitted_models[model_name] = search.best_estimator_
        cv_summary[model_name] = {
            "cv_roc_auc_mean": round(cv_mean, 5),
            "cv_roc_auc_std": round(cv_std, 5),
            "best_params": clean_params,
            "train_seconds": round(elapsed, 2),
        }
        logger.info(
            "Finished '%s' in %.1fs | TimeSeriesSplit ROC-AUC = %.4f +/- %.4f | params=%s",
            model_name,
            elapsed,
            cv_mean,
            cv_std,
            clean_params,
        )

    # Select winner strictly by CV ROC-AUC (never peeking at held-out 20%!).
    best_model_name = max(
        cv_summary.keys(), key=lambda k: cv_summary[k]["cv_roc_auc_mean"]
    )
    logger.info(
        "Selected best model from CV: '%s' (CV ROC-AUC = %.4f).",
        best_model_name,
        cv_summary[best_model_name]["cv_roc_auc_mean"],
    )

    models_path = Path(models_dir)
    if save_artifacts:
        models_path.mkdir(parents=True, exist_ok=True)
        for name, est in fitted_models.items():
            joblib.dump(est, models_path / f"{name}_pipeline.joblib")
        joblib.dump(
            fitted_models[best_model_name], models_path / "best_pipeline.joblib"
        )

    # Choose each model's decision threshold strictly from time-aware CV
    # out-of-fold predictions on the oldest 80% (never touching the holdout).
    cv_thresholds: dict[str, float] = {}
    for model_name, est in fitted_models.items():
        thr = select_threshold_from_cv(est, X_train, y_train, n_splits=n_splits)
        cv_thresholds[model_name] = thr
        cv_summary[model_name]["cv_threshold"] = round(thr, 4)
        logger.info(
            "Selected CV F1 threshold for '%s': %.4f (from %d-fold TimeSeriesSplit OOF)",
            model_name,
            thr,
            n_splits,
        )

    # Evaluate ONCE on the held-out newest 20% using the fixed CV thresholds.
    eval_summary = compute_and_save_outputs(
        models=fitted_models,
        cv_summary=cv_summary,
        X_test=X_test,
        y_test=y_test,
        best_model_name=best_model_name,
        outputs_dir=outputs_dir,
        max_perm_samples=max_perm_samples,
        perm_repeats=perm_repeats,
        random_state=random_state,
        thresholds_override=cv_thresholds,
    )

    metadata = {
        "best_model_key": best_model_name,
        "best_model": eval_summary["best_model"],
        "random_state": random_state,
        "n_splits": n_splits,
        "total_labeled_rows": int(len(train_df)),
        "train_rows": int(len(X_train)),
        "holdout_rows": int(len(X_test)),
        "train_positive_rate": round(float(y_train.mean()), 5),
        "holdout_positive_rate": round(float(y_test.mean()), 5),
        "train_date_min": str(X_train[DATE_COLUMN].min()),
        "train_date_max": str(X_train[DATE_COLUMN].max()),
        "holdout_date_min": str(X_test[DATE_COLUMN].min()),
        "holdout_date_max": str(X_test[DATE_COLUMN].max()),
        "cv_summary": cv_summary,
        "ui_reference": _extract_ui_reference(X_train),
        "total_seconds": round(time.perf_counter() - t0, 2),
    }

    if save_artifacts:
        (models_path / "training_metadata.json").write_text(
            json.dumps(metadata, indent=2), encoding="utf-8"
        )

    return {"metadata": metadata, "evaluation": eval_summary}


def main() -> None:
    """CLI entry point to train, tune, save models, and run final evaluation."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    result = train_and_evaluate()
    ev = result["evaluation"]
    print("\n=== Final Held-Out Evaluation (Newest 20%) ===")
    print(f"Selected model (by CV ROC-AUC): {ev['best_model']}")
    for row in ev["models"]:
        print(
            f"  {row['model']:<32} | "
            f"CV AUC={row['cv_roc_auc_mean']:.4f} | "
            f"Test AUC={row['roc_auc']:.4f} | "
            f"AP={row['average_precision']:.4f} | "
            f"P={row['precision']:.4f} | "
            f"R={row['recall']:.4f} | "
            f"F1={row['f1']:.4f} (thr={row['threshold']:.3f})"
        )


if __name__ == "__main__":
    main()
