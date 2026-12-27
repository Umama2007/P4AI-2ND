"""Verify consistency across Fine Radar evaluation outputs and predictions.csv."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"
OUTPUTS_DIR = BASE_DIR / "outputs"


def verify_artifacts() -> list[str]:
    """Check required artifacts and cross-file numerical invariants."""
    errors: list[str] = []

    required = [
        MODELS_DIR / "training_metadata.json",
        OUTPUTS_DIR / "metrics.json",
        OUTPUTS_DIR / "metrics_table.csv",
        OUTPUTS_DIR / "confusion_matrix.json",
        OUTPUTS_DIR / "calibration_data.json",
        OUTPUTS_DIR / "curves_data.json",
        OUTPUTS_DIR / "feature_importance.json",
        OUTPUTS_DIR / "feature_importance.csv",
        OUTPUTS_DIR / "ablation_results.json",
        OUTPUTS_DIR / "predictions.csv",
        OUTPUTS_DIR / "roc_curve.png",
        OUTPUTS_DIR / "pr_curve.png",
        OUTPUTS_DIR / "confusion_matrix.png",
        OUTPUTS_DIR / "calibration_plot.png",
        OUTPUTS_DIR / "feature_importance.png",
    ]
    for path in required:
        if not path.exists() or path.stat().st_size == 0:
            errors.append(f"Missing or empty artifact: {path.relative_to(BASE_DIR)}")

    if errors:
        return errors

    meta = json.loads(
        (MODELS_DIR / "training_metadata.json").read_text(encoding="utf-8")
    )
    metrics = json.loads((OUTPUTS_DIR / "metrics.json").read_text(encoding="utf-8"))
    cm = json.loads((OUTPUTS_DIR / "confusion_matrix.json").read_text(encoding="utf-8"))
    ablation = json.loads(
        (OUTPUTS_DIR / "ablation_results.json").read_text(encoding="utf-8")
    )
    preds = pd.read_csv(OUTPUTS_DIR / "predictions.csv")

    if meta["train_rows"] + meta["holdout_rows"] != meta["total_labeled_rows"]:
        errors.append("train_rows + holdout_rows does not equal total_labeled_rows.")

    if meta["holdout_rows"] != metrics["holdout_size"]:
        errors.append(
            "holdout_rows mismatch between training_metadata.json and metrics.json."
        )

    cm_total = cm["tn"] + cm["fp"] + cm["fn"] + cm["tp"]
    if cm_total != metrics["holdout_size"]:
        errors.append(
            f"Confusion matrix sum ({cm_total}) != holdout_size ({metrics['holdout_size']})."
        )

    if cm["tp"] + cm["fn"] != metrics["holdout_paid_count"]:
        errors.append("Confusion matrix actual positives != holdout_paid_count.")

    if cm["tn"] + cm["fp"] != metrics["holdout_unpaid_count"]:
        errors.append("Confusion matrix actual negatives != holdout_unpaid_count.")

    expected_cols = [
        "ticket_id",
        "predicted_probability_paid_on_time",
        "priority_rank",
    ]
    if list(preds.columns) != expected_cols:
        errors.append(f"Unexpected predictions.csv columns: {list(preds.columns)}")

    probs = preds["predicted_probability_paid_on_time"]
    if probs.isna().any() or not probs.between(0.0, 1.0).all():
        errors.append("predictions.csv contains NaN or out-of-range probabilities.")

    if not probs.is_monotonic_increasing:
        errors.append("predictions.csv probabilities are not sorted ascending.")

    if list(preds["priority_rank"]) != list(range(1, len(preds) + 1)):
        errors.append("predictions.csv priority_rank is not contiguous 1..N.")

    best = next((m for m in metrics["models"] if m["is_best"]), None)
    if best is None:
        errors.append("No winning model marked with is_best=true in metrics.json.")
    elif ablation["holdout_roc_auc"] >= best["roc_auc"]:
        errors.append("Unexpected ablation ROC-AUC >= full post-hearing ROC-AUC.")

    return errors


def main() -> int:
    errors = verify_artifacts()
    if errors:
        print("ARTIFACT VERIFICATION FAILED:")
        for err in errors:
            print(f"  - {err}")
        return 1
    print("ARTIFACT VERIFICATION PASSED: all 15 artifacts and invariants are valid.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
