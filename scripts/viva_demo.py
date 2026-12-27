"""Interactive CLI demo script for presenting Fine Radar during a viva or review.

Reads only committed JSON/CSV outputs (plus the local model if present), so it
works on any laptop even without downloading the gitignored raw CSV dataset.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"
OUTPUTS_DIR = BASE_DIR / "outputs"


def _load_json(path: Path) -> dict | list:
    if not path.exists():
        raise FileNotFoundError(
            f"Required file not found: {path}. Run training first."
        )
    return json.loads(path.read_text(encoding="utf-8"))


def show_overview() -> None:
    meta = _load_json(MODELS_DIR / "training_metadata.json")
    metrics = _load_json(OUTPUTS_DIR / "metrics.json")
    cm = _load_json(OUTPUTS_DIR / "confusion_matrix.json")
    best = next(m for m in metrics["models"] if m["is_best"])

    print("\n=== 1. Fine Radar — Dataset & Model Summary ===")
    print(f"Labeled tickets:   {meta['total_labeled_rows']:,}")
    print(
        f"Oldest 80% train:  {meta['train_rows']:,} rows "
        f"({meta['train_date_min'][:10]} -> {meta['train_date_max'][:10]}, "
        f"paid rate {meta['train_positive_rate']*100:.2f}%)"
    )
    print(
        f"Newest 20% hold:   {meta['holdout_rows']:,} rows "
        f"({meta['holdout_date_min'][:10]} -> {meta['holdout_date_max'][:10]}, "
        f"paid rate {meta['holdout_positive_rate']*100:.2f}%)"
    )
    print(f"Winning model:     {metrics['best_model']}")
    print(
        f"CV ROC-AUC (5x):   {best['cv_roc_auc_mean']:.4f} +/- {best['cv_roc_auc_std']:.4f}"
    )
    print(f"Holdout ROC-AUC:   {best['roc_auc']:.4f}")
    print(f"Holdout AP (PR):   {best['average_precision']:.4f}")
    print(
        f"CV threshold:      {best['threshold']:.4f} | "
        f"Precision={best['precision']:.4f} | Recall={best['recall']:.4f} | F1={best['f1']:.4f}"
    )
    print(
        f"Confusion matrix:  TN={cm['tn']:,}  FP={cm['fp']:,}  "
        f"FN={cm['fn']:,}  TP={cm['tp']:,}"
    )


def show_ablation() -> None:
    metrics = _load_json(OUTPUTS_DIR / "metrics.json")
    ab = _load_json(OUTPUTS_DIR / "ablation_results.json")
    best = next(m for m in metrics["models"] if m["is_best"])
    roc_gap = ab["holdout_roc_auc"] - best["roc_auc"]
    ap_gap = ab["holdout_average_precision"] - best["average_precision"]

    print("\n=== 2. Post-Hearing vs. Day-0 Issuance-Time Ablation ===")
    print(
        f"Full (post-hearing): ROC-AUC={best['roc_auc']:.4f} | "
        f"AP={best['average_precision']:.4f} | CV thr={best['threshold']:.4f}"
    )
    print(
        f"Day-0 ablation:      ROC-AUC={ab['holdout_roc_auc']:.4f} | "
        f"AP={ab['holdout_average_precision']:.4f} | CV thr={ab['cv_threshold']:.4f}"
    )
    print(f"Difference:          ROC-AUC={roc_gap:+.4f} | AP={ap_gap:+.4f}")
    print(f"Dropped features:    {', '.join(ab['dropped_features'])}")


def show_queue() -> None:
    preds_path = OUTPUTS_DIR / "predictions.csv"
    df = pd.read_csv(preds_path)
    p = df["predicted_probability_paid_on_time"]
    high = int((p < 0.08).sum())
    med = int(((p >= 0.08) & (p < 0.20)).sum())
    low = int((p >= 0.20).sum())

    print("\n=== 3. Priority Queue Summary (outputs/predictions.csv) ===")
    print(f"Total scored tickets: {len(df):,}")
    print(f"High risk   (<8%):    {high:,} ({high/len(df)*100:.2f}%)")
    print(f"Medium risk (8-20%):  {med:,} ({med/len(df)*100:.2f}%)")
    print(f"Lower risk  (>=20%):  {low:,} ({low/len(df)*100:.2f}%)")
    print("\nTop 5 tickets to review first (lowest chance of on-time payment):")
    print(df.head(5).to_string(index=False))
    print("\nBottom 3 tickets (highest chance of on-time payment):")
    print(df.tail(3).to_string(index=False))


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Print a concise Fine Radar viva walkthrough from saved outputs."
    )
    parser.add_argument(
        "section",
        nargs="?",
        choices=["all", "overview", "ablation", "queue"],
        default="all",
        help="Which demo section to print (default: all).",
    )
    args = parser.parse_args()

    if args.section in ("all", "overview"):
        show_overview()
    if args.section in ("all", "ablation"):
        show_ablation()
    if args.section in ("all", "queue"):
        show_queue()
    print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
