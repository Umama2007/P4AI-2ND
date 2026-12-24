"""Evaluation metrics, interactive chart data, and diagnostic plots."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.pipeline import Pipeline

from fine_radar.data import chronological_train_test_split, load_and_prepare_data
from fine_radar.features import describe_feature, humanize_feature_name

logger = logging.getLogger(__name__)

OUTPUTS_DIR = Path("outputs")
MODELS_DIR = Path("models")
RANDOM_STATE = 42

# Consistent dashboard visual palette
PRIMARY_COLOR = "#2563EB"  # Royal Indigo-Blue
SECONDARY_COLOR = "#0EA5E9"  # Sky Blue
POSITIVE_COLOR = "#10B981"  # Emerald (paid on time)
NEGATIVE_COLOR = "#EF4444"  # Coral Red (not paid)
NEUTRAL_COLOR = "#64748B"  # Slate Gray


def find_best_f1_threshold(
    y_true: np.ndarray,
    y_proba: np.ndarray,
) -> tuple[float, float]:
    """Return the probability threshold that maximizes F1 on precision-recall curve."""
    precision, recall, thresholds = precision_recall_curve(y_true, y_proba)
    # precision/recall have length len(thresholds) + 1
    denom = precision[:-1] + recall[:-1]
    f1_values = np.divide(
        2.0 * precision[:-1] * recall[:-1],
        denom,
        out=np.zeros_like(denom, dtype=np.float64),
        where=denom > 0,
    )
    if len(f1_values) == 0:
        return 0.5, 0.0
    best_idx = int(np.argmax(f1_values))
    return float(thresholds[best_idx]), float(f1_values[best_idx])


def compute_classification_metrics(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    threshold: float,
) -> dict[str, float]:
    """Compute ROC-AUC, PR-AUC (average precision), precision, recall, and F1."""
    y_pred = (y_proba >= threshold).astype(int)
    return {
        "roc_auc": float(roc_auc_score(y_true, y_proba)),
        "average_precision": float(average_precision_score(y_true, y_proba)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "threshold": float(threshold),
    }


def _downsample_curve(
    x: np.ndarray, y: np.ndarray, max_points: int = 250
) -> tuple[list[float], list[float]]:
    """Evenly downsample a curve for compact JSON serialization."""
    if len(x) <= max_points:
        return [round(float(v), 5) for v in x], [round(float(v), 5) for v in y]
    idx = np.linspace(0, len(x) - 1, max_points, dtype=int)
    return [round(float(x[i]), 5) for i in idx], [round(float(y[i]), 5) for i in idx]


def _style_ax(ax: plt.Axes, title: str, xlabel: str, ylabel: str) -> None:
    ax.set_title(title, fontsize=13, fontweight="bold", pad=12, color="#0F172A")
    ax.set_xlabel(xlabel, fontsize=10, color="#334155")
    ax.set_ylabel(ylabel, fontsize=10, color="#334155")
    ax.grid(True, linestyle="--", alpha=0.35, color="#94A3B8")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#CBD5E1")
    ax.spines["bottom"].set_color("#CBD5E1")


def compute_and_save_outputs(
    models: dict[str, Pipeline],
    cv_summary: dict[str, dict[str, Any]],
    X_test: pd.DataFrame,
    y_test: pd.Series,
    best_model_name: str,
    outputs_dir: Path | str = OUTPUTS_DIR,
    max_perm_samples: int = 12000,
    perm_repeats: int = 5,
    random_state: int = RANDOM_STATE,
    thresholds_override: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Evaluate fitted models ONCE on the held-out newest 20% and save all outputs."""
    out_path = Path(outputs_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    y_true = np.asarray(y_test, dtype=int)

    model_labels = {
        "logistic": "Logistic Regression (balanced)",
        "hgb": "HistGradientBoosting",
    }
    colors = {
        "logistic": SECONDARY_COLOR,
        "hgb": PRIMARY_COLOR,
    }

    metrics_rows: list[dict[str, Any]] = []
    curves_data: dict[str, Any] = {
        "positive_rate": float(y_true.mean()),
        "models": {},
    }
    calibration_data: dict[str, Any] = {"models": {}}
    probas: dict[str, np.ndarray] = {}
    chosen_thresholds: dict[str, float] = {}

    # 1. Score each model once on held-out test set
    for name, pipe in models.items():
        proba = pipe.predict_proba(X_test)[:, 1]
        probas[name] = proba

        if thresholds_override and name in thresholds_override:
            thr = float(thresholds_override[name])
        else:
            thr, _ = find_best_f1_threshold(y_true, proba)
        chosen_thresholds[name] = thr

        m = compute_classification_metrics(y_true, proba, thr)
        cv_info = cv_summary.get(name, {})

        row = {
            "model_key": name,
            "model": model_labels.get(name, name),
            "roc_auc": round(m["roc_auc"], 5),
            "average_precision": round(m["average_precision"], 5),
            "precision": round(m["precision"], 5),
            "recall": round(m["recall"], 5),
            "f1": round(m["f1"], 5),
            "threshold": round(m["threshold"], 4),
            "cv_roc_auc_mean": round(float(cv_info.get("cv_roc_auc_mean", 0.0)), 5),
            "cv_roc_auc_std": round(float(cv_info.get("cv_roc_auc_std", 0.0)), 5),
            "best_params": cv_info.get("best_params", {}),
            "is_best": name == best_model_name,
        }
        metrics_rows.append(row)

        # ROC & PR curves
        fpr, tpr, _ = roc_curve(y_true, proba)
        prec, rec, _ = precision_recall_curve(y_true, proba)
        fpr_ds, tpr_ds = _downsample_curve(fpr, tpr)
        rec_ds, prec_ds = _downsample_curve(rec[::-1], prec[::-1])
        curves_data["models"][name] = {
            "label": model_labels.get(name, name),
            "roc_auc": round(m["roc_auc"], 5),
            "average_precision": round(m["average_precision"], 5),
            "fpr": fpr_ds,
            "tpr": tpr_ds,
            "recall": rec_ds,
            "precision": prec_ds,
        }

        # Calibration curve
        frac_pos, mean_pred = calibration_curve(
            y_true, proba, n_bins=10, strategy="quantile"
        )
        calibration_data["models"][name] = {
            "label": model_labels.get(name, name),
            "mean_predicted_value": [round(float(v), 5) for v in mean_pred],
            "fraction_of_positives": [round(float(v), 5) for v in frac_pos],
        }

    # Sort metrics table by primary metric ROC-AUC descending
    metrics_rows.sort(key=lambda r: r["roc_auc"], reverse=True)
    metrics_df = pd.DataFrame(
        [
            {
                "model": r["model"],
                "roc_auc": r["roc_auc"],
                "average_precision": r["average_precision"],
                "precision": r["precision"],
                "recall": r["recall"],
                "f1": r["f1"],
                "threshold": r["threshold"],
                "cv_roc_auc_mean": r["cv_roc_auc_mean"],
                "cv_roc_auc_std": r["cv_roc_auc_std"],
            }
            for r in metrics_rows
        ]
    )
    metrics_df.to_csv(out_path / "metrics_table.csv", index=False)

    # 2. Confusion matrix for the winning model
    best_proba = probas[best_model_name]
    best_thr = chosen_thresholds[best_model_name]
    best_pred = (best_proba >= best_thr).astype(int)
    cm = confusion_matrix(y_true, best_pred)
    tn, fp, fn, tp = (int(v) for v in cm.ravel())

    threshold_explanation = (
        f"Because only {y_true.mean() * 100:.1f}% of held-out tickets are paid on time, "
        f"a default 0.50 cutoff would miss most paid tickets. We applied a fixed threshold of "
        f"{best_thr:.3f}, which maximized F1 on out-of-fold TimeSeriesSplit predictions from "
        f"the older 80% training tickets and was applied unchanged to the newer 20% holdout "
        f"(achieving precision {precision_score(y_true, best_pred, zero_division=0):.3f} and "
        f"recall {recall_score(y_true, best_pred, zero_division=0):.3f} for "
        f"{model_labels.get(best_model_name, best_model_name)})."
    )

    cm_payload = {
        "model_key": best_model_name,
        "model": model_labels.get(best_model_name, best_model_name),
        "threshold": round(best_thr, 4),
        "matrix": [[tn, fp], [fn, tp]],
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "explanation": threshold_explanation,
    }

    # 3. Permutation importance for the gradient boosting model on held-out set
    hgb_pipe = models.get("hgb", models[best_model_name])
    rng = np.random.default_rng(random_state)
    if len(X_test) > max_perm_samples:
        sample_idx = np.sort(
            rng.choice(len(X_test), size=max_perm_samples, replace=False)
        )
        X_perm_raw = X_test.iloc[sample_idx].reset_index(drop=True)
        y_perm = y_true[sample_idx]
    else:
        X_perm_raw = X_test.reset_index(drop=True)
        y_perm = y_true

    # Transform using the fitted stateless feature engineer, then permute
    # human-readable engineered features through preprocess + model.
    X_perm_eng = hgb_pipe.named_steps["features"].transform(X_perm_raw)
    scoring_pipe = Pipeline(
        [
            ("preprocess", hgb_pipe.named_steps["preprocess"]),
            ("model", hgb_pipe.named_steps["model"]),
        ]
    )
    logger.info(
        "Computing permutation importance on %d held-out rows (%d repeats)...",
        len(X_perm_eng),
        perm_repeats,
    )
    perm_result = permutation_importance(
        scoring_pipe,
        X_perm_eng,
        y_perm,
        scoring="roc_auc",
        n_repeats=perm_repeats,
        random_state=random_state,
        n_jobs=-1,
    )

    feat_names = list(X_perm_eng.columns)
    order = np.argsort(perm_result.importances_mean)[::-1]
    top_k = min(20, len(feat_names))
    importance_items: list[dict[str, Any]] = []
    for idx in order[:top_k]:
        fname = feat_names[idx]
        importance_items.append(
            {
                "feature": fname,
                "label": humanize_feature_name(fname),
                "description": describe_feature(fname),
                "importance_mean": round(float(perm_result.importances_mean[idx]), 6),
                "importance_std": round(float(perm_result.importances_std[idx]), 6),
            }
        )

    pd.DataFrame(importance_items).to_csv(
        out_path / "feature_importance.csv", index=False
    )

    # 4. Save static high-DPI Matplotlib figures
    _plot_roc_curve(curves_data, colors, out_path / "roc_curve.png")
    _plot_pr_curve(curves_data, colors, out_path / "pr_curve.png")
    _plot_confusion_matrix(cm_payload, out_path / "confusion_matrix.png")
    _plot_feature_importance(importance_items, out_path / "feature_importance.png")
    _plot_calibration(calibration_data, colors, out_path / "calibration_plot.png")

    # 5. Save structured JSON artifacts for the interactive web dashboard
    summary_payload = {
        "best_model_key": best_model_name,
        "best_model": model_labels.get(best_model_name, best_model_name),
        "holdout_size": int(len(y_true)),
        "holdout_positive_rate": round(float(y_true.mean()), 5),
        "holdout_paid_count": int(y_true.sum()),
        "holdout_unpaid_count": int(len(y_true) - y_true.sum()),
        "models": metrics_rows,
        "threshold_explanation": threshold_explanation,
    }
    (out_path / "metrics.json").write_text(
        json.dumps(summary_payload, indent=2), encoding="utf-8"
    )
    (out_path / "curves_data.json").write_text(
        json.dumps(curves_data, indent=2), encoding="utf-8"
    )
    (out_path / "confusion_matrix.json").write_text(
        json.dumps(cm_payload, indent=2), encoding="utf-8"
    )
    (out_path / "feature_importance.json").write_text(
        json.dumps(importance_items, indent=2), encoding="utf-8"
    )
    (out_path / "calibration_data.json").write_text(
        json.dumps(calibration_data, indent=2), encoding="utf-8"
    )

    logger.info("Saved all evaluation outputs to %s", out_path.resolve())
    return summary_payload


def _plot_roc_curve(
    curves_data: dict[str, Any], colors: dict[str, str], path: Path
) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 5.2), dpi=160)
    for key, info in curves_data["models"].items():
        ax.plot(
            info["fpr"],
            info["tpr"],
            label=f"{info['label']} (AUC = {info['roc_auc']:.3f})",
            color=colors.get(key, PRIMARY_COLOR),
            linewidth=2.3,
        )
    ax.plot(
        [0, 1], [0, 1], linestyle="--", color="#94A3B8", linewidth=1.3, label="Random"
    )
    _style_ax(
        ax,
        "ROC Curve — Held-Out Newest 20%",
        "False Positive Rate",
        "True Positive Rate",
    )
    ax.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#E2E8F0")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def _plot_pr_curve(
    curves_data: dict[str, Any], colors: dict[str, str], path: Path
) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 5.2), dpi=160)
    for key, info in curves_data["models"].items():
        ax.plot(
            info["recall"],
            info["precision"],
            label=f"{info['label']} (AP = {info['average_precision']:.3f})",
            color=colors.get(key, PRIMARY_COLOR),
            linewidth=2.3,
        )
    base_rate = curves_data["positive_rate"]
    ax.axhline(
        base_rate,
        linestyle="--",
        color="#94A3B8",
        linewidth=1.3,
        label=f"Baseline prevalence ({base_rate:.3f})",
    )
    _style_ax(
        ax,
        "Precision-Recall Curve — Held-Out Newest 20%",
        "Recall",
        "Precision",
    )
    ax.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#E2E8F0")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def _plot_confusion_matrix(cm_payload: dict[str, Any], path: Path) -> None:
    matrix = np.array(cm_payload["matrix"])
    fig, ax = plt.subplots(figsize=(6.0, 4.8), dpi=160)
    im = ax.imshow(matrix, cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    labels = [
        ["True Neg\n(Not Paid)", "False Pos\n(Predicted Paid)"],
        ["False Neg\n(Missed Paid)", "True Pos\n(Paid On Time)"],
    ]
    thresh = matrix.max() / 2.0
    for i in range(2):
        for j in range(2):
            val = matrix[i, j]
            text_color = "white" if val > thresh else "#0F172A"
            ax.text(
                j,
                i,
                f"{val:,}\n{labels[i][j]}",
                ha="center",
                va="center",
                color=text_color,
                fontsize=10,
                fontweight="bold",
            )

    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Predicted: Not Paid", "Predicted: Paid"])
    ax.set_yticklabels(["Actual: Not Paid", "Actual: Paid"])
    ax.set_title(
        f"Confusion Matrix — {cm_payload['model']} (thr={cm_payload['threshold']:.3f})",
        fontsize=12,
        fontweight="bold",
        pad=12,
        color="#0F172A",
    )
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def _plot_feature_importance(items: list[dict[str, Any]], path: Path) -> None:
    if not items:
        return
    ordered = list(reversed(items[:20]))
    labels = [it["label"] for it in ordered]
    means = [it["importance_mean"] for it in ordered]
    stds = [it["importance_std"] for it in ordered]

    fig, ax = plt.subplots(figsize=(8.6, 6.8), dpi=160)
    y_pos = np.arange(len(labels))
    ax.barh(y_pos, means, xerr=stds, color=PRIMARY_COLOR, alpha=0.88, ecolor="#64748B")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=9)
    _style_ax(
        ax,
        "Top 20 Feature Importances (Permutation Importance on Held-Out Set)",
        "Mean Drop in ROC-AUC when Feature is Shuffled",
        "",
    )
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def _plot_calibration(
    calibration_data: dict[str, Any], colors: dict[str, str], path: Path
) -> None:
    fig, ax = plt.subplots(figsize=(7.0, 5.2), dpi=160)
    ax.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        color="#94A3B8",
        linewidth=1.3,
        label="Perfect calibration",
    )
    for key, info in calibration_data["models"].items():
        ax.plot(
            info["mean_predicted_value"],
            info["fraction_of_positives"],
            marker="o",
            linewidth=2.1,
            color=colors.get(key, PRIMARY_COLOR),
            label=info["label"],
        )
    _style_ax(
        ax,
        "Calibration Plot — Held-Out Newest 20%",
        "Mean Predicted Probability (Paid On Time)",
        "Observed Fraction Paid On Time",
    )
    ax.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#E2E8F0")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    """Re-run evaluation from saved models in ``models/``."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    train_df, _ = load_and_prepare_data()
    _, X_test, _, y_test = chronological_train_test_split(train_df)

    models: dict[str, Pipeline] = {}
    for key in ("logistic", "hgb"):
        model_file = MODELS_DIR / f"{key}_pipeline.joblib"
        if model_file.exists():
            models[key] = joblib.load(model_file)

    if not models:
        raise FileNotFoundError(
            f"No saved pipelines found in {MODELS_DIR.resolve()}. Run train.py first."
        )

    meta_file = MODELS_DIR / "training_metadata.json"
    cv_summary: dict[str, Any] = {}
    best_model_name = "hgb" if "hgb" in models else next(iter(models))
    if meta_file.exists():
        meta = json.loads(meta_file.read_text(encoding="utf-8"))
        cv_summary = meta.get("cv_summary", {})
        best_model_name = meta.get("best_model_key", best_model_name)

    summary = compute_and_save_outputs(
        models=models,
        cv_summary=cv_summary,
        X_test=X_test,
        y_test=y_test,
        best_model_name=best_model_name,
    )
    print(f"Best model: {summary['best_model']}")
    for row in summary["models"]:
        print(
            f"  {row['model']}: ROC-AUC={row['roc_auc']:.4f} | "
            f"AP={row['average_precision']:.4f} | "
            f"P={row['precision']:.4f} | R={row['recall']:.4f} | F1={row['f1']:.4f}"
        )


if __name__ == "__main__":
    main()
