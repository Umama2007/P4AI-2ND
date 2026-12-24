"""Generate priority-ranked predictions for test.csv using the saved pipeline."""

from __future__ import annotations

import logging
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from fine_radar.data import DEFAULT_RAW_DIR, ID_COLUMN, load_and_prepare_data

logger = logging.getLogger(__name__)

MODELS_DIR = Path("models")
OUTPUTS_DIR = Path("outputs")
DEFAULT_MODEL_PATH = MODELS_DIR / "best_pipeline.joblib"
DEFAULT_PREDICTIONS_PATH = OUTPUTS_DIR / "predictions.csv"


def generate_predictions(
    test_df: pd.DataFrame,
    pipeline_path: Path | str = DEFAULT_MODEL_PATH,
    output_path: Path | str | None = DEFAULT_PREDICTIONS_PATH,
) -> pd.DataFrame:
    """Score unlabeled tickets and assign priority ranks (1 = least likely paid).

    Parameters
    ----------
    test_df:
        Merged unlabeled ticket dataframe containing ``ticket_id``.
    pipeline_path:
        Path to the saved scikit-learn Pipeline joblib file.
    output_path:
        Optional CSV destination. If ``None``, skips writing to disk.

    Returns
    -------
    pd.DataFrame
        Dataframe with columns:
        ``ticket_id``, ``predicted_probability_paid_on_time``, ``priority_rank``.
    """
    model_file = Path(pipeline_path)
    if not model_file.exists():
        raise FileNotFoundError(
            f"Saved pipeline not found at {model_file.resolve()}. Run train.py first."
        )

    pipeline = joblib.load(model_file)
    probs = np.clip(pipeline.predict_proba(test_df)[:, 1], 0.0, 1.0)

    preds = pd.DataFrame(
        {
            ID_COLUMN: test_df[ID_COLUMN].values,
            "predicted_probability_paid_on_time": np.round(probs, 6),
        }
    )

    # Rank 1 = lowest predicted probability of being paid on time (review first).
    preds = preds.sort_values(
        by=["predicted_probability_paid_on_time", ID_COLUMN],
        ascending=[True, True],
        kind="mergesort",
    ).reset_index(drop=True)
    preds["priority_rank"] = np.arange(1, len(preds) + 1, dtype=int)

    if output_path is not None:
        out_file = Path(output_path)
        out_file.parent.mkdir(parents=True, exist_ok=True)
        preds.to_csv(out_file, index=False)
        logger.info("Saved %d predictions to %s", len(preds), out_file.resolve())

    return preds


def main() -> None:
    """CLI entry point to load test.csv, run the saved pipeline, and save predictions."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    _, test_df = load_and_prepare_data(DEFAULT_RAW_DIR)
    preds = generate_predictions(test_df)
    print(f"Generated {len(preds):,} predictions -> {DEFAULT_PREDICTIONS_PATH}")
    print(
        f"Probability range: {preds['predicted_probability_paid_on_time'].min():.4f} "
        f"to {preds['predicted_probability_paid_on_time'].max():.4f} "
        f"(mean={preds['predicted_probability_paid_on_time'].mean():.4f})"
    )
    print(preds.head(5).to_string(index=False))


if __name__ == "__main__":
    main()

