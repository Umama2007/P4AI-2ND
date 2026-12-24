"""Builds the single scikit-learn Pipeline for Fine Radar models."""

from __future__ import annotations

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from fine_radar.features import (
    HIGH_CARDINALITY_FEATURES,
    LOW_CARDINALITY_FEATURES,
    NUMERIC_FEATURES,
    BlightFeatureEngineer,
    FrequencyEncoder,
)

RANDOM_STATE = 42


def build_preprocessor(scale_numeric: bool = False) -> ColumnTransformer:
    """Create the ColumnTransformer handling imputation, encoding, and scaling.

    Parameters
    ----------
    scale_numeric:
        If ``True``, appends ``StandardScaler`` to numeric and frequency-encoded
        branches (used for the linear model only).
    """
    num_steps: list[tuple[str, object]] = [
        ("imputer", SimpleImputer(strategy="median")),
    ]
    if scale_numeric:
        num_steps.append(("scaler", StandardScaler()))

    low_cat_steps: list[tuple[str, object]] = [
        ("imputer", SimpleImputer(strategy="constant", fill_value="missing")),
        (
            "onehot",
            OneHotEncoder(handle_unknown="ignore", sparse_output=False),
        ),
    ]

    high_cat_steps: list[tuple[str, object]] = [
        ("imputer", SimpleImputer(strategy="constant", fill_value="missing")),
        ("freq", FrequencyEncoder()),
    ]
    if scale_numeric:
        high_cat_steps.append(("scaler", StandardScaler()))

    return ColumnTransformer(
        transformers=[
            ("num", Pipeline(num_steps), NUMERIC_FEATURES),
            ("low_cat", Pipeline(low_cat_steps), LOW_CARDINALITY_FEATURES),
            ("high_cat", Pipeline(high_cat_steps), HIGH_CARDINALITY_FEATURES),
        ],
        remainder="drop",
        verbose_feature_names_out=True,
    )


def build_pipeline(
    model_name: str,
    random_state: int = RANDOM_STATE,
) -> Pipeline:
    """Build a single end-to-end Pipeline for one of the two supported models.

    Parameters
    ----------
    model_name:
        Either ``"logistic"`` (balanced LogisticRegression baseline) or
        ``"hgb"`` (HistGradientBoostingClassifier).
    random_state:
        Fixed seed for reproducibility.

    Returns
    -------
    sklearn.pipeline.Pipeline
        Full pipeline with feature engineering, preprocessing, and estimator.
    """
    key = model_name.lower().strip()
    if key == "logistic":
        preprocessor = build_preprocessor(scale_numeric=True)
        model = LogisticRegression(
            class_weight="balanced",
            max_iter=1000,
            random_state=random_state,
        )
    elif key == "hgb":
        preprocessor = build_preprocessor(scale_numeric=False)
        model = HistGradientBoostingClassifier(
            random_state=random_state,
        )
    else:
        raise ValueError(
            f"Unsupported model_name '{model_name}'. Choose 'logistic' or 'hgb'."
        )

    return Pipeline(
        steps=[
            ("features", BlightFeatureEngineer()),
            ("preprocess", preprocessor),
            ("model", model),
        ]
    )


def main() -> None:
    """Print the pipeline architecture for both models."""
    for name in ("logistic", "hgb"):
        pipe = build_pipeline(name)
        print(f"\n=== Pipeline: {name} ===")
        print(pipe)


if __name__ == "__main__":
    main()

