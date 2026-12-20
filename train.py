import argparse
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from features import (
    EXPECTED_COLUMNS,
    FEATURE_COLUMNS,
    MIX_COLUMNS,
    TARGET,
    add_engineered_features,
)


PROJECT_ROOT = Path(__file__).resolve().parent
DATA_PATH = PROJECT_ROOT / "data" / "concrete_data.csv"
MODEL_PATH = PROJECT_ROOT / "models" / "model.joblib"
RANDOM_STATE = 42
TEST_SIZE = 0.20


def load_dataset(data_path: Path) -> pd.DataFrame:
    """Load, validate and deduplicate the original concrete dataset."""
    df = pd.read_csv(data_path)
    original_rows = len(df)

    df.columns = df.columns.str.strip().str.lower()
    df = df.rename(columns={
        "age": "age_days",
        "concrete_compressive_strength": TARGET,
    })

    if not df.columns.is_unique:
        raise ValueError("Column names must be unique.")
    if set(df.columns) != set(EXPECTED_COLUMNS):
        raise ValueError(f"Unexpected dataset schema. Expected {EXPECTED_COLUMNS}.")

    df = df[EXPECTED_COLUMNS].apply(pd.to_numeric, errors="raise")
    if df.isna().any().any():
        raise ValueError("Missing values found.")
    if not np.isfinite(df.to_numpy()).all():
        raise ValueError("Non-finite values found.")

    invalid_checks = pd.Series({
        "negative_material_quantity": df[MIX_COLUMNS].lt(0).any(axis=1).sum(),
        "non_positive_cement": df["cement"].le(0).sum(),
        "non_positive_water": df["water"].le(0).sum(),
        "non_positive_age": df["age_days"].le(0).sum(),
        "fractional_age": df["age_days"].mod(1).ne(0).sum(),
        "non_positive_strength": df[TARGET].le(0).sum(),
    })
    invalid = invalid_checks[invalid_checks.gt(0)]
    if not invalid.empty:
        raise ValueError(f"Invalid observations found. Counts: {invalid.to_dict()}")

    df["age_days"] = df["age_days"].astype(int)
    df = df.drop_duplicates(ignore_index=True)

    print(f"Original observations: {original_rows:,}")
    print(f"Exact duplicates removed: {original_rows - len(df):,}")
    print(f"Clean observations: {len(df):,}")
    return df


def split_dataset(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Reproduce the notebook's group-based development and test split."""
    groups = df.groupby(MIX_COLUMNS, sort=False).ngroup()
    splitter = GroupShuffleSplit(
        n_splits=1, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )
    dev_idx, test_idx = next(splitter.split(df[FEATURE_COLUMNS], groups=groups))

    dev_groups = groups.iloc[dev_idx]
    test_groups = groups.iloc[test_idx]
    if not set(dev_groups).isdisjoint(test_groups):
        raise ValueError("Development and test mixture groups overlap.")

    dev_df = df.iloc[dev_idx].reset_index(drop=True)
    test_df = df.iloc[test_idx].reset_index(drop=True)
    print(f"Development set: {len(dev_df):,} observations, {dev_groups.nunique()} mixtures")
    print(f"Test set: {len(test_df):,} observations, {test_groups.nunique()} mixtures")
    return dev_df, test_df


def build_pipeline() -> Pipeline:
    """Create the selected Extra Trees pipeline with its fixed hyperparameters."""
    return Pipeline([
        ("features", FunctionTransformer(add_engineered_features, validate=False)),
        ("model", ExtraTreesRegressor(
            n_estimators=200,
            max_depth=None,
            min_samples_leaf=1,
            max_features=1.0,
            random_state=RANDOM_STATE,
            n_jobs=1,
        )),
    ])


def save_model(pipeline: Pipeline, model_path: Path) -> None:
    """Serialize the complete pipeline and replace the destination atomically."""
    model_path.parent.mkdir(parents=True, exist_ok=True)

    with NamedTemporaryFile(dir=model_path.parent, suffix=".joblib", delete=False) as temporary:
        temporary_path = Path(temporary.name)

    try:
        joblib.dump(pipeline, temporary_path, compress=3)
        os.replace(temporary_path, model_path)
    finally:
        temporary_path.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and serialize the concrete strength model.")
    parser.add_argument("--data-path", type=Path, default=DATA_PATH, help="Path to the source CSV.")
    parser.add_argument("--model-path", type=Path, default=MODEL_PATH, help="Destination for the trained pipeline.")
    args = parser.parse_args()

    df = load_dataset(args.data_path)
    dev_df, test_df = split_dataset(df)

    pipeline = build_pipeline()
    pipeline.fit(dev_df[FEATURE_COLUMNS], dev_df[TARGET])

    test_predictions = pipeline.predict(test_df[FEATURE_COLUMNS])
    y_test = test_df[TARGET]

    print("\nHeld-out test performance")
    print(f"RMSE (MPa): {root_mean_squared_error(y_test, test_predictions):.3f}")
    print(f"MAE (MPa): {mean_absolute_error(y_test, test_predictions):.3f}")
    print(f"R²: {r2_score(y_test, test_predictions):.3f}")

    save_model(pipeline, args.model_path)
    print(f"\nModel saved to {args.model_path.resolve()}")


if __name__ == "__main__":
    main()
