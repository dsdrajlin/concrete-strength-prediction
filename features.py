import numpy as np
import pandas as pd


MIX_COLUMNS = [
    "cement",
    "blast_furnace_slag",
    "fly_ash",
    "water",
    "superplasticizer",
    "coarse_aggregate",
    "fine_aggregate",
]
FEATURE_COLUMNS = MIX_COLUMNS + ["age_days"]
TARGET = "strength_mpa"
EXPECTED_COLUMNS = FEATURE_COLUMNS + [TARGET]

ENGINEERED_COLUMNS = [
    "total_binder",
    "water_cement_ratio",
    "water_binder_ratio",
    "log_age",
]


def add_engineered_features(X: pd.DataFrame) -> pd.DataFrame:
    """Add the four features selected in the regression experiments."""
    total_binder = X[["cement", "blast_furnace_slag", "fly_ash"]].sum(axis=1)
    return X.assign(
        total_binder=total_binder,
        water_cement_ratio=X["water"] / X["cement"],
        water_binder_ratio=X["water"] / total_binder,
        log_age=np.log1p(X["age_days"]),
    )
