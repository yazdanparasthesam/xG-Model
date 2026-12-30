"""Shared feature definition for training and serving.

Keeping this in one module is what guarantees the notebook, ``train.py`` and the
deployed API all build the design matrix the same way. If the API used a different
column order or a different encoder, the model would silently return nonsense.
"""

from __future__ import annotations

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TARGET = "is_goal"

#: Columns that are only used for evaluation or identification, never as inputs.
NON_FEATURES = [
    "match_id", "competition", "season", "team", "player_id", "player",
    "end_x", "end_y", "end_z", "statsbomb_xg", TARGET,
]

NUMERIC_FEATURES = [
    # geometry - the strongest predictors
    "distance", "angle", "x", "y",
    # goalkeeper and defenders (360 freeze frame)
    "distance_to_goalkeeper", "gk_distance_from_goal_line", "gk_offset_from_centre",
    "defenders_in_cone", "nearest_defender_dist", "mean_defender_cone_dist",
    "n_defenders_in_box", "n_attackers_in_box", "has_freeze_frame",
    # shot flags
    "under_pressure", "first_time", "one_on_one", "aerial_won", "open_goal",
    "deflected", "prev_is_cross", "prev_is_through_ball", "prev_is_cutback",
]

CATEGORICAL_FEATURES = [
    "body_part", "technique", "shot_type", "play_pattern", "prev_event_type",
]

FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def build_preprocessor() -> ColumnTransformer:
    """Median-impute and scale numerics, one-hot encode categoricals."""
    numeric = Pipeline(
        steps=[
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]
    )
    categorical = Pipeline(
        steps=[
            ("impute", SimpleImputer(strategy="constant", fill_value="missing")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric, NUMERIC_FEATURES),
            ("cat", categorical, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
        verbose_feature_names_out=True,
    )


class CalibratedXG:
    """A fitted pipeline plus an isotonic calibration map.

    Defined at module level on purpose: a class defined inside a function cannot be
    unpickled, which would break every consumer of the saved model.
    """

    def __init__(self, pipeline, isotonic):
        self.pipeline = pipeline
        self.isotonic = isotonic

    def predict_proba(self, X):
        import numpy as np

        raw = self.pipeline.predict_proba(X)[:, 1]
        calibrated = self.isotonic.predict(raw)
        return np.column_stack([1 - calibrated, calibrated])

    def predict(self, X, threshold: float = 0.5):
        return (self.predict_proba(X)[:, 1] >= threshold).astype(int)


def split_xy(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Return the design matrix and the binary target."""
    missing = [column for column in FEATURES if column not in frame.columns]
    if missing:
        raise ValueError(f"missing feature columns: {missing}")
    return frame[FEATURES].copy(), frame[TARGET].astype(int).copy()


def relative_geometry(x: float, y: float) -> dict[str, float]:
    """Recompute geometry from raw coordinates for the serving API.

    The API accepts a shot location and derives distance/angle itself, so a client
    cannot submit coordinates that contradict the features the model was trained on.
    """
    from download_data import shot_angle, shot_distance

    return {"distance": shot_distance(x, y), "angle": shot_angle(x, y)}
