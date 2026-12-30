"""Shot scoring logic shared by the API and the Streamlit app.

Having one implementation matters more than it looks. The API validates a request
into a Pydantic model, the Streamlit app has plain widget values, and the notebook
has a DataFrame row — but all three must produce the same design matrix in the same
column order, or the model silently returns different answers for the same shot.

`score_shot` is the single place where a shot dictionary becomes a probability.
"""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np
import pandas as pd

from download_data import shot_angle, shot_distance
from features import CATEGORICAL_FEATURES, FEATURES, NUMERIC_FEATURES

#: Penalties are excluded from training (see train.py). Their conversion rate is
#: stable at roughly 76%, so the service returns that directly instead of asking
#: the model to extrapolate to a shot type it never saw.
PENALTY_XG = 0.76

DEFAULTS: dict[str, Any] = {
    "x": 108.0,
    "y": 40.0,
    "body_part": "Right Foot",
    "technique": "Normal",
    "shot_type": "Open Play",
    "play_pattern": "Regular Play",
    "prev_event_type": "Carry",
    "under_pressure": False,
    "first_time": False,
    "one_on_one": False,
    "aerial_won": False,
    "open_goal": False,
    "deflected": False,
    "prev_is_cross": False,
    "prev_is_through_ball": False,
    "prev_is_cutback": False,
    "defenders_in_cone": None,
    "nearest_defender_dist": None,
    "mean_defender_cone_dist": None,
    "n_defenders_in_box": None,
    "n_attackers_in_box": None,
    "gk_distance_from_goal_line": None,
    "gk_offset_from_centre": None,
}

FLAG_FIELDS = [
    "under_pressure", "first_time", "one_on_one", "aerial_won", "open_goal",
    "deflected", "prev_is_cross", "prev_is_through_ball", "prev_is_cutback",
]

CONTEXT_FIELDS = [
    "defenders_in_cone", "nearest_defender_dist", "mean_defender_cone_dist",
    "n_defenders_in_box", "n_attackers_in_box", "gk_distance_from_goal_line",
    "gk_offset_from_centre",
]


def shot_to_frame(shot: Mapping[str, Any]) -> pd.DataFrame:
    """Build one row with every column the pipeline expects.

    Distance and angle are always derived from ``x`` and ``y`` here, so a caller
    cannot submit coordinates that contradict the geometry the model was trained on.
    """
    values = {**DEFAULTS, **{k: v for k, v in shot.items() if v is not None or k in CONTEXT_FIELDS}}
    x, y = float(values["x"]), float(values["y"])

    row: dict[str, Any] = {column: None for column in NUMERIC_FEATURES}
    row.update(
        {
            "distance": shot_distance(x, y),
            "angle": shot_angle(x, y),
            "x": x,
            "y": y,
            **{flag: int(bool(values[flag])) for flag in FLAG_FIELDS},
        }
    )

    for field in CONTEXT_FIELDS:
        row[field] = values[field]

    row["has_freeze_frame"] = int(values["defenders_in_cone"] is not None)

    if values["gk_distance_from_goal_line"] is not None and values["gk_offset_from_centre"] is not None:
        gk_x = 120.0 - float(values["gk_distance_from_goal_line"])
        gk_y = 40.0 + float(values["gk_offset_from_centre"])
        row["distance_to_goalkeeper"] = float(np.hypot(gk_x - x, gk_y - y))

    for column in CATEGORICAL_FEATURES:
        row[column] = values[column]

    return pd.DataFrame([row])[FEATURES]


def quality_label(xg: float) -> str:
    if xg < 0.05:
        return "low"
    if xg < 0.15:
        return "medium"
    if xg < 0.35:
        return "high"
    return "big"


def score_shot(model, shot: Mapping[str, Any], model_name: str = "xgboost") -> dict[str, Any]:
    """Return the full prediction payload for one shot."""
    values = {**DEFAULTS, **shot}
    x, y = float(values["x"]), float(values["y"])

    if values["shot_type"] == "Penalty":
        xg = PENALTY_XG
        penalty = True
    else:
        xg = float(model.predict_proba(shot_to_frame(values))[:, 1][0])
        penalty = False

    return {
        "xg": round(xg, 4),
        "xg_percent": round(xg * 100, 1),
        "chance_quality": quality_label(xg),
        "distance": round(shot_distance(x, y), 2),
        "angle_degrees": round(float(np.degrees(shot_angle(x, y))), 1),
        "penalty_assumed": penalty,
        "model": model_name,
    }
