"""Feature-group ablation: how much each block of features is worth.

    python ablation.py

Uses the same grouped split as ``train.py`` and a fixed logistic regression, so the
only thing that changes between rows is the feature set.
"""

from __future__ import annotations

import warnings

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore", category=UserWarning)

GEOMETRY = ["distance", "angle"]
SHOT_FLAGS = [
    "under_pressure", "first_time", "one_on_one", "aerial_won", "open_goal", "deflected",
]
DEFENSIVE = [
    "distance_to_goalkeeper", "gk_distance_from_goal_line", "gk_offset_from_centre",
    "defenders_in_cone", "nearest_defender_dist", "mean_defender_cone_dist",
    "n_defenders_in_box", "n_attackers_in_box", "has_freeze_frame",
]
POSITION = ["x", "y"]
BUILD_UP = ["prev_is_cross", "prev_is_through_ball", "prev_is_cutback"]


def evaluate(frame, train_idx, test_idx, numeric, categorical):
    y_train = frame["is_goal"].iloc[train_idx]
    y_test = frame["is_goal"].iloc[test_idx]

    preprocessor = ColumnTransformer(
        [
            (
                "num",
                Pipeline(
                    [("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]
                ),
                numeric,
            ),
            (
                "cat",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="constant", fill_value="missing")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                categorical,
            ),
        ]
    )
    model = Pipeline(
        [("prep", preprocessor), ("model", LogisticRegression(max_iter=3000))]
    )
    X = frame[numeric + categorical]
    model.fit(X.iloc[train_idx], y_train)
    p = model.predict_proba(X.iloc[test_idx])[:, 1]
    return {
        "roc_auc": roc_auc_score(y_test, p),
        "pr_auc": average_precision_score(y_test, p),
        "log_loss": log_loss(y_test, p),
    }


def main() -> None:
    frame = pd.read_csv("data/shots.csv")
    frame = frame[frame["shot_type"] != "Penalty"].reset_index(drop=True)

    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    train_idx, test_idx = next(splitter.split(frame, groups=frame["match_id"].values))

    experiments = [
        ("geometry only", GEOMETRY, []),
        ("+ shot flags and body part", GEOMETRY + SHOT_FLAGS, ["body_part"]),
        ("+ defensive context (360)", GEOMETRY + SHOT_FLAGS + DEFENSIVE, ["body_part"]),
        ("+ build-up and shot type", GEOMETRY + SHOT_FLAGS + DEFENSIVE + BUILD_UP,
         ["body_part", "technique", "shot_type", "play_pattern", "prev_event_type"]),
        ("+ raw position", GEOMETRY + POSITION + SHOT_FLAGS + DEFENSIVE + BUILD_UP,
         ["body_part", "technique", "shot_type", "play_pattern", "prev_event_type"]),
    ]

    rows = {
        label: evaluate(frame, train_idx, test_idx, numeric, categorical)
        for label, numeric, categorical in experiments
    }
    table = pd.DataFrame(rows).T
    print("\nLogistic regression, same grouped split as train.py\n")
    print(table.round(4).to_string())
    print("\nEvery row adds features to the row above it, so the deltas are the value")
    print("of that feature group - measured, not asserted.\n")


if __name__ == "__main__":
    main()
