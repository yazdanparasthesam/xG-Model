"""Tests for the shared scoring logic.

The Streamlit app and the FastAPI service must return the same number for the same
shot. That parity is not free — it is exactly the kind of drift that appears when
two entry points each build their own feature row — so it is asserted here.
"""

import joblib
import pytest
from fastapi.testclient import TestClient

from features import FEATURES
from predict import app
from scoring import PENALTY_XG, score_shot, shot_to_frame

BUNDLE = joblib.load("models/xg_pipeline.joblib")
MODEL = BUNDLE["model"]

SHOT = {"x": 108.0, "y": 40.0, "body_part": "Right Foot", "one_on_one": True}


def test_frame_has_exactly_the_training_columns():
    frame = shot_to_frame(SHOT)
    assert list(frame.columns) == FEATURES
    assert len(frame) == 1


def test_geometry_is_derived_not_trusted():
    frame = shot_to_frame({"x": 108.0, "y": 40.0})
    assert frame.loc[0, "distance"] == pytest.approx(12.0)
    assert frame.loc[0, "angle"] == pytest.approx(0.6435, abs=1e-4)


def test_penalty_uses_the_fixed_rate():
    result = score_shot(MODEL, {"x": 108.0, "y": 40.0, "shot_type": "Penalty"})
    assert result["penalty_assumed"] is True
    assert result["xg"] == pytest.approx(PENALTY_XG)


def test_local_and_api_paths_agree():
    local = score_shot(MODEL, SHOT, BUNDLE["champion"])
    with TestClient(app) as client:
        served = client.post("/predict", json=SHOT).json()
    assert local["xg"] == pytest.approx(served["xg"], abs=1e-6)
    assert local["angle_degrees"] == pytest.approx(served["angle_degrees"], abs=1e-6)
    assert local["chance_quality"] == served["chance_quality"]


def test_missing_context_defaults_are_harmless():
    """A caller that supplies only a location must still get a usable answer."""
    sparse = score_shot(MODEL, {"x": 100.0, "y": 40.0})
    full = score_shot(
        MODEL,
        {
            "x": 100.0, "y": 40.0, "body_part": "Right Foot", "technique": "Normal",
            "shot_type": "Open Play", "play_pattern": "Regular Play",
            "prev_event_type": "Carry", "under_pressure": False, "first_time": False,
            "one_on_one": False, "aerial_won": False, "open_goal": False,
            "deflected": False, "prev_is_cross": False,
            "prev_is_through_ball": False, "prev_is_cutback": False,
        },
    )
    assert sparse["xg"] == pytest.approx(full["xg"], abs=1e-9)
