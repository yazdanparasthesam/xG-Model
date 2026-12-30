"""FastAPI service that scores a football shot.

Run locally:
    uvicorn predict:app --host 0.0.0.0 --port 8000 --reload

Every request needs only a shot location; distance and angle are derived on the
server so a client cannot submit coordinates that disagree with the geometry the
model was trained on. Optional fields describe the shot context and the 360
freeze frame - omit them and sensible league-average behaviour is used.
"""

from __future__ import annotations

import json
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

import joblib
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from features import FEATURES
from scoring import score_shot

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "xg_pipeline.joblib"
METRICS_PATH = ROOT / "models" / "metrics.json"

STATE: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    if not MODEL_PATH.exists():
        raise RuntimeError(
            f"model not found at {MODEL_PATH}. Run `python train.py` first."
        )
    bundle = joblib.load(MODEL_PATH)
    STATE["model"] = bundle["model"]
    STATE["champion"] = bundle.get("champion", "unknown")
    STATE["features"] = bundle.get("features", FEATURES)
    STATE["loaded_at"] = datetime.now(timezone.utc).isoformat()
    if METRICS_PATH.exists():
        STATE["metrics"] = json.loads(METRICS_PATH.read_text()).get("test", {})
    yield
    STATE.clear()


app = FastAPI(
    title="xG API",
    description=(
        "Expected goals for a football shot. Trained on 16,545 non-penalty shots from "
        "658 matches of StatsBomb Open Data (World Cups, Euros, Copa America, AFCON, "
        "Bundesliga, WSL). Data (c) StatsBomb, used under the StatsBomb Open Data "
        "user agreement."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


BodyPart = Literal["Right Foot", "Left Foot", "Head", "Other"]
ShotType = Literal["Open Play", "Free Kick", "Corner", "Kick Off", "Penalty"]
PlayPattern = Literal[
    "Regular Play", "From Corner", "From Free Kick", "From Throw In",
    "From Counter", "From Goal Kick", "From Keeper", "From Kick Off", "Other",
]


class ShotRequest(BaseModel):
    """A single shot. Only the location is strictly required."""

    x: float = Field(..., ge=0, le=120, description="Pitch length, 0-120. Attacks towards 120.")
    y: float = Field(..., ge=0, le=80, description="Pitch width, 0-80. Goal mouth spans 36-44.")

    body_part: BodyPart = "Right Foot"
    technique: str = Field("Normal", description="Normal, Volley, Half Volley, Lob, ...")
    shot_type: ShotType = "Open Play"
    play_pattern: PlayPattern = "Regular Play"
    prev_event_type: str = "Carry"

    under_pressure: bool = False
    first_time: bool = False
    one_on_one: bool = False
    aerial_won: bool = False
    open_goal: bool = False
    deflected: bool = False
    prev_is_cross: bool = False
    prev_is_through_ball: bool = False
    prev_is_cutback: bool = False

    # Optional 360 freeze-frame context. Left as None, the model imputes the median
    # from the training data, which is the right behaviour for an unknown situation.
    defenders_in_cone: float | None = Field(None, ge=0, le=11)
    nearest_defender_dist: float | None = Field(None, ge=0, le=120)
    mean_defender_cone_dist: float | None = Field(None, ge=0, le=120)
    n_defenders_in_box: float | None = Field(None, ge=0, le=11)
    n_attackers_in_box: float | None = Field(None, ge=0, le=11)
    gk_distance_from_goal_line: float | None = Field(None, ge=0, le=120)
    gk_offset_from_centre: float | None = Field(None, ge=0, le=40)

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "x": 108.0,
                    "y": 40.0,
                    "body_part": "Right Foot",
                    "shot_type": "Open Play",
                    "under_pressure": False,
                    "one_on_one": True,
                },
                {
                    "x": 93.0,
                    "y": 38.0,
                    "body_part": "Head",
                    "technique": "Normal",
                    "prev_is_cross": True,
                    "defenders_in_cone": 2,
                    "nearest_defender_dist": 2.5,
                },
            ]
        }
    }


class ShotResponse(BaseModel):
    xg: float = Field(..., description="Probability the shot becomes a goal, 0-1")
    xg_percent: float
    chance_quality: Literal["low", "medium", "high", "big"]
    distance: float = Field(..., description="Yards to the centre of the goal")
    angle_degrees: float = Field(..., description="Angle subtended by the goal mouth")
    penalty_assumed: bool = False
    model: str


class BatchRequest(BaseModel):
    shots: list[ShotRequest] = Field(..., min_length=1, max_length=500)


class BatchResponse(BaseModel):
    predictions: list[ShotResponse]
    expected_goals_total: float


def _score(shot: ShotRequest) -> ShotResponse:
    model = STATE.get("model")
    if model is None:
        raise HTTPException(status_code=503, detail="model not loaded")

    result = score_shot(model, shot.model_dump(), STATE.get("champion", "unknown"))
    return ShotResponse(**result)


@app.get("/", tags=["meta"])
def root() -> dict:
    return {
        "service": "xG API",
        "docs": "/docs",
        "predict": "POST /predict",
        "health": "/health",
    }


@app.get("/health", tags=["meta"])
def health() -> dict:
    return {
        "status": "ok" if "model" in STATE else "degraded",
        "model_loaded": "model" in STATE,
        "champion": STATE.get("champion"),
        "loaded_at": STATE.get("loaded_at"),
    }


@app.get("/model-info", tags=["meta"])
def model_info() -> dict:
    return {
        "champion": STATE.get("champion"),
        "n_features": len(STATE.get("features", [])),
        "test_metrics": STATE.get("metrics", {}),
        "training_data": "StatsBomb Open Data - 658 matches, 16,545 non-penalty shots",
        "attribution": "Data (c) StatsBomb, used under the StatsBomb Open Data user agreement",
    }


@app.post("/predict", response_model=ShotResponse, tags=["predict"])
def predict(shot: ShotRequest) -> ShotResponse:
    """Score one shot."""
    return _score(shot)


@app.post("/predict/batch", response_model=BatchResponse, tags=["predict"])
def predict_batch(request: BatchRequest) -> BatchResponse:
    """Score up to 500 shots at once and return the expected-goals total."""
    predictions = [_score(shot) for shot in request.shots]
    return BatchResponse(
        predictions=predictions,
        expected_goals_total=round(sum(p.xg for p in predictions), 4),
    )
