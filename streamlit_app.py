"""Interactive xG demo.

Two ways to run it, chosen automatically:

* **Standalone** (Streamlit Community Cloud, or locally): loads
  ``models/xg_pipeline.joblib`` in-process. Nothing else needs to be running.
* **Client mode**: set ``API_URL`` and the page calls the FastAPI service instead —
  useful when you want the demo and the API to be provably the same model.

    streamlit run streamlit_app.py
    API_URL=https://my-api.onrender.com streamlit run streamlit_app.py
"""

from __future__ import annotations

import os
from pathlib import Path

import matplotlib.patches as patches
import matplotlib.pyplot as plt
import joblib
import requests
import streamlit as st

from scoring import score_shot

MODEL_PATH = Path(__file__).resolve().parent / "models" / "xg_pipeline.joblib"
API_URL = os.environ.get("API_URL", "").rstrip("/")

st.set_page_config(page_title="xG Explorer", page_icon="⚽", layout="wide")


@st.cache_resource(show_spinner="Loading the xG model…")
def load_model():
    bundle = joblib.load(MODEL_PATH)
    return bundle["model"], bundle.get("champion", "xgboost")


def predict(payload: dict) -> dict:
    """Local inference, or delegate to the API when API_URL is configured."""
    if API_URL:
        response = requests.post(f"{API_URL}/predict", json=payload, timeout=15)
        response.raise_for_status()
        return response.json()
    model, name = load_model()
    return score_shot(model, payload, name)


def draw_pitch(shot_x: float, shot_y: float, xg: float) -> plt.Figure:
    """Half pitch in StatsBomb coordinates (attacking towards x=120)."""
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.set_facecolor("#3a7d44")

    ax.plot([60, 120, 120, 60, 60], [0, 0, 80, 80, 0], color="white", lw=2)
    ax.plot([60, 60], [30, 50], color="white", lw=2)
    ax.add_patch(patches.Arc((60, 40), 18.3, 18.3, theta1=270, theta2=90, color="white", lw=2))
    ax.add_patch(patches.Rectangle((102, 18), 18, 44, fill=False, edgecolor="white", lw=2))
    ax.add_patch(patches.Rectangle((114, 30), 6, 20, fill=False, edgecolor="white", lw=2))
    ax.add_patch(patches.Circle((108, 40), 0.5, color="white"))
    ax.add_patch(patches.Arc((108, 40), 18.3, 18.3, theta1=233, theta2=307, color="white", lw=2))
    ax.add_patch(patches.Rectangle((120, 36), 1.5, 8, fill=False, edgecolor="white", lw=2))
    ax.plot([120, 120], [36, 44], color="#ffd166", lw=4)

    ax.plot([shot_x, 120], [shot_y, 36], color="white", ls=":", lw=1, alpha=0.7)
    ax.plot([shot_x, 120], [shot_y, 44], color="white", ls=":", lw=1, alpha=0.7)

    colour = "#d62828" if xg >= 0.3 else "#f77f00" if xg >= 0.1 else "#fcbf49"
    ax.scatter([shot_x], [shot_y], s=260, color=colour, edgecolor="black", zorder=5)
    ax.annotate(
        f"{xg * 100:.1f}%", (shot_x, shot_y), textcoords="offset points",
        xytext=(12, 10), color="white", fontsize=14, fontweight="bold",
    )

    ax.set_xlim(58, 124)
    ax.set_ylim(-2, 82)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    return fig


st.title("⚽ xG Explorer")
st.caption(
    "Expected goals from shot location and context. Model trained on 658 matches of "
    "StatsBomb Open Data. Data (c) StatsBomb, used under the StatsBomb Open Data "
    "user agreement."
)

if not API_URL and not MODEL_PATH.exists():
    st.error(
        f"No model at `{MODEL_PATH}` and no `API_URL` configured. "
        "Run `python train.py` first, or set `API_URL` to a running service."
    )
    st.stop()

left, right = st.columns([1, 1.1])

with left:
    st.subheader("The shot")
    x = st.slider("Distance along the pitch (x)", 60.0, 119.0, 108.0, 0.5)
    y = st.slider("Across the pitch (y)", 0.0, 80.0, 40.0, 0.5)

    body_part = st.selectbox("Body part", ["Right Foot", "Left Foot", "Head", "Other"])
    shot_type = st.selectbox("Shot type", ["Open Play", "Free Kick", "Corner", "Penalty"])
    technique = st.selectbox(
        "Technique", ["Normal", "Volley", "Half Volley", "Lob", "Backheel", "Overhead Kick"]
    )
    play_pattern = st.selectbox(
        "Play pattern",
        ["Regular Play", "From Corner", "From Free Kick", "From Throw In",
         "From Counter", "From Goal Kick", "From Keeper", "From Kick Off", "Other"],
    )
    prev_is_cross = st.checkbox("Preceded by a cross")

    st.markdown("**Context**")
    col_a, col_b = st.columns(2)
    with col_a:
        under_pressure = st.checkbox("Under pressure")
        first_time = st.checkbox("First time")
        one_on_one = st.checkbox("One on one")
    with col_b:
        open_goal = st.checkbox("Open goal")
        deflected = st.checkbox("Deflected")

    with st.expander("Defensive context (360 data)"):
        use_defenders = st.checkbox("Describe the defenders", value=False)
        defenders_in_cone = None
        nearest_defender = None
        if use_defenders:
            defenders_in_cone = st.slider("Defenders between shot and goal", 0, 10, 1)
            nearest_defender = st.slider("Nearest defender (yards)", 0.0, 30.0, 3.0, 0.5)

payload = {
    "x": x, "y": y,
    "body_part": body_part, "shot_type": shot_type,
    "technique": technique, "play_pattern": play_pattern,
    "prev_is_cross": prev_is_cross,
    "under_pressure": under_pressure, "first_time": first_time,
    "one_on_one": one_on_one, "open_goal": open_goal, "deflected": deflected,
}
if defenders_in_cone is not None:
    payload["defenders_in_cone"] = defenders_in_cone
    payload["nearest_defender_dist"] = nearest_defender

with right:
    try:
        result = predict(payload)
    except Exception as exc:  # noqa: BLE001
        st.error(f"Prediction failed: {exc}")
        st.stop()

    xg = result["xg"]
    st.subheader("Prediction")
    metric_cols = st.columns(3)
    metric_cols[0].metric("xG", f"{result['xg_percent']}%")
    metric_cols[1].metric("Distance", f"{result['distance']} yd")
    metric_cols[2].metric("Angle", f"{result['angle_degrees']}°")

    st.progress(min(1.0, xg * 2.5), text=f"{result['chance_quality'].title()} quality chance")

    if result["penalty_assumed"]:
        st.info("Penalties are scored with a fixed 76% conversion rate; see the README.")

    st.pyplot(draw_pitch(x, y, xg), clear_figure=True)

    with st.expander("Reference points"):
        st.markdown(
            """
| Situation | Typical xG |
|---|---|
| Penalty | 0.76 |
| Six-yard box tap-in | 0.38 |
| Penalty spot, open play | 0.16 |
| Edge of the box, central | 0.10 |
| 30+ yards | under 0.03 |
            """
        )

st.divider()
st.caption(
    f"Model: **{result['model']}** · "
    + (f"source: {API_URL}" if API_URL else "running standalone (model loaded in-process)")
)
st.caption("Data (c) StatsBomb, used under the StatsBomb Open Data user agreement.")
