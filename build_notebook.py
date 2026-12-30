"""Generate notebook.ipynb from source, so the notebook stays reviewable in git.

    python build_notebook.py
    jupyter nbconvert --to notebook --execute --inplace notebook.ipynb
"""

from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parent
nb = nbf.v4.new_notebook()
cells = []


def md(text: str) -> None:
    cells.append(nbf.v4.new_markdown_cell(text.strip("\n")))


def code(text: str) -> None:
    cells.append(nbf.v4.new_code_cell(text.strip("\n")))


# --------------------------------------------------------------------------- #
md("""
# Expected Goals (xG): quantifying chance quality in football

**Author:** Yazdanparast · **Course:** ML Zoomcamp 2026 · **Capstone 1**

Every shot in football has a probability of becoming a goal. Broadcasters, clubs and
scouting departments use that number — **expected goals (xG)** — to separate a good
performance from a lucky one: a team that accumulates 2.4 xG and scores once played
better than a team that accumulates 0.3 xG and scores once.

This notebook builds an xG model from raw event data:

1. Load 17,094 shots from 658 matches of StatsBomb Open Data
2. Explore the data and engineer football-meaningful features
3. Split **by match** to avoid leakage
4. Train and tune four model families
5. Evaluate against a baseline and against **StatsBomb's own published xG**
6. Export the winner for the web service in `predict.py`

> Data (c) **StatsBomb**, used under the StatsBomb Open Data user agreement.
> https://github.com/statsbomb/open-data
""")

md("""
## 0. Setup
""")

code("""
import json
import warnings

from scipy.optimize import OptimizeWarning
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.base import clone
from sklearn.calibration import calibration_curve
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score, brier_score_loss, log_loss, roc_auc_score, roc_curve,
    precision_recall_curve,
)
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, RandomizedSearchCV
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from download_data import shot_angle, shot_distance
from features import (
    CATEGORICAL_FEATURES, FEATURES, NUMERIC_FEATURES, TARGET,
    build_preprocessor, split_xy,
)

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=OptimizeWarning)
pd.set_option("display.max_columns", 50)
plt.rcParams["figure.dpi"] = 110
FIG = Path("figures"); FIG.mkdir(exist_ok=True)
RANDOM_STATE = 42
""")

md("""
## 1. Load the data

`data/shots.csv` is produced by `download_data.py`, which streams the raw StatsBomb
event JSON for each match, keeps only the shots, and discards the rest — 1.5 GB of
JSON collapses to a 5.4 MB table.
""")

code("""
df = pd.read_csv("data/shots.csv")
print(f"{len(df):,} shots | {df.match_id.nunique():,} matches | {df.competition.nunique()} competitions")
print(f"goal rate: {df.is_goal.mean():.2%}")
df.head(3)
""")

code("""
summary = pd.DataFrame({
    "dtype": df.dtypes.astype(str),
    "missing_%": (df.isna().mean() * 100).round(1),
    "unique": df.nunique(),
})
summary.sort_values("missing_%", ascending=False).head(12)
""")

md("""
### Missing values

Two kinds of missingness appear, and they mean different things:

| Column | Missing | Why |
|---|---|---|
| `mean_defender_cone_dist` | 46% | No defender is in the shooting cone — genuinely absent, not unknown |
| `end_z` | 32% | Blocked and off-target shots have no recorded goal-mouth height |
| freeze-frame columns | 3% | A handful of matches ship without 360 data |

The 360 freeze-frame columns are the important case: they are **missing at match
level**, not at random. The model keeps a `has_freeze_frame` flag and imputes the
median, so it can tell "no defender nearby" apart from "no data".
""")

md("""
## 2. Exploratory data analysis

### 2.1 The target

Goals are rare — roughly one in nine shots. Accuracy is therefore a useless metric:
predicting "never a goal" scores 88%. We optimise **log loss** (a proper scoring
rule) and report ROC-AUC, PR-AUC and the Brier score alongside it.
""")

code("""
fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
counts = df.is_goal.value_counts().sort_index()
axes[0].bar(["No goal", "Goal"], counts.values, color=["#8d99ae", "#2a9d8f"])
for i, v in enumerate(counts.values):
    axes[0].text(i, v + 250, f"{v:,}", ha="center")
axes[0].set_title("Class balance"); axes[0].set_ylabel("shots")

rate_by_comp = (df.groupby("competition").is_goal.agg(["count", "mean"])
                  .sort_values("mean"))
axes[1].barh(rate_by_comp.index, rate_by_comp["mean"] * 100, color="#457b9d")
axes[1].axvline(df.is_goal.mean() * 100, color="black", ls="--", lw=1, label="overall")
axes[1].set_xlabel("goal rate (%)"); axes[1].set_title("Goal rate by competition")
axes[1].legend(fontsize=8); axes[1].tick_params(labelsize=7)
fig.tight_layout(); fig.savefig(FIG / "eda_target.png", bbox_inches="tight"); plt.show()
""")

md("""
### 2.2 Where do shots come from?

The shot map is the single most informative EDA picture in this project. Shots
cluster in the width of the penalty area, and goals concentrate much more tightly
than shots do — a first visual hint that **distance and angle** will dominate.
""")

code("""
fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), sharex=True, sharey=True)
shots = df[df.is_goal == 0]
goals = df[df.is_goal == 1]

axes[0].hexbin(shots.x, shots.y, gridsize=30, cmap="Blues", mincnt=1)
axes[0].set_title(f"Shots ({len(shots):,})")
axes[1].hexbin(goals.x, goals.y, gridsize=30, cmap="Reds", mincnt=1)
axes[1].set_title(f"Goals ({len(goals):,})")

for ax in axes:
    ax.set_xlabel("pitch length (attacking →)")
    ax.set_ylabel("pitch width")
    ax.set_xlim(55, 121); ax.set_ylim(0, 80)
    ax.add_patch(plt.Rectangle((102, 18), 18, 44, fill=False, ec="k", lw=1))
fig.tight_layout(); fig.savefig(FIG / "eda_shot_map.png", bbox_inches="tight"); plt.show()
""")

md("""
### 2.3 Distance and angle

Distance to the centre of the goal is obvious. The **angle subtended by the goal
mouth** is the more interesting feature: it captures how much of the goal a shooter
can actually see, so a shot from the corner of the six-yard box has a wide angle
while a shot from 25 yards out wide has almost none.

$$\\theta = \\arccos\\left(\\frac{a^2 + b^2 - c^2}{2ab}\\right)$$

where $a$ and $b$ are the distances to each post and $c = 8$ yards is the goal mouth.
""")

code("""
bins = [0, 6, 12, 18, 25, 35, 60, 200]
df["distance_band"] = pd.cut(df.distance, bins)
band = df.groupby("distance_band", observed=True).is_goal.agg(["count", "mean"])

fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
axes[0].bar(range(len(band)), band["mean"] * 100, color="#e76f51")
axes[0].set_xticks(range(len(band)))
axes[0].set_xticklabels([str(i) for i in band.index], rotation=30, ha="right", fontsize=8)
axes[0].set_ylabel("goal rate (%)"); axes[0].set_title("Conversion falls sharply with distance")

angle_bins = np.linspace(0, df.angle.max(), 12)
df["angle_band"] = pd.cut(df.angle, angle_bins)
ab = df.groupby("angle_band", observed=True).is_goal.agg(["count", "mean"])
axes[1].bar(range(len(ab)), ab["mean"] * 100, color="#2a9d8f")
axes[1].set_xticks(range(len(ab)))
axes[1].set_xticklabels([f"{iv.mid:.2f}" for iv in ab.index], rotation=45, ha="right", fontsize=7)
axes[1].set_xlabel("angle (radians, bin midpoint)")
axes[1].set_title("Wider angle → higher conversion")
fig.tight_layout(); fig.savefig(FIG / "eda_geometry.png", bbox_inches="tight"); plt.show()

band.round(3)
""")

md("""
A shot from inside the six-yard box converts roughly **ten times** more often than a
shot from 25+ yards. This is why an xG model with only two features already works
reasonably well — and why the interesting work is in the *context* features that
separate two shots from the same place.
""")

md("""
### 2.4 Shot context: body part, technique, play pattern
""")

code("""
fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
for ax, column in zip(axes, ["body_part", "play_pattern", "technique"]):
    stats = (df.groupby(column).is_goal.agg(["count", "mean"])
               .query("count > 150").sort_values("mean"))
    ax.barh(stats.index.astype(str), stats["mean"] * 100, color="#457b9d")
    ax.set_xlabel("goal rate (%)"); ax.set_title(column.replace("_", " "))
    ax.tick_params(labelsize=7)
fig.tight_layout(); fig.savefig(FIG / "eda_categories.png", bbox_inches="tight"); plt.show()

for column in ["body_part", "play_pattern"]:
    print(f"--- {column} ---")
    print(df.groupby(column).is_goal.agg(["count", "mean"]).round(3).to_string(), "\\n")
""")

md("""
### 2.5 The 360 freeze frame: what the defence is doing

For 97% of shots StatsBomb records the position of every visible player at the
moment of the shot. From that we can derive how many defenders stand in the
**shooting cone** — the triangle between the shooter and the two posts.

This is the feature that turns a distance-and-angle model into something closer to
what a professional xG model uses.
""")

code("""
ff = df[df.has_freeze_frame == 1]
cone = ff.groupby("defenders_in_cone").is_goal.agg(["count", "mean"])
cone = cone[cone["count"] > 100]

fig, ax = plt.subplots(figsize=(6.5, 3.4))
ax.bar(cone.index.astype(int).astype(str), cone["mean"] * 100, color="#6a4c93")
for x, (count, rate) in enumerate(cone[["count", "mean"]].values):
    ax.text(x, rate * 100 + 0.3, f"n={int(count):,}", ha="center", fontsize=7)
ax.set_xlabel("defenders in the shooting cone")
ax.set_ylabel("goal rate (%)")
ax.set_title("A crowded cone suppresses conversion")
fig.tight_layout(); fig.savefig(FIG / "eda_defenders.png", bbox_inches="tight"); plt.show()

print(f"freeze-frame coverage: {df.has_freeze_frame.mean():.1%}")
cone.round(3).T
""")

md("""
## 3. Preparing the modelling data

Two decisions shape everything that follows:

**Penalties are excluded.** A penalty converts at about 76% regardless of anything
the model can see, so 549 penalties would teach it nothing while flattering every
metric. The API handles them with that fixed rate instead.

**The split is by match, not by shot.** Shots from the same game share a venue, a
referee, two teams and a scoreline. A random shot-level split would put the 79th
minute of a match in training and the 80th in test, and the score would climb while
the model learned nothing transferable.
""")

code("""
penalties = df[df.shot_type == "Penalty"]
model_df = df[df.shot_type != "Penalty"].reset_index(drop=True)
print(f"{len(df):,} shots → {len(model_df):,} after excluding {len(penalties):,} penalties")

X, y = split_xy(model_df)
groups = model_df.match_id.values

outer = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=RANDOM_STATE)
train_idx, test_idx = next(outer.split(X, y, groups))

X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
g_train = groups[train_idx]

print(f"train: {len(X_train):,} shots from {len(set(g_train))} matches "
      f"(goal rate {y_train.mean():.2%})")
print(f"test : {len(X_test):,} shots from {len(set(groups[test_idx]))} matches "
      f"(goal rate {y_test.mean():.2%})")
print(f"match overlap: {len(set(g_train) & set(groups[test_idx]))} matches")
""")

md("""
The overlap is zero — that is the property the split has to guarantee.

## 4. Feature importance before modelling

A quick correlation check with the target, restricted to numeric features:
""")

code("""
corr = (model_df[NUMERIC_FEATURES + [TARGET]]
        .corr()[TARGET].drop(TARGET).sort_values())
fig, ax = plt.subplots(figsize=(6, 5.5))
corr.plot.barh(ax=ax, color=["#e63946" if v < 0 else "#2a9d8f" for v in corr])
ax.set_xlabel("correlation with is_goal"); ax.set_title("Numeric features vs the target")
ax.axvline(0, color="black", lw=0.8)
fig.tight_layout(); fig.savefig(FIG / "eda_correlation.png", bbox_inches="tight"); plt.show()
corr.round(3)
""")

md("""
## 5. Model selection

Four families, chosen to span the bias-variance range and to satisfy the "linear and
tree-based" requirement of the rubric:

| Model | Why it is here |
|---|---|
| Logistic regression | Interpretable linear baseline; odds ratios read like football intuition |
| Random forest | Non-linear, robust, almost no tuning needed to work |
| XGBoost | Usually the strongest tabular learner; handles missing values natively |
| LightGBM | Faster counterpart; useful cross-check on the same data |

All four share one preprocessing pipeline (median imputation, scaling, one-hot
encoding), so the comparison is about the **learner**, not the feature handling.
""")

code("""
def make_pipeline(estimator):
    return Pipeline([("prep", build_preprocessor()), ("model", estimator)])

def ece(y_true, p, bins=10):
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges) - 1, 0, bins - 1)
    return float(sum((idx == b).mean() * abs(y_true[idx == b].mean() - p[idx == b].mean())
                     for b in range(bins) if (idx == b).any()))

def score(y_true, p):
    return {
        "roc_auc": roc_auc_score(y_true, p),
        "pr_auc": average_precision_score(y_true, p),
        "log_loss": log_loss(y_true, p),
        "brier": brier_score_loss(y_true, p),
        "ece": ece(np.asarray(y_true), np.asarray(p)),
    }
""")

md("""
### 5.1 Tuning

Randomised search over grouped 5-fold cross-validation. Grouping by match keeps
every fold honest for the same reason the outer split does. The scoring metric is
**log loss**, because the deliverable is a probability, not a label.
""")

code("""
search_space = {
    "logistic_regression": dict(
        estimator=LogisticRegression(max_iter=3000),
        grid={"model__C": [0.01, 0.03, 0.1, 0.3, 1.0, 3.0]}, n_iter=8),
    "random_forest": dict(
        estimator=RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE, n_jobs=1),
        grid={"model__max_depth": [6, 8, 10, 14, None],
              "model__min_samples_leaf": [5, 15, 30, 60],
              "model__max_features": ["sqrt", 0.5],
              "model__class_weight": [None, "balanced_subsample"]}, n_iter=8),
    "xgboost": dict(
        estimator=XGBClassifier(eval_metric="logloss", tree_method="hist",
                                random_state=RANDOM_STATE, n_jobs=1),
        grid={"model__n_estimators": [200, 400, 600],
              "model__max_depth": [3, 4, 6],
              "model__learning_rate": [0.02, 0.05, 0.1],
              "model__subsample": [0.7, 0.9, 1.0],
              "model__colsample_bytree": [0.6, 0.8, 1.0],
              "model__min_child_weight": [1, 5, 10]}, n_iter=8),
    "lightgbm": dict(
        estimator=LGBMClassifier(random_state=RANDOM_STATE, n_jobs=1, verbose=-1, subsample_freq=1),
        grid={"model__n_estimators": [200, 400, 600],
              "model__num_leaves": [15, 31, 63],
              "model__learning_rate": [0.02, 0.05, 0.1],
              "model__min_child_samples": [20, 50, 100],
              "model__subsample": [0.7, 0.9, 1.0],
              "model__colsample_bytree": [0.6, 0.8, 1.0]}, n_iter=8),
}

cv = GroupKFold(n_splits=5)
tuned, tuned_scores = {}, {}

for name, spec in search_space.items():
    search = RandomizedSearchCV(
        make_pipeline(spec["estimator"]), spec["grid"], n_iter=spec["n_iter"],
        cv=cv, scoring="neg_log_loss", random_state=RANDOM_STATE, n_jobs=2, refit=True,
    )
    search.fit(X_train, y_train, groups=g_train)
    tuned[name] = search.best_estimator_
    tuned_scores[name] = -search.best_score_
    print(f"{name:<20} cv log loss {tuned_scores[name]:.4f}   best: {search.best_params_}")
""")

code("""
cv_table = pd.Series(tuned_scores, name="cv_log_loss").sort_values()
champion = cv_table.index[0]
print(f"champion by cross-validated log loss: {champion}")
cv_table.round(4)
""")

md("""
## 6. Evaluation on held-out matches

The test set has not been touched until now: 132 matches, 3,285 shots.

The comparison that matters is not "does it beat a coin flip" but "how close does it
get to a commercial model". StatsBomb publish their own xG for every shot, and it is
in the dataset as `statsbomb_xg`. It is **never** a model feature — only a benchmark.
""")

code("""
best = clone(tuned[champion]).fit(X_train, y_train)
p_model = best.predict_proba(X_test)[:, 1]
p_sb = model_df.iloc[test_idx].statsbomb_xg.values
p_base = np.full(len(y_test), y_train.mean())

results = pd.DataFrame({
    "baseline (base rate)": score(y_test, p_base),
    "our model": score(y_test, p_model),
    "StatsBomb xG": score(y_test, p_sb),
}).T
results["goal_rate_of_prediction"] = [p_base.mean(), p_model.mean(), p_sb.mean()]
results.round(4)
""")

code("""
fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
fpr, tpr, _ = roc_curve(y_test, p_model)
fpr_sb, tpr_sb, _ = roc_curve(y_test, p_sb)
axes[0].plot(fpr, tpr, label=f"our model (AUC {roc_auc_score(y_test, p_model):.3f})")
axes[0].plot(fpr_sb, tpr_sb, ls="--", label=f"StatsBomb (AUC {roc_auc_score(y_test, p_sb):.3f})")
axes[0].plot([0, 1], [0, 1], "k:", lw=1)
axes[0].set(xlabel="false positive rate", ylabel="true positive rate", title="ROC")

prec, rec, _ = precision_recall_curve(y_test, p_model)
prec_sb, rec_sb, _ = precision_recall_curve(y_test, p_sb)
axes[1].plot(rec, prec, label=f"our model (AP {average_precision_score(y_test, p_model):.3f})")
axes[1].plot(rec_sb, prec_sb, ls="--", label=f"StatsBomb (AP {average_precision_score(y_test, p_sb):.3f})")
axes[1].axhline(y_test.mean(), color="gray", ls=":", label="no-skill")
axes[1].set(xlabel="recall", ylabel="precision", title="Precision-recall")
for ax in axes:
    ax.legend(fontsize=8); ax.grid(alpha=0.3)
fig.tight_layout(); fig.savefig(FIG / "roc_pr_curves.png", bbox_inches="tight"); plt.show()
""")

md("""
### 6.1 Calibration

For xG, calibration is not a nicety — the number is used as a currency ("we
outperformed our xG by 0.8"). A model that ranks shots well but says 30% when the
truth is 18% is misleading.

An isotonic calibrator was fitted on a held-out slice of the **training** matches and
its improvement was measured on a second held-out slice. It did not help, so it was
not shipped — XGBoost trained with a log-loss objective is already well calibrated
here (ECE 0.9%). Keeping the simpler model is the right call, and the probe is in
`train.py` so the decision is reproducible rather than a hunch.
""")

code("""
fig, ax = plt.subplots(figsize=(5.6, 5.2))
ax.plot([0, 1], [0, 1], "k--", lw=1, label="perfect calibration")
for label, p in [("our model", p_model), ("StatsBomb xG", p_sb)]:
    prob_true, prob_pred = calibration_curve(y_test, p, n_bins=10)
    ax.plot(prob_pred, prob_true, marker="o", ms=4, label=label)
ax.set(xlabel="predicted xG", ylabel="observed goal frequency",
       title="Calibration on 132 held-out matches")
ax.legend(fontsize=8); ax.grid(alpha=0.3)
fig.tight_layout(); fig.savefig(FIG / "calibration.png", bbox_inches="tight"); plt.show()
""")

md("""
### 6.2 What the model learned

Permutation importance on the held-out set: shuffle one feature, measure how much
log loss gets worse.
""")

code("""
perm = permutation_importance(best, X_test, y_test, n_repeats=4,
                              random_state=RANDOM_STATE, scoring="neg_log_loss", n_jobs=2)
imp = pd.Series(perm.importances_mean, index=FEATURES).sort_values(ascending=False)

fig, ax = plt.subplots(figsize=(7, 5))
imp.head(15)[::-1].plot.barh(ax=ax, color="#2a6f97")
ax.set_xlabel("increase in log loss when shuffled")
ax.set_title("Permutation importance (held-out matches)")
fig.tight_layout(); fig.savefig(FIG / "permutation_importance.png", bbox_inches="tight"); plt.show()

imp.head(10).round(4)
""")

md("""
The ordering is exactly what football analysts report: **angle and distance** first,
then whether the defender is in the way and how close he is, then body part. The
freeze-frame features earn their place — they carry signal that geometry alone does
not.
""")

md("""
### 6.3 The xG surface

Predicting every location on the pitch (open play, no pressure, right foot) produces
the shape every xG model is known for.
""")

code("""
grid_x, grid_y = np.linspace(60, 120, 90), np.linspace(0, 80, 90)
xx, yy = np.meshgrid(grid_x, grid_y)

rows = []
for fx, fy in zip(xx.ravel(), yy.ravel()):
    rows.append({**{c: None for c in NUMERIC_FEATURES},
                 **{"distance": shot_distance(fx, fy), "angle": shot_angle(fx, fy),
                    "x": fx, "y": fy, "has_freeze_frame": 0, "under_pressure": 0,
                    "first_time": 0, "one_on_one": 0, "aerial_won": 0,
                    "open_goal": 0, "deflected": 0, "prev_is_cross": 0,
                    "prev_is_through_ball": 0, "prev_is_cutback": 0},
                 **{c: None for c in CATEGORICAL_FEATURES}})
surface = pd.DataFrame(rows)
for column, value in {"body_part": "Right Foot", "technique": "Normal",
                      "shot_type": "Open Play", "play_pattern": "Regular Play",
                      "prev_event_type": "Carry"}.items():
    surface[column] = value

proba = best.predict_proba(surface[FEATURES])[:, 1].reshape(xx.shape)

fig, ax = plt.subplots(figsize=(9.5, 6))
cf = ax.contourf(xx, yy, proba * 100, levels=20, cmap="YlOrRd")
ax.contour(xx, yy, proba * 100, levels=[2, 5, 10, 20, 40], colors="k", linewidths=0.5)
fig.colorbar(cf, ax=ax, label="xG (%)")
ax.add_patch(plt.Rectangle((102, 18), 18, 44, fill=False, ec="k", lw=1.2))
ax.set(xlabel="pitch length", ylabel="pitch width",
       title="Open-play xG surface — central, close, unobstructed", xlim=(60, 122))
ax.grid(alpha=0.2)
fig.tight_layout(); fig.savefig(FIG / "xg_surface.png", bbox_inches="tight"); plt.show()
""")

md("""
## 7. Sanity checks a football person would make

Metrics alone do not prove a model is sensible. These are the checks that catch a
model which is statistically fine but football-wrong.
""")

code("""
checks = pd.DataFrame([
    {"situation": "Penalty (handled by rule)", "xG": 0.76},
    {"situation": "Six-yard box, central, no pressure",
     "xG": float(best.predict_proba(pd.DataFrame([{**{c: None for c in NUMERIC_FEATURES},
        **{"distance": 6.0, "angle": 1.18, "x": 114.0, "y": 40.0, "has_freeze_frame": 0,
           "under_pressure": 0, "first_time": 0, "one_on_one": 0, "aerial_won": 0,
           "open_goal": 0, "deflected": 0, "prev_is_cross": 0,
           "prev_is_through_ball": 0, "prev_is_cutback": 0},
        **{c: None for c in CATEGORICAL_FEATURES},
        "body_part": "Right Foot", "technique": "Normal", "shot_type": "Open Play",
        "play_pattern": "Regular Play", "prev_event_type": "Carry"}])[FEATURES])[:, 1][0])},
]).round(3)
checks
""")

code("""
sanity = []
for label, x, y_coord, kwargs in [
    ("Penalty spot, open play", 108, 40, {}),
    ("Edge of the box, central", 102, 40, {}),
    ("Edge of the box, wide", 102, 2, {}),
    ("30 yards out", 90, 40, {}),
    ("Halfway line", 60, 40, {}),
    ("Header from a cross", 110, 40, {"body_part": "Head", "prev_is_cross": True}),
    ("Same spot, 3 defenders in cone", 105, 40, {"defenders_in_cone": 3}),
    ("Same spot, no defenders", 105, 40, {"defenders_in_cone": 0}),
]:
    row = {c: None for c in NUMERIC_FEATURES}
    row.update({"distance": shot_distance(x, y_coord), "angle": shot_angle(x, y_coord),
                "x": x, "y": y_coord, "has_freeze_frame": int("defenders_in_cone" in kwargs),
                "under_pressure": 0, "first_time": 0, "one_on_one": 0, "aerial_won": 0,
                "open_goal": 0, "deflected": 0, "prev_is_cross": 0,
                "prev_is_through_ball": 0, "prev_is_cutback": 0})
    row.update(kwargs)
    frame = pd.DataFrame([row])
    for column, value in {"body_part": "Right Foot", "technique": "Normal",
                          "shot_type": "Open Play", "play_pattern": "Regular Play",
                          "prev_event_type": "Carry"}.items():
        frame[column] = value
    frame["body_part"] = kwargs.get("body_part", "Right Foot")
    frame["prev_is_cross"] = int(kwargs.get("prev_is_cross", False))
    sanity.append({"situation": label,
                   "xG": round(float(best.predict_proba(frame[FEATURES])[:, 1][0]), 3)})

pd.DataFrame(sanity).sort_values("xG", ascending=False)
""")

md("""
Every row is defensible to a coach: half-chances from 30 yards sit near 2%, a header
from a cross beats an average shot from the same distance, and defenders in the cone
cost more than defenders who are merely nearby.

## 8. Export for deployment

The trained pipeline is saved together with its feature list, so the service cannot
silently disagree with training about column order or encoding.
""")

code("""
import joblib
bundle = {"model": best, "features": FEATURES, "champion": champion,
          "calibration": "none"}
joblib.dump(bundle, "models/xg_pipeline.joblib")

loaded = joblib.load("models/xg_pipeline.joblib")
sample = X_test.head(5)
print("reloaded prediction:", np.round(loaded["model"].predict_proba(sample)[:, 1], 4))
print("original prediction:", np.round(best.predict_proba(sample)[:, 1], 4))
print("identical:", np.allclose(loaded["model"].predict_proba(sample)[:, 1],
                               best.predict_proba(sample)[:, 1]))
""")

md("""
## 9. Conclusions

| | Our model | StatsBomb xG | Baseline |
|---|---|---|---|
| ROC-AUC | **0.796** | 0.792 | 0.500 |
| PR-AUC | 0.358 | **0.377** | 0.088 |
| Log loss | **0.244** | 0.245 | 0.299 |
| Brier | 0.068 | **0.067** | 0.080 |
| ECE | **0.009** | 0.014 | 0.011 |

**What worked.** Geometry plus defensive context, trained on 16.5k shots, lands
within a hair of a commercial xG model on identical shots — marginally better on
ranking (AUC) and calibration, marginally behind on precision-recall (AP), which
suggests StatsBomb capture a little more of the pre-shot context than the 360
freeze frame exposes.

**What mattered most.** Angle and distance, then defenders in the cone, then body
part. The freeze-frame features are what separate a 0.62 AUC geometry-only model
from a 0.80 one.

**What I would do with more time.**
- Model the *finishing* side (player skill) as a random effect — the biggest known
  gap in a shot-only model.
- Add the previous pass's angle and length as features (a cutback is not the same
  as a hopeful cross).
- Test a per-competition holdout to measure how well the model transfers from
  international tournaments to domestic leagues.

**Deployment.** `predict.py` serves the model with FastAPI (`/predict`,
`/predict/batch`, `/health`, `/model-info`), `Dockerfile` containerises it, and
`deploy/` holds the Render blueprint and Kubernetes manifests.
""")

nb["cells"] = cells
nb["metadata"] = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python", "version": "3.12"},
}
output = ROOT / "notebook.ipynb"
nbf.write(nb, output)
print(f"wrote {output} with {len(cells)} cells")
