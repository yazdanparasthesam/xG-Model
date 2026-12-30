"""Train and evaluate the xG model.

    python train.py              # full run (~2-4 min)
    python train.py --quick      # fewer tuning iterations

What it does
------------
1. Loads ``data/shots.csv`` (built by ``download_data.py``).
2. Drops penalties, which are a near-constant ~0.76 conversion and would flatter
   every metric without teaching the model anything about open play.
3. Splits **by match**, so shots from the same game never appear on both sides.
   A random shot-level split leaks match context and inflates the score.
4. Trains four model families and tunes each with randomised search over grouped
   cross-validation.
5. Calibrates the winner on a held-out slice of the training matches.
6. Evaluates on the untouched test matches *and* against StatsBomb's own
   published xG on exactly the same shots.
7. Writes ``models/xg_pipeline.joblib``, ``models/metrics.json`` and figures.
"""

from __future__ import annotations

import argparse
import json
import time
import warnings
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.base import clone
from sklearn.calibration import calibration_curve
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
    precision_recall_curve,
)
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, RandomizedSearchCV
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from features import (
    CATEGORICAL_FEATURES,
    FEATURES,
    NUMERIC_FEATURES,
    TARGET,
    CalibratedXG,
    build_preprocessor,
    split_xy,
)

# scipy >= 1.16 warns that it no longer understands the `iprint` option that older
# scikit-learn versions still pass to lbfgs. Purely cosmetic, but it floods the console.
from scipy.optimize import OptimizeWarning  # noqa: E402

warnings.filterwarnings("ignore", category=OptimizeWarning)

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "shots.csv"
MODEL_DIR = ROOT / "models"
FIG_DIR = ROOT / "figures"
RANDOM_STATE = 42


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #
def expected_calibration_error(y_true: np.ndarray, p: np.ndarray, bins: int = 10) -> float:
    """Mean absolute gap between predicted probability and observed frequency."""
    edges = np.linspace(0.0, 1.0, bins + 1)
    idx = np.clip(np.digitize(p, edges) - 1, 0, bins - 1)
    ece = 0.0
    for b in range(bins):
        mask = idx == b
        if mask.sum() == 0:
            continue
        ece += mask.mean() * abs(y_true[mask].mean() - p[mask].mean())
    return float(ece)


def classification_metrics(y_true: np.ndarray, p: np.ndarray, threshold: float = 0.5) -> dict:
    pred = (p >= threshold).astype(int)
    return {
        "roc_auc": float(roc_auc_score(y_true, p)),
        "pr_auc": float(average_precision_score(y_true, p)),
        "log_loss": float(log_loss(y_true, p)),
        "brier": float(brier_score_loss(y_true, p)),
        "ece": expected_calibration_error(y_true, p),
        "precision_at_0.5": float(precision_score(y_true, pred, zero_division=0)),
        "recall_at_0.5": float(recall_score(y_true, pred, zero_division=0)),
        "f1_at_0.5": float(f1_score(y_true, pred, zero_division=0)),
        "base_rate": float(y_true.mean()),
    }


# --------------------------------------------------------------------------- #
# Model zoo
# --------------------------------------------------------------------------- #
def model_zoo(quick: bool) -> dict[str, tuple[object, dict]]:
    n_iter = 5 if quick else 8

    def wrap(estimator):
        return Pipeline(steps=[("prep", build_preprocessor()), ("model", estimator)])

    return {
        "logistic_regression": (
            wrap(LogisticRegression(max_iter=3000, solver="lbfgs")),
            {"model__C": [0.01, 0.03, 0.1, 0.3, 1.0, 3.0]},
        ),
        "random_forest": (
            wrap(
                RandomForestClassifier(
                    n_estimators=200, random_state=RANDOM_STATE, n_jobs=1
                )
            ),
            {
                "model__max_depth": [6, 8, 10, 14, None],
                "model__min_samples_leaf": [5, 15, 30, 60],
                "model__max_features": ["sqrt", 0.5],
                "model__class_weight": [None, "balanced_subsample"],
            },
        ),
        "xgboost": (
            wrap(
                XGBClassifier(
                    eval_metric="logloss",
                    random_state=RANDOM_STATE,
                    n_jobs=1,
                    tree_method="hist",
                )
            ),
            {
                "model__n_estimators": [200, 400, 600],
                "model__max_depth": [3, 4, 6],
                "model__learning_rate": [0.02, 0.05, 0.1],
                "model__subsample": [0.7, 0.9, 1.0],
                "model__colsample_bytree": [0.6, 0.8, 1.0],
                "model__min_child_weight": [1, 5, 10],
            },
        ),
        "lightgbm": (
            wrap(
                LGBMClassifier(
                    random_state=RANDOM_STATE, n_jobs=1, verbose=-1, subsample_freq=1
                )
            ),
            {
                "model__n_estimators": [200, 400, 600],
                "model__num_leaves": [15, 31, 63],
                "model__learning_rate": [0.02, 0.05, 0.1],
                "model__min_child_samples": [20, 50, 100],
                "model__subsample": [0.7, 0.9, 1.0],
                "model__colsample_bytree": [0.6, 0.8, 1.0],
            },
        ),
    }, n_iter


# --------------------------------------------------------------------------- #
# Plot helpers
# --------------------------------------------------------------------------- #
def plot_calibration(curves: dict[str, tuple[np.ndarray, np.ndarray]], path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="perfect calibration")
    for label, (prob_true, prob_pred) in curves.items():
        ax.plot(prob_pred, prob_true, marker="o", ms=4, label=label)
    ax.set_xlabel("Predicted probability (xG)")
    ax.set_ylabel("Observed goal frequency")
    ax.set_title("Calibration on held-out matches")
    ax.legend(loc="upper left", fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_curves(y_true: np.ndarray, predictions: dict[str, np.ndarray], path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for label, p in predictions.items():
        fpr, tpr, _ = roc_curve(y_true, p)
        axes[0].plot(fpr, tpr, label=f"{label} (AUC {roc_auc_score(y_true, p):.3f})")
        prec, rec, _ = precision_recall_curve(y_true, p)
        axes[1].plot(rec, prec, label=f"{label} (AP {average_precision_score(y_true, p):.3f})")
    axes[0].plot([0, 1], [0, 1], "k--", lw=1)
    axes[0].set(xlabel="False positive rate", ylabel="True positive rate", title="ROC curve")
    axes[1].set(xlabel="Recall", ylabel="Precision", title="Precision-recall curve")
    for ax in axes:
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_importance(model: Pipeline, X: pd.DataFrame, y: pd.Series, path: Path) -> None:
    result = permutation_importance(
        model, X, y, n_repeats=4, random_state=RANDOM_STATE, scoring="neg_log_loss", n_jobs=2
    )
    order = np.argsort(result.importances_mean)[-15:]
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.barh(np.array(FEATURES)[order], result.importances_mean[order], color="#2a6f97")
    ax.set_xlabel("Drop in log loss when the feature is shuffled")
    ax.set_title("Permutation importance (held-out matches)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_xg_surface(model: Pipeline, path: Path) -> None:
    """xG as a function of shot location - the classic football analytics picture."""
    grid_x = np.linspace(60, 120, 120)
    grid_y = np.linspace(0, 80, 120)
    xx, yy = np.meshgrid(grid_x, grid_y)

    from download_data import shot_angle, shot_distance

    rows = []
    for fx, fy in zip(xx.ravel(), yy.ravel()):
        rows.append(
            {
                "distance": shot_distance(fx, fy),
                "angle": shot_angle(fx, fy),
                "x": fx,
                "y": fy,
                "distance_to_goalkeeper": np.nan,
                "gk_distance_from_goal_line": np.nan,
                "gk_offset_from_centre": np.nan,
                "defenders_in_cone": np.nan,
                "nearest_defender_dist": np.nan,
                "mean_defender_cone_dist": np.nan,
                "n_defenders_in_box": np.nan,
                "n_attackers_in_box": np.nan,
                "has_freeze_frame": 0,
                "under_pressure": 0,
                "first_time": 0,
                "one_on_one": 0,
                "aerial_won": 0,
                "open_goal": 0,
                "deflected": 0,
                "prev_is_cross": 0,
                "prev_is_through_ball": 0,
                "prev_is_cutback": 0,
                "body_part": "Right Foot",
                "technique": "Normal",
                "shot_type": "Open Play",
                "play_pattern": "Regular Play",
                "prev_event_type": "Carry",
            }
        )
    frame = pd.DataFrame(rows)
    proba = model.predict_proba(frame[FEATURES])[:, 1].reshape(xx.shape)

    fig, ax = plt.subplots(figsize=(10, 6.5))
    filled = ax.contourf(xx, yy, proba * 100, levels=20, cmap="YlOrRd")
    ax.contour(xx, yy, proba * 100, levels=[2, 5, 10, 20, 40], colors="k", linewidths=0.5)
    fig.colorbar(filled, ax=ax, label="xG (%)")
    ax.set_xlabel("Pitch length (yards, attacking to the right)")
    ax.set_ylabel("Pitch width (yards)")
    ax.set_title("Open-play xG surface, no pressure, right foot")
    ax.set_xlim(60, 122)
    ax.set_ylim(0, 80)
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true", help="fewer tuning iterations")
    args = parser.parse_args()

    MODEL_DIR.mkdir(exist_ok=True)
    FIG_DIR.mkdir(exist_ok=True)

    frame = pd.read_csv(DATA)
    raw_shots = len(frame)

    # Penalties are a different generative process; the API handles them with a
    # fixed conversion rate instead of pretending the model learned them.
    penalties = frame[frame["shot_type"] == "Penalty"]
    frame = frame[frame["shot_type"] != "Penalty"].reset_index(drop=True)
    print(f"shots: {raw_shots:,} | penalties excluded: {len(penalties):,} | modelling: {len(frame):,}")

    X, y = split_xy(frame)

    # ---- split by match ---------------------------------------------------- #
    groups = frame["match_id"].values
    outer = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=RANDOM_STATE)
    train_idx, test_idx = next(outer.split(X, y, groups))
    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
    g_train = groups[train_idx]

    # A slice of the training matches is reserved for calibration, so the test set
    # stays untouched until the very end.
    inner = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=RANDOM_STATE)
    fit_idx, cal_idx = next(inner.split(X_train, y_train, g_train))
    X_fit, y_fit, g_fit = X_train.iloc[fit_idx], y_train.iloc[fit_idx], g_train[fit_idx]
    X_cal, y_cal = X_train.iloc[cal_idx], y_train.iloc[cal_idx]

    print(
        f"train matches: {len(set(g_train))} ({len(X_train):,} shots) | "
        f"test matches: {len(set(groups[test_idx]))} ({len(X_test):,} shots)"
    )
    print(f"  of which calibration: {len(X_cal):,} shots | fitting: {len(X_fit):,} shots\n")

    # ---- tune every model -------------------------------------------------- #
    zoo, n_iter = model_zoo(args.quick)
    cv = GroupKFold(n_splits=5)
    results: dict[str, dict] = {}
    best_models: dict[str, Pipeline] = {}

    for name, (pipeline, grid) in zoo.items():
        started = time.time()
        search = RandomizedSearchCV(
            pipeline,
            param_distributions=grid,
            n_iter=n_iter,
            cv=cv,
            scoring="neg_log_loss",
            random_state=RANDOM_STATE,
            n_jobs=2,
            refit=True,
        )
        search.fit(X_train, y_train, groups=g_train)
        best_models[name] = search.best_estimator_
        results[name] = {
            "cv_log_loss": float(-search.best_score_),
            # keep native types so metrics.json can be reloaded and re-fitted directly
            "best_params": {
                k: v if isinstance(v, (int, float, bool)) or v is None else str(v)
                for k, v in search.best_params_.items()
            },
            "fit_seconds": round(time.time() - started, 1),
        }
        print(f"  {name:<20} cv log loss {results[name]['cv_log_loss']:.4f}  "
              f"({results[name]['fit_seconds']}s)")

    # ---- pick the winner by cross-validated log loss ----------------------- #
    champion = min(results, key=lambda k: results[k]["cv_log_loss"])
    print(f"\nchampion: {champion}")

    # ---- calibration: measure whether it helps, do not assume it does ------ #
    # The calibration slice is split in two. One half fits the isotonic map, the
    # other half decides whether to ship it. Comparing the two on the same model
    # is the only way to tell a real improvement from a change in the base model.
    base_fit = clone(best_models[champion]).fit(X_fit, y_fit)

    half = len(X_cal) // 2
    X_cal_a, y_cal_a = X_cal.iloc[:half], y_cal.iloc[:half]
    X_cal_b, y_cal_b = X_cal.iloc[half:], y_cal.iloc[half:]

    iso_probe = IsotonicRegression(out_of_bounds="clip").fit(
        base_fit.predict_proba(X_cal_a)[:, 1], y_cal_a
    )
    p_probe_raw = base_fit.predict_proba(X_cal_b)[:, 1]
    p_probe_iso = iso_probe.predict(p_probe_raw)
    raw_ll = log_loss(y_cal_b, p_probe_raw)
    iso_ll = log_loss(y_cal_b, p_probe_iso)

    use_isotonic = iso_ll < raw_ll - 1e-4
    print(f"calibration probe: raw log loss {raw_ll:.4f} | isotonic {iso_ll:.4f} "
          f"-> {'isotonic' if use_isotonic else 'not applied'}")

    calibrator = None
    if use_isotonic:
        calibrator = IsotonicRegression(out_of_bounds="clip").fit(
            base_fit.predict_proba(X_cal)[:, 1], y_cal
        )

    # Final model uses every training match.
    final_model = clone(best_models[champion]).fit(X_train, y_train)
    p_test_raw = final_model.predict_proba(X_test)[:, 1]
    p_test_served = (
        calibrator.predict(base_fit.predict_proba(X_test)[:, 1])
        if use_isotonic
        else p_test_raw
    )

    sb_xg = frame.iloc[test_idx]["statsbomb_xg"].values

    metrics = {
        "meta": {
            "shots_modelled": int(len(frame)),
            "shots_total": int(raw_shots),
            "penalties_excluded": int(len(penalties)),
            "train_matches": int(len(set(g_train))),
            "test_matches": int(len(set(groups[test_idx]))),
            "test_shots": int(len(X_test)),
            "features": FEATURES,
            "champion": champion,
            "calibration": "isotonic" if use_isotonic else "none",
        },
        "models": results,
        "test": {
            "uncalibrated": classification_metrics(y_test.values, p_test_raw),
            "model": classification_metrics(y_test.values, p_test_served),
            "statsbomb_xg_benchmark": classification_metrics(y_test.values, sb_xg),
            "baseline_base_rate": classification_metrics(
                y_test.values, np.full(len(y_test), y_train.mean())
            ),
        },
    }

    print("\nheld-out test metrics")
    print(f"{'model':<26}{'AUC':>8}{'AP':>8}{'logloss':>10}{'brier':>9}{'ECE':>8}")
    for label, m in metrics["test"].items():
        print(
            f"{label:<26}{m['roc_auc']:>8.4f}{m['pr_auc']:>8.4f}"
            f"{m['log_loss']:>10.4f}{m['brier']:>9.4f}{m['ece']:>8.4f}"
        )

    # ---- save the deployable artefact -------------------------------------- #
    # The served model is the calibrated one; we pickle the fitted pipeline plus
    # the isotonic map in a single object so serving has no extra moving parts.
    served = CalibratedXG(base_fit, calibrator) if use_isotonic else final_model
    joblib.dump(
        {
            "model": served,
            "features": FEATURES,
            "champion": champion,
            "calibration": metrics["meta"]["calibration"],
        },
        MODEL_DIR / "xg_pipeline.joblib",
    )
    (MODEL_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2))

    # ---- figures ----------------------------------------------------------- #
    plot_calibration(
        {
            "shipped model": calibration_curve(y_test, p_test_served, n_bins=10),
            "uncalibrated": calibration_curve(y_test, p_test_raw, n_bins=10),
            "StatsBomb xG": calibration_curve(y_test, sb_xg, n_bins=10),
        },
        FIG_DIR / "calibration.png",
    )
    plot_curves(
        y_test.values,
        {"shipped model": p_test_served, "StatsBomb xG": sb_xg},
        FIG_DIR / "roc_pr_curves.png",
    )
    plot_importance(final_model, X_test, y_test, FIG_DIR / "permutation_importance.png")
    plot_xg_surface(served, FIG_DIR / "xg_surface.png")

    print(f"\nartefacts written to {MODEL_DIR} and {FIG_DIR}")


if __name__ == "__main__":
    main()
