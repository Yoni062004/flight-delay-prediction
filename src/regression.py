"""Predict HOW LATE a flight will arrive, in minutes (regression).

The classifier in train.py answers "will this flight arrive 15+ minutes late?".
This script answers three questions about the number of minutes instead, each with
scikit-learn, and each against the simplest possible guess:

    1. Typical delay     "what is the most likely arrival time?"
                         gradient boosting with absolute error (it predicts the median)
                         vs. always predicting the training median (-7 minutes)
                         scored by MAE: the average miss, in minutes
    2. Average delay     "how many delay minutes should we expect on average?"
                         Ridge (linear) and gradient boosting with squared error
                         vs. always predicting the training mean
                         scored by R^2: the share of the ups and downs explained
    3. Delay buffer      "how much slack covers 9 flights in 10?"
                         gradient boosting with quantile loss (90th percentile)
                         vs. the same flat buffer for every flight
                         scored by pinball loss (lower is better) and coverage
                         (the share of flights that arrived within the buffer; aim: 90%)

The buffer is the most useful for airline planning: it says which flights need more
slack for a connection or a crew change, and how much.

Same rules as train.py:
    - only features known before departure (the same 17 as the all-features classifier)
    - split by date: train Sep 2025 - May 2026, validate June 2026, test Jul - Aug 2026
    - settings were chosen on June with 20% of the training flights; test was not looked at
    - arrival_delay_minutes is the TARGET here, never a feature

Delay minutes have a long tail (a few flights are 70+ hours late). For training, they
are capped at 3 hours, so a handful of extreme flights cannot pull the model around.
The cap does not change the median or the 90th percentile, which stay below 3 hours.
MAE and pinball loss are scored on the real, uncapped minutes; R^2 on capped minutes,
because one 4,000-minute flight would otherwise decide the score on its own.

Run (from the project folder):
    .venv\\Scripts\\python src\\regression.py              full run (about 15 minutes), saves everything
    .venv\\Scripts\\python src\\regression.py --sample 0.2 quick try on 20% of the training flights
"""

from __future__ import annotations

import argparse
import sys
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.metrics import make_scorer, mean_absolute_error, mean_pinball_loss, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, TargetEncoder

from features import CATEGORICAL_FEATURES, ID_COLUMNS, load_features
from load import PROCESSED_DIR, load_flights
from train import ALL_FEATURES, MODELS_DIR, REPORTS_DIR, split_labels

MINUTES = "arrival_delay_minutes"
CAP_MINUTES = 180
BUFFER_QUANTILE = 0.9

REGRESSION_METRICS_CSV = REPORTS_DIR / "regression_metrics.csv"
REGRESSION_IMPORTANCE_CSV = REPORTS_DIR / "regression_importance.csv"
REGRESSION_PREDICTIONS_PARQUET = PROCESSED_DIR / "regression_predictions.parquet"

CATEGORIES = [c for c in CATEGORICAL_FEATURES if c in ALL_FEATURES]
NUMBERS = [c for c in ALL_FEATURES if c not in CATEGORIES]

# Gradient boosting settings, the same for all three questions. Cautious, like the
# classifier: small trees and large leaves. Early stopping uses a random 10% of the
# TRAINING flights, so June and the test months play no part in when it stops.
BOOSTING_SETTINGS = {
    "max_iter": 500,
    "learning_rate": 0.08,
    "max_leaf_nodes": 31,
    "min_samples_leaf": 2000,
    "l2_regularization": 1.0,
    "early_stopping": True,
    "validation_fraction": 0.1,
    "n_iter_no_change": 20,
    "random_state": 42,
}


def load_data() -> pd.DataFrame:
    """Features plus the delay minutes, one row per completed flight."""
    data = load_features(columns=list(dict.fromkeys(ID_COLUMNS + ALL_FEATURES)))
    minutes = load_flights(columns=["flight_date", "flight_number", "origin", MINUTES])
    # Both tables list the completed flights in the same order. Check it, rather than trust it.
    same = (
        len(data) == len(minutes)
        and (data["flight_date"].to_numpy() == minutes["flight_date"].to_numpy()).all()
        and (data["flight_number"].to_numpy() == minutes["flight_number"].to_numpy()).all()
        and (data["origin"].astype(str).to_numpy() == minutes["origin"].astype(str).to_numpy()).all()
    )
    if not same:
        raise ValueError("features.parquet and flights.parquet are not in the same order; rebuild the features.")
    data[MINUTES] = minutes[MINUTES].to_numpy().astype("float32")
    data["split"] = split_labels(data["flight_date"])
    return data


def boosting(loss: str, **extra) -> object:
    """Gradient boosting, with airports, airlines and aircraft types turned into numbers.

    TargetEncoder replaces each airport (or airline, or aircraft family) with its average
    delay on the training flights, using cross-fitting so a flight never sees its own
    delay. target_type="continuous" matters: delay minutes are whole numbers, and without
    it scikit-learn treats them as thousands of separate classes.
    """
    return make_pipeline(
        ColumnTransformer([
            ("categories", TargetEncoder(target_type="continuous", random_state=42), CATEGORIES),
            ("numbers", "passthrough", NUMBERS),
        ]),
        HistGradientBoostingRegressor(loss=loss, **extra, **BOOSTING_SETTINGS),
    )


def ridge() -> object:
    """A straight-line model: one-hot categories (rare ones grouped) plus scaled numbers."""
    return make_pipeline(
        ColumnTransformer([
            ("categories", OneHotEncoder(handle_unknown="ignore", min_frequency=200),
             CATEGORIES + ["departure_hour", "day_of_week"]),
            ("numbers", StandardScaler(), NUMBERS),
        ]),
        Ridge(alpha=1.0),
    )


def score(minutes: np.ndarray, typical: dict, average: dict, buffer: dict) -> list[dict]:
    """One row per model, with the score that fits its question."""
    capped = np.minimum(minutes, CAP_MINUTES)
    rows = []
    for name, predicted in typical.items():
        rows.append({"question": "typical delay", "model": name,
                     "mae_minutes": mean_absolute_error(minutes, predicted),
                     "median_error_minutes": float(np.median(np.abs(minutes - predicted)))})
    for name, predicted in average.items():
        rows.append({"question": "average delay", "model": name,
                     "r2_capped": r2_score(capped, predicted),
                     "mae_minutes": mean_absolute_error(minutes, predicted)})
    for name, predicted in buffer.items():
        rows.append({"question": "delay buffer (90%)", "model": name,
                     "pinball_loss": mean_pinball_loss(minutes, predicted, alpha=BUFFER_QUANTILE),
                     "coverage": float((minutes <= predicted).mean()),
                     "average_buffer_minutes": float(predicted.mean())})
    return rows


def run(sample: float = 1.0) -> pd.DataFrame:
    start = time.time()
    data = load_data()
    train = data[data["split"] == "train"]
    if sample < 1:
        train = train.sample(frac=sample, random_state=42)
    holdout = data[data["split"] != "train"].copy()
    del data
    y_capped = train[MINUTES].clip(upper=CAP_MINUTES)
    print(f"train {len(train):,} | validate {(holdout['split'] == 'validate').sum():,} | "
          f"test {(holdout['split'] == 'test').sum():,}", flush=True)

    models = {
        "typical": ("Gradient boosting, absolute error", boosting("absolute_error")),
        "average_ridge": ("Ridge (linear)", ridge()),
        "average": ("Gradient boosting, squared error", boosting("squared_error")),
        "buffer": ("Gradient boosting, 90th percentile", boosting("quantile", quantile=BUFFER_QUANTILE)),
    }
    predicted = {}
    for key, (name, model) in models.items():
        print(f"Fitting {name} ...", flush=True)
        model.fit(train[ALL_FEATURES], y_capped)
        predicted[key] = model.predict(holdout[ALL_FEATURES]).astype("float32")
        trees = getattr(model[-1], "n_iter_", None)
        print(f"  done{f', {trees} trees' if trees else ''} ({time.time() - start:.0f}s)", flush=True)

    flat = {
        "median": float(y_capped.median()),
        "mean": float(y_capped.mean()),
        "buffer": float(y_capped.quantile(BUFFER_QUANTILE)),
    }
    groups = {"All flights": pd.Series(True, index=holdout.index), "Delta": holdout["carrier"] == "DL"}
    rows = []
    for split in ("validate", "test"):
        for group, in_group in groups.items():
            mask = ((holdout["split"] == split) & in_group).to_numpy()
            minutes = holdout.loc[mask, MINUTES].to_numpy()
            n = int(mask.sum())
            for row in score(
                minutes,
                typical={"Always the training median": np.full(n, flat["median"]),
                         models["typical"][0]: predicted["typical"][mask]},
                average={"Always the training mean": np.full(n, flat["mean"]),
                         models["average_ridge"][0]: predicted["average_ridge"][mask],
                         models["average"][0]: predicted["average"][mask]},
                buffer={"Same buffer for every flight": np.full(n, flat["buffer"]),
                        models["buffer"][0]: predicted["buffer"][mask]},
            ):
                rows.append({"split": split, "group": group, "flights": n, **row})
    metrics = pd.DataFrame(rows)

    # Which features move the buffer most? Shuffle one feature at a time on 50,000 June
    # flights and measure how much worse the buffer gets. (June, not the test months,
    # so the test months stay untouched until the final scores.)
    print("Permutation importance for the buffer model ...", flush=True)
    june = holdout[holdout["split"] == "validate"].sample(50_000, random_state=42)
    importance = permutation_importance(
        models["buffer"][1], june[ALL_FEATURES], june[MINUTES],
        scoring=make_scorer(mean_pinball_loss, alpha=BUFFER_QUANTILE, greater_is_better=False),
        n_repeats=3, random_state=42, n_jobs=1,
    )
    importance_table = (pd.DataFrame({"feature": ALL_FEATURES,
                                      "pinball_loss_increase": importance.importances_mean,
                                      "spread": importance.importances_std})
                        .sort_values("pinball_loss_increase", ascending=False))

    if sample == 1:
        MODELS_DIR.mkdir(exist_ok=True)
        REPORTS_DIR.mkdir(exist_ok=True)
        for key, (name, model) in models.items():
            joblib.dump(model, MODELS_DIR / f"regression_{key}.joblib", compress=3)
        metrics.round(4).to_csv(REGRESSION_METRICS_CSV, index=False)
        importance_table.round(4).to_csv(REGRESSION_IMPORTANCE_CSV, index=False)
        saved = holdout[ID_COLUMNS + ["carrier", "origin", "destination", "departure_hour",
                                      "day_of_week", MINUTES, "split"]].copy()
        saved["predicted_typical"] = predicted["typical"]
        saved["predicted_average"] = predicted["average"]
        saved["predicted_buffer_90"] = predicted["buffer"]
        saved.to_parquet(REGRESSION_PREDICTIONS_PARQUET, index=False)
        print(f"Saved models to {MODELS_DIR}, scores to {REGRESSION_METRICS_CSV}, "
              f"predictions to {REGRESSION_PREDICTIONS_PARQUET}")
    else:
        print("Sample run: nothing saved.")

    print(f"Done in {time.time() - start:.0f}s")
    return metrics


def main() -> int:
    parser = argparse.ArgumentParser(description="Predict arrival delay minutes with scikit-learn.")
    parser.add_argument("--sample", type=float, default=1.0, help="share of the training flights to use (default: all)")
    args = parser.parse_args()
    metrics = run(args.sample)
    pd.set_option("display.width", 220)
    print(metrics.round(3).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
