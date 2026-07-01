#!/usr/bin/env python3
"""
Training script for the bike-demand submission.

This is the FINAL training process: it trains on the complete, original
train_set.csv (every city, the full date range) rather than our local
train/develop/validation tiers - those tiers deliberately carve out gap
buffers between each other (e.g. Feb 11-12, Feb 22) for the development
process, so concatenating just the three of them would still miss a few
days. train_set.csv has no such gaps. This also includes city3, which was
deliberately held out during development as a zero-shot generalization
test (see GAME_PLAN.md / city_holdout_drill.py), but there is no reason to
withhold it from the model we actually ship.

Because every local row is now used for training, there is no held-out
local data left to run early stopping against. n_estimators is therefore
FIXED at 70 - the optimal round count discovered earlier via early
stopping on the train/develop split (see README "Training Strategy").

feature_fraction=0.8 and bagging_fraction=0.8 (bagging_freq=1) were added
after a feature-importance audit showed station-specific averages
(station_hour_weekday_avg, station_overall_avg) carrying ~66% of total
gain, while station metadata (lat/lng, POI counts) was underused (<1%
each) despite being available even for stations with no history. Randomly
hiding features/rows per tree forces some trees to rely on the
under-used signals instead. Verified empirically on the train/develop/
validation split before adopting: MAE improved consistently on both
develop (0.5928->0.5890) and validation (0.7249->0.7210), and the
station-specific gain share dropped (66.2%->63.5%), confirming the
mechanism worked as intended rather than just adding noise.

Run from this folder:
    cd submissions/my_team
    python train.py

Expected dataset:
    ../../dataset/train_set.csv

Output:
    weights.joblib
"""

from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd

from model import (
    BikeDataPreprocessor,
    CATEGORICAL_COLUMNS,
    PreprocessingConfig,
    build_fallback_tables,
    build_features,
    compute_feature_fill_values,
)

DATA_ROOT = Path("../../dataset")
TRAIN_CSV = DATA_ROOT / "train_set.csv"
OUTPUT_WEIGHTS = "weights.joblib"

# Discovered via early stopping on the train/develop split - see README.
FINAL_N_ESTIMATORS = 70


def main() -> None:
    rides = pd.read_csv(TRAIN_CSV, low_memory=False)

    preprocessor = BikeDataPreprocessor(PreprocessingConfig())
    station_hour = preprocessor.fit_transform_rides(rides)

    fallback_tables = build_fallback_tables(station_hour)
    feature_fill_values = compute_feature_fill_values(station_hour)
    X, feature_columns, categorical_categories = build_features(
        station_hour, fallback_tables, feature_fill_values=feature_fill_values
    )
    y = station_hour["demand"]

    model = lgb.LGBMRegressor(
        objective="regression_l1",
        n_estimators=FINAL_N_ESTIMATORS,
        num_leaves=31,
        min_data_in_leaf=50,
        learning_rate=0.05,
        feature_fraction=0.8,
        bagging_fraction=0.8,
        bagging_freq=1,
    )
    model.fit(X, y, categorical_feature=CATEGORICAL_COLUMNS)

    train_preds = np.maximum(model.predict(X), 0.0)
    train_mae = float(np.mean(np.abs(y.to_numpy() - train_preds)))

    artifacts = {
        "model": model,
        "feature_columns": feature_columns,
        "categorical_categories": categorical_categories,
        "fallback_tables": fallback_tables,
        "feature_fill_values": feature_fill_values,
        "preprocessor_artifacts": preprocessor.artifacts,
        "metadata": {"model_version": "v5-final-feature-bagging-fraction"},
    }
    joblib.dump(artifacts, OUTPUT_WEIGHTS)

    print(f"Trained on {len(X):,} station-hour rows (full train_set.csv - all cities, full date range).")
    print(f"Trees used: {FINAL_N_ESTIMATORS} (fixed, from the earlier early-stopping result)")
    print(f"Train MAE: {train_mae:.4f}")
    print(f"Saved {OUTPUT_WEIGHTS}")
    print()
    print("Note: this model was trained on every local row we have, so there is")
    print("no untouched local data left to score it against. The last official")
    print("evaluate.py-based estimate (without feature/bagging_fraction) was")
    print("MAE=0.928 (overall). Our train/develop/validation experiment found")
    print("feature/bagging_fraction adds a further small, consistent improvement")
    print("(~0.5%) on top of that, but was not re-verified through the official")
    print("evaluate.py pipeline at this exact configuration.")


if __name__ == "__main__":
    main()
