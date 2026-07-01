# Bike Demand Forecasting — Challenge 1 Submission

**Team:** Shachar Wettenstein, Tamar Perry Rubinstein, Idan Koren, Yuval Slein

A LightGBM-based model that predicts hourly bike demand per station, trained
on ride-level logs from three cities and designed to generalize to stations
and cities not seen during training.

## Model Architecture

- **Algorithm:** LightGBM (`LGBMRegressor`), `objective="regression_l1"` —
  optimizes mean absolute error directly, matching the competition's grading
  metric.
- **Hyperparameters:** `num_leaves=31`, `min_data_in_leaf=50`,
  `learning_rate=0.05`, `n_estimators=70` (fixed; see *Training Strategy*
  for how this was determined), `feature_fraction=0.8`,
  `bagging_fraction=0.8`, `bagging_freq=1`.
- **Categorical handling:** `city` and `holiday_name` are passed to LightGBM
  as native categoricals, using a fixed training-time vocabulary plus an
  explicit `"__unknown__"` bucket, so a value never seen in training cannot
  crash inference.

## Preprocessing Pipeline

Implemented in a custom `BikeDataPreprocessor` class (`model.py`):

- **Station-hour aggregation:** raw ride-level rows are grouped into
  `(city, station, hour)` demand counts. The station-hour grid is built per
  station over its own observed active window (not a full city × station ×
  hour cross product), avoiding phantom zero-demand rows for periods before
  a station existed.
- **Validation:** values outside conservative physical bounds (e.g.
  impossible temperatures, negative counts/distances) are treated as
  invalid and converted to missing before imputation.
- **Missing-value imputation**, with a station → city → global fallback
  hierarchy:
  - Static station attributes (coordinates, POI counts, bike-lane length):
    station's own historical value → city median → global median.
  - Smoothly-varying weather (temperature, humidity, wind): linear
    interpolation within city over time, then the same city/global fallback.
  - Event-like weather (rain, snowfall, precipitation): nearest observed
    reading, falling back to zero rather than a median.
  - A `{column}_was_missing` flag is added for every imputed field, so the
    model can learn to distinguish observed values from imputed ones.
- **Fit/transform separation:** all imputation statistics are learned from
  training data only and reused — never refit — when transforming the
  develop, validation, or hidden test sets.

## Generalization Strategy

To perform reliably on stations and cities absent from training (e.g.
city3, or any city not represented in the training data at all), the model
avoids relying on raw station identity and instead uses:

- **A shrinkage-smoothed historical demand hierarchy:**
  `station × hour × weekday → station overall → city × hour × weekday →
  city overall → global × hour × weekday → global mean`. Each level is
  blended toward its parent in proportion to how much data supports it, so
  thin-history stations/cities fall back gracefully instead of overfitting,
  and an entirely unseen station or city still receives a sensible,
  time-aware estimate.
- **Station metadata over raw IDs:** `start_station_id` is never fed to the
  model directly; only its derived historical averages and static
  attributes (coordinates, POI counts) are used, which transfer naturally
  to new stations.

## Key Features

- **Calendar:** hour, weekday, weekend, holiday, working day, month.
- **Cyclical time encoding:** `hour_sin`/`hour_cos`, `weekday_sin`/`weekday_cos`,
  so the model treats hour 23 and hour 0 (and Sunday/Monday) as adjacent.
- **`is_rush_hour`:** flag for hours 7–9 and 17–19.
- **Weather:** temperature, humidity, apparent temperature, precipitation,
  rain, snowfall, cloud cover, wind speed.
- **Station metadata:** latitude/longitude, bike-lane length, park area,
  university/office/retail/restaurant POI counts, transit stop count,
  distance to nearest rail station and to city center.
- **Missingness flags** for every imputed weather/static column.
- **Historical fallback averages** described above.

## Training Strategy

- **Tree count:** determined via an earlier experiment on a held-out local
  develop set — trained with up to 2000 boosting rounds and **early
  stopping** (`stopping_rounds=50`); the optimal point was found at **70
  trees**, well short of the 2000-round budget, confirming that a fixed,
  untuned tree count would have overfit. The model actually submitted is
  trained on the complete dataset (every city, full date range), so there
  is no held-out data left to run early stopping against directly — it
  instead uses that same discovered value (`n_estimators=70`) as a fixed
  hyperparameter.
- **Feature/row subsampling:** a feature-importance audit showed two
  station-specific historical averages alone carrying ~66% of the model's
  predictive gain, while station metadata (coordinates, POI counts) was
  underused (under 1% each) despite being available even for stations with
  no history. Adding `feature_fraction=0.8` and `bagging_fraction=0.8`
  (`bagging_freq=1`) forces a fraction of trees to learn without the
  dominant features, encouraging the ensemble to also draw on the
  under-used signals. Verified empirically before adopting: MAE improved
  consistently on both the develop and validation slices, and the
  station-specific share of total gain dropped accordingly.

## Design Decisions

- **Three-tier local data split — train / develop / validation:** the local
  training data is split chronologically (never randomly, since this is a
  forecasting problem) into three tiers, with deliberate time gaps between
  them to simulate the evaluator testing on data observed long after the
  most recent training example. `train` is used to fit the model,
  `develop` is checked repeatedly during model iteration (including the
  early-stopping step above), and `validation` is sealed and checked only
  once, near the end, to give an honest estimate of real performance. Once
  hyperparameters and tree count were finalized this way, the model we
  actually submit is retrained on the complete dataset (see *Training
  Strategy*) so it benefits from every available row.
- **Preprocessing as a first-class, reusable component:** the preprocessing
  pipeline is implemented once as `BikeDataPreprocessor` and called
  identically during training and prediction, so the features the model is
  trained on and the features it sees at inference time can never silently
  diverge.

## How to Run

```bash
cd submissions/challenge_1_322935107_322694654_207882036_208002550
python train.py
```

`train.py` reads ride-level data from `../../dataset/train_set.csv`, builds
the station-hour training table through `BikeDataPreprocessor`, fits the
LightGBM model with the fixed hyperparameters described above, and saves
every artifact needed for inference (model, fallback tables, preprocessing
artifacts, feature lists) into a single `weights.joblib`. `predict.py` and
`model.py` then use that file to serve predictions.

## Dependencies

- `lightgbm`
- `pandas`
- `numpy`
- `joblib`
