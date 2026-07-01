"""
BikeDemandModel: LightGBM station-hour demand predictor.

Architecture (see GAME_PLAN.md Sections 2-4):
  - BikeDataPreprocessor / PreprocessingConfig: the team's real preprocessing
    pipeline (station-hour aggregation, missing-value handling, station/
    weather fallback artifacts). Embedded here in full (not imported from a
    sibling file) because the grader only ever sees model.py + predict.py +
    weights.joblib - nothing outside this submission folder.
  - build_fallback_tables(): shrinkage-smoothed historical demand averages
    (Gotcha 1: stale lags) that also generalize to unseen stations/cities
    (Gotcha 2).
  - build_features(): the ONE feature-assembly function used identically
    at train time and inside predict(), layered on top of whatever
    BikeDataPreprocessor produces.
  - BikeDemandModel: required class name, wraps everything for predict.py.
"""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import numpy as np
import pandas as pd

try:
    import joblib
except Exception:
    joblib = None


# =============================================================================
# BikeDataPreprocessor - real preprocessing pipeline (data-foundation layer)
# =============================================================================

CITY_COL = "city"
STATION_COL = "start_station_id"
HOUR_COL = "hour_ts"
DEMAND_COL = "demand"


RAW_COLUMNS = [
    "started_at", "ended_at", "start_station_id", "end_station_id",
    "usage_time_minutes", "distance_meters", "user_type", "start_lat", "start_lng",
    "temperature_2m", "relative_humidity_2m", "apparent_temperature", "precipitation",
    "rain", "snowfall", "cloud_cover", "wind_speed_10m", "bike_lane_length_500m",
    "park_area_500m", "university_count_1000m", "city", "office_poi_count_1000m",
    "retail_poi_count_1000m", "restaurant_cafe_count_500m", "transit_stop_count_500m",
    "distance_to_nearest_rail_station", "distance_to_city_center", "date", "weekday",
    "weekend", "holiday", "holiday_name", "working_day", "hour_ts",
]

DATETIME_COLUMNS = ["started_at", "ended_at", "hour_ts"]
BINARY_COLUMNS = ["weekend", "holiday", "working_day"]

# Preprocessing-level "treat as string/normalize consistently" columns - a
# different, broader concept than the GBM-facing CATEGORICAL_COLUMNS below
# (e.g. start_station_id is normalized here for consistency, but is NOT fed
# to the GBM as a raw categorical - see Gotcha 2 in GAME_PLAN.md).
PREPROCESSING_CATEGORICAL_COLUMNS = [
    "city", "user_type", "holiday_name", "start_station_id", "end_station_id",
]

WEATHER_INTERPOLATE_COLUMNS = [
    "temperature_2m", "relative_humidity_2m", "apparent_temperature",
    "cloud_cover", "wind_speed_10m",
]
WEATHER_EVENT_COLUMNS = ["precipitation", "rain", "snowfall"]
WEATHER_COLUMNS = WEATHER_INTERPOLATE_COLUMNS + WEATHER_EVENT_COLUMNS

STATIC_STATION_COLUMNS = [
    "start_lat", "start_lng", "bike_lane_length_500m", "park_area_500m",
    "university_count_1000m", "office_poi_count_1000m", "retail_poi_count_1000m",
    "restaurant_cafe_count_500m", "transit_stop_count_500m",
    "distance_to_nearest_rail_station", "distance_to_city_center",
]

NON_NEGATIVE_COLUMNS = [
    "usage_time_minutes", "bike_lane_length_500m", "park_area_500m",
    "university_count_1000m", "office_poi_count_1000m", "retail_poi_count_1000m",
    "restaurant_cafe_count_500m", "transit_stop_count_500m",
    "distance_to_nearest_rail_station", "distance_to_city_center",
    "precipitation", "rain", "snowfall", "wind_speed_10m",
]

PREPROCESSING_NUMERIC_COLUMNS = sorted(
    set(
        ["usage_time_minutes", "distance_meters", "start_lat", "start_lng",
         "temperature_2m", "relative_humidity_2m", "apparent_temperature",
         "precipitation", "rain", "snowfall", "cloud_cover", "wind_speed_10m"]
        + STATIC_STATION_COLUMNS
    )
)

# Domain bounds are intentionally conservative. Values outside these ranges
# are treated as invalid, converted to NaN, and later imputed.
DOMAIN_BOUNDS = {
    "temperature_2m": (-50.0, 60.0),
    "apparent_temperature": (-70.0, 70.0),
    "relative_humidity_2m": (0.0, 100.0),
    "cloud_cover": (0.0, 100.0),
    "wind_speed_10m": (0.0, 80.0),
    "precipitation": (0.0, 500.0),
    "rain": (0.0, 500.0),
    "snowfall": (0.0, 500.0),
    "start_lat": (-90.0, 90.0),
    "start_lng": (-180.0, 180.0),
    "usage_time_minutes": (0.0, 24.0 * 60.0),
    "bike_lane_length_500m": (0.0, 100000.0),
    "park_area_500m": (0.0, 10000000.0),
    "university_count_1000m": (0.0, 10000.0),
    "office_poi_count_1000m": (0.0, 100000.0),
    "retail_poi_count_1000m": (0.0, 100000.0),
    "restaurant_cafe_count_500m": (0.0, 100000.0),
    "transit_stop_count_500m": (0.0, 100000.0),
    "distance_to_nearest_rail_station": (0.0, 1000000.0),
    "distance_to_city_center": (0.0, 1000000.0),
}

MISSING_TOKENS = {"", " ", "na", "n/a", "nan", "none", "null", "missing", "unknown", "<na>", "nat"}
TRUE_TOKENS = {"1", "+1", "true", "t", "yes", "y", "positive", "pos"}
FALSE_TOKENS = {"0", "false", "f", "no", "n", "negative", "neg"}


class PreprocessingConfig:
    """
    Plain class, not @dataclass, deliberately: the checker's load_module()
    execs this file without registering it in sys.modules first, and
    dataclass's ClassVar/InitVar string-annotation detection looks up
    sys.modules[cls.__module__] internally - which would raise
    'NoneType' object has no attribute '__dict__' in that environment.
    A plain __init__ avoids that introspection entirely.
    """

    def __init__(
        self,
        build_full_station_hour_grid: bool = True,
        add_missing_flags: bool = True,
        drop_distance_meters: bool = True,
        weather_interpolation: str = "linear_within_city",
        event_weather_imputation: str = "nearest_then_zero",
        static_imputation: str = "city_median_then_global_median",
        keep_user_type: bool = False,
        keep_end_station_id: bool = False,
        max_static_consistency_examples: int = 20,
    ) -> None:
        self.build_full_station_hour_grid = build_full_station_hour_grid
        self.add_missing_flags = add_missing_flags
        self.drop_distance_meters = drop_distance_meters
        self.weather_interpolation = weather_interpolation
        self.event_weather_imputation = event_weather_imputation
        self.static_imputation = static_imputation
        self.keep_user_type = keep_user_type
        self.keep_end_station_id = keep_end_station_id
        self.max_static_consistency_examples = max_static_consistency_examples


class ReportBuilder:
    """Simple markdown report builder, used for human-readable audit output."""

    def __init__(self) -> None:
        self.lines: List[str] = []

    def section(self, title: str) -> None:
        self.lines.append("")
        self.lines.append(f"## {title}")
        self.lines.append("")

    def text(self, value: str) -> None:
        self.lines.append(value)

    def table(self, df: pd.DataFrame, max_rows: int = 30) -> None:
        if df is None or df.empty:
            self.lines.append("_No rows to show._")
            return
        shown = df.head(max_rows)
        self.lines.append("```text")
        self.lines.append(shown.to_string(index=False))
        self.lines.append("```")

    def write(self, path: Path) -> None:
        path.write_text("\n".join(self.lines).strip() + "\n", encoding="utf-8")


def save_object(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if joblib is not None:
        joblib.dump(obj, path)
        return
    with path.open("wb") as handle:
        pickle.dump(obj, handle)


def load_object(path: Path) -> Any:
    if joblib is not None:
        return joblib.load(path)
    with path.open("rb") as handle:
        return pickle.load(handle)


def normalize_text_series(series: pd.Series) -> pd.Series:
    result = series.astype("string").str.strip().str.lower()
    result = result.mask(result.isin(MISSING_TOKENS), pd.NA)
    return result


def normalize_city_series(series: pd.Series) -> pd.Series:
    return normalize_text_series(series).fillna("__unknown_city__")


def normalize_station_id_series(series: pd.Series) -> pd.Series:
    if pd.api.types.is_numeric_dtype(series):
        numeric = pd.to_numeric(series, errors="coerce")
        rounded = numeric.round()
        integer_like = numeric.notna() & np.isclose(numeric, rounded)
        result = series.astype("string")
        result.loc[integer_like] = rounded.loc[integer_like].astype("Int64").astype("string")
        result = result.str.strip()
    else:
        result = series.astype("string").str.strip()
        result = result.str.replace(r"^([+-]?\d+)\.0$", r"\1", regex=True)

    lowered = result.str.lower()
    result = result.mask(lowered.isin(MISSING_TOKENS), pd.NA)
    return result.fillna("__missing_station__")


def normalize_binary_series(series: pd.Series) -> pd.Series:
    text = series.astype("string").str.strip().str.lower()
    result = pd.Series(np.nan, index=series.index, dtype="float64")
    result.loc[text.isin(TRUE_TOKENS)] = 1.0
    result.loc[text.isin(FALSE_TOKENS)] = 0.0
    numeric = pd.to_numeric(series, errors="coerce")
    result.loc[numeric == 1] = 1.0
    result.loc[numeric == 0] = 0.0
    return result


def safe_mode(series: pd.Series, default: Any = np.nan) -> Any:
    cleaned = series.dropna()
    if cleaned.empty:
        return default
    modes = cleaned.mode()
    return modes.iloc[0] if not modes.empty else default


def fill_by_city_then_global(df: pd.DataFrame, col: str, city_medians: pd.Series, global_value: float) -> pd.Series:
    values = df[col].copy()
    values = values.fillna(df[CITY_COL].map(city_medians))
    values = values.fillna(global_value)
    return values.fillna(0.0)


def add_missing_flag(df: pd.DataFrame, col: str, config: PreprocessingConfig) -> None:
    """
    Adds a `{col}_was_missing` indicator BEFORE any fallback-filling touches
    `col`. Idempotent by design: if the flag column already exists (an
    earlier stage of this same pipeline run already captured the original
    missingness), this is a no-op - whichever stage runs FIRST wins, so a
    later fallback layer can never make an originally-missing value look
    "not missing".
    """
    if not config.add_missing_flags:
        return
    flag_col = f"{col}_was_missing"
    if flag_col in df.columns:
        return
    df[flag_col] = df[col].isna().astype("int8")


def hour_range_for_city(city_df: pd.DataFrame) -> pd.DatetimeIndex:
    min_hour, max_hour = city_df[HOUR_COL].min(), city_df[HOUR_COL].max()
    if pd.isna(min_hour) or pd.isna(max_hour):
        return pd.DatetimeIndex([])
    return pd.date_range(start=min_hour, end=max_hour, freq="h")


class BikeDataPreprocessor:
    """
    Robust preprocessing pipeline for bike-demand forecasting.

    Fit methods (fit_transform_rides) must be called on training rides only.
    Transform methods (transform_raw_rides_to_station_hour,
    transform_target_rows) reuse only train-fitted artifacts - never refit
    anything from validation/test data.
    """

    def __init__(self, config: Optional[PreprocessingConfig] = None) -> None:
        self.config = config or PreprocessingConfig()
        self.report = ReportBuilder()
        self.artifacts: Dict[str, Any] = {}

    @classmethod
    def from_artifacts(cls, artifacts: Dict[str, Any]) -> "BikeDataPreprocessor":
        preprocessor = cls(PreprocessingConfig(**artifacts.get("config", {})))
        preprocessor.artifacts = artifacts
        return preprocessor

    def fit_transform_rides(self, raw_df: pd.DataFrame) -> pd.DataFrame:
        prepared = self.prepare_raw_dataframe(raw_df, context="train")
        self.audit_dataframe(prepared, context="train_after_cleaning")

        prepared = prepared[
            (prepared[CITY_COL].notna())
            & (prepared[STATION_COL].notna())
            & (prepared[STATION_COL] != "__missing_station__")
            & (prepared[HOUR_COL].notna())
        ].copy()

        station_metadata = self.build_station_metadata(prepared)
        city_hour_features = self.build_city_hour_features(prepared)
        self.fit_artifacts(prepared, station_metadata, city_hour_features)

        station_hour = self.build_station_hour_dataset(
            rides_df=prepared,
            station_metadata=station_metadata,
            city_hour_features=city_hour_features,
            include_demand=True,
        )
        station_hour = self.finalize_feature_columns(station_hour)
        self.artifacts["feature_columns"] = [c for c in station_hour.columns if c != DEMAND_COL]
        return station_hour

    def transform_raw_rides_to_station_hour(self, raw_df: pd.DataFrame) -> pd.DataFrame:
        """
        Converts ride-level rows (e.g. our team's develop/validation slices)
        into a station-hour dataset for local evaluation.

        Never refits station_metadata or city_hour_features from `raw_df` -
        only ever uses the TRAIN-fitted artifacts (the same ones
        transform_target_rows uses), exactly mirroring how the real hidden
        evaluator treats this data. Demand is computed from `raw_df`'s own
        rides, which is correct - that's the label we're scoring against,
        not a leaked feature.
        """
        self.ensure_fitted()
        prepared = self.prepare_raw_dataframe(raw_df, context="transform_raw_rides")
        prepared = prepared[
            (prepared[CITY_COL].notna())
            & (prepared[STATION_COL].notna())
            & (prepared[STATION_COL] != "__missing_station__")
            & (prepared[HOUR_COL].notna())
        ].copy()

        keys = [CITY_COL, STATION_COL, HOUR_COL]
        demand = prepared.groupby(keys).size().reset_index(name=DEMAND_COL)

        train_station_metadata = self.artifacts.get("station_metadata")
        if train_station_metadata is None or train_station_metadata.empty:
            train_station_metadata = self.build_station_metadata(prepared)

        if self.config.build_full_station_hour_grid:
            grid = self.build_active_window_grid(prepared, train_station_metadata)
        else:
            grid = prepared[keys].drop_duplicates().copy()

        grid = grid.merge(demand, on=keys, how="left")
        grid[DEMAND_COL] = grid[DEMAND_COL].fillna(0).astype("float64")

        grid = self.attach_station_metadata_to_targets(grid)
        grid = self.fill_weather_from_artifacts(grid)
        grid = self.add_time_features(grid)
        grid = self.finalize_holiday_name(grid)
        grid = self.drop_unused_columns(grid)
        grid = self.finalize_feature_columns(grid, allow_missing_columns=True)

        feature_columns = self.artifacts.get("feature_columns", [])
        if feature_columns:
            for col in feature_columns:
                if col not in grid.columns:
                    grid[col] = 0
            ordered = feature_columns + ([DEMAND_COL] if DEMAND_COL in grid.columns else [])
            grid = grid[ordered]
        return grid

    def transform_target_rows(self, target_df: pd.DataFrame) -> pd.DataFrame:
        """Transforms station-hour target rows into model-ready features. No grid, no demand required."""
        self.ensure_fitted()
        df = self.prepare_raw_dataframe(target_df, context="target_rows")
        if HOUR_COL not in df.columns:
            raise ValueError(f"Target rows must contain {HOUR_COL} or started_at.")

        df = self.add_time_features(df)
        df = self.attach_station_metadata_to_targets(df)
        df = self.fill_weather_from_artifacts(df)
        df = self.fill_static_from_artifacts(df)
        df = self.finalize_holiday_name(df)
        df = self.drop_unused_columns(df)
        df = self.finalize_feature_columns(df, allow_missing_columns=True)

        feature_columns = self.artifacts.get("feature_columns", [])
        if feature_columns:
            for col in feature_columns:
                if col not in df.columns:
                    df[col] = 0
            df = df[feature_columns]
        return df

    def prepare_raw_dataframe(self, raw_df: pd.DataFrame, context: str) -> pd.DataFrame:
        df = raw_df.copy()
        df.columns = [str(col).strip() for col in df.columns]

        for col in RAW_COLUMNS:
            if col not in df.columns:
                df[col] = np.nan

        if CITY_COL in df.columns:
            df[CITY_COL] = normalize_city_series(df[CITY_COL])
        if STATION_COL in df.columns:
            df[STATION_COL] = normalize_station_id_series(df[STATION_COL])
        if "end_station_id" in df.columns:
            df["end_station_id"] = normalize_station_id_series(df["end_station_id"])

        for col in DATETIME_COLUMNS:
            if col in df.columns:
                df[col] = pd.to_datetime(df[col], errors="coerce")

        if HOUR_COL in df.columns and df[HOUR_COL].isna().all() and "started_at" in df.columns:
            df[HOUR_COL] = df["started_at"].dt.floor("h")
        elif HOUR_COL in df.columns and "started_at" in df.columns:
            missing_hour = df[HOUR_COL].isna()
            df.loc[missing_hour, HOUR_COL] = df.loc[missing_hour, "started_at"].dt.floor("h")

        if HOUR_COL in df.columns:
            # Always floor to the hour, even if already provided - matches
            # the official evaluator's target_hour_start definition exactly
            # (build_station_hour_eval_data.py: ts.dt.floor("h")), so our
            # grouping key can never diverge from theirs due to sub-hour noise.
            df[HOUR_COL] = pd.to_datetime(df[HOUR_COL], errors="coerce").dt.floor("h")

        if "date" in df.columns:
            df["date"] = pd.to_datetime(df["date"], errors="coerce").dt.date

        for col in PREPROCESSING_NUMERIC_COLUMNS:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce").replace([np.inf, -np.inf], np.nan)

        for col in BINARY_COLUMNS:
            if col in df.columns:
                df[col] = normalize_binary_series(df[col])

        for col in ["user_type", "holiday_name"]:
            if col in df.columns:
                df[col] = normalize_text_series(df[col])

        df = self.clean_invalid_values(df, context=context)
        df = self.add_time_features(df)
        df = self.finalize_holiday_name(df)
        return df

    def clean_invalid_values(self, df: pd.DataFrame, context: str) -> pd.DataFrame:
        self.report.section(f"Invalid value cleaning: {context}")
        invalid_rows: List[Dict[str, Any]] = []

        for col in NON_NEGATIVE_COLUMNS:
            if col not in df.columns:
                continue
            invalid_mask = df[col] < 0
            count = int(invalid_mask.sum())
            if count > 0:
                invalid_rows.append({"column": col, "rule": "negative_value", "count": count})
                df.loc[invalid_mask, col] = np.nan

        for col, (lower, upper) in DOMAIN_BOUNDS.items():
            if col not in df.columns:
                continue
            invalid_mask = (df[col] < lower) | (df[col] > upper)
            count = int(invalid_mask.sum())
            if count > 0:
                invalid_rows.append({"column": col, "rule": f"outside_bounds_[{lower},{upper}]", "count": count})
                df.loc[invalid_mask, col] = np.nan

        if "started_at" in df.columns and "ended_at" in df.columns:
            invalid_time_mask = df["ended_at"].notna() & df["started_at"].notna() & (df["ended_at"] < df["started_at"])
            count = int(invalid_time_mask.sum())
            if count > 0:
                invalid_rows.append({"column": "started_at/ended_at", "rule": "ended_before_started", "count": count})

        self.report.table(pd.DataFrame(invalid_rows))
        return df

    def add_time_features(self, df: pd.DataFrame) -> pd.DataFrame:
        if HOUR_COL not in df.columns:
            return df

        df["hour"] = df[HOUR_COL].dt.hour
        df["month"] = df[HOUR_COL].dt.month
        df["day"] = df[HOUR_COL].dt.day
        df["dayofyear"] = df[HOUR_COL].dt.dayofyear
        df["weekofyear"] = df[HOUR_COL].dt.isocalendar().week.astype("float64")
        df["weekday_from_ts"] = df[HOUR_COL].dt.weekday
        df["weekend_from_ts"] = df["weekday_from_ts"].isin([5, 6]).astype("int8")

        if "weekday" not in df.columns or df["weekday"].isna().all():
            df["weekday"] = df["weekday_from_ts"]
        if "weekend" not in df.columns or df["weekend"].isna().all():
            df["weekend"] = df["weekend_from_ts"]
        if "working_day" not in df.columns or df["working_day"].isna().all():
            holiday_values = df["holiday"] if "holiday" in df.columns else pd.Series(0, index=df.index)
            df["working_day"] = ((df["weekend_from_ts"] == 0) & (holiday_values.fillna(0) == 0)).astype("int8")
        if "holiday" not in df.columns or df["holiday"].isna().all():
            df["holiday"] = 0

        for col in ["weekday", "weekend", "working_day", "holiday"]:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")

        # Cyclic time features help models understand 23:00 and 00:00 are close.
        df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24.0)
        df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24.0)
        df["weekday_sin"] = np.sin(2 * np.pi * df["weekday_from_ts"] / 7.0)
        df["weekday_cos"] = np.cos(2 * np.pi * df["weekday_from_ts"] / 7.0)
        return df

    def finalize_holiday_name(self, df: pd.DataFrame) -> pd.DataFrame:
        if "holiday_name" not in df.columns:
            df["holiday_name"] = pd.NA
        if "holiday" not in df.columns:
            df["holiday"] = 0

        holiday_numeric = pd.to_numeric(df["holiday"], errors="coerce").fillna(0)
        df["holiday_name"] = normalize_text_series(df["holiday_name"])
        df.loc[(holiday_numeric == 0) & (df["holiday_name"].isna()), "holiday_name"] = "no_holiday"
        df.loc[(holiday_numeric == 1) & (df["holiday_name"].isna()), "holiday_name"] = "unknown_holiday"
        df["holiday_name"] = df["holiday_name"].fillna("unknown_holiday")
        return df

    def audit_dataframe(self, df: pd.DataFrame, context: str) -> None:
        self.report.section(f"Audit summary: {context}")
        summary = pd.DataFrame([
            {"metric": "rows", "value": len(df)},
            {"metric": "columns", "value": len(df.columns)},
            {"metric": "min_hour_ts", "value": str(df[HOUR_COL].min()) if HOUR_COL in df else "NA"},
            {"metric": "max_hour_ts", "value": str(df[HOUR_COL].max()) if HOUR_COL in df else "NA"},
        ])
        self.report.table(summary)

        if CITY_COL in df.columns:
            city_counts = df[CITY_COL].value_counts(dropna=False).reset_index()
            city_counts.columns = ["city", "rows"]
            self.report.section("Rows per city")
            self.report.table(city_counts)

        missing = df.isna().mean().mul(100).sort_values(ascending=False).reset_index()
        missing.columns = ["column", "missing_percent"]
        self.report.section("Missing values percent")
        self.report.table(missing)

        numeric_cols = [c for c in PREPROCESSING_NUMERIC_COLUMNS if c in df.columns]
        if numeric_cols:
            numeric_summary = df[numeric_cols].describe(percentiles=[0.01, 0.5, 0.99]).T.reset_index()
            numeric_summary = numeric_summary.rename(columns={"index": "column"})
            self.report.section("Numeric ranges and quantiles")
            self.report.table(numeric_summary, max_rows=80)

        self.audit_static_consistency(df)
        self.audit_calendar_consistency(df)

    def audit_calendar_consistency(self, df: pd.DataFrame) -> None:
        """Cross-checks the raw `weekday` column against hour_ts-derived weekday -
        catches a different weekday convention (e.g. 0=Sunday vs 0=Monday) silently
        feeding an inconsistent calendar signal to the model."""
        if "weekday" not in df.columns or "weekday_from_ts" not in df.columns:
            return
        mismatch = df["weekday"].notna() & df["weekday_from_ts"].notna() & (df["weekday"] != df["weekday_from_ts"])
        count = int(mismatch.sum())
        self.report.section("Calendar consistency: weekday vs hour_ts-derived weekday")
        if count > 0:
            self.report.text(f"{count} rows have a `weekday` value inconsistent with hour_ts-derived weekday.")
        else:
            self.report.text("No mismatches found.")

    def audit_static_consistency(self, df: pd.DataFrame) -> None:
        if CITY_COL not in df.columns or STATION_COL not in df.columns:
            return
        rows: List[Dict[str, Any]] = []
        for col in STATIC_STATION_COLUMNS:
            if col not in df.columns:
                continue
            grouped = df.groupby([CITY_COL, STATION_COL], dropna=False)[col]
            summary = grouped.agg(["nunique", "min", "max", "count"]).reset_index()
            inconsistent = summary[summary["nunique"] > 1].copy()
            if inconsistent.empty:
                continue
            inconsistent["spread"] = inconsistent["max"] - inconsistent["min"]
            inconsistent = inconsistent.sort_values(["spread", "nunique"], ascending=False)
            for _, row in inconsistent.head(self.config.max_static_consistency_examples).iterrows():
                rows.append({
                    "column": col, "city": row[CITY_COL], "station": row[STATION_COL],
                    "n_unique_values": row["nunique"], "min": row["min"], "max": row["max"],
                    "spread": row["spread"], "count": row["count"],
                })
        self.report.section("Static station feature consistency warnings")
        self.report.table(pd.DataFrame(rows), max_rows=100)

    def build_station_metadata(self, df: pd.DataFrame) -> pd.DataFrame:
        group_cols = [CITY_COL, STATION_COL]
        available = [c for c in STATIC_STATION_COLUMNS if c in df.columns]
        if not available:
            return df[group_cols].drop_duplicates().copy()

        metadata = df.groupby(group_cols, dropna=False)[available].median().reset_index()
        for col in available:
            add_missing_flag(metadata, col, self.config)
        metadata = self.impute_static_columns(metadata)

        self.report.section("Station metadata shape")
        self.report.text(f"Rows: {len(metadata)}, columns: {len(metadata.columns)}")
        return metadata

    def build_city_hour_features(self, df: pd.DataFrame) -> pd.DataFrame:
        group_cols = [CITY_COL, HOUR_COL]
        available_weather = [c for c in WEATHER_COLUMNS if c in df.columns]
        agg_dict: Dict[str, Any] = {c: "median" for c in available_weather}
        for col in ["weekday", "weekend", "holiday", "working_day"]:
            if col in df.columns:
                agg_dict[col] = "median"
        if "holiday_name" in df.columns:
            agg_dict["holiday_name"] = safe_mode

        if not agg_dict:
            city_hour = df[group_cols].drop_duplicates().copy()
        else:
            city_hour = df.groupby(group_cols, dropna=False).agg(agg_dict).reset_index()

        city_hour = self.expand_city_hour_range(city_hour, df)
        city_hour = self.add_time_features(city_hour)
        city_hour = self.finalize_holiday_name(city_hour)
        city_hour = self.impute_weather_columns(city_hour)

        for col in ["weekday", "weekend", "holiday", "working_day"]:
            if col in city_hour.columns:
                city_hour[col] = pd.to_numeric(city_hour[col], errors="coerce").fillna(0)

        self.report.section("City-hour feature shape")
        self.report.text(f"Rows: {len(city_hour)}, columns: {len(city_hour.columns)}")
        return city_hour

    def expand_city_hour_range(self, city_hour: pd.DataFrame, source_df: pd.DataFrame) -> pd.DataFrame:
        parts: List[pd.DataFrame] = []
        for city, city_df in source_df.groupby(CITY_COL, sort=False):
            hours = hour_range_for_city(city_df)
            if len(hours) == 0:
                continue
            parts.append(pd.DataFrame({CITY_COL: city, HOUR_COL: hours}))
        if not parts:
            return city_hour
        full_city_hours = pd.concat(parts, ignore_index=True)
        return full_city_hours.merge(city_hour, on=[CITY_COL, HOUR_COL], how="left")

    def impute_weather_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        for col in WEATHER_COLUMNS:
            if col not in df.columns:
                df[col] = np.nan
            add_missing_flag(df, col, self.config)

        df = df.sort_values([CITY_COL, HOUR_COL]).copy()

        if self.config.weather_interpolation == "linear_within_city":
            for col in WEATHER_INTERPOLATE_COLUMNS:
                if col not in df.columns:
                    continue
                parts = [
                    city_df[col].astype("float64").interpolate(method="linear", limit_direction="both")
                    for _, city_df in df.groupby(CITY_COL, sort=False)
                ]
                if parts:
                    df[col] = pd.concat(parts).sort_index()
        else:
            raise ValueError(f"Unknown weather_interpolation strategy: {self.config.weather_interpolation!r}")

        if self.config.event_weather_imputation == "nearest_then_zero":
            for col in WEATHER_EVENT_COLUMNS:
                if col not in df.columns:
                    continue
                parts = [city_df[col].ffill().bfill() for _, city_df in df.groupby(CITY_COL, sort=False)]
                if parts:
                    df[col] = pd.concat(parts).sort_index()
        else:
            raise ValueError(f"Unknown event_weather_imputation strategy: {self.config.event_weather_imputation!r}")

        city_medians = self.get_city_medians(df, WEATHER_INTERPOLATE_COLUMNS)
        global_medians = self.get_global_medians(df, WEATHER_INTERPOLATE_COLUMNS)

        for col in WEATHER_COLUMNS:
            if col not in df.columns:
                continue
            if col in WEATHER_EVENT_COLUMNS:
                # An hour with no precipitation observation is assumed to have
                # had none, rather than borrowing a city/global median.
                df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)
            else:
                df[col] = fill_by_city_then_global(
                    df, col, city_medians.get(col, pd.Series(dtype="float64")), global_medians.get(col, 0.0)
                )
        return df

    def impute_static_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        for col in STATIC_STATION_COLUMNS:
            if col not in df.columns:
                df[col] = np.nan
            add_missing_flag(df, col, self.config)

        if self.config.static_imputation != "city_median_then_global_median":
            raise ValueError(f"Unknown static_imputation strategy: {self.config.static_imputation!r}")

        city_medians = self.get_city_medians(df, STATIC_STATION_COLUMNS)
        global_medians = self.get_global_medians(df, STATIC_STATION_COLUMNS)
        for col in STATIC_STATION_COLUMNS:
            df[col] = fill_by_city_then_global(
                df, col, city_medians.get(col, pd.Series(dtype="float64")), global_medians.get(col, 0.0)
            )
        return df

    def get_city_medians(self, df: pd.DataFrame, columns: Iterable[str]) -> Dict[str, pd.Series]:
        return {c: df.groupby(CITY_COL)[c].median() for c in columns if c in df.columns}

    def get_global_medians(self, df: pd.DataFrame, columns: Iterable[str]) -> Dict[str, float]:
        result: Dict[str, float] = {}
        for c in columns:
            if c in df.columns:
                value = df[c].median()
                result[c] = float(value) if pd.notna(value) else 0.0
        return result

    def fit_artifacts(self, prepared: pd.DataFrame, station_metadata: pd.DataFrame, city_hour_features: pd.DataFrame) -> None:
        self.artifacts = {
            "config": vars(self.config),
            "station_metadata": station_metadata,
            "city_static_medians": self.get_city_medians(station_metadata, STATIC_STATION_COLUMNS),
            "global_static_medians": self.get_global_medians(station_metadata, STATIC_STATION_COLUMNS),
            "city_weather_medians": self.get_city_medians(city_hour_features, WEATHER_COLUMNS),
            "global_weather_medians": self.get_global_medians(city_hour_features, WEATHER_COLUMNS),
            "known_cities": sorted(list(prepared[CITY_COL].dropna().unique())),
        }

    def build_station_hour_dataset(self, rides_df, station_metadata, city_hour_features, include_demand: bool) -> pd.DataFrame:
        keys = [CITY_COL, STATION_COL, HOUR_COL]
        if self.config.build_full_station_hour_grid:
            grid = self.build_active_window_grid(rides_df, station_metadata)
        else:
            grid = rides_df[keys].drop_duplicates().copy()

        if include_demand:
            demand = rides_df.groupby(keys).size().reset_index(name=DEMAND_COL)
            grid = grid.merge(demand, on=keys, how="left")
            grid[DEMAND_COL] = grid[DEMAND_COL].fillna(0).astype("float64")

        grid = grid.merge(station_metadata, on=[CITY_COL, STATION_COL], how="left")
        grid = grid.merge(city_hour_features, on=[CITY_COL, HOUR_COL], how="left")

        grid = self.fill_static_from_artifacts(grid)
        grid = self.fill_weather_from_artifacts(grid)
        grid = self.add_time_features(grid)
        grid = self.finalize_holiday_name(grid)
        grid = self.drop_unused_columns(grid)
        return grid

    def build_active_window_grid(self, rides_df: pd.DataFrame, station_metadata: pd.DataFrame) -> pd.DataFrame:
        """
        Builds station-hour rows only across each station's own observed
        active period in `rides_df`, instead of every station x every hour
        in the city's full range. Avoids phantom zero-demand rows for
        periods before a station existed/was active (the old full-grid
        behavior was comparable in size to the real ride count - e.g. ~1.1M
        extra rows for city1 alone). Stations known from train metadata with
        zero rides in `rides_df` fall back to the city's own observed range,
        so they still get correct zero-demand coverage instead of vanishing.
        """
        station_windows = (
            rides_df.groupby([CITY_COL, STATION_COL])[HOUR_COL]
            .agg(first_hour="min", last_hour="max")
            .reset_index()
        )
        known_stations = station_metadata[[CITY_COL, STATION_COL]].drop_duplicates()
        station_windows = known_stations.merge(station_windows, on=[CITY_COL, STATION_COL], how="left")
        city_bounds = rides_df.groupby(CITY_COL)[HOUR_COL].agg(city_first="min", city_last="max")

        parts: List[pd.DataFrame] = []
        for row in station_windows.itertuples(index=False):
            start, end = row.first_hour, row.last_hour
            if pd.isna(start) or pd.isna(end):
                if row.city not in city_bounds.index:
                    continue
                start, end = city_bounds.loc[row.city, "city_first"], city_bounds.loc[row.city, "city_last"]
                if pd.isna(start) or pd.isna(end):
                    continue
            hours = pd.date_range(start, end, freq="h")
            if len(hours) == 0:
                continue
            parts.append(pd.DataFrame({CITY_COL: row.city, STATION_COL: row.start_station_id, HOUR_COL: hours}))

        if not parts:
            return rides_df[[CITY_COL, STATION_COL, HOUR_COL]].drop_duplicates().copy()

        grid = pd.concat(parts, ignore_index=True)
        self.report.section("Active-window station-hour grid")
        self.report.text(f"Rows in active-window grid: {len(grid)}")
        return grid

    def attach_station_metadata_to_targets(self, df: pd.DataFrame) -> pd.DataFrame:
        station_metadata = self.artifacts.get("station_metadata")
        if station_metadata is None:
            return self.impute_static_columns(df)

        metadata_cols = [CITY_COL, STATION_COL] + [c for c in STATIC_STATION_COLUMNS if c in station_metadata.columns]
        suffix = "__from_train"
        df = df.merge(station_metadata[metadata_cols], on=[CITY_COL, STATION_COL], how="left", suffixes=("", suffix))

        for col in STATIC_STATION_COLUMNS:
            train_col = f"{col}{suffix}"
            if col not in df.columns:
                df[col] = np.nan
            # Flag missingness BEFORE filling from train metadata - this is
            # the one point in the predict-time path where we can still tell
            # whether the target row originally had this value.
            add_missing_flag(df, col, self.config)
            if train_col in df.columns:
                df[col] = df[col].fillna(df[train_col])
                df = df.drop(columns=[train_col])
        return df

    def drop_unused_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        drop_cols = []
        if self.config.drop_distance_meters and "distance_meters" in df.columns:
            drop_cols.append("distance_meters")
        if not self.config.keep_user_type and "user_type" in df.columns:
            drop_cols.append("user_type")
        if not self.config.keep_end_station_id and "end_station_id" in df.columns:
            drop_cols.append("end_station_id")
        for col in ["started_at", "ended_at", "date"]:
            if col in df.columns:
                drop_cols.append(col)
        existing = [c for c in drop_cols if c in df.columns]
        return df.drop(columns=existing) if existing else df

    def finalize_feature_columns(self, df: pd.DataFrame, allow_missing_columns: bool = False) -> pd.DataFrame:
        result = df.copy()
        for col in result.columns:
            if pd.api.types.is_datetime64_any_dtype(result[col]):
                result[col] = result[col].astype("string")

        for col in [CITY_COL, STATION_COL, "holiday_name"]:
            if col in result.columns:
                result[col] = result[col].astype("string").fillna("unknown")

        for col in result.columns:
            if col.endswith("_was_missing") or col in BINARY_COLUMNS:
                result[col] = pd.to_numeric(result[col], errors="coerce").fillna(0).astype("int8")

        for col in result.columns:
            if col in [CITY_COL, STATION_COL, "holiday_name", HOUR_COL]:
                continue
            if col == DEMAND_COL:
                result[col] = pd.to_numeric(result[col], errors="coerce").fillna(0).astype("float64")
                continue
            if pd.api.types.is_object_dtype(result[col]) or pd.api.types.is_string_dtype(result[col]):
                continue
            result[col] = pd.to_numeric(result[col], errors="coerce").fillna(0)

        return result

    def fill_weather_from_artifacts(self, df: pd.DataFrame) -> pd.DataFrame:
        city_medians = self.artifacts.get("city_weather_medians", {})
        global_medians = self.artifacts.get("global_weather_medians", {})
        for col in WEATHER_COLUMNS:
            if col not in df.columns:
                df[col] = np.nan
            add_missing_flag(df, col, self.config)
            if col in WEATHER_EVENT_COLUMNS:
                df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)
            else:
                df[col] = fill_by_city_then_global(
                    df, col, city_medians.get(col, pd.Series(dtype="float64")), global_medians.get(col, 0.0)
                )
        return df

    def fill_static_from_artifacts(self, df: pd.DataFrame) -> pd.DataFrame:
        city_medians = self.artifacts.get("city_static_medians", {})
        global_medians = self.artifacts.get("global_static_medians", {})
        for col in STATIC_STATION_COLUMNS:
            if col not in df.columns:
                df[col] = np.nan
            add_missing_flag(df, col, self.config)
            df[col] = fill_by_city_then_global(
                df, col, city_medians.get(col, pd.Series(dtype="float64")), global_medians.get(col, 0.0)
            )
        return df

    def ensure_fitted(self) -> None:
        if not self.artifacts:
            raise ValueError("Preprocessor is not fitted. Load artifacts or call fit_transform_rides.")


# =============================================================================
# GBM feature layer (fallback hierarchy + LightGBM-facing feature assembly)
# =============================================================================

CALENDAR_NUMERIC = ["hour", "weekday", "weekend", "holiday", "working_day"]
WEATHER_NUMERIC = list(WEATHER_COLUMNS)
STATION_NUMERIC = list(STATIC_STATION_COLUMNS)
CYCLICAL_NUMERIC = ["hour_sin", "hour_cos", "weekday_sin", "weekday_cos"]
# month: computed by BikeDataPreprocessor.add_time_features but previously never
# added to a feature list, so it was silently unused. is_rush_hour: computed
# directly below in build_features since it's a pure function of "hour".
EXTRA_NUMERIC_FEATURES = ["month", "is_rush_hour"]
MISSINGNESS_FLAG_FEATURES = [f"{c}_was_missing" for c in STATIC_STATION_COLUMNS + WEATHER_COLUMNS]

RAW_NUMERIC_FEATURES = (
    CALENDAR_NUMERIC + WEATHER_NUMERIC + STATION_NUMERIC + CYCLICAL_NUMERIC
    + EXTRA_NUMERIC_FEATURES + MISSINGNESS_FLAG_FEATURES
)
CATEGORICAL_COLUMNS = ["city", "holiday_name"]  # GBM-facing categoricals only - NOT station_id, see Gotcha 2
RUSH_HOUR_HOURS = {7, 8, 9, 17, 18, 19}
FALLBACK_FEATURE_NAMES = [
    "station_hour_weekday_avg", "station_overall_avg",
    "city_hour_weekday_avg", "city_overall_avg",
    "global_hour_weekday_avg", "global_mean_avg",
    "station_history_count",
]


def normalize_station_id(s: pd.Series) -> pd.Series:
    """101, 101.0, and '101.0' all become '101' - guarantees train-time and
    predict-time station keys match regardless of how the ID was typed/serialized.
    (Mirrors BikeDataPreprocessor.normalize_station_id_series; kept here too
    since this layer must stay correct even if called standalone.)"""
    raw = s.astype("string").str.strip()
    numeric = pd.to_numeric(raw, errors="coerce")
    is_int_like = numeric.notna() & np.isfinite(numeric) & (numeric % 1 == 0)
    out = raw.copy()
    out.loc[is_int_like] = numeric.loc[is_int_like].astype("int64").astype("string")
    return out.fillna("__missing_station__")


def ensure_columns(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Guarantees every expected column exists, even if the input format omits
    it entirely - creates it as NaN so the fill logic below can populate it,
    instead of a KeyError downstream. Defense-in-depth: BikeDataPreprocessor
    already guarantees this, but this layer must stay correct on its own too."""
    df = df.copy()
    for col in columns:
        if col not in df.columns:
            df[col] = np.nan
    return df


def derive_time_parts(df: pd.DataFrame) -> pd.DataFrame:
    """Fills hour/weekday from target_hour_start or hour_ts when missing."""
    df = df.copy()
    ts = None
    if "target_hour_start" in df.columns:
        ts = pd.to_datetime(df["target_hour_start"], errors="coerce")
    elif "hour_ts" in df.columns:
        ts = pd.to_datetime(df["hour_ts"], errors="coerce")
    if ts is not None:
        df["hour"] = df["hour"].fillna(ts.dt.hour)
        df["weekday"] = df["weekday"].fillna(ts.dt.weekday)
    return df


def compute_feature_fill_values(clean_train_df: pd.DataFrame) -> dict:
    """Train-time medians, reused at predict time for any numeric feature
    that's missing or entirely absent."""
    fills = {}
    for col in RAW_NUMERIC_FEATURES:
        if col in clean_train_df.columns:
            value = pd.to_numeric(clean_train_df[col], errors="coerce").median()
            if pd.notna(value):
                fills[col] = float(value)
    return fills


def _agg(df: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    return df.groupby(keys)["demand"].agg(mean="mean", count="size").reset_index()


def build_fallback_tables(clean_train_df: pd.DataFrame, k: float = 20.0) -> dict:
    """
    Historical fallback hierarchy, computed from TRAIN data only.
    Each level is shrunk toward its parent, weighted by sample size, so
    thin-history stations/cities fall back gracefully instead of overfitting.
    """
    df = clean_train_df.copy()
    df["start_station_id"] = normalize_station_id(df["start_station_id"])
    global_mean = float(df["demand"].mean())

    # City-agnostic, station-agnostic level: "what does demand typically look
    # like at this hour on this weekday, anywhere". This is the strongest
    # fallback available for a station/city never seen in training (city3/city4) -
    # stronger than the flat global_mean because it keeps the time-of-week signal.
    ghw_tbl = _agg(df, ["hour", "weekday"])
    ghw_tbl["shrunk"] = (ghw_tbl["count"] * ghw_tbl["mean"] + k * global_mean) / (ghw_tbl["count"] + k)
    global_hour_weekday = {(r.hour, r.weekday): r.shrunk for r in ghw_tbl.itertuples()}

    city_tbl = _agg(df, ["city"])
    city_tbl["shrunk"] = (city_tbl["count"] * city_tbl["mean"] + k * global_mean) / (city_tbl["count"] + k)
    city_overall = dict(zip(city_tbl["city"], city_tbl["shrunk"]))

    chw_tbl = _agg(df, ["city", "hour", "weekday"])
    chw_tbl["parent"] = chw_tbl["city"].map(city_overall)
    chw_tbl["shrunk"] = (chw_tbl["count"] * chw_tbl["mean"] + k * chw_tbl["parent"]) / (chw_tbl["count"] + k)
    city_hour_weekday = {(r.city, r.hour, r.weekday): r.shrunk for r in chw_tbl.itertuples()}

    st_tbl = _agg(df, ["city", "start_station_id"])
    st_tbl["parent"] = st_tbl["city"].map(city_overall)
    st_tbl["shrunk"] = (st_tbl["count"] * st_tbl["mean"] + k * st_tbl["parent"]) / (st_tbl["count"] + k)
    station_overall = {(r.city, r.start_station_id): r.shrunk for r in st_tbl.itertuples()}
    station_history_count = {(r.city, r.start_station_id): r.count for r in st_tbl.itertuples()}

    shw_tbl = _agg(df, ["city", "start_station_id", "hour", "weekday"])
    shw_tbl["parent"] = [
        station_overall.get((c, s), global_mean)
        for c, s in zip(shw_tbl["city"], shw_tbl["start_station_id"])
    ]
    shw_tbl["shrunk"] = (shw_tbl["count"] * shw_tbl["mean"] + k * shw_tbl["parent"]) / (shw_tbl["count"] + k)
    station_hour_weekday = {(r.city, r.start_station_id, r.hour, r.weekday): r.shrunk for r in shw_tbl.itertuples()}

    return {
        "global_mean": global_mean,
        "global_hour_weekday": global_hour_weekday,
        "city_overall": city_overall,
        "city_hour_weekday": city_hour_weekday,
        "station_overall": station_overall,
        "station_hour_weekday": station_hour_weekday,
        "station_history_count": station_history_count,
    }


def build_features(
    df: pd.DataFrame,
    fallback_tables: dict,
    categorical_categories: dict | None = None,
    feature_fill_values: dict | None = None,
) -> tuple[pd.DataFrame, list[str], dict]:
    """
    Assemble the final numeric feature matrix on top of whatever
    BikeDataPreprocessor produced. Used identically at train time
    (categorical_categories=None -> fit them here) and at predict time
    (categorical_categories + feature_fill_values passed in from
    weights.joblib).

    Unseen station_id/city handling: every fallback lookup below uses
    .map().fillna() chains that terminate in global_mean, which is always
    defined - no KeyError, no leftover NaN, for any station/city never seen
    in training.
    """
    df = ensure_columns(df, RAW_NUMERIC_FEATURES + CATEGORICAL_COLUMNS + ["hour", "weekday"])
    df = derive_time_parts(df)
    df["start_station_id"] = normalize_station_id(df["start_station_id"])
    df["is_rush_hour"] = df["hour"].isin(RUSH_HOUR_HOURS).astype(int)

    fills = feature_fill_values or {}
    for col in RAW_NUMERIC_FEATURES:
        df[col] = pd.to_numeric(df[col], errors="coerce")
        fill_value = fills.get(col)
        if fill_value is None or pd.isna(fill_value):
            fill_value = df[col].median()
        if pd.isna(fill_value):
            fill_value = 0.0
        df[col] = df[col].fillna(fill_value)

    gm = fallback_tables["global_mean"]
    city_key = df["city"]
    station_key = list(zip(df["city"], df["start_station_id"]))
    chw_key = list(zip(df["city"], df["hour"], df["weekday"]))
    shw_key = list(zip(df["city"], df["start_station_id"], df["hour"], df["weekday"]))
    hw_key = list(zip(df["hour"], df["weekday"]))

    # Computed first so city_overall_avg (and everything that falls back to it -
    # city_hour_weekday_avg, station_overall_avg, station_hour_weekday_avg) lands
    # on a time-aware estimate instead of a flat number when the city itself is
    # unseen (city3/city4), without needing a separate per-level fallback chain.
    df["global_hour_weekday_avg"] = (
        pd.Series(hw_key, index=df.index).map(fallback_tables["global_hour_weekday"]).fillna(gm)
    )
    df["city_overall_avg"] = city_key.map(fallback_tables["city_overall"]).fillna(df["global_hour_weekday_avg"])
    df["city_hour_weekday_avg"] = (
        pd.Series(chw_key, index=df.index).map(fallback_tables["city_hour_weekday"]).fillna(df["city_overall_avg"])
    )
    df["station_overall_avg"] = (
        pd.Series(station_key, index=df.index).map(fallback_tables["station_overall"]).fillna(df["city_overall_avg"])
    )
    df["station_hour_weekday_avg"] = (
        pd.Series(shw_key, index=df.index).map(fallback_tables["station_hour_weekday"]).fillna(df["station_overall_avg"])
    )
    df["global_mean_avg"] = gm
    df["station_history_count"] = (
        pd.Series(station_key, index=df.index).map(fallback_tables["station_history_count"]).fillna(0)
    )

    fitting = categorical_categories is None
    if fitting:
        categorical_categories = {}

    for col in CATEGORICAL_COLUMNS:
        if fitting:
            categorical_categories[col] = sorted(df[col].astype(str).unique())
        known = categorical_categories[col]
        as_str = df[col].astype(str)
        df[col] = as_str.where(as_str.isin(known), "__unknown__")
        df[col] = pd.Categorical(df[col], categories=known + ["__unknown__"])

    feature_columns = RAW_NUMERIC_FEATURES + FALLBACK_FEATURE_NAMES + CATEGORICAL_COLUMNS
    return df[feature_columns], feature_columns, categorical_categories


class BikeDemandModel:
    """Required class name. Wraps the real preprocessor + GBM feature layer + LightGBM model."""

    def __init__(self):
        self.artifacts = None
        self.preprocessor: BikeDataPreprocessor | None = None

    def load_artifacts(self, artifacts: dict) -> None:
        self.artifacts = artifacts
        self.preprocessor = BikeDataPreprocessor.from_artifacts(artifacts["preprocessor_artifacts"])

    def predict(self, test_df: pd.DataFrame) -> np.ndarray:
        if self.artifacts is None or self.preprocessor is None:
            raise RuntimeError("Model is not loaded. Call load_artifacts() first.")

        clean = self.preprocessor.transform_target_rows(test_df)
        X, _, _ = build_features(
            clean,
            self.artifacts["fallback_tables"],
            categorical_categories=self.artifacts["categorical_categories"],
            feature_fill_values=self.artifacts["feature_fill_values"],
        )
        X = X[self.artifacts["feature_columns"]]

        preds = self.artifacts["model"].predict(X)
        preds = np.nan_to_num(preds, nan=self.artifacts["fallback_tables"]["global_mean"])
        return np.maximum(preds, 0.0).astype(np.float64)
