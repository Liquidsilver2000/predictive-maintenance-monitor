"""Leakage-aware feature construction and temporal splitting."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from data.generate_data import validate_telemetry


@dataclass(frozen=True)
class FeatureConfig:
    window_days: int = 14
    horizon_days: int = 7
    min_history: int = 7
    train_fraction: float = 2 / 3
    gap_days: int = 7

    def validate(self) -> None:
        if self.window_days < self.min_history or self.min_history < 2:
            raise ValueError("window_days must be >= min_history >= 2")
        if self.horizon_days != 7:
            raise ValueError("This project defines a seven-day prediction horizon")
        if not 0.5 <= self.train_fraction <= 0.8:
            raise ValueError("train_fraction must be between 0.5 and 0.8")
        if self.gap_days < self.horizon_days:
            raise ValueError("The split gap must cover the complete label horizon")


FEATURE_COLUMNS = [
    "temperature_c_mean",
    "temperature_c_std",
    "temperature_c_last",
    "temperature_c_slope",
    "temperature_c_missing_pct",
    "vibration_mm_s_mean",
    "vibration_mm_s_std",
    "vibration_mm_s_last",
    "vibration_mm_s_slope",
    "vibration_mm_s_missing_pct",
    "error_count_7d_sum",
    "error_count_14d_sum",
    "error_count_mean",
    "error_count_max",
    "error_count_last",
    "error_count_missing_pct",
    "service_events_14d",
    "days_since_service",
    "window_observations",
]


def _slope(values: np.ndarray) -> float:
    finite = np.isfinite(values)
    if finite.sum() < 2:
        return 0.0
    x = np.arange(len(values), dtype=float)[finite]
    y = values[finite]
    return float(np.polyfit(x, y, 1)[0])


def _segment_features(segment: pd.DataFrame, config: FeatureConfig) -> pd.DataFrame:
    result = segment[["atm_id", "date"]].copy()
    sensors = ["temperature_c", "vibration_mm_s", "error_count"]
    for column in sensors:
        rolling = segment[column].rolling(config.window_days, min_periods=1)
        result[f"{column}_mean"] = rolling.mean().to_numpy()
        result[f"{column}_std"] = rolling.std().fillna(0.0).to_numpy()
        result[f"{column}_last"] = segment[column].to_numpy()
        result[f"{column}_slope"] = rolling.apply(_slope, raw=True).to_numpy()
        missing = segment[column].isna().astype(float)
        result[f"{column}_missing_pct"] = (
            missing.rolling(config.window_days, min_periods=1).mean().to_numpy()
        )

    result["error_count_7d_sum"] = segment["error_count"].rolling(7, min_periods=1).sum().to_numpy()
    result["error_count_14d_sum"] = (
        segment["error_count"].rolling(config.window_days, min_periods=1).sum().to_numpy()
    )
    result["error_count_max"] = (
        segment["error_count"].rolling(config.window_days, min_periods=1).max().to_numpy()
    )
    result["service_events_14d"] = (
        segment["service_event"]
        .astype(int)
        .rolling(config.window_days, min_periods=1)
        .sum()
        .to_numpy()
    )
    result["window_observations"] = np.minimum(np.arange(1, len(segment) + 1), config.window_days)
    return result


def _labels_for_atm(atm: pd.DataFrame, horizon: int) -> tuple[np.ndarray, np.ndarray]:
    failures = atm["failure"].to_numpy(dtype=bool)
    services = atm["service_event"].to_numpy(dtype=bool)
    labels = np.zeros(len(atm), dtype=int)
    complete = np.zeros(len(atm), dtype=bool)

    for index in range(len(atm)):
        end = index + horizon + 1
        if end > len(atm):
            continue
        complete[index] = True
        future_failures = np.flatnonzero(failures[index + 1 : end])
        future_services = np.flatnonzero(services[index + 1 : end])
        if not len(future_failures):
            continue
        first_failure = int(future_failures[0])
        first_service = int(future_services[0]) if len(future_services) else horizon + 1
        labels[index] = int(first_failure < first_service)
    return labels, complete


def build_features(
    telemetry: pd.DataFrame,
    config: FeatureConfig = FeatureConfig(),
    *,
    include_censored: bool = False,
) -> pd.DataFrame:
    """Build grouped trailing features and a seven-day-ahead binary label.

    Windows restart on a service day and after a failure. Rows with insufficient
    post-reset history, a failure on the current day, or incomplete follow-up are
    excluded by default. A future service before a failure makes the label zero.
    """

    config.validate()
    validate_telemetry(telemetry)
    if config.window_days != 14:
        raise ValueError("The documented baseline uses the fixed 14-day feature window")
    source = telemetry.sort_values(["atm_id", "date"]).reset_index(drop=True)
    pieces: list[pd.DataFrame] = []

    for _, atm in source.groupby("atm_id", sort=True):
        atm = atm.copy().reset_index(drop=True)
        atm["_segment"] = (
            atm["service_event"] | atm["failure"].shift(1, fill_value=False).astype(bool)
        ).cumsum()
        labels, complete = _labels_for_atm(atm, config.horizon_days)
        atm_frames: list[pd.DataFrame] = []
        for _, segment in atm.groupby("_segment", sort=False):
            source_indexes = segment.index.to_numpy()
            segment = segment.reset_index(drop=True)
            features = _segment_features(segment, config)
            features["_source_index"] = source_indexes
            features["_segment_position"] = np.arange(1, len(segment) + 1)
            features["_days_since_service"] = np.arange(0, len(segment))
            atm_frames.append(features)
        engineered = pd.concat(atm_frames, ignore_index=True).sort_values("_source_index")
        engineered["label"] = labels
        engineered["followup_complete"] = complete
        engineered["_current_failure"] = atm["failure"].to_numpy(dtype=bool)
        pieces.append(engineered)

    output = pd.concat(pieces, ignore_index=True)
    # Service starts a segment, whereas a failure starts a new segment next day.
    # Derive days since actual service separately from the segment-local counter.
    output["days_since_service"] = 0
    for atm_id, indexes in output.groupby("atm_id").groups.items():
        atm_source = source[source["atm_id"] == atm_id].reset_index(drop=True)
        last_service = 0
        days: list[int] = []
        for i, row in atm_source.iterrows():
            if row["service_event"]:
                last_service = i
            days.append(i - last_service)
        output.loc[indexes, "days_since_service"] = days

    keep = (output["_segment_position"] >= config.min_history) & ~output["_current_failure"]
    if not include_censored:
        keep &= output["followup_complete"]
    output = output.loc[keep].copy()
    output["label"] = output["label"].astype(int)
    columns = ["atm_id", "date", "label", "followup_complete", *FEATURE_COLUMNS]
    return output[columns].sort_values(["date", "atm_id"]).reset_index(drop=True)


def temporal_train_test_split(
    features: pd.DataFrame,
    config: FeatureConfig = FeatureConfig(),
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Timestamp]:
    """Split by date with a seven-day embargo before the test horizon."""

    if features.empty:
        raise ValueError("No complete feature rows are available")
    dates = np.array(sorted(pd.to_datetime(features["date"].unique())))
    split_position = int(len(dates) * config.train_fraction)
    if split_position <= 0 or split_position >= len(dates):
        raise ValueError("Not enough distinct dates for a temporal split")
    split_date = pd.Timestamp(dates[split_position])
    train_end = split_date - pd.Timedelta(days=config.gap_days)
    train = features[features["date"] < train_end].copy()
    test = features[features["date"] >= split_date].copy()
    if train.empty or test.empty:
        raise ValueError("Temporal split produced an empty train or test set")
    if train["label"].nunique() < 2:
        raise ValueError("Training data must contain both outcome classes")
    return (
        train.sort_values(["date", "atm_id"]).reset_index(drop=True),
        test.sort_values(["date", "atm_id"]).reset_index(drop=True),
        split_date,
    )
