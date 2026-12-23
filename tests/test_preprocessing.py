"""Generation, feature, labeling and splitting correctness checks."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from data.generate_data import (
    REQUIRED_COLUMNS,
    SimulationConfig,
    generate_atm_data,
    validate_telemetry,
)
from src.preprocessing import build_features
from tests.conftest import tiny_telemetry


def test_default_generation_schema_and_size(default_run: dict[str, object]) -> None:
    frame = default_run["telemetry"]
    assert isinstance(frame, pd.DataFrame)
    assert frame.shape == (80 * 180, 8)
    assert list(frame.columns) == REQUIRED_COLUMNS
    assert frame["atm_id"].nunique() == 80
    assert not frame.duplicated(["atm_id", "date"]).any()
    assert frame["failure"].dtype == bool
    assert frame["service_event"].dtype == bool
    assert (frame["vibration_mm_s"].dropna() >= 0).all()
    assert (frame["downtime_minutes"] >= 0).all()


def test_generation_is_reproducible_and_seed_sensitive() -> None:
    first = generate_atm_data(SimulationConfig(n_atms=8, n_days=60, seed=42))
    second = generate_atm_data(SimulationConfig(n_atms=8, n_days=60, seed=42))
    changed = generate_atm_data(SimulationConfig(n_atms=8, n_days=60, seed=43))
    pd.testing.assert_frame_equal(first, second)
    assert not first["temperature_c"].equals(changed["temperature_c"])


def test_generation_bounds_and_schema_validation() -> None:
    with pytest.raises(ValueError, match="n_atms"):
        generate_atm_data(SimulationConfig(n_atms=2))
    frame = generate_atm_data(SimulationConfig(n_atms=8, n_days=60))
    with pytest.raises(ValueError, match="Missing telemetry columns"):
        validate_telemetry(frame.drop(columns="failure"))


def test_failure_exactly_seven_days_ahead_is_positive() -> None:
    raw = tiny_telemetry()
    raw.loc[14, "failure"] = True
    features = build_features(raw, include_censored=True)
    day_seven = features[features["date"] == raw.loc[7, "date"]].iloc[0]
    day_six = features[features["date"] == raw.loc[6, "date"]].iloc[0]
    assert day_seven["label"] == 1
    assert day_six["label"] == 0


def test_service_before_future_failure_resets_label() -> None:
    raw = tiny_telemetry()
    raw.loc[12, "service_event"] = True
    raw.loc[14, "failure"] = True
    features = build_features(raw, include_censored=True)
    row = features[features["date"] == raw.loc[7, "date"]].iloc[0]
    assert row["label"] == 0


def test_service_restarts_trailing_feature_window() -> None:
    raw = tiny_telemetry()
    raw.loc[:9, "temperature_c"] = 100.0
    raw.loc[10:, "temperature_c"] = 10.0
    raw.loc[10, "service_event"] = True
    features = build_features(raw, include_censored=True)
    row = features[features["date"] == raw.loc[16, "date"]].iloc[0]
    assert row["temperature_c_mean"] == pytest.approx(10.0)
    assert row["window_observations"] == 7
    assert row["days_since_service"] == 6
    assert not (features["date"] == raw.loc[15, "date"]).any()


def test_censored_seven_day_tail_is_excluded() -> None:
    raw = tiny_telemetry()
    complete = build_features(raw)
    with_censored = build_features(raw, include_censored=True)
    assert complete["date"].max() == raw["date"].max() - pd.Timedelta(days=7)
    assert with_censored["date"].max() == raw["date"].max()
    assert len(with_censored) > len(complete)


def test_rolling_features_do_not_cross_atm_entities() -> None:
    raw = tiny_telemetry(n_atms=2)
    features = build_features(raw)
    means = features.groupby("atm_id")["temperature_c_mean"].unique()
    assert np.allclose(means["ATM-001"], 10.0)
    assert np.allclose(means["ATM-002"], 50.0)


def test_temporal_split_has_full_horizon_embargo(default_run: dict[str, object]) -> None:
    train = default_run["train"]
    test = default_run["test"]
    split_date = default_run["split_date"]
    assert train["date"].max() < split_date - pd.Timedelta(days=7)
    assert test["date"].min() == split_date
    assert set(train["date"]).isdisjoint(set(test["date"]))
