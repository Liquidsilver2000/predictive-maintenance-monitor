"""Shared deterministic fixtures for the analysis tests."""

from __future__ import annotations

import pandas as pd
import pytest

from data.generate_data import generate_atm_data
from src.model import add_risk_band, score_risk_model, train_risk_model
from src.preprocessing import build_features, temporal_train_test_split


@pytest.fixture(scope="session")
def default_run() -> dict[str, object]:
    telemetry = generate_atm_data()
    features = build_features(telemetry)
    train, test, split_date = temporal_train_test_split(features)
    model = train_risk_model(train, 42)
    scored = add_risk_band(score_risk_model(model, test))
    return {
        "telemetry": telemetry,
        "features": features,
        "train": train,
        "test": test,
        "split_date": split_date,
        "model": model,
        "scored": scored,
    }


def tiny_telemetry(n_days: int = 30, n_atms: int = 1) -> pd.DataFrame:
    dates = pd.date_range("2025-01-01", periods=n_days)
    frames = []
    for atm in range(n_atms):
        frames.append(
            pd.DataFrame(
                {
                    "atm_id": f"ATM-{atm + 1:03d}",
                    "date": dates,
                    "temperature_c": 10.0 + 40.0 * atm,
                    "vibration_mm_s": 1.0,
                    "error_count": 1.0,
                    "service_event": False,
                    "downtime_minutes": 0,
                    "failure": False,
                }
            )
        )
    return pd.concat(frames, ignore_index=True)
