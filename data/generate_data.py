"""Deterministic synthetic ATM telemetry generation.

The simulator creates fictional data only. Failure and downtime are outcome fields;
the modeling pipeline never uses them as predictors.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

REQUIRED_COLUMNS = [
    "atm_id",
    "date",
    "temperature_c",
    "vibration_mm_s",
    "error_count",
    "service_event",
    "downtime_minutes",
    "failure",
]


@dataclass(frozen=True)
class SimulationConfig:
    """Bounded settings for the synthetic fleet."""

    n_atms: int = 80
    n_days: int = 180
    seed: int = 42
    start_date: str = "2025-01-01"

    def validate(self) -> None:
        if not 8 <= self.n_atms <= 200:
            raise ValueError("n_atms must be between 8 and 200")
        if not 60 <= self.n_days <= 365:
            raise ValueError("n_days must be between 60 and 365")
        if not 0 <= self.seed <= 9999:
            raise ValueError("seed must be between 0 and 9999")
        pd.Timestamp(self.start_date)

    def to_dict(self) -> dict[str, int | str]:
        return asdict(self)


def generate_atm_data(config: SimulationConfig = SimulationConfig()) -> pd.DataFrame:
    """Generate daily ATM telemetry with wear, maintenance, failures and noise.

    Service is performed before that day's measurements and resets latent wear.
    A failure causes corrective resetting before the following day. Predictor
    missingness is introduced only after outcomes have been simulated.
    """

    config.validate()
    rng = np.random.default_rng(config.seed)
    dates = pd.date_range(config.start_date, periods=config.n_days, freq="D")
    records: list[dict[str, object]] = []

    for atm_number in range(1, config.n_atms + 1):
        atm_id = f"ATM-{atm_number:03d}"
        wear = float(rng.uniform(0.04, 0.32))
        baseline_temp = float(rng.uniform(24.0, 30.0))
        baseline_vibration = float(rng.uniform(0.7, 1.5))
        failure_yesterday = False

        for day_number, date in enumerate(dates):
            if failure_yesterday:
                wear = float(rng.uniform(0.025, 0.09))
                failure_yesterday = False

            service_probability = 0.004 + (0.035 if wear > 0.82 else 0.0)
            service = bool(rng.random() < service_probability)
            if service:
                wear = float(rng.uniform(0.02, 0.08))

            seasonal = 1.8 * np.sin(2 * np.pi * day_number / 45.0)
            temperature = baseline_temp + seasonal + 10.5 * wear + float(rng.normal(0.0, 1.15))
            vibration = max(
                0.15,
                baseline_vibration + 4.4 * wear + float(rng.normal(0.0, 0.32)),
            )
            error_rate = max(0.08, 0.35 + 5.2 * wear + max(temperature - 36.0, 0.0) * 0.22)
            error_count = int(rng.poisson(error_rate))

            failure_probability = (
                0.0007
                + 0.052 * wear**3
                + 0.0025 * error_count
                + 0.005 * max(temperature - 38.0, 0.0)
            )
            failure = bool(rng.random() < min(failure_probability, 0.32))
            if failure:
                downtime = int(rng.integers(180, 721))
                failure_yesterday = True
                wear = float(rng.uniform(0.025, 0.09))
            else:
                downtime = int(rng.integers(0, 16)) if rng.random() < 0.06 else 0
                wear = min(
                    1.25, wear + 0.0022 + 0.00045 * error_count + float(rng.uniform(0, 0.0014))
                )

            records.append(
                {
                    "atm_id": atm_id,
                    "date": date,
                    "temperature_c": round(temperature, 3),
                    "vibration_mm_s": round(vibration, 3),
                    "error_count": error_count,
                    "service_event": service,
                    "downtime_minutes": downtime,
                    "failure": failure,
                }
            )

    frame = pd.DataFrame.from_records(records)
    missing_rates = {
        "temperature_c": 0.010,
        "vibration_mm_s": 0.010,
        "error_count": 0.004,
    }
    for column, rate in missing_rates.items():
        mask = rng.random(len(frame)) < rate
        frame.loc[mask, column] = np.nan

    frame["error_count"] = frame["error_count"].astype(float)
    frame["service_event"] = frame["service_event"].astype(bool)
    frame["failure"] = frame["failure"].astype(bool)
    frame["downtime_minutes"] = frame["downtime_minutes"].astype(int)
    return frame[REQUIRED_COLUMNS].sort_values(["atm_id", "date"]).reset_index(drop=True)


def validate_telemetry(frame: pd.DataFrame) -> None:
    """Raise a useful error when required telemetry fields are absent or invalid."""

    missing = set(REQUIRED_COLUMNS) - set(frame.columns)
    if missing:
        raise ValueError(f"Missing telemetry columns: {sorted(missing)}")
    if frame.empty:
        raise ValueError("Telemetry must contain at least one row")
    if frame.duplicated(["atm_id", "date"]).any():
        raise ValueError("atm_id and date must uniquely identify a row")
    if frame[["service_event", "failure"]].isna().any().any():
        raise ValueError("service_event and failure cannot be missing")
