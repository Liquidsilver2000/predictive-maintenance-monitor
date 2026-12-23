"""Episode-level alert evaluation, filtering and export helpers."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from typing import Any

import pandas as pd


@dataclass(frozen=True)
class AlertMetrics:
    rule: str
    threshold: float
    total_failures: int
    detected_failures: int
    missed_failures: int
    event_recall: float
    median_advance_warning_days: float
    alert_episodes: int
    false_alarm_episodes: int
    operational_days: int
    false_alarms_per_100_operational_days: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def alert_episodes(alerts: pd.DataFrame) -> pd.DataFrame:
    """Group consecutive daily alerts into one episode per ATM."""

    columns = ["atm_id", "episode_id", "start_date", "end_date", "alert_days", "dates"]
    if alerts.empty:
        return pd.DataFrame(columns=columns)
    episodes: list[dict[str, Any]] = []
    episode_number = 0
    for atm_id, group in alerts.groupby("atm_id", sort=True):
        group = group.sort_values("date")
        previous_date: pd.Timestamp | None = None
        active: list[pd.Timestamp] = []

        def flush() -> None:
            nonlocal episode_number, active
            if active:
                episode_number += 1
                episodes.append(
                    {
                        "atm_id": atm_id,
                        "episode_id": episode_number,
                        "start_date": active[0],
                        "end_date": active[-1],
                        "alert_days": len(active),
                        "dates": tuple(active),
                    }
                )
                active = []

        for row in group.itertuples():
            date = pd.Timestamp(row.date)
            if not bool(row.alert):
                flush()
                previous_date = date
                continue
            if previous_date is None or (date - previous_date).days != 1:
                flush()
            active.append(date)
            previous_date = date
        flush()
    return pd.DataFrame(episodes, columns=columns)


def _has_future_failure(
    atm_truth: pd.DataFrame,
    alert_dates: tuple[pd.Timestamp, ...],
    horizon: int,
) -> bool:
    for date in alert_dates:
        future = atm_truth[
            (atm_truth["date"] > date) & (atm_truth["date"] <= date + pd.Timedelta(days=horizon))
        ]
        service = future[future["service_event"]]
        failure = future[future["failure"]]
        if failure.empty:
            continue
        first_failure = failure["date"].min()
        first_service = service["date"].min() if not service.empty else pd.Timestamp.max
        if first_failure < first_service:
            return True
    return False


def evaluate_alert_rule(
    scored: pd.DataFrame,
    telemetry: pd.DataFrame,
    *,
    rule_name: str,
    threshold: float,
    horizon: int = 7,
) -> tuple[AlertMetrics, pd.DataFrame, pd.DataFrame]:
    """Evaluate failure recall and false episodes under identical test conditions.

    A failure is eligible only when at least one scored ATM-day exists in its
    preceding seven-day window after the latest reset. Detection uses alert days
    strictly before failure. Multiple warnings for one failure count only once.
    """

    required = {"atm_id", "date", "alert"}
    if not required.issubset(scored.columns):
        raise ValueError(f"Scored data requires {sorted(required)}")
    alerts = scored.sort_values(["atm_id", "date"]).copy()
    alerts["date"] = pd.to_datetime(alerts["date"])
    truth = telemetry.sort_values(["atm_id", "date"]).copy()
    truth["date"] = pd.to_datetime(truth["date"])
    episodes = alert_episodes(alerts)
    failure_records: list[dict[str, Any]] = []

    for atm_id, atm_truth in truth.groupby("atm_id", sort=True):
        atm_scored = alerts[alerts["atm_id"] == atm_id]
        if atm_scored.empty:
            continue
        start = atm_scored["date"].min()
        end = atm_scored["date"].max()
        atm_failures = atm_truth[atm_truth["failure"] & atm_truth["date"].between(start, end)]
        for failure_row in atm_failures.itertuples():
            failure_date = pd.Timestamp(failure_row.date)
            prior_resets = atm_truth[
                (atm_truth["date"] < failure_date)
                & (atm_truth["service_event"] | atm_truth["failure"])
            ]
            last_reset = prior_resets["date"].max() if not prior_resets.empty else pd.Timestamp.min
            window_start = max(failure_date - pd.Timedelta(days=horizon), last_reset)
            candidates = atm_scored[
                (atm_scored["date"] >= window_start)
                & (atm_scored["date"] < failure_date)
                & (atm_scored["date"] > last_reset)
            ]
            if candidates.empty:
                continue
            warning_dates = candidates.loc[candidates["alert"], "date"]
            detected = not warning_dates.empty
            lead = float((failure_date - warning_dates.min()).days) if detected else float("nan")
            failure_records.append(
                {
                    "atm_id": atm_id,
                    "failure_date": failure_date,
                    "detected": detected,
                    "advance_warning_days": lead,
                    "warning_count": int(len(warning_dates)),
                }
            )

    false_alarm_count = 0
    episode_flags: list[dict[str, Any]] = []
    for episode in episodes.itertuples(index=False):
        atm_truth = truth[truth["atm_id"] == episode.atm_id]
        linked = _has_future_failure(atm_truth, tuple(episode.dates), horizon)
        false_alarm_count += int(not linked)
        episode_flags.append(
            {
                "atm_id": episode.atm_id,
                "episode_id": episode.episode_id,
                "start_date": episode.start_date,
                "end_date": episode.end_date,
                "false_alarm": not linked,
            }
        )

    failure_frame = pd.DataFrame(failure_records)
    detected_count = int(failure_frame["detected"].sum()) if not failure_frame.empty else 0
    total = int(len(failure_frame))
    operational = alerts.merge(
        truth[["atm_id", "date", "downtime_minutes"]],
        on=["atm_id", "date"],
        how="left",
        validate="one_to_one",
    )
    operational_days = int((operational["downtime_minutes"] < 1440).sum())
    median_lead = (
        float(failure_frame.loc[failure_frame["detected"], "advance_warning_days"].median())
        if detected_count
        else 0.0
    )
    metrics = AlertMetrics(
        rule=rule_name,
        threshold=float(threshold),
        total_failures=total,
        detected_failures=detected_count,
        missed_failures=total - detected_count,
        event_recall=detected_count / total if total else 0.0,
        median_advance_warning_days=median_lead,
        alert_episodes=int(len(episodes)),
        false_alarm_episodes=false_alarm_count,
        operational_days=operational_days,
        false_alarms_per_100_operational_days=(
            100.0 * false_alarm_count / operational_days if operational_days else 0.0
        ),
    )
    return metrics, failure_frame, pd.DataFrame(episode_flags)


def compare_alert_rules(
    scored: pd.DataFrame,
    telemetry: pd.DataFrame,
    *,
    threshold_a: float,
    threshold_b: float,
    baseline_threshold: float,
) -> pd.DataFrame:
    """Compare two model thresholds with the training-tuned error baseline."""

    rows: list[dict[str, Any]] = []
    for name, threshold, rule in [
        ("Model A", threshold_a, "model"),
        ("Model B", threshold_b, "model"),
        ("Error-count baseline", baseline_threshold, "baseline"),
    ]:
        values = (
            scored["risk_probability"] >= threshold
            if rule == "model"
            else scored["error_count_7d_sum"].fillna(0) >= threshold
        )
        alerted = scored.copy()
        alerted["alert"] = values
        metrics, _, _ = evaluate_alert_rule(alerted, telemetry, rule_name=name, threshold=threshold)
        rows.append(metrics.to_dict())
    return pd.DataFrame(rows)


def filter_predictions(
    predictions: pd.DataFrame,
    *,
    risk_bands: list[str] | None = None,
    atm_ids: list[str] | None = None,
) -> pd.DataFrame:
    """Filter evaluation rows for the table and its matching CSV export."""

    output = predictions
    if risk_bands:
        output = output[output["risk_band"].isin(risk_bands)]
    if atm_ids:
        output = output[output["atm_id"].isin(atm_ids)]
    return output.sort_values(["date", "atm_id"]).reset_index(drop=True)


def predictions_to_csv(predictions: pd.DataFrame) -> str:
    """Serialize a stable, documented set of evaluation fields."""

    columns = [
        "atm_id",
        "date",
        "label",
        "risk_probability",
        "risk_band",
        "error_count_7d_sum",
    ]
    output = predictions[columns].copy()
    output["date"] = pd.to_datetime(output["date"]).dt.strftime("%Y-%m-%d")
    output["risk_probability"] = output["risk_probability"].round(6)
    return output.to_csv(index=False)


def settings_to_json(settings: dict[str, Any]) -> str:
    """Create reproducible, human-readable settings JSON."""

    return json.dumps(settings, indent=2, sort_keys=True) + "\n"
