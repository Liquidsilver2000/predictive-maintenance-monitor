"""Model, event metric, baseline and export checks."""

from __future__ import annotations

import io
import json

import pandas as pd
import pytest

from src.evaluation import (
    alert_episodes,
    compare_alert_rules,
    evaluate_alert_rule,
    filter_predictions,
    predictions_to_csv,
    settings_to_json,
)
from src.model import apply_alert_rule
from tests.conftest import tiny_telemetry


def test_fixed_predictions_survive_threshold_changes(default_run: dict[str, object]) -> None:
    scored = default_run["scored"]
    low = apply_alert_rule(scored, threshold=0.25)
    high = apply_alert_rule(scored, threshold=0.75)
    pd.testing.assert_series_equal(low["risk_probability"], high["risk_probability"])
    assert low["alert"].sum() >= high["alert"].sum()


def test_baseline_is_training_tuned_and_uses_error_rule(default_run: dict[str, object]) -> None:
    model = default_run["model"]
    scored = default_run["scored"]
    baseline = apply_alert_rule(scored, threshold=model.baseline_threshold, rule="baseline")
    expected = scored["error_count_7d_sum"].fillna(0) >= model.baseline_threshold
    pd.testing.assert_series_equal(baseline["alert"], expected, check_names=False)
    assert model.baseline_threshold > 0


def test_alert_episodes_stop_on_non_alert_day() -> None:
    dates = pd.date_range("2025-01-01", periods=5)
    frame = pd.DataFrame(
        {"atm_id": "ATM-001", "date": dates, "alert": [True, True, False, True, True]}
    )
    episodes = alert_episodes(frame)
    assert len(episodes) == 2
    assert episodes["alert_days"].tolist() == [2, 2]


def test_multiple_warnings_count_failure_once() -> None:
    raw = tiny_telemetry(n_days=20)
    raw.loc[10, "failure"] = True
    scored = raw.loc[3:15, ["atm_id", "date"]].copy()
    scored["alert"] = [True] * 7 + [False] * 6
    metrics, failures, _ = evaluate_alert_rule(scored, raw, rule_name="test", threshold=0.5)
    assert metrics.total_failures == 1
    assert metrics.detected_failures == 1
    assert metrics.event_recall == 1.0
    assert metrics.median_advance_warning_days == 7
    assert failures.iloc[0]["warning_count"] == 7


def test_false_alarm_rate_uses_episodes_and_operational_days() -> None:
    raw = tiny_telemetry(n_days=10)
    scored = raw[["atm_id", "date"]].copy()
    scored["alert"] = [True, True, False, False, False, False, False, False, False, False]
    metrics, _, episodes = evaluate_alert_rule(scored, raw, rule_name="test", threshold=0.5)
    assert metrics.alert_episodes == 1
    assert metrics.false_alarm_episodes == 1
    assert metrics.operational_days == 10
    assert metrics.false_alarms_per_100_operational_days == 10.0
    assert episodes["false_alarm"].tolist() == [True]


def test_missed_failure_is_explicit() -> None:
    raw = tiny_telemetry(n_days=20)
    raw.loc[10, "failure"] = True
    scored = raw.loc[3:15, ["atm_id", "date"]].copy()
    scored["alert"] = False
    metrics, _, _ = evaluate_alert_rule(scored, raw, rule_name="test", threshold=0.5)
    assert metrics.total_failures == 1
    assert metrics.missed_failures == 1
    assert metrics.event_recall == 0.0


def test_default_metrics_match_independent_failure_arithmetic(
    default_run: dict[str, object],
) -> None:
    scored = default_run["scored"]
    telemetry = default_run["telemetry"]
    model = default_run["model"]
    comparison = compare_alert_rules(
        scored,
        telemetry,
        threshold_a=0.35,
        threshold_b=0.65,
        baseline_threshold=model.baseline_threshold,
    )
    assert list(comparison["rule"]) == ["Model A", "Model B", "Error-count baseline"]
    for row in comparison.itertuples():
        assert row.total_failures == 30
        assert row.detected_failures + row.missed_failures == row.total_failures
        expected = row.detected_failures / row.total_failures
        assert row.event_recall == pytest.approx(expected)
        expected_false_rate = 100 * row.false_alarm_episodes / row.operational_days
        assert row.false_alarms_per_100_operational_days == pytest.approx(expected_false_rate)


def test_filter_csv_and_json_exports(default_run: dict[str, object]) -> None:
    scored = default_run["scored"]
    one_atm = sorted(scored["atm_id"].unique())[0]
    filtered = filter_predictions(scored, risk_bands=["High"], atm_ids=[one_atm])
    csv = predictions_to_csv(filtered)
    restored = pd.read_csv(io.StringIO(csv))
    assert len(restored) == len(filtered)
    assert set(restored["atm_id"]) <= {one_atm}
    assert set(restored["risk_band"]) <= {"High"}
    settings = json.loads(settings_to_json({"seed": 42, "threshold": 0.35}))
    assert settings == {"seed": 42, "threshold": 0.35}
