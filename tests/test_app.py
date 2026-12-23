"""Streamlit control, reset and cold-start smoke checks."""

from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_app_opens_populated_without_exception() -> None:
    app = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=120)
    app.run()
    assert not app.exception
    assert app.title[0].value == "Predictive Maintenance Monitor"
    assert len(app.metric) == 4
    assert app.session_state["seed"] == 42
    assert app.session_state["threshold_a"] == 0.35
    labels = [button.label for button in app.button]
    assert "View Case Study" in labels
    assert "Reset to default scenario" in labels


def test_controls_and_reset_restore_default_scenario() -> None:
    app = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=120)
    app.run()
    app.slider(key="threshold_a").set_value(0.75).run()
    assert app.session_state["threshold_a"] == 0.75
    assert not app.exception
    app.number_input(key="seed").set_value(43)
    app.selectbox(key="dataset_scale").set_value("Small · 24 ATMs × 120 days").run()
    assert app.session_state["seed"] == 43
    assert app.session_state["dataset_scale"] == "Small · 24 ATMs × 120 days"
    assert len(app.metric) == 4
    assert not app.exception
    app.button(key="default_scenario_main").click().run()
    assert app.session_state["seed"] == 42
    assert app.session_state["dataset_scale"] == "Default · 80 ATMs × 180 days"
    assert app.session_state["threshold_a"] == 0.35
    assert app.session_state["threshold_b"] == 0.65
    assert app.session_state["selected_atm"] == "ATM-001"
    assert not app.exception
