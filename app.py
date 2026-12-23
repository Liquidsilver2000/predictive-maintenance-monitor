"""Predictive Maintenance Monitor — standalone Streamlit application."""

from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st

from data.generate_data import SimulationConfig, generate_atm_data
from src.evaluation import (
    compare_alert_rules,
    evaluate_alert_rule,
    filter_predictions,
    predictions_to_csv,
    settings_to_json,
)
from src.model import (
    add_risk_band,
    apply_alert_rule,
    model_coefficients,
    score_risk_model,
    train_risk_model,
)
from src.preprocessing import (
    FEATURE_COLUMNS,
    FeatureConfig,
    build_features,
    temporal_train_test_split,
)
from src.visualization import (
    comparison_figure,
    distribution_figure,
    risk_grid_figure,
    sensor_trace_figure,
)

DEFAULTS: dict[str, Any] = {
    "seed": 42,
    "dataset_scale": "Default · 80 ATMs × 180 days",
    "threshold_a": 0.35,
    "threshold_b": 0.65,
    "risk_bands": ["Low", "Medium", "High"],
    "selected_atm": "ATM-001",
}
SCALES = {
    "Small · 24 ATMs × 120 days": (24, 120),
    "Default · 80 ATMs × 180 days": (80, 180),
    "Large · 120 ATMs × 240 days": (120, 240),
}
FEATURE_CONFIG = FeatureConfig()


@st.cache_data(show_spinner=False)
def cached_generation(seed: int, n_atms: int, n_days: int) -> pd.DataFrame:
    return generate_atm_data(SimulationConfig(n_atms=n_atms, n_days=n_days, seed=seed))


@st.cache_data(show_spinner=False)
def cached_features(telemetry: pd.DataFrame) -> pd.DataFrame:
    return build_features(telemetry, FEATURE_CONFIG)


@st.cache_resource(show_spinner=False)
def cached_training(
    train: pd.DataFrame, test: pd.DataFrame, seed: int
) -> tuple[Any, pd.DataFrame, pd.DataFrame]:
    model = train_risk_model(train, seed)
    train_scored = score_risk_model(model, train)
    test_scored = add_risk_band(score_risk_model(model, test))
    return model, train_scored, test_scored


def reset_defaults() -> None:
    """Restore data, decisions, filters and selection in one click."""

    st.session_state.clear()
    st.session_state.update(DEFAULTS)


def ensure_state() -> None:
    for key, value in DEFAULTS.items():
        st.session_state.setdefault(key, value)


def settings_payload(
    seed: int,
    scale: str,
    threshold_a: float,
    threshold_b: float,
    baseline_threshold: float,
    split_date: pd.Timestamp,
) -> dict[str, Any]:
    n_atms, n_days = SCALES[scale]
    return {
        "project": "Predictive Maintenance Monitor",
        "synthetic_demonstration": True,
        "seed": seed,
        "n_atms": n_atms,
        "n_days": n_days,
        "feature_window_days": FEATURE_CONFIG.window_days,
        "prediction_horizon_days": FEATURE_CONFIG.horizon_days,
        "minimum_post_reset_history_days": FEATURE_CONFIG.min_history,
        "train_fraction": FEATURE_CONFIG.train_fraction,
        "split_gap_days": FEATURE_CONFIG.gap_days,
        "test_start": split_date.strftime("%Y-%m-%d"),
        "model_threshold_a": threshold_a,
        "model_threshold_b": threshold_b,
        "baseline_error_count_7d_threshold": baseline_threshold,
        "baseline_tuned_on": "training rows only; maximum daily-label F1",
    }


def _grid_selected_atm() -> str | None:
    event = st.session_state.get("fleet_risk_grid")
    if not isinstance(event, dict):
        return None
    selection = event.get("selection", {})
    for point in selection.get("points", []):
        customdata = point.get("customdata")
        if isinstance(customdata, (list, tuple)) and customdata:
            return str(customdata[0])
    return None


def _display_metrics(metrics: pd.DataFrame) -> pd.DataFrame:
    return metrics[
        [
            "rule",
            "threshold",
            "total_failures",
            "detected_failures",
            "missed_failures",
            "event_recall",
            "median_advance_warning_days",
            "alert_episodes",
            "false_alarm_episodes",
            "false_alarms_per_100_operational_days",
        ]
    ].rename(
        columns={
            "rule": "Rule",
            "threshold": "Threshold",
            "total_failures": "Failures",
            "detected_failures": "Detected",
            "missed_failures": "Missed",
            "event_recall": "Event recall",
            "median_advance_warning_days": "Median warning · days",
            "alert_episodes": "Alert episodes",
            "false_alarm_episodes": "False episodes",
            "false_alarms_per_100_operational_days": "False alarms /100 days",
        }
    )


def _scenario_changes(
    seed: int, scale: str, threshold_a: float, threshold_b: float
) -> pd.DataFrame:
    rows = [
        ("Seed", DEFAULTS["seed"], seed),
        ("Dataset scale", DEFAULTS["dataset_scale"], scale),
        ("Model A threshold", DEFAULTS["threshold_a"], threshold_a),
        ("Model B threshold", DEFAULTS["threshold_b"], threshold_b),
    ]
    return pd.DataFrame(
        [
            {
                "Setting": name,
                "Default": str(default),
                "Current": str(current),
                "Changed": default != current,
            }
            for name, default, current in rows
        ]
    )


@st.dialog("Project case study", width="large")
def show_case_study(context: dict[str, Any]) -> None:
    """Native accessible dialog: close control, Escape and focus return."""

    a = context["a"]
    b = context["b"]
    baseline = context["baseline"]
    st.markdown("""<style>
[data-testid="stMainBlockContainer"]{padding-top:3.75rem!important}
.simulation-label{display:inline-flex;align-items:center;width:fit-content;max-width:100%;color:#42DCE8;background:rgba(66,220,232,.08);border:1px solid rgba(66,220,232,.35);border-radius:999px;padding:7px 16px;font-size:11px;line-height:1.4;font-weight:700;letter-spacing:1.25px;text-transform:uppercase;white-space:normal;overflow-wrap:anywhere;margin:0 0 20px}
h1{color:#F8FAFC!important;font-size:clamp(24px,4vw,44px)!important;font-weight:800!important;line-height:1.18!important;margin:0 0 8px!important}
</style>""",unsafe_allow_html=True)
    st.markdown(
        f"""
### Executive summary
This synthetic demonstration asks whether trailing ATM sensor behavior can provide useful
warning of failure within seven days. At the current **Model A threshold of {a.threshold:.0%}**,
{a.detected_failures} of {a.total_failures} eligible test failures were detected, with
{a.false_alarms_per_100_operational_days:.2f} false alarm episodes per 100 operational ATM-days.

### Problem
A maintenance team must decide when to inspect a machine before it fails. The trade-off is not
accuracy alone: earlier detection can reduce missed failures, while a lower threshold can create
more inspection episodes. The viewer can change two alert thresholds and compare them with a
simple error-count rule under the same test dates.

### Data
The fixed sample contains **{context["n_atms"]} fictional ATMs × {context["n_days"]} days**,
generated with seed **{context["seed"]}**. Daily fields are temperature (°C), vibration (mm/s),
error count, service events and downtime (minutes). Wear, measurement noise and predictor
missingness are simulated. Failure and downtime are outcomes, never model predictors.

### Method
Fourteen-day trailing windows restart after service or failure. A label is positive only when a
failure occurs in the next one to seven days before a service reset. Incomplete follow-up tails
and the first six post-reset days are removed. A seven-day embargo separates train and test dates.
Median imputation, standardization and class-balanced logistic regression are fit on training
rows only. The error-count threshold is also tuned on training rows only.

### Measured results
Model A recall is **{a.event_recall:.1%}**; Model B recall is **{b.event_recall:.1%}**; the
baseline recall is **{baseline.event_recall:.1%}**. Median advance warnings are
**{a.median_advance_warning_days:.1f}**, **{b.median_advance_warning_days:.1f}** and
**{baseline.median_advance_warning_days:.1f} days**, respectively. These are measured results
from the current run, not deployment claims.

### Limitations
The simulator determines the relationship between sensors and failures, so these results do not
estimate real-world savings or reliability. Recurring ATMs are evaluated at later dates; no
future or cross-ATM target aggregates are used. Consecutive daily alerts are grouped into
episodes, and a failure is counted once even when several warnings precede it. Failures without
a scored prior window are excluded from event recall.

### Guided experiment
Return to **Scenario comparison**, move Model A or Model B, and inspect the changed-settings
table. Model B currently misses **{b.missed_failures}** eligible failures, a concrete poor-result
case when its higher threshold suppresses warnings. Threshold changes reuse fixed predictions;
only an explicit seed or scale change regenerates the sample.
"""
    )
    if st.button("Close case study", key="close_case_study"):
        st.rerun()


def main() -> None:
    st.set_page_config(
        page_title="Predictive Maintenance Monitor",
        page_icon="◫",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    ensure_state()
    st.markdown(
        """
<style>
:root {
  --navy: #080C16; --panel: #101827; --cyan: #42DCE8;
  --muted: #AAB8CA; --white: #F2F6FA; --line: #1E3B47;
}
html, body, [class*="css"] { font-family: "Segoe UI", Arial, sans-serif; }
.stApp { background: #080C16; color: var(--white); }
.stAppViewContainer { background: radial-gradient(circle at 85% 0%, #0D1B27 0%, #080C16 34%); }
.block-container { max-width: 1540px; padding: 2rem 2.2rem 4rem; }
h1, h2, h3 { color: var(--white); letter-spacing: -0.025em; }
h1 { font-size: clamp(2.1rem, 4vw, 4rem); line-height: 1.05; margin-bottom: 1rem; }
h2 { font-size: 1.55rem; margin-top: 1.1rem; }
h3 { font-size: 1.08rem; }
p, li, label, .stMarkdown { font-size: 16px; line-height: 1.62; }
.stMarkdown p { color: #C5D0DE; }
[data-testid="stSidebar"] { background: rgba(12, 20, 32, .97); border-right: 1px solid var(--line); }
[data-testid="stSidebar"] .block-container { padding: 1.5rem 1.2rem; }
[data-testid="stMetric"] { background: rgba(16, 24, 39, .82); border: 1px solid var(--line); padding: 18px; }
[data-testid="stMetricLabel"] { color: var(--muted); font-family: Consolas, monospace; text-transform: uppercase; letter-spacing: .06em; }
[data-testid="stMetricValue"] { color: var(--white); font-family: Consolas, monospace; }
[data-testid="stMetricDelta"] { font-family: Consolas, monospace; }
[data-testid="stBorderContainer"] { background: rgba(16, 24, 39, .78); border-color: var(--line); }
[data-testid="stTabs"] [data-baseweb="tab-list"] { gap: 4px; border-bottom: 1px solid var(--line); }
[data-testid="stTabs"] button { min-height: 48px; color: var(--muted); }
[data-testid="stTabs"] button[aria-selected="true"] { color: var(--cyan); border-bottom: 2px solid var(--cyan); }
button, [role="button"], input, select { transition: border-color .16s ease, background-color .16s ease; }
button:focus-visible, [role="button"]:focus-visible, input:focus-visible, select:focus-visible,
a:focus-visible { outline: 3px solid var(--cyan) !important; outline-offset: 3px; }
.stButton button, .stDownloadButton button { min-height: 44px; border: 1px solid #2D6670; background: #122532; color: var(--white); }
.stButton button:hover, .stDownloadButton button:hover { border-color: var(--cyan); background: #17333E; }
.stButton button[kind="primary"] { background: var(--cyan); color: #071117; font-weight: 700; }
.eyebrow { font-family: Consolas, monospace; font-size: .78rem; letter-spacing: .15em; color: var(--cyan); text-transform: uppercase; }
.synthetic { display: inline-block; border: 1px solid #2D6670; background: #10242D; padding: 5px 10px; color: #8EE7ED; font-family: Consolas, monospace; font-size: .78rem; }
.first-action { max-width: 72ch; font-size: 1.05rem; color: #C5D0DE; border-left: 2px solid var(--cyan); padding-left: 16px; }
.section-note { color: var(--muted); max-width: 75ch; }
.small-mono { font-family: Consolas, monospace; color: var(--muted); font-size: .82rem; }
[data-testid="stDataFrame"] { border: 1px solid var(--line); }
[data-testid="stDialog"] [role="dialog"] { max-height: 86vh; overflow-y: auto; background: #101827; }
hr { border-color: var(--line); }
@media (max-width: 700px) {
  .block-container { padding: 1.2rem 1rem 3rem; }
  h1 { font-size: 2.2rem; }
  [data-testid="stMetric"] { padding: 14px; }
}
@media (prefers-reduced-motion: reduce) {
  *, *::before, *::after { scroll-behavior: auto !important; transition: none !important; animation: none !important; }
}
</style>
""",
        unsafe_allow_html=True,
    )

    selected_from_grid = _grid_selected_atm()
    if selected_from_grid:
        st.session_state["selected_atm"] = selected_from_grid

    with st.sidebar:
        st.markdown('<div class="eyebrow">Experiment controls</div>', unsafe_allow_html=True)
        st.markdown("### Fixed sample. Flexible decisions.")
        st.caption(
            "Seed or scale changes explicitly regenerate data. Threshold changes reuse model probabilities."
        )
        st.number_input("Random seed", min_value=0, max_value=9999, step=1, key="seed")
        st.selectbox("Dataset scale", options=list(SCALES), key="dataset_scale")
        st.slider("Model A alert threshold", 0.05, 0.95, step=0.05, key="threshold_a")
        st.slider("Model B alert threshold", 0.05, 0.95, step=0.05, key="threshold_b")
        st.multiselect("Risk bands shown", ["Low", "Medium", "High"], key="risk_bands")
        st.button("Reset to default scenario", on_click=reset_defaults, use_container_width=True)
        st.markdown("---")
        st.markdown("**Decision definitions**")
        st.caption(
            "Recall: detected eligible failures ÷ eligible failures. Warning: days from earliest alert to failure. False alarm: an alert episode with no failure in the following seven days."
        )

    seed = int(st.session_state["seed"])
    scale = str(st.session_state["dataset_scale"])
    threshold_a = float(st.session_state["threshold_a"])
    threshold_b = float(st.session_state["threshold_b"])
    n_atms, n_days = SCALES[scale]

    with st.spinner("Preparing the fixed synthetic scenario…"):
        telemetry = cached_generation(seed, n_atms, n_days)
        features = cached_features(telemetry)
        train, test, split_date = temporal_train_test_split(features, FEATURE_CONFIG)
        model, _, scored = cached_training(train, test, seed)

    metrics = compare_alert_rules(
        scored,
        telemetry,
        threshold_a=threshold_a,
        threshold_b=threshold_b,
        baseline_threshold=model.baseline_threshold,
    )
    a_alerted = apply_alert_rule(scored, threshold=threshold_a)
    b_alerted = apply_alert_rule(scored, threshold=threshold_b)
    a_metrics, _, _ = evaluate_alert_rule(
        a_alerted, telemetry, rule_name="Model A", threshold=threshold_a
    )
    b_metrics, b_failures, _ = evaluate_alert_rule(
        b_alerted, telemetry, rule_name="Model B", threshold=threshold_b
    )
    baseline_metrics = metrics.iloc[2]

    settings = settings_payload(
        seed, scale, threshold_a, threshold_b, model.baseline_threshold, split_date
    )
    with st.sidebar:
        st.download_button(
            "Download reproducible settings · JSON",
            data=settings_to_json(settings),
            file_name="predictive_maintenance_settings.json",
            mime="application/json",
            use_container_width=True,
        )

    st.markdown("""<style>
[data-testid="stMainBlockContainer"]{padding-top:3.75rem!important}
.simulation-label{display:inline-flex;align-items:center;width:fit-content;max-width:100%;color:#42DCE8;background:rgba(66,220,232,.08);border:1px solid rgba(66,220,232,.35);border-radius:999px;padding:7px 16px;font-size:11px;line-height:1.4;font-weight:700;letter-spacing:1.25px;text-transform:uppercase;white-space:normal;overflow-wrap:anywhere;margin:0 0 20px}
h1{color:#F8FAFC!important;font-size:clamp(24px,4vw,44px)!important;font-weight:800!important;line-height:1.18!important;margin:0 0 8px!important}
</style>""",unsafe_allow_html=True)
    st.markdown('<div class="simulation-label">SYNTHETIC DEMONSTRATION · EDUCATIONAL SIMULATION</div>', unsafe_allow_html=True)
    st.title("Predictive Maintenance Monitor")
    st.markdown(
        """
**Decision to explore:** which alert threshold catches enough failures without creating
unmanageable inspection noise? Start with the default A/B comparison, then select an ATM
to connect its risk to temperature, vibration, errors and maintenance resets.
"""
    )
    st.markdown(
        '<p class="first-action">First action: compare Model A with Model B below; then use the ATM selector or box-select the fleet grid to inspect one machine.</p>',
        unsafe_allow_html=True,
    )
    if st.button("View Case Study", type="primary"):
        show_case_study(
            {
                "a": a_metrics,
                "b": b_metrics,
                "baseline": baseline_metrics,
                "n_atms": n_atms,
                "n_days": n_days,
                "seed": seed,
            }
        )

    st.markdown("### Test-horizon decision summary")
    st.caption(
        f"Fixed sample: {n_atms} ATMs × {n_days} days · seed {seed} · test dates {split_date.date()} to {test['date'].max().date()} · Model A compared with the error-count baseline"
    )
    kpi1, kpi2, kpi3, kpi4 = st.columns(4)
    kpi1.metric(
        "Event recall",
        f"{a_metrics.event_recall:.1%}",
        f"{a_metrics.event_recall - baseline_metrics['event_recall']:+.1%} vs baseline",
        help="Detected eligible failures divided by all eligible failures in the test horizon.",
    )
    kpi2.metric(
        "Median advance warning",
        f"{a_metrics.median_advance_warning_days:.1f} days",
        f"{a_metrics.median_advance_warning_days - baseline_metrics['median_advance_warning_days']:+.1f} days",
        help="Median days from the earliest alert in a seven-day window to a detected failure.",
    )
    kpi3.metric(
        "False alarms /100 days",
        f"{a_metrics.false_alarms_per_100_operational_days:.2f}",
        f"{a_metrics.false_alarms_per_100_operational_days - baseline_metrics['false_alarms_per_100_operational_days']:+.2f}",
        delta_color="inverse",
        help="False alert episodes per 100 operational ATM-days; lower is better.",
    )
    kpi4.metric(
        "Missed failures",
        f"{a_metrics.missed_failures}",
        f"{a_metrics.missed_failures - int(baseline_metrics['missed_failures']):+d}",
        delta_color="inverse",
        help="Eligible failures without an alert in the previous one to seven days.",
    )

    st.markdown("## Fleet risk → machine evidence")
    st.markdown(
        '<p class="section-note">The grid shows the latest scored risk for each ATM. H/M/L text, hover labels and the table supplement color. The selected ATM is outlined and drives the trace and detail record.</p>',
        unsafe_allow_html=True,
    )
    latest = scored.sort_values("date").groupby("atm_id", as_index=False).tail(1).copy()
    latest["alert_a"] = latest["risk_probability"] >= threshold_a
    latest["alert_b"] = latest["risk_probability"] >= threshold_b
    visible_latest = latest[latest["risk_band"].isin(st.session_state["risk_bands"])]
    atm_options = sorted(latest["atm_id"].tolist())
    if st.session_state["selected_atm"] not in atm_options:
        st.session_state["selected_atm"] = atm_options[0]
    selected_atm = str(st.session_state["selected_atm"])

    grid_column, detail_column = st.columns([1.65, 1], gap="large")
    with grid_column:
        if visible_latest.empty:
            st.info(
                "No ATMs match the selected risk bands. Add a band in the sidebar to restore the grid."
            )
        else:
            st.plotly_chart(
                risk_grid_figure(visible_latest, selected_atm, threshold_a),
                use_container_width=True,
                key="fleet_risk_grid",
                on_select="rerun",
                selection_mode=["box", "lasso"],
                config={"displaylogo": False, "displayModeBar": True},
            )
            st.caption(
                "Interaction: drag a box or lasso around grid markers to select an ATM; the selector at right provides an equivalent keyboard control."
            )
        with st.expander("Fleet grid · table alternative"):
            st.dataframe(
                visible_latest[
                    ["atm_id", "date", "risk_probability", "risk_band", "alert_a", "alert_b"]
                ].sort_values("risk_probability", ascending=False),
                use_container_width=True,
                hide_index=True,
                column_config={
                    "risk_probability": st.column_config.ProgressColumn(
                        "Seven-day risk", min_value=0.0, max_value=1.0, format="percent"
                    )
                },
            )
    with detail_column:
        st.selectbox("Selected ATM", options=atm_options, key="selected_atm")
        selected_atm = str(st.session_state["selected_atm"])
        selected = latest[latest["atm_id"] == selected_atm].iloc[0]
        st.markdown(f"### {selected_atm} · latest scored day")
        st.markdown(
            f"**{selected['risk_probability']:.1%}** seven-day risk · **{selected['risk_band']} band**  \n"
            f"Alert A ({threshold_a:.0%}): **{'ON' if selected['alert_a'] else 'OFF'}**  \n"
            f"Alert B ({threshold_b:.0%}): **{'ON' if selected['alert_b'] else 'OFF'}**"
        )
        selected_raw = telemetry[telemetry["atm_id"] == selected_atm]
        selected_failures = int(selected_raw["failure"].sum())
        selected_services = int(selected_raw["service_event"].sum())
        st.markdown(
            f"Observed full-sample record: **{selected_failures} failures**, "
            f"**{selected_services} service resets**, "
            f"**{selected_raw['downtime_minutes'].sum():,} downtime minutes**."
        )
        st.dataframe(
            selected_raw.tail(7)[
                [
                    "date",
                    "temperature_c",
                    "vibration_mm_s",
                    "error_count",
                    "service_event",
                    "failure",
                ]
            ],
            hide_index=True,
            use_container_width=True,
        )

    st.plotly_chart(
        sensor_trace_figure(telemetry, scored, selected_atm, threshold_a),
        use_container_width=True,
        config={"displaylogo": False, "displayModeBar": True},
    )
    st.caption(
        "Dotted vertical lines mark service resets. Red diamonds mark observed failures; neither field is used as a predictor."
    )

    st.markdown("## Clickable analysis workflow")
    tabs = st.tabs(
        [
            "1 · Inputs",
            "2 · Preparation",
            "3 · Analysis",
            "4 · Evaluation",
            "5 · Scenario comparison",
        ]
    )

    with tabs[0]:
        st.markdown("### Inputs · inspect the actual synthetic records")
        st.markdown(
            "The simulator creates gradual wear, measurement noise, sporadic missing predictors, preventive service and failure-driven downtime. Service occurs before that day's measurements; corrective reset occurs after a failure. The sample stays fixed while decision thresholds change."
        )
        st.dataframe(
            telemetry.head(14),
            use_container_width=True,
            hide_index=True,
            column_config={"date": st.column_config.DateColumn("Date", format="YYYY-MM-DD")},
        )
        quality = pd.DataFrame(
            {
                "Check": [
                    "Rows",
                    "Unique ATMs",
                    "Duplicate ATM-days",
                    "Missing temperature",
                    "Missing vibration",
                    "Missing error count",
                    "Failure events",
                    "Service events",
                ],
                "Value": [
                    len(telemetry),
                    telemetry["atm_id"].nunique(),
                    int(telemetry.duplicated(["atm_id", "date"]).sum()),
                    int(telemetry["temperature_c"].isna().sum()),
                    int(telemetry["vibration_mm_s"].isna().sum()),
                    int(telemetry["error_count"].isna().sum()),
                    int(telemetry["failure"].sum()),
                    int(telemetry["service_event"].sum()),
                ],
            }
        )
        input_left, input_right = st.columns([1, 1.7])
        input_left.dataframe(quality, hide_index=True, use_container_width=True)
        input_right.plotly_chart(distribution_figure(telemetry), use_container_width=True)
        st.info(
            "Quality assumption: missing sensor measurements remain missing during feature construction and are median-imputed inside the training pipeline. No failure or service values are imputed."
        )

    with tabs[1]:
        st.markdown("### Preparation · trailing windows, labels and temporal holdout")
        st.markdown(
            "For each ATM, rolling statistics use only its current and prior rows within a maintenance segment. A service day starts a new segment; the day after failure does too. At least seven post-reset observations are required. A failure exactly seven days ahead is positive; eight days ahead is not. The final seven days per ATM are censored because complete follow-up is unavailable."
        )
        prep_summary = pd.DataFrame(
            {
                "Record": [
                    "Raw ATM-days",
                    "Complete scored rows",
                    "Training rows",
                    "Test rows",
                    "Train dates",
                    "Test dates",
                ],
                "Value": [
                    f"{len(telemetry):,}",
                    f"{len(features):,}",
                    f"{len(train):,}",
                    f"{len(test):,}",
                    f"{train['date'].min().date()} → {train['date'].max().date()}",
                    f"{test['date'].min().date()} → {test['date'].max().date()}",
                ],
            }
        )
        st.dataframe(prep_summary, hide_index=True, use_container_width=True)
        st.dataframe(features.head(12), use_container_width=True, hide_index=True)
        with st.expander(f"Selected transformation · {selected_atm}"):
            st.dataframe(
                features[features["atm_id"] == selected_atm].tail(10)[
                    [
                        "date",
                        "label",
                        "temperature_c_mean",
                        "temperature_c_slope",
                        "vibration_mm_s_mean",
                        "error_count_7d_sum",
                        "days_since_service",
                        "window_observations",
                    ]
                ],
                use_container_width=True,
                hide_index=True,
            )
        st.info(
            "Leakage assumption: recurring ATMs are allowed at later test dates, but rolling windows are ATM-local, no entity target statistics are used, and a seven-day embargo prevents training labels from reaching into the test horizon."
        )

    with tabs[2]:
        st.markdown("### Analysis · fit transformations on training rows only")
        st.markdown(
            "The model is class-balanced logistic regression over median-imputed, standardized trailing features. It estimates additive log-odds rather than learning abrupt interactions; that is a deliberate, inspectable modeling assumption. The baseline uses only the trailing seven-day error sum."
        )
        analysis_left, analysis_right = st.columns([1.3, 1])
        analysis_left.dataframe(
            model_coefficients(model).head(14),
            use_container_width=True,
            hide_index=True,
            column_config={
                "standardized_coefficient": st.column_config.NumberColumn(format="%.4f")
            },
        )
        analysis_right.markdown(
            f"**Training positives:** {int(train['label'].sum()):,} / {len(train):,} rows ({train['label'].mean():.1%})  \n"
            f"**Test positives:** {int(test['label'].sum()):,} / {len(test):,} rows ({test['label'].mean():.1%})  \n"
            f"**Baseline threshold:** ≥ {model.baseline_threshold:.0f} errors in seven days  \n"
            f"**Baseline tuning:** maximum daily-label F1 on training rows only"
        )
        medians = (
            train[FEATURE_COLUMNS]
            .median()
            .rename_axis("Feature")
            .reset_index(name="Training imputation median")
        )
        with st.expander("Actual fitted imputation values"):
            st.dataframe(medians, use_container_width=True, hide_index=True)

    with tabs[3]:
        st.markdown("### Evaluation · identical test conditions for every rule")
        st.markdown(
            "Consecutive alert days form one episode. A failure is detected when at least one alert occurs strictly one to seven days before it, after the latest reset. Multiple warnings still count as one detected failure. False alarms are episodes with no linked failure; their rate uses scored ATM-days with less than 1,440 downtime minutes."
        )
        st.dataframe(
            _display_metrics(metrics),
            use_container_width=True,
            hide_index=True,
            column_config={
                "Event recall": st.column_config.NumberColumn(format="percent"),
                "Threshold": st.column_config.NumberColumn(format="%.2f"),
                "Median warning · days": st.column_config.NumberColumn(format="%.1f"),
                "False alarms /100 days": st.column_config.NumberColumn(format="%.2f"),
            },
        )
        st.plotly_chart(comparison_figure(metrics), use_container_width=True)
        st.markdown("#### Filtered test predictions")
        export_atms = st.multiselect(
            "Optional ATM filter for table and CSV",
            options=atm_options,
            default=[],
            help="Leave empty to include every ATM; sidebar risk bands still apply.",
        )
        filtered = filter_predictions(
            scored,
            risk_bands=list(st.session_state["risk_bands"]),
            atm_ids=export_atms,
        )
        if filtered.empty:
            st.info(
                "No prediction rows match these filters. Clear the ATM filter or add a risk band."
            )
        else:
            st.caption(
                f"Showing up to 250 of {len(filtered):,} matching rows. The CSV contains all matching rows."
            )
            st.dataframe(
                filtered.head(250)[
                    [
                        "atm_id",
                        "date",
                        "label",
                        "risk_probability",
                        "risk_band",
                        "error_count_7d_sum",
                    ]
                ],
                use_container_width=True,
                hide_index=True,
            )
        st.download_button(
            "Download filtered results · CSV",
            data=predictions_to_csv(filtered),
            file_name="predictive_maintenance_filtered_results.csv",
            mime="text/csv",
            disabled=filtered.empty,
        )

    with tabs[4]:
        st.markdown("### Scenario comparison · change decisions, not the sample")
        st.button(
            "Run one-click default scenario", key="default_scenario_main", on_click=reset_defaults
        )
        changes = _scenario_changes(seed, scale, threshold_a, threshold_b)
        changed = changes[changes["Changed"]]
        if changed.empty:
            st.success(
                "No settings changed: this is the default seed, scale and A/B threshold scenario."
            )
        else:
            st.warning(
                "Changed settings: "
                + "; ".join(changed["Setting"].tolist())
                + ". All other default settings remain unchanged."
            )
        st.dataframe(changes, use_container_width=True, hide_index=True)
        st.dataframe(
            _display_metrics(metrics.iloc[:2]),
            use_container_width=True,
            hide_index=True,
            column_config={"Event recall": st.column_config.NumberColumn(format="percent")},
        )
        st.markdown("#### What this means")
        st.markdown(
            f"Model A detected **{a_metrics.detected_failures} of {a_metrics.total_failures}** eligible test failures and produced **{a_metrics.false_alarms_per_100_operational_days:.2f}** false alarm episodes per 100 operational days. Model B detected **{b_metrics.detected_failures} of {b_metrics.total_failures}** at **{b_metrics.false_alarms_per_100_operational_days:.2f}** false alarms per 100 days. Compare both recall and false alarms: a threshold is not better merely because it alerts more often."
        )
        missed = b_failures[~b_failures["detected"]] if not b_failures.empty else pd.DataFrame()
        if not missed.empty:
            example = missed.iloc[0]
            st.markdown("#### A case where the method performs poorly")
            st.markdown(
                f"At the current Model B threshold, **{b_metrics.missed_failures} eligible failures were missed**. One example is **{example['atm_id']} on {example['failure_date'].date()}**: no alert appeared in its usable seven-day window. This shows the operational cost of a stricter threshold, not a claim about real ATM behavior."
            )
            example_raw = telemetry[
                (telemetry["atm_id"] == example["atm_id"])
                & (telemetry["date"] < example["failure_date"])
                & (telemetry["date"] >= example["failure_date"] - pd.Timedelta(days=7))
            ]
            st.dataframe(
                example_raw[
                    [
                        "atm_id",
                        "date",
                        "temperature_c",
                        "vibration_mm_s",
                        "error_count",
                        "service_event",
                        "failure",
                    ]
                ],
                use_container_width=True,
                hide_index=True,
            )
        else:
            st.info(
                "Model B has no missed eligible failures in this scenario. To inspect a poor-result case, raise its threshold and review the missed-failure count and example here."
            )
        st.info(
            "Interpretation boundary: all results describe this synthetic test horizon only. No customer, business-impact, deployment or real-world reliability claim is made."
        )

    st.markdown("---")
    st.markdown(
        '<p class="small-mono">Standalone local project · deterministic seed · no runtime network data · analysis logic independent of Streamlit</p>',
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
