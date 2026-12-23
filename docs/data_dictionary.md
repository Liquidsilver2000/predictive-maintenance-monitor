# Data dictionary

## Raw telemetry: `data/generate_data.py`

One row represents one fictional ATM on one daily date.

| Field | Type | Units / values | Description |
|---|---|---|---|
| `atm_id` | string | `ATM-001` … | Stable fictional machine identifier. |
| `date` | datetime64 | daily timestamp | Observation date; unique with `atm_id`. |
| `temperature_c` | float, nullable | °C | Noisy daily temperature measurement. |
| `vibration_mm_s` | float, nullable | mm/s | Noisy daily vibration measurement; nonnegative. |
| `error_count` | float, nullable | errors/day | Poisson-generated daily error count; float only to represent missing values. |
| `service_event` | boolean | true/false | Preventive service performed before that day's measurements. |
| `downtime_minutes` | integer | minutes/day | Outcome field; high after failure, otherwise occasional short downtime. Never a predictor. |
| `failure` | boolean | true/false | Simulator outcome truth. Never a predictor. |

## Engineered features: `src/preprocessing.py`

All rolling features are ATM-local and use the current and prior rows in the current maintenance segment.

| Field | Units / values | Description |
|---|---|---|
| `label` | 0 or 1 | Failure in the next 1–7 days before a future service reset. |
| `followup_complete` | boolean | Whether all seven future dates exist; incomplete tails are excluded by default. |
| `temperature_c_mean`, `temperature_c_std`, `temperature_c_last` | °C | Trailing 14-day mean, sample standard deviation and current value. |
| `temperature_c_slope` | °C/day | Least-squares slope over available finite values in the trailing window. |
| `temperature_c_missing_pct` | 0–1 fraction | Missing-value fraction in the trailing window. |
| `vibration_mm_s_mean`, `vibration_mm_s_std`, `vibration_mm_s_last` | mm/s | Trailing 14-day vibration summaries. |
| `vibration_mm_s_slope` | (mm/s)/day | Trailing least-squares vibration slope. |
| `vibration_mm_s_missing_pct` | 0–1 fraction | Missing vibration fraction. |
| `error_count_7d_sum` | errors/7 days | Baseline and model feature; sums available daily counts. |
| `error_count_14d_sum` | errors/14 days | Trailing error sum over the model window. |
| `error_count_mean`, `error_count_last` | errors/day | Trailing mean and current daily count. |
| `error_count_max` | errors/day | Trailing maximum daily count. |
| `error_count_missing_pct` | 0–1 fraction | Missing error-count fraction. |
| `service_events_14d` | events/14 days | Service count within the current segment's trailing window. |
| `days_since_service` | days | Days since the latest actual service, zero on service day. |
| `window_observations` | days | Number of observations in the segment, capped at 14. |
| `risk_probability` | 0–1 probability | Fixed logistic-model score added after prediction. |
| `risk_band` | Low / Medium / High | Probability band: Low <0.33, Medium 0.33–<0.66, High ≥0.66. |
| `alert` | boolean | Threshold-dependent decision added during evaluation. |
| `alert_threshold` | numeric | Threshold used for the current rule. |
| `rule` | model / baseline | Decision rule type. |

## Filtered CSV export

The CSV includes `atm_id`, ISO `date`, `label`, `risk_probability` rounded to six decimals, `risk_band`, and `error_count_7d_sum`. It contains exactly the rows matching the selected risk bands and optional ATM filter, not merely the 250-row screen preview.

## Settings JSON export

The JSON records the seed, ATM count, day count, feature window, horizon, minimum history, train fraction, split gap, test start, both model thresholds, baseline threshold and baseline tuning rule. It contains no local paths or credentials.
