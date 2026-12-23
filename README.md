# Predictive Maintenance Monitor

**Which alert threshold catches enough ATM failures within seven days without creating too much inspection noise?**

This standalone Streamlit project simulates a fictional ATM fleet, builds leakage-safe trailing-window features, and compares two model alert thresholds with a training-tuned error-count baseline. Open the app directly to the populated default scenario, move the Model A/B thresholds, and inspect how event recall, advance warning, missed failures and false alarms change. Select an ATM to connect the fleet risk grid to its sensor traces and maintenance history.

**Synthetic demonstration only.** No customers, deployment history, business impact or real-world reliability is claimed. The app uses no runtime network data, keys, remote fonts or map tiles.

![Populated predictive maintenance dashboard](assets/screenshots/dashboard.png)

## Guided experiment

1. Keep the default seed **42** and **80 ATMs × 180 days** sample.
2. Compare **Model A = 0.35** with **Model B = 0.65**.
3. Open **Scenario comparison** to see which settings changed and read a measured poor-result case.
4. Select an ATM or box/lasso-select the fleet grid to inspect its coordinated traces and detail record.
5. Download the filtered test predictions as CSV and all reproducible settings as JSON.
6. Use **Reset to default scenario** to restore data, thresholds, filters, selection and metrics.

Threshold changes reuse fixed model probabilities. Changing seed or dataset scale explicitly regenerates the sample; every costly stage is cached with its relevant inputs.

![Default threshold experiment and missed-failure example](assets/screenshots/experiment.png)

## Reproducible default findings

Measured with Python 3.11.2, seed 42, a 14-day feature window, seven-day prediction horizon, two-thirds temporal split and seven-day embargo. Test dates are **2025-04-28 through 2025-06-22**, with **4,113 scored test rows** and **30 eligible failures**. The baseline threshold of **21 errors in seven days** was tuned on training rows only.

| Rule | Threshold | Detected / eligible | Event recall | Median advance warning | Missed failures | False alarm episodes /100 operational days |
|---|---:|---:|---:|---:|---:|---:|
| Model A | 0.35 | 30 / 30 | 100.0% | 7.0 days | 0 | 3.0635 |
| Model B | 0.65 | 17 / 30 | 56.7% | 7.0 days | 13 | 3.0635 |
| Error-count baseline | 21 errors | 14 / 30 | 46.7% | 7.0 days | 16 | 1.4588 |

One concrete trade-off: Model A detects all 30 eligible failures but produces more false alarms per 100 operational days than the baseline. Model B misses 13 eligible failures; the app displays one actual missed ATM/date and its preceding sensor records. These are measurements from this synthetic holdout, not expected operational outcomes.

## Workflow

```mermaid
flowchart LR
    A[Deterministic ATM simulator] --> B[ATM-local trailing windows]
    B --> C[Seven-day labels and censored-tail removal]
    C --> D[Temporal split with seven-day embargo]
    D --> E[Training-only imputation, scaling and logistic regression]
    D --> F[Training-tuned error-count baseline]
    E --> G[Fixed test probabilities]
    F --> H[Identical episode evaluation]
    G --> H
    G --> I[Model A / Model B threshold decisions]
    I --> H
    H --> J[Fleet grid, sensor traces, comparison, CSV and JSON]
```

Every workflow tab exposes actual records or calculations: raw samples and quality checks, engineered features and split dates, fitted coefficients and imputation values, evaluation metrics and filtered predictions, then scenario changes and interpretation. See [methodology and metric definitions](docs/methodology.md) and the [field-level data dictionary](docs/data_dictionary.md).

## Run locally

### PowerShell · Windows

From the parent folder containing `predictive-maintenance-monitor`:

```powershell
cd predictive-maintenance-monitor
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Open the local URL printed by Streamlit, normally `http://localhost:8501`.

### Bash · Linux / macOS

```bash
cd predictive-maintenance-monitor
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

The project targets Python 3.11 on Windows and Linux, CPU only. Dependencies are pinned in `requirements.txt`; the delivered verification used a fresh isolated Python 3.11.2 installation on Linux.

## Verify

Install development dependencies, then run all checks:

### PowerShell

```powershell
python -m pip install -r requirements-dev.txt
python -m pip check
python -m pytest -q
python -m ruff check .
python -m jupyter nbconvert --to notebook --execute --inplace notebooks/exploratory_analysis.ipynb --ExecutePreprocessor.timeout=180
python -m streamlit run app.py
```

### Bash

```bash
python -m pip install -r requirements-dev.txt
python -m pip check
python -m pytest -q
python -m ruff check .
python -m jupyter nbconvert --to notebook --execute --inplace notebooks/exploratory_analysis.ipynb --ExecutePreprocessor.timeout=180
python -m streamlit run app.py
```

Delivered verification results:

- Fresh isolated installation and `pip check`: passed; no broken requirements.
- Pytest: **19 passed**, including the exact-seven-day label, service reset, censored tail, single-failure counting, baseline, metrics, controls, reset, exports and app cold start.
- Ruff: passed.
- Notebook: executed in place from a fresh kernel; its first code cell supports starting in either the project root or `notebooks/`.
- Live Chromium exercise: threshold change, explicit changed-settings message, one-click reset, shared ATM selection, CSV/JSON downloads and independent row-count/settings read-back passed.
- Case-study dialog: required sections present, scrollable, Escape closes, and focus returns to the trigger.
- Layout: no horizontal page overflow at 375, 768, 1024 or 1440 pixels; KPI and content columns stack on narrow screens; table alternatives are available.
- Browser console: zero errors and zero warnings during the final checks; inspected requests returned HTTP 200.
- Windows launch commands are supplied but were not executed on a Windows host.

## Project guide

```text
predictive-maintenance-monitor/
├── app.py                              # Streamlit experience and cached orchestration
├── .streamlit/config.toml              # Local dark operations theme
├── data/
│   ├── generate_data.py                # Deterministic fictional telemetry generator
│   └── __init__.py
├── src/
│   ├── preprocessing.py                # Trailing features, labels and temporal split
│   ├── model.py                        # Logistic model, baseline and fixed scoring
│   ├── evaluation.py                   # Episodes, event metrics, filters and exports
│   ├── visualization.py                # Reusable Plotly figures
│   └── __init__.py
├── notebooks/
│   └── exploratory_analysis.ipynb      # Executed analysis using the same local functions
├── tests/                              # 19 pytest checks
├── docs/
│   ├── methodology.md
│   └── data_dictionary.md
├── assets/screenshots/
│   ├── dashboard.png                   # Genuine live desktop capture
│   └── experiment.png                  # Genuine live guided-experiment capture
├── requirements.txt
├── requirements-dev.txt
├── pyproject.toml
└── .gitignore
```

Generated datasets, model artifacts, environments, secrets, caches and notebook checkpoints are ignored. Source generators are part of the project. Licensing is intentionally left to the owner.

## Methodological boundaries

The generator controls the relationships that the model learns, so strong results may not transfer. Logistic regression assumes additive standardized log-odds and can miss abrupt failures or interactions. ATMs recur at later test dates, but features are ATM-local and no future values, cross-ATM target aggregates or target encoding are used. Failures without a scored prior window are excluded from event recall. Alert evaluation does not optimize maintenance cost, staffing or parts availability.
