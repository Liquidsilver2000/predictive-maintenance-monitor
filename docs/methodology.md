# Methodology

## Decision and scope

The monitor explores whether trailing sensor behavior can warn of an ATM failure within seven days, and how an alert threshold changes event recall, advance warning and false alarms. Every record is fictional and generated locally. Results describe only the current synthetic temporal holdout.

## Generation

The default configuration is seed 42, 80 ATMs and 180 consecutive daily observations starting 2025-01-01. Each ATM has a different baseline temperature and vibration. A hidden wear state increases smoothly with error activity. Temperature includes a 45-day seasonal component and Gaussian noise; vibration includes Gaussian noise and a lower physical bound; errors follow a Poisson distribution whose rate rises with wear and high temperature.

Service occurs before that day's measurements with a small baseline probability and a higher probability at extreme wear. It resets hidden wear. A failure creates 180–720 downtime minutes and resets wear before the next day. Non-failure downtime is 0–15 minutes on a small subset of days. After outcomes are generated, approximately 1% of temperature and vibration values and 0.4% of error counts are independently set missing. Service and failure truth are never missing.

The hidden wear state is not exported. `failure` and `downtime_minutes` are outcome fields and are excluded from model predictors. The application never claims customers, deployment, savings or real-world reliability.

## Features and labels

For each ATM independently, the pipeline computes 14-day trailing means, standard deviations, latest values, linear slopes and missingness fractions for temperature, vibration and errors. It also computes seven- and 14-day error sums, maximum errors, service count, days since service and observation count. All windows use current and prior rows only.

Feature history restarts on a service day and on the day after failure. At least seven observations in the current segment are required. Current failure days are not prediction rows. Median imputation and standardization are fitted only on training rows.

A row's label is one when at least one failure occurs strictly one to seven days after its date, provided no service occurs before the first such failure. Thus exactly seven days ahead is positive and eight days ahead is negative. A service before the future failure makes the label zero. The final seven dates per ATM have incomplete follow-up and are excluded.

## Temporal holdout and model

Distinct feature dates are ordered. The split position is two-thirds through the dates. Training rows end before `split_date - 7 days`; test rows begin on `split_date`. This embargo ensures every training label's complete follow-up precedes the test horizon. ATMs can recur at later dates, matching monitoring of an existing fleet; no cross-ATM target statistics, target encoding or future values are used.

The classifier is class-balanced logistic regression (`C=0.5`, maximum 1,000 iterations). It models additive standardized log-odds and does not explicitly represent interactions or abrupt regime changes. The simple baseline alerts when the trailing seven-day error sum meets or exceeds an integer threshold. That threshold maximizes daily-label F1 on training rows only, preferring fewer alerts on ties. Test data is reserved for reporting.

Probabilities are computed once per data/model configuration. Changing either model alert threshold only reapplies the decision rule and evaluation; it does not regenerate data or refit the model.

## Alert and event definitions

- **Alert day:** a scored ATM-day whose model probability meets the selected threshold, or whose seven-day error sum meets the baseline threshold.
- **Alert episode:** consecutive daily alert days for one ATM. A non-alert day or calendar gap ends the episode.
- **Eligible failure:** a failure within the test scoring period with at least one scored ATM-day in its previous seven days after the latest service or failure reset.
- **Detected failure:** an eligible failure with at least one alert strictly before it in that usable window. Multiple alert days or episodes still count as one detected failure.
- **Advance warning:** days from the earliest alerting day in the usable window to failure. The median is calculated over detected eligible failures; zero is displayed when none are detected.
- **Event recall:** detected eligible failures divided by all eligible failures.
- **Missed failures:** eligible failures minus detected eligible failures.
- **False alarm episode:** an alert episode with no alert day linked to a failure in its following seven days before a service reset.
- **Operational ATM-day:** a scored day with less than 1,440 downtime minutes.
- **False alarms per 100 operational days:** 100 × false alarm episodes ÷ operational ATM-days.

The denominator and eligible-failure rules are identical for Model A, Model B and the baseline. Metrics are event-oriented and therefore need not match row-level classification scores.

## Limitations and edge cases

The simulator controls the signal, noise, maintenance and failure mechanisms. Strong synthetic performance may not transfer. Logistic regression can perform poorly when a threshold suppresses all warnings, when failures are abrupt, or when post-reset history is too short. Failures without a usable scored prior window are excluded from recall rather than counted as misses. Missing predictors can reduce signal, and a future service can censor what would otherwise be a positive label. Small scales may produce unstable class balances. Threshold evaluation does not optimize maintenance cost, staffing or parts availability.
