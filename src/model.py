"""Model training, fixed-probability scoring and alert-rule application."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_fscore_support
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.preprocessing import FEATURE_COLUMNS


@dataclass
class TrainedRiskModel:
    pipeline: Pipeline
    baseline_threshold: float
    seed: int
    feature_columns: list[str]


def tune_baseline_threshold(train: pd.DataFrame) -> float:
    """Tune the error-count rule on training rows only, using daily-label F1."""

    values = train["error_count_7d_sum"].fillna(0.0).to_numpy(dtype=float)
    labels = train["label"].to_numpy(dtype=int)
    upper = max(2, int(np.nanquantile(values, 0.995)))
    candidates = np.arange(1, upper + 1, dtype=float)
    best_threshold = 1.0
    best_key = (-1.0, float("inf"))
    for threshold in candidates:
        predicted = (values >= threshold).astype(int)
        _, _, f1, _ = precision_recall_fscore_support(
            labels, predicted, average="binary", zero_division=0
        )
        # Prefer fewer alerts when F1 ties.
        key = (float(f1), -float(predicted.mean()))
        if key > best_key:
            best_key = key
            best_threshold = float(threshold)
    return best_threshold


def train_risk_model(train: pd.DataFrame, seed: int = 42) -> TrainedRiskModel:
    """Fit imputation, scaling and logistic regression on training data only."""

    if train["label"].nunique() != 2:
        raise ValueError("Training requires both positive and negative labels")
    pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            (
                "classifier",
                LogisticRegression(
                    C=0.5,
                    class_weight="balanced",
                    max_iter=1000,
                    random_state=seed,
                ),
            ),
        ]
    )
    pipeline.fit(train[FEATURE_COLUMNS], train["label"].astype(int))
    return TrainedRiskModel(
        pipeline=pipeline,
        baseline_threshold=tune_baseline_threshold(train),
        seed=seed,
        feature_columns=list(FEATURE_COLUMNS),
    )


def score_risk_model(model: TrainedRiskModel, features: pd.DataFrame) -> pd.DataFrame:
    """Return fixed probabilities; no decision threshold is used here."""

    scored = features.copy()
    scored["risk_probability"] = model.pipeline.predict_proba(features[model.feature_columns])[:, 1]
    return scored


def apply_alert_rule(
    scored: pd.DataFrame,
    *,
    threshold: float,
    rule: str = "model",
) -> pd.DataFrame:
    """Apply a decision setting to cached scores without refitting the model."""

    if not 0.0 < threshold < 1.0 and rule == "model":
        raise ValueError("Model alert threshold must be strictly between 0 and 1")
    if threshold < 0 and rule == "baseline":
        raise ValueError("Baseline error threshold cannot be negative")
    output = scored.copy()
    if rule == "model":
        output["alert"] = output["risk_probability"] >= threshold
    elif rule == "baseline":
        output["alert"] = output["error_count_7d_sum"].fillna(0.0) >= threshold
    else:
        raise ValueError("rule must be 'model' or 'baseline'")
    output["alert_threshold"] = float(threshold)
    output["rule"] = rule
    return output


def add_risk_band(scored: pd.DataFrame) -> pd.DataFrame:
    """Attach readable probability bands independent of the alert threshold."""

    output = scored.copy()
    output["risk_band"] = pd.cut(
        output["risk_probability"],
        bins=[-np.inf, 0.33, 0.66, np.inf],
        labels=["Low", "Medium", "High"],
        right=False,
    ).astype(str)
    return output


def model_coefficients(model: TrainedRiskModel) -> pd.DataFrame:
    """Expose standardized logistic coefficients for inspection."""

    names = model.feature_columns
    coefficients = model.pipeline.named_steps["classifier"].coef_[0]
    return (
        pd.DataFrame({"feature": names, "standardized_coefficient": coefficients})
        .assign(abs_coefficient=lambda frame: frame["standardized_coefficient"].abs())
        .sort_values("abs_coefficient", ascending=False)
        .drop(columns="abs_coefficient")
        .reset_index(drop=True)
    )
