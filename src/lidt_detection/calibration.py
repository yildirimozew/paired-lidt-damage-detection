"""Temperature calibration and decision-threshold selection."""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize_scalar


def calibrated_probability(logit_margin: np.ndarray, temperature: float) -> np.ndarray:
    margin = np.asarray(logit_margin, dtype=np.float64) / float(temperature)
    return 1.0 / (1.0 + np.exp(-np.clip(margin, -50.0, 50.0)))


def fit_temperature(labels: np.ndarray, logit_margin: np.ndarray) -> float:
    labels = np.asarray(labels, dtype=np.float64)
    logits = np.asarray(logit_margin, dtype=np.float64)

    def negative_log_likelihood(log_temperature: float) -> float:
        probability = calibrated_probability(logits, np.exp(log_temperature))
        return float(
            -np.mean(labels * np.log(probability + 1e-7)
                     + (1.0 - labels) * np.log(1.0 - probability + 1e-7))
        )

    result = minimize_scalar(negative_log_likelihood, bounds=(-3.0, 3.0), method="bounded")
    if not result.success:
        raise RuntimeError("Temperature optimization failed")
    return float(np.exp(result.x))


def select_threshold(
    labels: np.ndarray,
    probabilities: np.ndarray,
    *,
    recall_weight: float = 0.60,
) -> float:
    labels = np.asarray(labels, dtype=np.int64)
    probabilities = np.asarray(probabilities, dtype=np.float64)
    unique = np.unique(probabilities)
    if not len(unique) or not np.isfinite(probabilities).all() or set(np.unique(labels)) != {0, 1}:
        raise ValueError("Threshold fitting requires finite probabilities and both classes")
    thresholds = np.r_[np.nextafter(unique.min(), -np.inf), unique,
                       np.nextafter(unique.max(), np.inf)]
    best: tuple[float, float, float, float] | None = None
    selected = 0.5
    for threshold in thresholds:
        prediction = probabilities >= threshold
        positive = labels == 1
        negative = ~positive
        recall = float(prediction[positive].mean()) if positive.any() else 0.0
        specificity = float((~prediction[negative]).mean()) if negative.any() else 0.0
        utility = recall_weight * recall + (1.0 - recall_weight) * specificity
        rank = (utility, recall, specificity, float(threshold))
        if best is None or rank > best:
            best = rank
            selected = float(threshold)
    return selected

