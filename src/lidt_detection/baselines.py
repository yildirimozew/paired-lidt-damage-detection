"""Scalar/logistic controls with the preprocessing actually used in the experiments."""
import numpy as np
import pandas as pd
from scipy import ndimage
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from .preprocessing import load_mono8, annotation_mask, fill_from_nearest_valid, _fit_canvas

FEATURE_NAMES = ("mean_abs", "p95_abs", "p99_abs", "fraction_ge8", "fraction_ge16",
                 "fraction_ge32", "mean_positive", "bright_pixel_increase",
                 "largest_region_fraction", "largest_region_intensity")


def features(row, profile: dict, method: str) -> np.ndarray:
    before, after = load_mono8(row.before_path), load_mono8(row.after_path)
    if before.shape != after.shape:
        raise ValueError("Pair dimensions differ")
    invalid = annotation_mask(before.shape, profile.get(str(row.source_domain), []))
    if method == "variance":
        return np.array([np.log1p(np.var(np.abs(after-before)[~invalid]))])
    before, protected, _ = _fit_canvas(fill_from_nearest_valid(before, invalid), invalid)
    after, protected_after, _ = _fit_canvas(fill_from_nearest_valid(after, invalid), invalid)
    valid = ~(protected | protected_after)
    difference = after-before
    magnitude = np.abs(difference[valid])
    if method == "p99":
        return np.array([np.percentile(magnitude, 99)])
    if method != "logistic":
        raise ValueError(method)
    components, count = ndimage.label(valid & (np.abs(difference) >= 25))
    fraction = intensity = 0.
    if count:
        sizes = ndimage.sum(np.ones_like(components), components, np.arange(1, count+1))
        region = components == int(np.argmax(sizes)+1)
        fraction, intensity = region.sum()/valid.sum(), np.abs(difference[region]).mean()
    return np.array([magnitude.mean(), np.percentile(magnitude,95), np.percentile(magnitude,99),
        (magnitude>=8).mean(), (magnitude>=16).mean(), (magnitude>=32).mean(),
        np.maximum(difference[valid],0).mean(),
        ((after>=200)&(before<200)&valid).sum()/valid.sum(), fraction, intensity])


def fit_predict(fit: pd.DataFrame, test: pd.DataFrame, profile: dict, method: str) -> np.ndarray:
    x = np.stack([features(row,profile,method) for row in fit.itertuples(index=False)])
    z = np.stack([features(row,profile,method) for row in test.itertuples(index=False)])
    scaler = StandardScaler().fit(x)
    model = LogisticRegression(C=1.,class_weight="balanced",max_iter=3000,random_state=0)
    model.fit(scaler.transform(x),fit.binary_label.to_numpy(int))
    return model.decision_function(scaler.transform(z))
