import numpy as np

from lidt_detection.calibration import calibrated_probability, select_threshold


def test_calibrated_probability_is_monotonic():
    probability = calibrated_probability(np.asarray([-2.0, 0.0, 2.0]), 2.0)
    assert np.all(np.diff(probability) > 0)
    assert probability[1] == 0.5


def test_threshold_uses_weighted_recall_and_specificity():
    labels = np.asarray([0, 0, 1, 1])
    probability = np.asarray([0.1, 0.4, 0.6, 0.9])
    threshold = select_threshold(labels, probability)
    assert 0.4 < threshold <= 0.6

