"""Metrics are checked against values worked out by hand."""

import json

import numpy as np
import pytest

from utils.metrics import compute_metrics, select_threshold


def test_hand_checked_example():
    # 4 spoof (2 accepted as real), 6 real (2 rejected as spoof)
    y_true = [0, 0, 0, 0, 1, 1, 1, 1, 1, 1]
    predicted = [0, 0, 1, 1, 1, 1, 1, 0, 0, 1]
    p_real = [0.1 if p == 0 else 0.9 for p in predicted]
    result = compute_metrics(y_true, p_real, 0.5)

    assert result["confusion_matrix"] == [[2, 2], [2, 4]]
    assert result["accuracy"] == pytest.approx(0.6)
    assert result["apcer"] == pytest.approx(0.5)
    assert result["bpcer"] == pytest.approx(2 / 6)
    assert result["acer"] == pytest.approx((0.5 + 2 / 6) / 2)
    assert result["per_class"]["REAL"]["precision"] == pytest.approx(4 / 6)
    assert result["per_class"]["SPOOF"]["recall"] == pytest.approx(0.5)


def test_perfect_classifier():
    result = compute_metrics([0, 1, 0, 1], [0.1, 0.9, 0.2, 0.8])
    assert result["acer"] == 0 and result["roc_auc"] == 1.0


def test_single_class_gives_none_not_nan():
    result = compute_metrics([1, 1, 1], [0.9, 0.8, 0.2])
    assert result["apcer"] is None and result["acer"] is None and result["roc_auc"] is None
    json.dumps(result)  # must be JSON-serialisable


def test_invalid_input_is_rejected():
    with pytest.raises(ValueError):
        compute_metrics([], [])
    with pytest.raises(ValueError):
        compute_metrics([0, 1], [0.5])


def test_threshold_selection_separates_classes():
    rng = np.random.default_rng(0)
    y_true = np.array([0] * 50 + [1] * 50)
    scores = np.concatenate([rng.uniform(0.05, 0.65, 50), rng.uniform(0.72, 0.99, 50)])
    threshold = select_threshold(y_true, scores)
    assert 0.65 <= threshold <= 0.72
    assert compute_metrics(y_true, scores, threshold)["acer"] == 0
    assert select_threshold([1, 1], [0.5, 0.6]) is None
