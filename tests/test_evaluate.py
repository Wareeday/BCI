"""Tests for ml/evaluate.py input checks and report labels (issues #27, #28, #29)."""

import numpy as np
import pytest

from ml.evaluate import evaluate_classifier


class FakeModel:
    """Returns each sample's first value as the predicted class."""

    def __init__(self):
        self.calls = 0

    def predict(self, x):
        self.calls += 1
        return int(x[0]), np.zeros(4), 1.0


def run(y_true, y_pred=None, **kwargs):
    y_true = np.array(y_true)
    X = np.array(y_true if y_pred is None else y_pred).reshape(-1, 1)
    return evaluate_classifier(FakeModel(), X, y_true, n_inference_trials=1, **kwargs)


def test_report_names_follow_label_values():
    report = run([1, 3, 1, 3])["classification_report"]
    assert report["right"]["support"] == 2
    assert report["rest"]["support"] == 2
    assert "left" not in report and "feet" not in report


def test_predicted_class_missing_from_y_test():
    report = run([0, 0], y_pred=[0, 2])["classification_report"]
    assert report["feet"]["support"] == 0


def test_p300_names():
    report = run([1, 1], paradigm="p300")["classification_report"]
    assert report["target"]["support"] == 2


def test_label_without_a_name_is_rejected():
    with pytest.raises(ValueError, match="labels"):
        run([0, 2], paradigm="p300")


def test_unknown_paradigm_is_rejected():
    with pytest.raises(ValueError, match="paradigm"):
        run([0, 1], paradigm="motor_imagey")


@pytest.mark.parametrize("n_samples, trials", [(0, 1), (2, 0), (2, -1)])
def test_bad_sizes_are_rejected_before_prediction(n_samples, trials):
    model = FakeModel()
    with pytest.raises(ValueError):
        evaluate_classifier(model, np.zeros((n_samples, 1)), np.zeros(n_samples, dtype=int),
                            n_inference_trials=trials)
    assert model.calls == 0
