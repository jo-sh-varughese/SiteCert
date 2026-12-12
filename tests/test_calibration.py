import numpy as np
import pytest
from conftest import sample_labels

from sitecert.calibration.metrics import (brier, classwise_ece, ece, evaluate, nll,
                                          reliability_table, softmax)
from sitecert.calibration.scalers import (BiasCorrectedTemperatureScaling, Identity,
                                          PriorShift, TemperatureScaling)


def test_brier_and_nll_known_values():
    probs = np.array([[1.0, 0.0], [0.5, 0.5]])
    y = np.array([0, 1])
    assert brier(probs, y) == pytest.approx((0.0 + 0.5) / 2)
    assert nll(probs, y) == pytest.approx(np.log(2) / 2)


def test_reliability_counts_sum_to_n(rng):
    conf = rng.random(1000)
    t = reliability_table(conf, rng.random(1000) < conf, n_bins=10)
    assert t["count"].sum() == 1000


def test_ece_small_for_calibrated_and_large_for_overconfident(rng, calibrated_logits):
    z, y = calibrated_logits
    assert ece(softmax(z / 2.0), y) < 0.03
    assert ece(softmax(z), y) > 0.05          # temperature 1 is overconfident here
    assert classwise_ece(softmax(z / 2.0), y) < 0.03


def test_temperature_scaling_recovers_true_temperature(calibrated_logits):
    z, y = calibrated_logits
    assert TemperatureScaling().fit(z, y).T == pytest.approx(2.0, rel=0.08)


def test_bcts_recovers_bias(rng):
    z = rng.normal(scale=2.0, size=(8000, 3))
    bias = np.array([0.0, 1.0, -1.0])
    y = sample_labels(softmax(z + bias), rng)
    m = BiasCorrectedTemperatureScaling().fit(z, y)
    assert m.T == pytest.approx(1.0, abs=0.1)
    np.testing.assert_allclose(m.b, bias, atol=0.15)


def test_prior_shift_unit_weights_is_identity(calibrated_logits):
    z, _ = calibrated_logits
    np.testing.assert_allclose(PriorShift(np.ones(4)).predict_proba(z), Identity().predict_proba(z))


def test_evaluate_returns_all_metrics(calibrated_logits):
    z, y = calibrated_logits
    m = evaluate(softmax(z / 2), y)
    assert set(m) == {"accuracy", "auroc", "macro_f1", "nll", "brier", "ece", "classwise_ece"}
    assert 0.5 < m["auroc"] <= 1.0
