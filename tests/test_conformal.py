import numpy as np
import pytest
from conftest import sample_labels

from sitecert.calibration.metrics import softmax
from sitecert.conformal.risk import CERVICAL_TRIAGE_COSTS, ConformalRiskControl, default_costs
from sitecert.conformal.split import (LabelShiftConformal, SplitConformal, aps_scores,
                                      conformal_quantile, set_metrics, weighted_quantile)


def _draw(rng, n, K=4, prior_shift=None):
    z = rng.normal(scale=2.0, size=(n, K))
    if prior_shift is not None:
        z = z + np.log(prior_shift)
    p = softmax(z)
    return p, sample_labels(p, rng)


@pytest.mark.parametrize("score", ["lac", "aps"])
def test_split_conformal_marginal_coverage(rng, score):
    cov = []
    for _ in range(150):
        p, y = _draw(rng, 1000)
        cp = SplitConformal(0.1, score).fit(p[:500], y[:500])
        cov.append(set_metrics(cp.predict(p[500:]), y[500:])["coverage"])
    assert np.mean(cov) == pytest.approx(0.9, abs=0.01)


def test_weighted_quantile_with_unit_weights_matches_standard(rng):
    s = rng.random(199)
    q = weighted_quantile(s, np.ones(199), np.array([1.0]), 0.1)[0]
    assert q == pytest.approx(conformal_quantile(s, 0.1))


def test_aps_score_of_top_class_is_its_probability():
    p = np.array([[0.7, 0.2, 0.1]])
    np.testing.assert_allclose(aps_scores(p), [[0.7, 0.9, 1.0]])


def _shared_conditional(rng, n, pi):
    """p(scores | y) is identical across sites; class 3 is hard (weak signal)."""
    y = rng.choice(4, size=n, p=pi)
    boost = np.array([0.4, 0.4, 0.4, 0.05])[y]
    p = softmax(rng.normal(scale=1.0, size=(n, 4)))
    p[np.arange(n), y] += boost
    return p / p.sum(1, keepdims=True), y


def test_label_shift_weighting_restores_coverage(rng):
    """Under prevalence shift toward a hard class, unweighted sets under-cover; weighting the
    calibration scores by the true w_y restores nominal coverage on average."""
    pi_s = np.array([0.25, 0.25, 0.25, 0.25])
    pi_t = np.array([0.05, 0.05, 0.10, 0.80])
    w = pi_t / pi_s
    plain, weighted = [], []
    for _ in range(100):
        ps, ys = _shared_conditional(rng, 800, pi_s)
        pt, yt = _shared_conditional(rng, 800, pi_t)
        plain.append(set_metrics(SplitConformal(0.1).fit(ps, ys).predict(pt), yt)["coverage"])
        weighted.append(set_metrics(LabelShiftConformal(w, 0.1).fit(ps, ys).predict(pt),
                                    yt)["coverage"])
    assert np.mean(plain) < 0.87
    assert np.mean(weighted) == pytest.approx(0.9, abs=0.015)


def test_conformal_risk_control_bounds_expected_loss(rng):
    risks = []
    for _ in range(150):
        p, y = _draw(rng, 1000)
        crc = ConformalRiskControl(0.1, CERVICAL_TRIAGE_COSTS).fit(p[:500], y[:500])
        risks.append(crc.risk(p[500:], y[500:]))
    assert np.mean(risks) <= 0.1 + 0.005


def test_default_costs_by_label_space():
    assert default_costs(("normal", "LSIL", "HSIL", "cancer")).tolist() == [0.3, 0.6, 1.0, 1.0]
    assert default_costs(("a", "b")).tolist() == [1.0, 1.0]
