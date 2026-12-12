import math

import numpy as np
import pytest

from sitecert.certify.bounds import (clopper_pearson, conformal_coverage_lower,
                                     conformal_pac_n, dkw_n, ece_n, ece_radius,
                                     hoeffding_n, hoeffding_radius, pac_conformal_rank)
from sitecert.certify.certificate import DeploymentCertificate
from sitecert.certify.sample_complexity import LearningCurve, fit_power_law, n_star


def test_hoeffding_n_inverts_radius():
    n = hoeffding_n(0.05, 0.1)
    assert hoeffding_radius(n, 0.1) <= 0.05 < hoeffding_radius(n - 1, 0.1)


def test_ece_n_inverts_radius_and_is_monotone():
    n = ece_n(0.08, 0.05, 5)
    assert ece_radius(n, 5, 0.05) <= 0.08 < ece_radius(n - 1, 5, 0.05)
    assert ece_n(0.05, 0.05, 10) > ece_n(0.05, 0.05, 5)


def test_conformal_coverage_lower_matches_monte_carlo(rng):
    """Coverage of the k-th order statistic of n uniform scores is Beta(k, n + 1 - k)."""
    n, alpha, delta = 200, 0.1, 0.1
    k = math.ceil((n + 1) * (1 - alpha))
    cov = np.sort(rng.random((20000, n)), axis=1)[:, k - 1]
    assert np.quantile(cov, delta) == pytest.approx(conformal_coverage_lower(n, alpha, delta),
                                                    abs=0.004)


def test_conformal_pac_n_exact_beats_dkw():
    exact = conformal_pac_n(0.1, 0.05, 0.1)
    assert exact < dkw_n(0.05, 0.1)
    assert conformal_coverage_lower(exact, 0.1, 0.1) >= 0.85


def test_pac_conformal_rank_is_training_conditional(rng):
    n, alpha, delta = 500, 0.1, 0.1
    k = pac_conformal_rank(n, alpha, delta)
    cov = np.sort(rng.random((20000, n)), axis=1)[:, k - 1]
    assert np.mean(cov >= 1 - alpha) >= 1 - delta - 0.01


def test_clopper_pearson_covers(rng):
    hits = 0
    for _ in range(2000):
        k = rng.binomial(80, 0.3)
        lo, hi = clopper_pearson(k, 80, 0.1)
        hits += lo <= 0.3 <= hi
    assert hits / 2000 >= 0.9


def test_power_law_fit_and_n_star_recover_truth():
    grid = np.array([25, 50, 100, 200, 400, 800, 1600])
    a, b, c = 0.4, 0.5, 0.002
    q = a * grid ** -b + c
    pl = fit_power_law(grid, q)
    assert pl["b"] == pytest.approx(b, rel=0.05)
    excess = np.repeat(q[:, None], 10, axis=1)       # zero-variance replicates
    curve = LearningCurve("temperature", "ece", grid.tolist(), excess.tolist(), 0.0, 0.1)
    est = n_star(curve, eps=0.02)
    truth = (a / (0.02 - c)) ** (1 / b)
    assert est.extrapolated == pytest.approx(truth, rel=0.05)
    assert est.empirical == 800                       # first grid size at or above truth (~494)


def _cert(**kw):
    base = dict(site="S", drift_verdict="acquisition_shift", n_labeled=3000, eps=0.05, delta=0.1,
                alpha=0.1, ece_tolerance=0.1,
                n_star={"recalibration_fit": 300, "ece_verification": 2000,
                        "conformal_verification": 70},
                metrics_before={}, metrics_after={}, ece_upper_bound=0.08,
                conformal={"coverage": 0.9}, recalibrator="temperature")
    base.update(kw)
    return DeploymentCertificate(**base).decide()


def test_certificate_decisions():
    assert _cert().n_required == 2300
    assert _cert().status == "READY"
    assert _cert(n_labeled=1500).status == "CONDITIONAL"
    assert _cert(n_labeled=500).status == "NOT_READY"
    assert _cert(n_labeled=500, drift_verdict="prevalence_shift").status == "CONDITIONAL"
    assert _cert(n_labeled=500, drift_verdict="prevalence_shift",
                 labeled_calibration_p=0.001).status == "NOT_READY"
    assert _cert(ece_upper_bound=0.2).status != "READY"
    assert "SiteCert certificate" in _cert().to_markdown()


def _overconfident(n, rng, temp=0.8, K=4):
    z = rng.normal(scale=2.0, size=(n, K))
    p = np.exp(z) / np.exp(z).sum(1, keepdims=True)
    y = np.minimum((rng.random((n, 1)) > np.cumsum(p, 1)).sum(1), K - 1)
    q = np.exp(z / temp) / np.exp(z / temp).sum(1, keepdims=True)
    return q.max(1), q.argmax(1) == y


def test_variance_adaptive_certificates_are_valid_and_tighter(rng):
    from sitecert.certify.bounds import (_residual_matrix, ece_upper_bernstein,
                                         ece_upper_betting, ece_upper_hoeffding)
    c, k = _overconfident(400_000, rng)
    true = np.abs(_residual_matrix(c, k, 5).mean(0)).sum()
    hb, eb, bt = [], [], []
    for _ in range(40):
        c, k = _overconfident(1000, rng)
        hb.append(ece_upper_hoeffding(c, k)); eb.append(ece_upper_bernstein(c, k)); bt.append(ece_upper_betting(c, k))
    for ucb in (hb, eb, bt):
        assert np.mean(np.array(ucb) >= true) >= 0.95
    assert np.mean(bt) < np.mean(eb) < np.mean(hb)


def test_ece_certificate_n_beats_worst_case():
    from sitecert.certify.bounds import ece_certificate_n
    assert ece_certificate_n(0.08, 0.05, 5, var=0.1) < ece_n(0.08, 0.05, 5) / 2
