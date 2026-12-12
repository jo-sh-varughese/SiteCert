import numpy as np
import pytest
from conftest import sample_labels

from sitecert.calibration.metrics import softmax
from sitecert.data.synthetic import BenchmarkSpec, SiteSpec, generate_cohort
from sitecert.drift.audit import audit_site, calibration_consistency_test
from sitecert.drift.covariate import classifier_two_sample_test, mmd_test
from sitecert.drift.label_shift import bbse, bbsd_test, mlls_em
from sitecert.pipeline import SourceModel
from sitecert.calibration.scalers import TemperatureScaling


def test_mmd_detects_mean_shift_and_not_null(rng):
    X = rng.normal(size=(300, 5))
    assert mmd_test(X, rng.normal(size=(300, 5)) + 0.5, n_perm=200).p_value < 0.01
    assert mmd_test(X, rng.normal(size=(300, 5)), n_perm=200).p_value > 0.01


def test_c2st_auc_near_half_under_null(rng):
    res, clf = classifier_two_sample_test(rng.normal(size=(400, 5)), rng.normal(size=(400, 5)))
    assert abs(res.statistic - 0.5) < 0.07
    assert np.all(clf.density_ratio(rng.normal(size=(10, 5))) > 0)


def _label_shift_data(rng, pi_s, pi_t, n=6000):
    means = np.array([[0, 0], [2.5, 0], [0, 2.5]])

    def draw(pi):
        y = rng.choice(3, size=n, p=pi)
        return means[y] + rng.normal(size=(n, 2)), y
    Xs, ys = draw(pi_s)
    Xt, yt = draw(pi_t)
    # Bayes posterior under the source prior: a calibrated source classifier
    def post(X):
        ll = -0.5 * ((X[:, None, :] - means[None]) ** 2).sum(-1)
        return softmax(ll + np.log(pi_s))
    return post(Xs), ys, post(Xt), yt


def test_mlls_and_bbse_recover_target_prior(rng):
    pi_s, pi_t = np.array([1 / 3, 1 / 3, 1 / 3]), np.array([0.6, 0.3, 0.1])
    ps, ys, pt, _ = _label_shift_data(rng, pi_s, pi_t)
    np.testing.assert_allclose(mlls_em(pt, pi_s)["pi_t"], pi_t, atol=0.03)
    np.testing.assert_allclose(bbse(ps, ys, pt)["pi_t"], pi_t, atol=0.04)
    assert bbsd_test(ps, pt).p_value < 1e-6


def _two_site_cohort(**target):
    spec = BenchmarkSpec(seed=7, dim=8, sites=[
        SiteSpec("SRC", 2500, (0.4, 0.25, 0.25, 0.1), role="source"),
        SiteSpec("TGT", 1500, **target)])
    return generate_cohort(spec)


NOT_PREVALENCE = {"acquisition_shift", "mixed_shift"}


@pytest.mark.parametrize("target, expected", [
    (dict(prevalence=(0.1, 0.2, 0.3, 0.4)), {"prevalence_shift"}),
    # acquisition vs mixed is not identifiable once predictions move (see audit docstring);
    # the decision-relevant claim is "not explained by prevalence"
    (dict(prevalence=(0.4, 0.25, 0.25, 0.1), stain_shift=0.35, scanner_shift=0.6), NOT_PREVALENCE),
    (dict(prevalence=(0.1, 0.2, 0.3, 0.4), stain_shift=0.35, scanner_shift=0.6), NOT_PREVALENCE),
    (dict(prevalence=(0.4, 0.25, 0.25, 0.1)), {"no_detected_shift"}),
])
def test_audit_verdicts(rng, target, expected):
    c = _two_site_cohort(**target)
    tr, cal = c["SRC"].split(0.6, rng)
    m = SourceModel().fit(tr.X, tr.y)
    ts = TemperatureScaling().fit(m.logits(cal.X), cal.y)
    a = audit_site("TGT", cal.X, cal.y, ts.predict_proba(m.logits(cal.X)), c["TGT"].X,
                   ts.predict_proba(m.logits(c["TGT"].X)))
    assert a.verdict in expected


def test_calibration_consistency_test(rng):
    z = rng.normal(scale=2.0, size=(1500, 4))
    p = softmax(z)
    y = sample_labels(p, rng)
    assert calibration_consistency_test(p, y, n_boot=200)["p_value"] > 0.01
    assert calibration_consistency_test(softmax(3 * z), y, n_boot=200)["p_value"] < 0.01
