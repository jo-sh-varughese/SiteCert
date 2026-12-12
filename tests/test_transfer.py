import numpy as np

from sitecert.data.synthetic import cross_cancer_benchmark, generate_cohort
from sitecert.transfer import CoralMap, summarise, transfer_study


def test_coral_map_matches_source_moments(rng):
    Xs = rng.normal(size=(4000, 4)) @ np.diag([1.0, 2.0, 0.5, 1.5])
    Xt = rng.normal(size=(4000, 4)) * 3.0 + 5.0
    Z = CoralMap(reg=0.0).fit(Xs, Xt).transform(Xt)
    np.testing.assert_allclose(Z.mean(0), Xs.mean(0), atol=1e-8)
    np.testing.assert_allclose(np.cov(Z, rowvar=False), np.cov(Xs, rowvar=False), atol=1e-6)


def test_hospital_acquisition_is_shared_across_cancers():
    specs = cross_cancer_benchmark(organ_shift=0.0, n=300, cancers=("cervical", "oral"))
    assert [s.name for s in specs["cervical"].sites] == [s.name for s in specs["oral"].sites]
    cohorts = {c: generate_cohort(s) for c, s in specs.items()}
    assert cohorts["oral"].class_names == ("normal", "dysplasia", "OSCC")


def test_drift_ranking_transfers_when_shift_is_hospital_level():
    shared = {c: generate_cohort(s) for c, s in
              cross_cancer_benchmark(organ_shift=0.0, n=800, cancers=("cervical", "oral")).items()}
    res = transfer_study(shared, n_rep=5)
    assert summarise(res)["mean_spearman_c2st"] >= 0.7
