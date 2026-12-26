import numpy as np

from reports.week3_audit import _perm_within, cond_c2st


def _data(site_effect: float, seed: int = 0):
    """Two sites with very different class mixes; features depend on class (+ optional site)."""
    rng = np.random.default_rng(seed)
    site = np.r_[np.zeros(60, int), np.ones(60, int)]
    lab = np.r_[rng.choice(2, 60, p=[0.8, 0.2]), rng.choice(2, 60, p=[0.2, 0.8])]
    X = rng.normal(size=(120, 6))
    X[:, 0] += 3.0 * lab
    X[:, 1] += site_effect * site
    return X, site, lab


def test_class_mix_alone_is_not_a_site_shift():
    X, site, lab = _data(0.0)
    r = cond_c2st(X, site, lab, n_perm=100)
    assert r["stat"] > 0.6          # an unconditional C2ST would see the class mix...
    assert r["p"] > 0.05            # ...but the within-class null absorbs it


def test_site_effect_is_detected_beyond_class_mix():
    X, site, lab = _data(1.5)
    assert cond_c2st(X, site, lab, n_perm=100)["p"] < 0.05


def test_multigroup_and_uninformative_strata():
    rng = np.random.default_rng(1)
    g = np.repeat(np.arange(4), 20)
    X = rng.normal(size=(80, 5)) + 2.0 * np.eye(5)[g][:, :5]
    strata = np.r_[np.zeros(76, int), np.full(4, 9)]
    g[-4:] = 3                     # stratum 9 holds one group only: dropped
    r = cond_c2st(X, g, strata, n_perm=50)
    assert r["statistic"] == "balanced accuracy" and r["n"] == 76 and r["p"] < 0.05


def test_permutation_preserves_group_counts_within_strata():
    rng = np.random.default_rng(0)
    g, s = rng.integers(0, 3, 50), rng.integers(0, 4, 50)
    p = _perm_within(g, s, rng)
    for k in range(4):
        assert sorted(p[s == k]) == sorted(g[s == k])
