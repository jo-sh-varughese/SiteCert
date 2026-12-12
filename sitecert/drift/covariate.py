"""Two-sample tests for feature (covariate) drift between a source and a target site.

* ``mmd_test``: unbiased MMD^2 with a Gaussian kernel at the median-heuristic bandwidth,
  calibrated by permutation (Gretton et al., 2012).
* ``classifier_two_sample_test``: a domain classifier's out-of-fold AUROC (Lopez-Paz and
  Oquab, 2017). Its odds give a density-ratio estimate w(x) = p_t(x) / p_s(x) used by
  covariate-shift-weighted conformal prediction (Tibshirani et al., 2019).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial.distance import cdist
from scipy.stats import norm
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


@dataclass
class TestResult:
    statistic: float
    p_value: float
    name: str

    def to_dict(self) -> dict:
        return {"test": self.name, "statistic": self.statistic, "p_value": self.p_value}


def _subsample(X: np.ndarray, max_n: int, rng: np.random.Generator) -> np.ndarray:
    return X if len(X) <= max_n else X[rng.choice(len(X), max_n, replace=False)]


def median_bandwidth(Z: np.ndarray) -> float:
    d = cdist(Z, Z, "sqeuclidean")
    med = np.median(d[np.triu_indices_from(d, k=1)])
    return float(np.sqrt(med / 2.0)) if med > 0 else 1.0


def _mmd2_from_kernel(K: np.ndarray, a: np.ndarray) -> np.ndarray:
    """Unbiased MMD^2 for one or many membership vectors.

    ``a`` is (P, N) boolean with True for first-sample members; returns (P,) statistics.
    """
    a = a.astype(float)
    b = 1.0 - a
    m, n = a.sum(1), b.sum(1)
    diag = np.diag(K)
    Ka, Kb = a @ K, b @ K
    sxx = np.einsum("pi,pi->p", Ka, a) - a @ diag
    syy = np.einsum("pi,pi->p", Kb, b) - b @ diag
    sxy = np.einsum("pi,pi->p", Ka, b)
    return sxx / (m * (m - 1)) + syy / (n * (n - 1)) - 2 * sxy / (m * n)


def mmd_test(X: np.ndarray, Y: np.ndarray, n_perm: int = 300, max_n: int = 600,
             bandwidth: float | None = None, seed: int = 0) -> TestResult:
    rng = np.random.default_rng(seed)
    X, Y = _subsample(X, max_n, rng), _subsample(Y, max_n, rng)
    Z = np.vstack([X, Y])
    sigma = bandwidth or median_bandwidth(Z)
    K = np.exp(-cdist(Z, Z, "sqeuclidean") / (2 * sigma ** 2))
    a0 = np.zeros(len(Z), dtype=bool)
    a0[: len(X)] = True
    stat = float(_mmd2_from_kernel(K, a0[None])[0])
    perms = np.stack([rng.permutation(a0) for _ in range(n_perm)])
    null = _mmd2_from_kernel(K, perms)
    p = (1 + np.sum(null >= stat)) / (1 + n_perm)
    return TestResult(stat, float(p), "mmd")


class DomainClassifier:
    """Logistic source-vs-target classifier; exposes the C2ST and a density ratio."""

    def __init__(self, C: float = 1.0, n_splits: int = 5, seed: int = 0):
        self.C, self.n_splits, self.seed = C, n_splits, seed
        self.model = None
        self.n_s = self.n_t = 0

    def _new(self):
        return make_pipeline(StandardScaler(), LogisticRegression(C=self.C, max_iter=2000))

    def fit(self, X_s: np.ndarray, X_t: np.ndarray) -> "DomainClassifier":
        Z = np.vstack([X_s, X_t])
        d = np.r_[np.zeros(len(X_s)), np.ones(len(X_t))]
        self.n_s, self.n_t = len(X_s), len(X_t)
        oof = np.zeros(len(Z))
        for tr, te in StratifiedKFold(self.n_splits, shuffle=True,
                                      random_state=self.seed).split(Z, d):
            oof[te] = self._new().fit(Z[tr], d[tr]).predict_proba(Z[te])[:, 1]
        self.oof_auc = float(roc_auc_score(d, oof))
        self.model = self._new().fit(Z, d)
        return self

    def test(self) -> TestResult:
        """One-sided test of AUROC = 0.5 using the Mann-Whitney null variance."""
        n1, n2 = self.n_s, self.n_t
        se = np.sqrt((n1 + n2 + 1) / (12.0 * n1 * n2))
        return TestResult(self.oof_auc, float(norm.sf((self.oof_auc - 0.5) / se)), "c2st_auc")

    def density_ratio(self, X: np.ndarray, clip: float = 50.0) -> np.ndarray:
        p = np.clip(self.model.predict_proba(X)[:, 1], 1e-6, 1 - 1e-6)
        return np.clip(p / (1 - p) * (self.n_s / self.n_t), 1.0 / clip, clip)


def classifier_two_sample_test(X_s: np.ndarray, X_t: np.ndarray, seed: int = 0
                               ) -> tuple[TestResult, DomainClassifier]:
    clf = DomainClassifier(seed=seed).fit(X_s, X_t)
    return clf.test(), clf
