"""Finite-sample bounds that turn a labeled target sample of size n into a guarantee.

Each ``*_n`` function returns the smallest n for which the guarantee holds at accuracy eps and
failure probability delta; each ``*_radius`` function inverts it for a given n.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.stats import beta


def hoeffding_radius(n: int, delta: float, value_range: float = 1.0,
                     two_sided: bool = True) -> float:
    c = 2.0 if two_sided else 1.0
    return value_range * math.sqrt(math.log(c / delta) / (2.0 * n))


def hoeffding_n(eps: float, delta: float, value_range: float = 1.0,
                two_sided: bool = True) -> int:
    c = 2.0 if two_sided else 1.0
    return math.ceil(value_range ** 2 * math.log(c / delta) / (2.0 * eps ** 2))


def clopper_pearson(k: int, n: int, delta: float) -> tuple[float, float]:
    """Exact two-sided (1 - delta) interval for a binomial proportion."""
    lo = 0.0 if k == 0 else float(beta.ppf(delta / 2, k, n - k + 1))
    hi = 1.0 if k == n else float(beta.ppf(1 - delta / 2, k + 1, n - k))
    return lo, hi


def ece_radius(n: int, n_bins: int, delta: float) -> float:
    """Uniform deviation of the plug-in binned ECE from its population value.

    With bins fixed in advance, ECE = sum_b |E[Z_b]| where Z_b = (1[correct] - conf) 1[conf in b].
    Then |ECE_hat - ECE| <= sum_b |Z_hat_b - E Z_b| = max_{s in {-1,1}^B} s.(Z_hat - E Z), and every
    s.Z lies in [-1, 1] because exactly one bin is active per case. Hoeffding plus a union bound
    over the 2^B sign vectors gives, with probability >= 1 - delta,

        |ECE_hat - ECE| <= sqrt(2 (B ln 2 + ln(1 / delta)) / n).
    """
    return math.sqrt(2.0 * (n_bins * math.log(2.0) + math.log(1.0 / delta)) / n)


def ece_n(eps: float, delta: float, n_bins: int = 15) -> int:
    return math.ceil(2.0 * (n_bins * math.log(2.0) + math.log(1.0 / delta)) / eps ** 2)


def conformal_coverage_lower(n: int, alpha: float, delta: float) -> float:
    """delta-quantile of split-conformal coverage, which is Beta(k, n + 1 - k) distributed
    with k = ceil((n + 1)(1 - alpha)) for continuous scores (Vovk, 2012)."""
    k = math.ceil((n + 1) * (1 - alpha))
    if k > n:
        return 1.0
    return float(beta.ppf(delta, k, n + 1 - k))


def conformal_pac_n(alpha: float, eps: float, delta: float, n_max: int = 200_000,
                    stable: int = 50) -> int:
    """Smallest n from which split conformal at level alpha satisfies
    P(coverage >= 1 - alpha - eps) >= 1 - delta for ``stable`` consecutive sizes
    (the ceiling in k makes the requirement saw-toothed in n)."""
    target = 1 - alpha - eps
    run = 0
    for n in range(1, n_max + 1):
        if conformal_coverage_lower(n, alpha, delta) >= target:
            run += 1
            if run == stable:
                return n - stable + 1
        else:
            run = 0
    return n_max


def pac_conformal_rank(n: int, alpha: float, delta: float) -> int | None:
    """Smallest order statistic k such that thresholding at the k-th smallest calibration score
    gives P(coverage >= 1 - alpha) >= 1 - delta (training-conditional validity). None if n is
    too small for any k <= n."""
    ks = np.arange(1, n + 1)
    ok = beta.cdf(1 - alpha, ks, n + 1 - ks) <= delta
    return int(ks[np.argmax(ok)]) if ok.any() else None


def _residual_matrix(conf: np.ndarray, correct: np.ndarray, n_bins: int) -> np.ndarray:
    """(n, B) matrix Z with Z[i, b] = (1[correct_i] - conf_i) 1[conf_i in bin b] (fixed edges)."""
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ids = np.clip(np.searchsorted(edges, conf, side="right") - 1, 0, n_bins - 1)
    Z = np.zeros((len(conf), n_bins))
    Z[np.arange(len(conf)), ids] = correct.astype(float) - conf
    return Z


def _sign_vectors(n_bins: int) -> np.ndarray:
    return np.array(np.meshgrid(*[[-1.0, 1.0]] * n_bins)).reshape(n_bins, -1).T


def ece_upper_hoeffding(conf, correct, n_bins: int = 5, delta: float = 0.05) -> float:
    """Proposition 1 certificate: plug-in ECE + sqrt(2 (B ln 2 + ln(1/delta)) / n)."""
    Z = _residual_matrix(np.asarray(conf), np.asarray(correct), n_bins)
    return float(np.abs(Z.mean(0)).sum() + ece_radius(len(Z), n_bins, delta))


def ece_upper_bernstein(conf, correct, n_bins: int = 5, delta: float = 0.05) -> float:
    """Variance-adaptive certificate (Proposition 2).

    Since ECE = max over sign vectors s of s.E[Z], an upper confidence bound on each s.E[Z] at
    level delta / 2^B bounds ECE. Each X^s_i = s.Z_i lies in [-1, 1]; the empirical Bernstein
    inequality (Maurer and Pontil, 2009, Thm 4), rescaled from [0, 1], gives
        E X^s <= mean(X^s) + sqrt(2 V_s L / n) + 14 L / (3 (n - 1)),  L = B ln 2 + ln(2 / delta),
    with V_s the unbiased sample variance. The width scales with sqrt(V_s), which is
    E[(1[correct] - conf)^2], about 0.1 for a reasonable classifier, instead of the worst case 1.
    """
    Z = _residual_matrix(np.asarray(conf), np.asarray(correct), n_bins)
    n = len(Z)
    X = Z @ _sign_vectors(n_bins).T                     # (n, 2^B)
    L = n_bins * math.log(2.0) + math.log(2.0 / delta)
    ucb = X.mean(0) + np.sqrt(2 * X.var(0, ddof=1) * L / n) + 14 * L / (3 * (n - 1))
    return float(ucb.max())


def ece_upper_betting(conf, correct, n_bins: int = 5, delta: float = 0.05, grid: int = 400,
                      c: float = 0.5, seed: int = 0) -> float:
    """Betting certificate: per sign vector, the fixed-n predictable plug-in hedged-capital
    upper confidence bound of Waudby-Smith and Ramdas (2024) at level delta / 2^B, maximised over
    sign vectors. Observations are mapped to Y = (X + 1) / 2 in [0, 1]. For candidate mean m, the
    capital prod_i (1 + lam_i (m - Y_i)) is a nonnegative supermartingale when E[Y] >= m, so by
    Ville's inequality m is rejected once it reaches 2^B / delta. The bound is the largest grid
    value not rejected, plus one grid step."""
    Z = _residual_matrix(np.asarray(conf), np.asarray(correct), n_bins)
    n = len(Z)
    Z = Z[np.random.default_rng(seed).permutation(n)]   # any fixed order of iid data is valid
    Y = (Z @ _sign_vectors(n_bins).T + 1.0) / 2.0       # (n, S)
    log_thresh = math.log(2 ** n_bins / delta)
    # predictable plug-in variance estimates (do not depend on m)
    csum = np.cumsum(Y, axis=0)
    idx = np.arange(1, n + 1)[:, None]
    mu_hat = (0.5 + np.vstack([np.zeros((1, Y.shape[1])), csum[:-1]])) / idx
    sq = np.cumsum((Y - mu_hat) ** 2, axis=0)
    var_hat = (0.25 + np.vstack([np.zeros((1, Y.shape[1])), sq[:-1]])) / idx
    lam_raw = np.sqrt(2 * log_thresh / (n * var_hat))
    ms = np.linspace(0.0, 1.0, grid + 1)[1:-1]
    best = np.empty(Y.shape[1])
    for s in range(Y.shape[1]):
        y, lr = Y[:, s], lam_raw[:, s]
        lam = np.minimum(lr[None, :], c / (1.0 - ms)[:, None])          # (grid, n)
        logk = np.log1p(lam * (ms[:, None] - y[None, :])).sum(1)
        ok = ms[logk < log_thresh]
        best[s] = (ok.max() if ok.size else ms[0]) + 1.0 / grid
    return float((2.0 * best - 1.0).max())                # back to the [-1, 1] scale


def ece_certificate_n(eps: float, delta: float, n_bins: int = 5, var: float = 0.1) -> int:
    """Smallest n whose Proposition-2 radius sqrt(2 v L / n) + 14 L / (3 (n - 1)) is <= eps at an
    assumed residual variance ``var`` (planning value; the certificate itself uses the observed
    variance)."""
    L = n_bins * math.log(2.0) + math.log(2.0 / delta)
    n = 2
    while math.sqrt(2 * var * L / n) + 14 * L / (3 * (n - 1)) > eps:
        n += 1
    return n


def dkw_n(eps: float, delta: float) -> int:
    """Closed-form sufficient n for the PAC coverage guarantee via the DKW inequality."""
    return math.ceil(math.log(1.0 / delta) / (2.0 * eps ** 2))
