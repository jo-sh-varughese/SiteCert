"""Site sample complexity N*(eps, delta) for target recalibration.

For a target site t, a recalibration procedure A that maps n labeled target cases to a
calibrated predictor g_n, and a calibration-aware risk R_t (ECE, Brier, NLL), define the
excess risk Delta_t(n) = R_t(g_n) - R_t(g_pool), where g_pool uses every available target
label. The SiteCert objective is

    N*_t(eps, delta) = min { n : P_{S_n ~ P_t^n} [ Delta_t(n) <= eps ] >= 1 - delta }.

It is estimated by repeated subsampling: for each n on a grid, A is refit on ``n_rep``
independent subsamples, the (1 - delta) quantile q(n) of the excess is recorded, and
N* is read off the grid and extrapolated through the inverse power law q(n) = a n^-b + c
(Figueroa et al., 2012; Hestness et al., 2017).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np
from scipy.optimize import curve_fit

from sitecert.calibration.metrics import METRICS
from sitecert.calibration.scalers import RECALIBRATORS


@dataclass
class LearningCurve:
    method: str
    metric: str
    grid: list
    excess: list          # n_grid x n_rep
    pooled_risk: float
    delta: float

    def quantile(self, delta: float | None = None) -> np.ndarray:
        d = self.delta if delta is None else delta
        return np.quantile(np.asarray(self.excess), 1 - d, axis=1)


@dataclass
class NStarEstimate:
    eps: float
    delta: float
    empirical: float               # smallest grid n from which q(n) <= eps (inf if none)
    extrapolated: float            # power-law solution (inf if eps <= asymptote)
    power_law: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


def recalibration_learning_curve(logits_pool: np.ndarray, y_pool: np.ndarray,
                                 logits_test: np.ndarray, y_test: np.ndarray,
                                 method: str = "temperature", metric: str = "ece",
                                 grid: list[int] | None = None, n_rep: int = 200,
                                 delta: float = 0.1, seed: int = 0) -> LearningCurve:
    rng = np.random.default_rng(seed)
    fn = METRICS[metric]
    make = RECALIBRATORS[method]
    pooled = fn(make().fit(logits_pool, y_pool).predict_proba(logits_test), y_test)
    if grid is None:
        grid = [g for g in (25, 50, 75, 100, 150, 200, 300, 400, 600, 800, 1000)
                if g <= len(y_pool)]
    excess = np.empty((len(grid), n_rep))
    for i, n in enumerate(grid):
        for r in range(n_rep):
            idx = rng.choice(len(y_pool), size=n, replace=False)
            p = make().fit(logits_pool[idx], y_pool[idx]).predict_proba(logits_test)
            excess[i, r] = fn(p, y_test) - pooled
    return LearningCurve(method, metric, list(grid), excess.tolist(), float(pooled), delta)


def _power_law(n, a, b, c):
    return a * np.power(n, -b) + c


def fit_power_law(grid: np.ndarray, q: np.ndarray) -> dict:
    grid, q = np.asarray(grid, float), np.asarray(q, float)
    p0 = (max(q[0] - q[-1], 1e-3) * grid[0] ** 0.5, 0.5, q[-1])
    try:
        (a, b, c), _ = curve_fit(_power_law, grid, q, p0=p0, maxfev=20_000,
                                 bounds=([0.0, 0.05, -1.0], [np.inf, 3.0, 1.0]))
    except RuntimeError:
        return {"a": float("nan"), "b": float("nan"), "c": float("nan"), "rmse": float("nan")}
    rmse = float(np.sqrt(np.mean((_power_law(grid, a, b, c) - q) ** 2)))
    return {"a": float(a), "b": float(b), "c": float(c), "rmse": rmse}


def n_star(curve: LearningCurve, eps: float, delta: float | None = None) -> NStarEstimate:
    d = curve.delta if delta is None else delta
    grid = np.asarray(curve.grid)
    q = curve.quantile(d)
    ok = q <= eps
    # smallest n such that the requirement holds at n and at every larger grid size
    tail_ok = np.flip(np.logical_and.accumulate(np.flip(ok)))
    empirical = float(grid[np.argmax(tail_ok)]) if tail_ok.any() else float("inf")
    pl = fit_power_law(grid, q)
    a, b, c = pl["a"], pl["b"], pl["c"]
    if np.isfinite(a) and eps > c and a > 0:
        extrap = float(np.ceil((a / (eps - c)) ** (1.0 / b)))
    elif np.isfinite(a) and a == 0 and eps > c:
        extrap = float(grid[0])
    else:
        extrap = float("inf")
    return NStarEstimate(eps, d, empirical, extrap, pl)
