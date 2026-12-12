"""Post-hoc recalibration maps from logits to probabilities.

Every recaliber exposes ``fit(logits, y) -> self`` and ``predict_proba(logits) -> probs``.
``PriorShift`` is the exception: it needs no target labels, only an estimate of the target
class prior (from ``sitecert.drift.label_shift``).
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize, minimize_scalar

from sitecert.calibration.metrics import EPS, softmax


def _nll_from_logits(z: np.ndarray, y: np.ndarray) -> float:
    z = z - z.max(axis=1, keepdims=True)
    lse = np.log(np.exp(z).sum(axis=1))
    return float(np.mean(lse - z[np.arange(len(y)), y]))


class Identity:
    def fit(self, logits: np.ndarray, y: np.ndarray) -> "Identity":
        return self

    def predict_proba(self, logits: np.ndarray) -> np.ndarray:
        return softmax(logits)


class TemperatureScaling:
    """Single-parameter temperature scaling (Guo et al., 2017), fit by NLL on log T."""

    def __init__(self, bounds: tuple[float, float] = (-3.0, 3.0)):
        self.bounds = bounds
        self.T = 1.0

    def fit(self, logits: np.ndarray, y: np.ndarray) -> "TemperatureScaling":
        res = minimize_scalar(lambda lt: _nll_from_logits(logits / np.exp(lt), y),
                              bounds=self.bounds, method="bounded")
        self.T = float(np.exp(res.x))
        return self

    def predict_proba(self, logits: np.ndarray) -> np.ndarray:
        return softmax(logits / self.T)


class BiasCorrectedTemperatureScaling:
    """Temperature plus per-class bias (BCTS; Alexandari et al., 2020). The bias terms absorb
    the prior mismatch that plain temperature scaling cannot, at the cost of K-1 extra
    parameters and therefore a larger target-label requirement."""

    def __init__(self, l2: float = 1e-3):
        self.l2 = l2
        self.T, self.b = 1.0, None

    def fit(self, logits: np.ndarray, y: np.ndarray) -> "BiasCorrectedTemperatureScaling":
        K = logits.shape[1]

        def obj(theta):
            lt, b = theta[0], np.concatenate([[0.0], theta[1:]])  # first bias fixed: identifiable
            return _nll_from_logits(logits / np.exp(lt) + b, y) + self.l2 * np.sum(b ** 2)

        res = minimize(obj, np.zeros(K), method="L-BFGS-B",
                       bounds=[(-3.0, 3.0)] + [(-10.0, 10.0)] * (K - 1))
        self.T = float(np.exp(res.x[0]))
        self.b = np.concatenate([[0.0], res.x[1:]])
        return self

    def predict_proba(self, logits: np.ndarray) -> np.ndarray:
        return softmax(logits / self.T + self.b)


class PriorShift:
    """Bayes-rule prior correction p_t(y|x) ∝ w_y p_s(y|x) with w = pi_t / pi_s
    (Saerens et al., 2002). Valid under pure prevalence shift; label-free at the target."""

    def __init__(self, weights: np.ndarray, base=None):
        self.w = np.asarray(weights, dtype=float)
        self.base = base if base is not None else Identity()

    def fit(self, logits: np.ndarray, y: np.ndarray) -> "PriorShift":
        return self

    def predict_proba(self, logits: np.ndarray) -> np.ndarray:
        p = self.base.predict_proba(logits) * self.w
        return p / np.clip(p.sum(axis=1, keepdims=True), EPS, None)


RECALIBRATORS = {
    "none": Identity,
    "temperature": TemperatureScaling,
    "bcts": BiasCorrectedTemperatureScaling,
}
