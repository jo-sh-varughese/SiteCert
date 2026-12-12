"""Split conformal prediction sets, unweighted and shift-weighted.

* ``SplitConformal``: exchangeable calibration data (Vovk et al.; Angelopoulos and Bates).
* ``LabelShiftConformal``: calibration points weighted by w_y = pi_t(y) / pi_s(y); the test
  point's weight depends on the candidate label (Podkopaev and Ramdas, 2021).
* ``CovariateShiftConformal``: weights from a density ratio w(x) = p_t(x) / p_s(x)
  (Tibshirani et al., 2019). Valid only if p(y | x) is shared, which acquisition shift breaks;
  the benchmark measures how much coverage this costs.
"""
from __future__ import annotations

import numpy as np


def lac_scores(probs: np.ndarray) -> np.ndarray:
    """Least-ambiguous-classifier score s(x, k) = 1 - p_k(x) for every label (n, K)."""
    return 1.0 - probs


def aps_scores(probs: np.ndarray) -> np.ndarray:
    """Adaptive prediction set score: probability mass of all labels ranked at or above k."""
    order = np.argsort(-probs, axis=1)
    sorted_p = np.take_along_axis(probs, order, axis=1)
    cum = np.cumsum(sorted_p, axis=1)
    out = np.empty_like(probs)
    np.put_along_axis(out, order, cum, axis=1)
    return out


SCORES = {"lac": lac_scores, "aps": aps_scores}


def conformal_quantile(scores: np.ndarray, alpha: float) -> float:
    n = len(scores)
    k = int(np.ceil((n + 1) * (1 - alpha)))
    return float("inf") if k > n else float(np.sort(scores)[k - 1])


def weighted_quantile(scores: np.ndarray, weights: np.ndarray, test_weight: np.ndarray,
                      alpha: float) -> np.ndarray:
    """(1 - alpha) quantile of sum_i p_i delta_{s_i} + p_test delta_{+inf} for each test weight,
    where p_i = w_i / (sum w + w_test). Returns one threshold per entry of ``test_weight``."""
    order = np.argsort(scores)
    s, w = scores[order], weights[order]
    cum = np.cumsum(w)
    test_weight = np.atleast_1d(np.asarray(test_weight, dtype=float))
    need = (1 - alpha) * (cum[-1] + test_weight)
    pos = np.searchsorted(cum, need, side="left")
    return np.where(pos < len(s), s[np.minimum(pos, len(s) - 1)], np.inf)


class SplitConformal:
    def __init__(self, alpha: float = 0.1, score: str = "lac"):
        self.alpha, self.score = alpha, score
        self.qhat = None

    def fit(self, probs: np.ndarray, y: np.ndarray) -> "SplitConformal":
        s = SCORES[self.score](probs)[np.arange(len(y)), y]
        self.qhat = conformal_quantile(s, self.alpha)
        return self

    def predict(self, probs: np.ndarray) -> np.ndarray:
        return SCORES[self.score](probs) <= self.qhat


class LabelShiftConformal:
    def __init__(self, weights: np.ndarray, alpha: float = 0.1, score: str = "lac"):
        self.w = np.asarray(weights, dtype=float)
        self.alpha, self.score = alpha, score
        self.q = None

    def fit(self, probs: np.ndarray, y: np.ndarray) -> "LabelShiftConformal":
        s = SCORES[self.score](probs)[np.arange(len(y)), y]
        self.q = weighted_quantile(s, self.w[y], self.w, self.alpha)  # one threshold per label
        return self

    def predict(self, probs: np.ndarray) -> np.ndarray:
        return SCORES[self.score](probs) <= self.q[None, :]


class CovariateShiftConformal:
    def __init__(self, alpha: float = 0.1, score: str = "lac"):
        self.alpha, self.score = alpha, score

    def fit(self, probs: np.ndarray, y: np.ndarray, w_cal: np.ndarray) -> "CovariateShiftConformal":
        self.s = SCORES[self.score](probs)[np.arange(len(y)), y]
        self.w_cal = np.asarray(w_cal, dtype=float)
        return self

    def predict(self, probs: np.ndarray, w_test: np.ndarray) -> np.ndarray:
        q = weighted_quantile(self.s, self.w_cal, w_test, self.alpha)
        return SCORES[self.score](probs) <= q[:, None]


def set_metrics(sets: np.ndarray, y: np.ndarray) -> dict:
    covered = sets[np.arange(len(y)), y]
    K = sets.shape[1]
    per_class = [float(covered[y == k].mean()) if np.any(y == k) else float("nan")
                 for k in range(K)]
    return {"coverage": float(covered.mean()), "avg_size": float(sets.sum(1).mean()),
            "worst_class_coverage": float(np.nanmin(per_class)),
            "class_coverage": per_class, "empty_rate": float((sets.sum(1) == 0).mean())}
