"""Conformal risk control (Angelopoulos et al., 2024) for clinically weighted set losses.

Prediction sets are C_lambda(x) = {k : p_k(x) >= 1 - lambda}; they grow with lambda, so any
loss of the form cost(y) * 1[y not in C_lambda(x)] is non-increasing in lambda. The selected

    lambda_hat = inf { lambda : n / (n + 1) * R_n(lambda) + B / (n + 1) <= alpha }

guarantees E[L(C_lambda_hat(X), Y)] <= alpha for exchangeable target data, where B bounds the
loss. With unit costs the guarantee reduces to marginal coverage 1 - alpha.
"""
from __future__ import annotations

import numpy as np

# Per-class costs of excluding the true class from a prediction set. Illustrative values: the
# cervical profile is to be replaced by costs derived from the pathologist-defined TissueNet
# error-cost matrix (Lomenie et al., 2022) and the oral profile set with the clinical advisor.
CERVICAL_TRIAGE_COSTS = np.array([0.3, 0.6, 1.0, 1.0])   # normal, LSIL, HSIL, cancer
ORAL_TRIAGE_COSTS = np.array([0.3, 0.8, 1.0])            # normal, dysplasia, OSCC
_COSTS_BY_LABELS = {
    ("normal", "LSIL", "HSIL", "cancer"): CERVICAL_TRIAGE_COSTS,
    ("normal", "dysplasia", "OSCC"): ORAL_TRIAGE_COSTS,
}


def default_costs(class_names: tuple[str, ...]) -> np.ndarray:
    """Clinical cost profile for a label space; unit costs (plain coverage) if none is defined."""
    return _COSTS_BY_LABELS.get(tuple(class_names), np.ones(len(class_names)))


def sets_at(probs: np.ndarray, lam: float) -> np.ndarray:
    return probs >= 1.0 - lam


def weighted_miss_loss(probs: np.ndarray, y: np.ndarray, lambdas: np.ndarray,
                       costs: np.ndarray | None = None) -> np.ndarray:
    """(len(lambdas), n) matrix of losses cost(y_i) * 1[y_i not in C_lambda(x_i)]."""
    c = np.ones(probs.shape[1]) if costs is None else np.asarray(costs, dtype=float)
    p_true = probs[np.arange(len(y)), y]
    miss = p_true[None, :] < 1.0 - lambdas[:, None]
    return miss * c[y][None, :]


class ConformalRiskControl:
    def __init__(self, alpha: float = 0.1, costs: np.ndarray | None = None,
                 grid: int = 1001):
        self.alpha = alpha
        self.costs = costs
        self.B = 1.0 if costs is None else float(np.max(costs))
        self.lambdas = np.linspace(0.0, 1.0, grid)
        self.lam = None

    def fit(self, probs: np.ndarray, y: np.ndarray) -> "ConformalRiskControl":
        n = len(y)
        risk = weighted_miss_loss(probs, y, self.lambdas, self.costs).mean(axis=1)
        ok = (n / (n + 1)) * risk + self.B / (n + 1) <= self.alpha
        self.lam = float(self.lambdas[np.argmax(ok)]) if ok.any() else 1.0
        return self

    def predict(self, probs: np.ndarray) -> np.ndarray:
        return sets_at(probs, self.lam)

    def risk(self, probs: np.ndarray, y: np.ndarray) -> float:
        return float(weighted_miss_loss(probs, y, np.array([self.lam]), self.costs).mean())
