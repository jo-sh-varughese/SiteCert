"""Discrimination and calibration metrics for K-class probabilistic predictions.

All functions take ``probs`` of shape (n, K) with rows summing to one and integer labels
``y`` of shape (n,).
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import f1_score, roc_auc_score

EPS = 1e-12


def softmax(logits: np.ndarray) -> np.ndarray:
    z = logits - logits.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def accuracy(probs: np.ndarray, y: np.ndarray) -> float:
    return float(np.mean(probs.argmax(1) == y))


def nll(probs: np.ndarray, y: np.ndarray) -> float:
    return float(-np.mean(np.log(np.clip(probs[np.arange(len(y)), y], EPS, 1.0))))


def brier(probs: np.ndarray, y: np.ndarray) -> float:
    """Multi-class Brier score: mean squared distance to the one-hot label (range [0, 2])."""
    onehot = np.eye(probs.shape[1])[y]
    return float(np.mean(np.sum((probs - onehot) ** 2, axis=1)))


def _bin_edges(conf: np.ndarray, n_bins: int, strategy: str) -> np.ndarray:
    if strategy == "uniform":
        return np.linspace(0.0, 1.0, n_bins + 1)
    if strategy == "quantile":   # equal-mass bins
        edges = np.quantile(conf, np.linspace(0.0, 1.0, n_bins + 1))
        edges[0], edges[-1] = 0.0, 1.0
        return edges
    raise ValueError(f"unknown binning strategy {strategy!r}")


def reliability_table(conf: np.ndarray, correct: np.ndarray, n_bins: int = 15,
                      strategy: str = "uniform") -> dict[str, np.ndarray]:
    """Per-bin counts, mean confidence and empirical accuracy for a reliability diagram."""
    edges = _bin_edges(conf, n_bins, strategy)
    ids = np.clip(np.searchsorted(edges, conf, side="right") - 1, 0, n_bins - 1)
    count = np.bincount(ids, minlength=n_bins).astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean_conf = np.bincount(ids, weights=conf, minlength=n_bins) / count
        acc = np.bincount(ids, weights=correct.astype(float), minlength=n_bins) / count
    return {"edges": edges, "count": count, "conf": mean_conf, "acc": acc}


def ece(probs: np.ndarray, y: np.ndarray, n_bins: int = 15, strategy: str = "uniform") -> float:
    """Top-label expected calibration error (Naeini et al., 2015; Guo et al., 2017)."""
    conf = probs.max(1)
    t = reliability_table(conf, probs.argmax(1) == y, n_bins, strategy)
    m = t["count"] > 0
    return float(np.sum(t["count"][m] / len(y) * np.abs(t["acc"][m] - t["conf"][m])))


def classwise_ece(probs: np.ndarray, y: np.ndarray, n_bins: int = 15) -> float:
    """Mean over classes of the binned calibration error of p_k against 1[y = k]
    (Kull et al., 2019). Sensitive to miscalibration of minority classes such as 3+."""
    out = []
    for k in range(probs.shape[1]):
        t = reliability_table(probs[:, k], y == k, n_bins, "uniform")
        m = t["count"] > 0
        out.append(np.sum(t["count"][m] / len(y) * np.abs(t["acc"][m] - t["conf"][m])))
    return float(np.mean(out))


def auroc(probs: np.ndarray, y: np.ndarray) -> float:
    """Macro one-vs-rest AUROC over the classes present in ``y``."""
    present = np.unique(y)
    if len(present) < 2:
        return float("nan")
    if probs.shape[1] == 2:
        return float(roc_auc_score(y, probs[:, 1]))
    return float(np.mean([roc_auc_score(y == k, probs[:, k]) for k in present]))


def macro_f1(probs: np.ndarray, y: np.ndarray) -> float:
    return float(f1_score(y, probs.argmax(1), average="macro",
                          labels=np.arange(probs.shape[1]), zero_division=0))


METRICS = {"accuracy": accuracy, "auroc": auroc, "macro_f1": macro_f1, "nll": nll,
           "brier": brier, "ece": ece, "classwise_ece": classwise_ece}


# TissueNet challenge error weights for (true, predicted) over normal / LSIL / HSIL / cancer, set
# by expert pathologist consensus [lomenie2022tissuenet, J Pathol Inform 2022, Fig. / metric
# section]. Symmetric; non-adjacent errors cost more. Score = 1 - mean cost.
TISSUENET_COST = np.array([[0.0, 0.1, 0.7, 1.0],
                           [0.1, 0.0, 0.3, 0.7],
                           [0.7, 0.3, 0.0, 0.3],
                           [1.0, 0.7, 0.3, 0.0]])


def cost_score(y_pred: np.ndarray, y: np.ndarray, cost: np.ndarray = TISSUENET_COST) -> float:
    """TissueNet score: 1 minus the mean misclassification cost of hard predictions."""
    return float(1.0 - cost[np.asarray(y), np.asarray(y_pred)].mean())


def bayes_decision(probs: np.ndarray, cost: np.ndarray = TISSUENET_COST) -> np.ndarray:
    """Cost-minimising class under the model's probabilities: argmin_j sum_k p_k cost[k, j].
    Optimal only if ``probs`` are calibrated, which is what the site certificate guards."""
    return np.argmin(probs @ cost, axis=1)


def evaluate(probs: np.ndarray, y: np.ndarray) -> dict[str, float]:
    return {name: fn(probs, y) for name, fn in METRICS.items()}


def bootstrap_ci(metric, probs: np.ndarray, y: np.ndarray, n_boot: int = 1000,
                 level: float = 0.95, seed: int = 0) -> tuple[float, float, float]:
    """Point estimate and percentile bootstrap interval for any metric(probs, y)."""
    rng = np.random.default_rng(seed)
    n = len(y)
    stats = np.array([metric(probs[i], y[i]) for i in
                      (rng.integers(0, n, n) for _ in range(n_boot))])
    lo, hi = np.nanquantile(stats, [(1 - level) / 2, (1 + level) / 2])
    return float(metric(probs, y)), float(lo), float(hi)
