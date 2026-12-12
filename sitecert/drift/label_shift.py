"""Label (prevalence) shift estimation and detection from unlabeled target predictions.

* ``bbse``: black-box shift estimation, w = C^{-1} mu_t (Lipton et al., 2018).
* ``mlls_em``: maximum-likelihood prior estimation by EM (Saerens et al., 2002); accurate when
  the source probabilities are calibrated, e.g. by BCTS (Alexandari et al., 2020).
* ``bbsd_test``: chi-square test on the predicted-label histogram (black-box shift detection,
  Rabanser et al., 2019).
"""
from __future__ import annotations

import numpy as np
from scipy.stats import chi2_contingency

from sitecert.drift.covariate import TestResult


def joint_confusion(probs: np.ndarray, y: np.ndarray, K: int) -> np.ndarray:
    """C[i, j] = P_s(yhat = i, y = j) from hard source predictions."""
    C = np.zeros((K, K))
    np.add.at(C, (probs.argmax(1), y), 1.0)
    return C / len(y)


def bbse(probs_src: np.ndarray, y_src: np.ndarray, probs_tgt: np.ndarray) -> dict:
    K = probs_src.shape[1]
    C = joint_confusion(probs_src, y_src, K)
    mu_t = np.bincount(probs_tgt.argmax(1), minlength=K) / len(probs_tgt)
    w, *_ = np.linalg.lstsq(C, mu_t, rcond=None)
    w = np.clip(w, 0.0, None)
    pi_s = np.bincount(y_src, minlength=K) / len(y_src)
    pi_t = w * pi_s
    pi_t = pi_t / pi_t.sum() if pi_t.sum() > 0 else pi_s.copy()
    return {"pi_t": pi_t, "weights": _weights(pi_t, pi_s), "condition_number": float(np.linalg.cond(C))}


def mlls_em(probs_tgt: np.ndarray, pi_s: np.ndarray, max_iter: int = 1000,
            tol: float = 1e-8) -> dict:
    pi_s = np.asarray(pi_s, dtype=float)
    pi_t = pi_s.copy()
    for it in range(max_iter):
        post = probs_tgt * (pi_t / pi_s)
        post /= post.sum(axis=1, keepdims=True)
        new = post.mean(axis=0)
        if np.max(np.abs(new - pi_t)) < tol:
            pi_t = new
            break
        pi_t = new
    return {"pi_t": pi_t, "weights": _weights(pi_t, pi_s), "iterations": it + 1}


def _weights(pi_t: np.ndarray, pi_s: np.ndarray) -> np.ndarray:
    return np.where(pi_s > 0, pi_t / np.clip(pi_s, 1e-12, None), 0.0)


def bbsd_test(probs_src: np.ndarray, probs_tgt: np.ndarray) -> TestResult:
    K = probs_src.shape[1]
    table = np.stack([np.bincount(probs_src.argmax(1), minlength=K),
                      np.bincount(probs_tgt.argmax(1), minlength=K)])
    table = table[:, table.sum(0) > 0]
    if table.shape[1] < 2:
        return TestResult(0.0, 1.0, "bbsd_chi2")
    stat, p, *_ = chi2_contingency(table)
    return TestResult(float(stat), float(p), "bbsd_chi2")
