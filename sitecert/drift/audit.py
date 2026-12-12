"""Unlabeled drift audit: is a target site's shift explained by prevalence alone?

Under pure prevalence shift, p_t(x) = sum_k pi_t(k) p_s(x | k). The audit therefore
(1) tests for any feature drift (C2ST, MMD) and prediction drift (BBSD), (2) estimates the
target prior by MLLS, (3) importance-resamples the source with weights w_y = pi_t / pi_s and
re-tests against the target. If drift disappears after label reweighting, prevalence shift
suffices and the label-free ``PriorShift`` correction is the principled remedy; if it
persists, p(x | y) changed (acquisition shift) and target labels are needed.

Identifiability caveat: once p(x | y) moves, a change in the prior is not identifiable from
unlabeled data without further assumptions. The split between ``acquisition_shift`` (prediction
histogram unchanged) and ``mixed_shift`` is therefore a heuristic; strong acquisition shift that
moves predictions across class boundaries is reported as ``mixed_shift``. The decision-relevant
distinction, prevalence-explained versus not, is the one the residual test supports.

Annotation shift changes p(y | x) without touching p(x), so no unlabeled test can detect it.
The audit reports this limitation explicitly; ``calibration_consistency_test`` covers it once
a labeled target sample exists.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from sitecert.calibration.metrics import ece
from sitecert.drift.covariate import classifier_two_sample_test, mmd_test
from sitecert.drift.label_shift import bbse, bbsd_test, mlls_em

VERDICTS = ("no_detected_shift", "prevalence_shift", "acquisition_shift", "mixed_shift")


@dataclass
class DriftAudit:
    site: str
    c2st_auc: float
    c2st_p: float
    mmd2: float
    mmd_p: float
    bbsd_p: float
    pi_source: list
    pi_target_mlls: list
    pi_target_bbse: list
    prior_l1_shift: float
    residual_mmd_p: float
    verdict: str
    alpha: float

    def to_dict(self) -> dict:
        return asdict(self)


def audit_site(site: str, X_s: np.ndarray, y_s: np.ndarray, probs_s: np.ndarray,
               X_t: np.ndarray, probs_t: np.ndarray, alpha: float = 0.05,
               seed: int = 0) -> DriftAudit:
    """Audit target drift using source labels but **no** target labels.

    ``probs_s`` / ``probs_t`` must come from the source-calibrated model.
    """
    K = probs_s.shape[1]
    rng = np.random.default_rng(seed)
    c2st, _ = classifier_two_sample_test(X_s, X_t, seed=seed)
    mmd = mmd_test(X_s, X_t, seed=seed)
    bbsd = bbsd_test(probs_s, probs_t)

    pi_s = np.bincount(y_s, minlength=K) / len(y_s)
    em = mlls_em(probs_t, pi_s)
    bb = bbse(probs_s, y_s, probs_t)

    # Reweight the source to the estimated target prior by rejection sampling: accept case i with
    # probability w_i / max(w). Resampling *with replacement* would create exact duplicates, whose
    # unit kernel values bias the MMD upward and falsely reject "prevalence alone".
    w = em["weights"][y_s]
    keep = rng.random(len(y_s)) < w / w.max()
    resid = mmd_test(X_s[keep], X_t, seed=seed + 1)

    a = alpha / 3.0  # Bonferroni over the three detection tests
    detected = min(c2st.p_value, mmd.p_value, bbsd.p_value) < a
    l1 = float(np.abs(em["pi_t"] - pi_s).sum())
    # Evidence of a prior change comes from the prediction histogram (BBSD), not from the size
    # of the MLLS estimate: under acquisition shift p(x | y) moves, MLLS is biased, and a
    # spurious prior change of several points appears even when pi_t = pi_s.
    prior_changed = bbsd.p_value < a
    if not detected:
        verdict = "no_detected_shift"
    elif resid.p_value >= alpha:
        verdict = "prevalence_shift"
    elif not prior_changed:
        verdict = "acquisition_shift"
    else:
        verdict = "mixed_shift"
    return DriftAudit(site, c2st.statistic, c2st.p_value, mmd.statistic, mmd.p_value,
                      bbsd.p_value, pi_s.tolist(), em["pi_t"].tolist(), bb["pi_t"].tolist(),
                      l1, resid.p_value, verdict, alpha)


def calibration_consistency_test(probs: np.ndarray, y: np.ndarray, n_boot: int = 1000,
                                 n_bins: int = 15, seed: int = 0) -> dict:
    """Labeled test of H0 "the model is calibrated at this site" by consistency resampling:
    labels are redrawn from the model's own probabilities and the observed ECE is compared
    with the resulting null distribution. Detects annotation and acquisition shift alike."""
    rng = np.random.default_rng(seed)
    obs = ece(probs, y, n_bins)
    cum = np.cumsum(probs, axis=1)
    null = np.empty(n_boot)
    for b in range(n_boot):
        y_star = np.minimum((rng.random((len(y), 1)) > cum).sum(1), probs.shape[1] - 1)
        null[b] = ece(probs, y_star, n_bins)
    return {"ece": obs, "p_value": float((1 + np.sum(null >= obs)) / (1 + n_boot)),
            "null_mean": float(null.mean())}
