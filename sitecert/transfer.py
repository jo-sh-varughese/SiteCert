"""Cross-cancer transfer of site certification (hypothesis H5).

Question: if hospital h has been audited for cancer A, how much of that evidence carries over to
cancer B at the same hospital? Two transfer channels are measured:

1. **Drift and budget transfer.** Per (cancer, hospital), the unlabeled drift magnitude (C2ST AUC)
   and the recalibration budget N*_fit are computed. Transfer holds if their rank across
   hospitals agrees between cancers (Spearman rho across hospitals).
2. **Harmonisation transfer.** A hospital-level feature alignment (CORAL: match mean and
   covariance to the source hospital) is fitted on *cancer A's unlabeled* features at h and
   applied unchanged to cancer B at h. It is compared with no alignment and with alignment fitted
   on cancer B itself (the oracle that needs B's unlabeled images). Transfer holds if the
   transferred map recovers a large share of the oracle's reduction in drift and miscalibration.

The CORAL target statistics include each cancer's case mix, so prevalence differences between
cancers are an expected source of imperfect transfer, and the analysis reports them as such.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import spearmanr

from sitecert.calibration.metrics import ece
from sitecert.calibration.scalers import TemperatureScaling
from sitecert.certify.sample_complexity import n_star, recalibration_learning_curve
from sitecert.data.schema import Cohort
from sitecert.drift.covariate import DomainClassifier


class CoralMap:
    """Affine map x -> (x - mu_t) C_t^{-1/2} C_s^{1/2} + mu_s aligning target to source moments."""

    def __init__(self, reg: float = 1e-3):
        self.reg = reg

    @staticmethod
    def _sqrt(C: np.ndarray, inv: bool = False) -> np.ndarray:
        w, V = np.linalg.eigh(C)
        w = np.clip(w, 1e-12, None)
        return (V * (w ** (-0.5 if inv else 0.5))) @ V.T

    def fit(self, X_src: np.ndarray, X_tgt: np.ndarray) -> "CoralMap":
        d = X_src.shape[1]
        Cs = np.cov(X_src, rowvar=False) + self.reg * np.eye(d)
        Ct = np.cov(X_tgt, rowvar=False) + self.reg * np.eye(d)
        self.mu_s, self.mu_t = X_src.mean(0), X_tgt.mean(0)
        self.W = self._sqrt(Ct, inv=True) @ self._sqrt(Cs)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        return (X - self.mu_t) @ self.W + self.mu_s


def _c2st_auc(X_s: np.ndarray, X_t: np.ndarray, seed: int) -> float:
    return DomainClassifier(seed=seed).fit(X_s, X_t).oof_auc


def transfer_study(cohorts: dict[str, Cohort], source: str = "H-SRC", n_rep: int = 40,
                   eps: float = 0.02, delta: float = 0.1, seed: int = 0) -> dict:
    """Run both transfer analyses over every ordered pair of cancers sharing hospital names."""
    from sitecert.pipeline import SourceModel   # local import avoids a cycle

    rng = np.random.default_rng(seed)
    cancers = list(cohorts)
    hospitals = [h for h in cohorts[cancers[0]].names() if h != source]
    models, per_site = {}, {c: {} for c in cancers}
    for c in cancers:
        src_train, src_cal = cohorts[c][source].split(0.6, rng)
        m = SourceModel(overconfidence=2.0, seed=seed).fit(src_train.X, src_train.y)
        ts = TemperatureScaling().fit(m.logits(src_cal.X), src_cal.y)
        models[c] = (m, ts, src_cal)
        for h in hospitals:
            site = cohorts[c][h]
            pool, verify = site.split(0.5, rng)
            curve = recalibration_learning_curve(
                m.logits(pool.X), pool.y, m.logits(verify.X), verify.y, method="temperature",
                grid=[g for g in (25, 50, 100, 200, 400, 800) if g <= pool.n], n_rep=n_rep,
                delta=delta, seed=seed)
            ns = n_star(curve, eps)
            per_site[c][h] = {
                "c2st_auc": _c2st_auc(src_cal.X, site.X, seed),
                "ece_source_calibrated": ece(ts.predict_proba(m.logits(site.X)), site.y),
                "n_star_fit": ns.empirical if np.isfinite(ns.empirical) else ns.extrapolated,
                # continuous power-law solution: the grid value ties too often for rank statistics
                "n_star_extrapolated": ns.extrapolated,
            }

    pairs = []
    for a in cancers:
        for b in cancers:
            if a == b:
                continue
            m_b, ts_b, cal_b = models[b]
            rows = []
            for h in hospitals:
                Xa_h, Xb_h = cohorts[a][h].X, cohorts[b][h].X
                yb = cohorts[b][h].y
                transferred = CoralMap().fit(models[a][2].X, Xa_h)    # fitted on cancer A only
                oracle = CoralMap().fit(cal_b.X, Xb_h)                # fitted on cancer B
                row = {"hospital": h}
                for name, X in (("none", Xb_h), ("transferred", transferred.transform(Xb_h)),
                                ("oracle", oracle.transform(Xb_h))):
                    row[f"c2st_{name}"] = _c2st_auc(cal_b.X, X, seed)
                    row[f"ece_{name}"] = ece(ts_b.predict_proba(m_b.logits(X)), yb)
                rows.append(row)
            gain = lambda k: np.mean([r[f"{k}_none"] - r[f"{k}_transferred"] for r in rows])
            ogain = lambda k: np.mean([r[f"{k}_none"] - r[f"{k}_oracle"] for r in rows])
            pairs.append({
                "from": a, "to": b, "rows": rows,
                "spearman_c2st": _spearman([per_site[a][h]["c2st_auc"] for h in hospitals],
                                           [per_site[b][h]["c2st_auc"] for h in hospitals]),
                "spearman_nstar": _spearman([per_site[a][h]["n_star_extrapolated"] for h in hospitals],
                                            [per_site[b][h]["n_star_extrapolated"] for h in hospitals]),
                "c2st_gain_transferred": float(gain("c2st")), "c2st_gain_oracle": float(ogain("c2st")),
                "ece_gain_transferred": float(gain("ece")), "ece_gain_oracle": float(ogain("ece")),
            })
    return {"cancers": cancers, "hospitals": hospitals, "per_site": per_site, "pairs": pairs}


def _spearman(a: list, b: list) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 3 or np.ptp(a[ok]) == 0 or np.ptp(b[ok]) == 0:
        return float("nan")
    return float(spearmanr(a[ok], b[ok])[0])


def summarise(result: dict, min_oracle_gain: float = 0.005) -> dict:
    """Mean cross-cancer rank agreement, and the share of the oracle harmonisation gain that the
    transferred map recovers (NaN when the oracle itself gains less than ``min_oracle_gain``)."""
    p = result["pairs"]

    def share(k):
        o = np.mean([x[f"{k}_gain_oracle"] for x in p])
        return float(np.mean([x[f"{k}_gain_transferred"] for x in p]) / o) if o > min_oracle_gain else float("nan")

    return {"mean_spearman_c2st": float(np.mean([x["spearman_c2st"] for x in p])),
            "mean_spearman_nstar": float(np.nanmean([x["spearman_nstar"] for x in p])),
            "c2st_gain_share": share("c2st"), "ece_gain_share": share("ece")}
