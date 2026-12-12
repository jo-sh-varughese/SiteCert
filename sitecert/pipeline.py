"""End-to-end SiteCert run: source model -> drift audit -> recalibration -> conformal -> N* -> certificate.

Per target site the cases are split into a *fitting pool* (labels used for recalibration and
learning curves) and a disjoint *verification set* (labels used for the ECE bound, conformal
calibration of the deployed sets and all reported metrics). Labels of the target site are never
used by the drift audit.
"""
from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from sitecert.calibration.metrics import ece, evaluate
from sitecert.calibration.scalers import (BiasCorrectedTemperatureScaling, PriorShift,
                                          TemperatureScaling)
from sitecert.certify.bounds import (conformal_pac_n, ece_certificate_n, ece_n,
                                     ece_upper_betting, ece_upper_hoeffding)
from sitecert.certify.certificate import DeploymentCertificate
from sitecert.certify.sample_complexity import n_star, recalibration_learning_curve
from sitecert.conformal.risk import ConformalRiskControl, default_costs
from sitecert.conformal.split import (CovariateShiftConformal, LabelShiftConformal,
                                      SplitConformal, set_metrics)
from sitecert.data.schema import Cohort
from sitecert.data.synthetic import BenchmarkSpec, default_benchmark, generate_cohort
from sitecert.drift.audit import audit_site, calibration_consistency_test
from sitecert.drift.covariate import DomainClassifier


@dataclass
class RunConfig:
    alpha: float = 0.10            # conformal miscoverage level
    delta: float = 0.10            # total failure probability of the certificate
    eps_coverage: float = 0.05     # tolerated coverage shortfall
    eps_recal: float = 0.02        # tolerated excess ECE of the fitted recalibrator
    eps_ece: float = 0.08          # ECE estimation radius used to size the verification set
    ece_tolerance: float = 0.10    # deployable if certified ECE upper bound <= this
    cert_bins: int = 5             # bins of the certified (fixed-edge) ECE
    n_labeled_fit: int = 300       # labeled target cases spent on recalibration
    source_train_frac: float = 0.6
    target_pool_frac: float = 0.375
    overconfidence: float = 2.0    # logit sharpening emulating deep-network overconfidence
    n_rep: int = 100               # learning-curve subsamples per grid point
    n_conformal_splits: int = 50   # repeated calibrate/evaluate halves of the verification set
    seed: int = 0


class SourceModel:
    """Multinomial logistic head on frozen features, standing in for the deployed classifier."""

    def __init__(self, overconfidence: float = 1.0, seed: int = 0):
        self.k = overconfidence
        self.clf = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=5000,
                                                                      random_state=seed))

    def fit(self, X: np.ndarray, y: np.ndarray) -> "SourceModel":
        self.clf.fit(X, y)
        return self

    def logits(self, X: np.ndarray) -> np.ndarray:
        return self.k * self.clf.decision_function(X)


def choose_recalibrator(verdict: str) -> str:
    """Prevalence change moves the optimal class biases, which temperature scaling cannot
    represent, so BCTS is used whenever the audit implicates the prior."""
    return "bcts" if verdict in ("prevalence_shift", "mixed_shift") else "temperature"


def run_site(name: str, cohort: Cohort, src_cal, model: SourceModel, src_ts: TemperatureScaling,
             cfg: RunConfig, rng: np.random.Generator) -> dict:
    site = cohort[name]
    pool, verify = site.split(cfg.target_pool_frac, rng)
    zs, zp, zv = model.logits(src_cal.X), model.logits(pool.X), model.logits(verify.X)
    ps, pp, pv = src_ts.predict_proba(zs), src_ts.predict_proba(zp), src_ts.predict_proba(zv)

    audit = audit_site(name, src_cal.X, src_cal.y, ps, pool.X, pp, seed=cfg.seed)
    method = choose_recalibrator(audit.verdict)

    fit_idx = rng.choice(pool.n, size=min(cfg.n_labeled_fit, pool.n), replace=False)
    zf, yf = zp[fit_idx], pool.y[fit_idx]
    recals = {
        "source_ts": src_ts,
        "prior_shift_mlls": PriorShift(np.asarray(audit.pi_target_mlls) /
                                       np.asarray(audit.pi_source), base=src_ts),
        "site_ts": TemperatureScaling().fit(zf, yf),
        "site_bcts": BiasCorrectedTemperatureScaling().fit(zf, yf),
    }
    metrics = {k: evaluate(r.predict_proba(zv), verify.y) for k, r in recals.items()}
    chosen = recals["site_bcts" if method == "bcts" else "site_ts"]
    pv_after = chosen.predict_proba(zv)

    # conformal: repeated random halves of the verification set (calibrate / evaluate)
    w_label = np.asarray(audit.pi_target_mlls) / np.asarray(audit.pi_source)
    dom = DomainClassifier(seed=cfg.seed).fit(src_cal.X, pool.X)
    w_src, w_ver = dom.density_ratio(src_cal.X), dom.density_ratio(verify.X)
    fixed = {   # calibrated once on source data; only the evaluation half varies
        "source split": SplitConformal(cfg.alpha).fit(ps, src_cal.y),
        "label-shift weighted": LabelShiftConformal(w_label, cfg.alpha).fit(ps, src_cal.y),
        "covariate-shift weighted": CovariateShiftConformal(cfg.alpha).fit(ps, src_cal.y, w_src),
    }
    runs: dict[str, list] = {k: [] for k in [*fixed, "site-labeled split", "crc_clinical"]}
    half = verify.n // 2
    for _ in range(cfg.n_conformal_splits):
        perm = rng.permutation(verify.n)
        cal_i, ev_i = perm[:half], perm[half:]
        yv = verify.y[ev_i]
        for k, cp in fixed.items():
            sets = (cp.predict(pv[ev_i], w_ver[ev_i]) if k == "covariate-shift weighted"
                    else cp.predict(pv[ev_i]))
            runs[k].append(set_metrics(sets, yv))
        runs["site-labeled split"].append(set_metrics(
            SplitConformal(cfg.alpha).fit(pv_after[cal_i], verify.y[cal_i]).predict(pv_after[ev_i]), yv))
        crc = ConformalRiskControl(cfg.alpha, default_costs(cohort.class_names)).fit(pv_after[cal_i],
                                                                         verify.y[cal_i])
        runs["crc_clinical"].append({"lambda": crc.lam, "risk": crc.risk(pv_after[ev_i], yv),
                                 **set_metrics(crc.predict(pv_after[ev_i]), yv)})
    agg = {k: _aggregate(v) for k, v in runs.items()}
    crc_res = agg.pop("crc_clinical")
    conformal = agg

    # labeled check of the label-free correction: annotation shift shows up only here
    p_prior = recals["prior_shift_mlls"].predict_proba(zv)
    labeled_test = calibration_consistency_test(p_prior, verify.y, n_boot=300, seed=cfg.seed)

    curve = recalibration_learning_curve(zp, pool.y, zv, verify.y, method=method,
                                         metric="ece", n_rep=cfg.n_rep, delta=cfg.delta,
                                         seed=cfg.seed)
    ns = n_star(curve, cfg.eps_recal)
    fit_req = ns.empirical if math.isfinite(ns.empirical) else ns.extrapolated

    d_half = cfg.delta / 2   # ECE bound and coverage guarantee share the verification set
    conf_v, corr_v = pv_after.max(1), pv_after.argmax(1) == verify.y
    resid_var = float(((corr_v - conf_v) ** 2).mean())
    cert = DeploymentCertificate(
        site=name, drift_verdict=audit.verdict, n_labeled=len(fit_idx) + verify.n,
        eps=cfg.eps_coverage, delta=cfg.delta, alpha=cfg.alpha, ece_tolerance=cfg.ece_tolerance,
        n_star={"recalibration_fit": fit_req,
                # Proposition 2 planning size at the observed residual variance; the worst-case
                # Proposition 1 size is reported alongside in ``certificate_bounds``
                "ece_verification": ece_certificate_n(cfg.eps_ece, d_half, cfg.cert_bins, resid_var),
                "conformal_verification": conformal_pac_n(cfg.alpha, cfg.eps_coverage, d_half)},
        metrics_before=metrics["source_ts"],
        metrics_after=metrics["site_bcts" if method == "bcts" else "site_ts"],
        ece_upper_bound=ece_upper_betting(conf_v, corr_v, cfg.cert_bins, d_half),
        conformal=conformal["site-labeled split"], recalibrator=method,
        labeled_calibration_p=labeled_test["p_value"],
    ).decide()

    return {
        "site": name, "meta": {k: v for k, v in site.meta.items()},
        "n_pool": pool.n, "n_verify": verify.n, "audit": audit.to_dict(),
        "calibration_test_source_ts": calibration_consistency_test(pv, verify.y, n_boot=300,
                                                                   seed=cfg.seed),
        "calibration_test_prior_corrected": labeled_test,
        "metrics": metrics, "conformal": conformal, "crc_clinical": crc_res,
        "learning_curve": {"grid": curve.grid, "q": curve.quantile().tolist(),
                           "median": np.median(np.asarray(curve.excess), axis=1).tolist(),
                           "pooled_ece": curve.pooled_risk, "method": method},
        "n_star": ns.to_dict(), "certificate": cert.to_dict(),
        "certificate_bounds": {
            "residual_variance": resid_var,
            "ece_upper_hoeffding": ece_upper_hoeffding(conf_v, corr_v, cfg.cert_bins, d_half),
            "ece_upper_betting": cert.ece_upper_bound,
            "n_ece_worst_case": ece_n(cfg.eps_ece, d_half, cfg.cert_bins)},
        "certificate_md": cert.to_markdown(),
        "_plot": {"probs_before": pv, "probs_after": pv_after, "y": verify.y},
    }


def run_benchmark(spec: BenchmarkSpec | None = None, cfg: RunConfig | None = None,
                  out_dir: str | Path = "results/benchmark", fig_dir: str | Path = "figures",
                  make_figures: bool = True) -> dict:
    spec = spec or default_benchmark()
    cfg = cfg or RunConfig()
    t0 = time.time()
    rng = np.random.default_rng(cfg.seed)
    cohort = generate_cohort(spec)
    src_name = next(s.name for s in spec.sites if s.role == "source")
    src_train, src_cal = cohort[src_name].split(cfg.source_train_frac, rng)
    model = SourceModel(cfg.overconfidence, cfg.seed).fit(src_train.X, src_train.y)
    zc = model.logits(src_cal.X)
    src_ts = TemperatureScaling().fit(zc, src_cal.y)
    source = {"site": src_name, "n_train": src_train.n, "n_cal": src_cal.n,
              "temperature": src_ts.T,
              "metrics_raw": evaluate(TemperatureScaling().predict_proba(zc), src_cal.y),
              "metrics_ts": evaluate(src_ts.predict_proba(zc), src_cal.y)}

    sites = [run_site(s.name, cohort, src_cal, model, src_ts, cfg, rng)
             for s in spec.sites if s.role != "source"]

    out_dir, fig_dir = Path(out_dir), Path(fig_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    figures = make_figures and _figures(sites, cfg, fig_dir)
    result = {"config": asdict(cfg), "benchmark": spec.to_dict(), "cohort": cohort.summary(),
              "source": source,
              "sites": [{k: v for k, v in s.items() if not k.startswith("_")} for s in sites],
              "figures": [str(p) for p in figures] if figures else [],
              "runtime_s": round(time.time() - t0, 1)}
    (out_dir / "results.json").write_text(json.dumps(result, indent=2, default=_default))
    (out_dir / "certificates.md").write_text(
        "# SiteCert deployment certificates (semi-synthetic benchmark)\n\n" +
        "\n".join(s["certificate_md"] for s in sites), encoding="utf-8")
    return result


def _figures(sites: list[dict], cfg: RunConfig, fig_dir: Path) -> list[Path]:
    from sitecert.viz import plots
    paths = [plots.drift_heatmap([s["audit"] for s in sites], fig_dir / "drift_audit.png"),
             plots.learning_curves({s["site"]: {**s["learning_curve"],
                                                "n_star": s["n_star"]["empirical"]}
                                    for s in sites}, cfg.eps_recal,
                                   fig_dir / "sample_complexity.png"),
             plots.coverage_bars({s["site"]: {k: v["coverage"] for k, v in s["conformal"].items()}
                                  for s in sites}, cfg.alpha, fig_dir / "conformal_coverage.png")]
    for s in sites:
        p = s["_plot"]
        paths.append(plots.reliability_diagram(
            {"source-calibrated": p["probs_before"],
             f"site-recalibrated ({s['learning_curve']['method']})": p["probs_after"]},
            p["y"], f"Reliability at {s['site']}", fig_dir / f"reliability_{s['site']}.png"))
    return paths


def _aggregate(runs: list[dict]) -> dict:
    """Mean of every scalar metric over repeated splits, plus the SD of coverage."""
    out = {}
    for k, v in runs[0].items():
        if isinstance(v, list):
            out[k] = np.nanmean(np.asarray([r[k] for r in runs], dtype=float), axis=0).tolist()
        else:
            out[k] = float(np.mean([r[k] for r in runs]))
    out["coverage_sd"] = float(np.std([r["coverage"] for r in runs], ddof=1))
    out["n_splits"] = len(runs)
    return out


def _default(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, float) and not math.isfinite(o):
        return str(o)
    return str(o)
