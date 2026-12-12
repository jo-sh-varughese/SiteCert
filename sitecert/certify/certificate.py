"""Deployment-readiness certificate for one target site.

The certificate combines the unlabeled drift audit, the labeled-sample requirements and the
measured post-recalibration behaviour into a three-level decision:

* ``READY``        -- the labeled budget (fit + verification) meets N* and the certified ECE upper
                      bound and conformal coverage meet their tolerances;
* ``CONDITIONAL``  -- either the audit attributes the drift to prevalence alone and a labeled
                      consistency test does not refute that (label-free prior correction applies,
                      with monitoring), or the budget is within a factor of two of N*;
* ``NOT_READY``    -- otherwise.
"""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field


@dataclass
class DeploymentCertificate:
    site: str
    drift_verdict: str
    n_labeled: int
    eps: float
    delta: float
    alpha: float
    ece_tolerance: float
    n_star: dict                     # recalibration_fit, ece_verification, conformal_verification
    metrics_before: dict
    metrics_after: dict
    ece_upper_bound: float
    conformal: dict
    recalibrator: str
    labeled_calibration_p: float = 1.0   # consistency test of the label-free correction
    status: str = ""
    reasons: list = field(default_factory=list)

    @property
    def n_required(self) -> float:
        """Fitting and verification samples must be disjoint, so the fit requirement adds to
        the larger of the two verification requirements (which share one held-out sample)."""
        fit = self.n_star.get("recalibration_fit", 0)
        verify = max(self.n_star.get("ece_verification", 0),
                     self.n_star.get("conformal_verification", 0))
        return float(fit) + float(verify)

    def decide(self) -> "DeploymentCertificate":
        reasons = []
        budget_ok = self.n_labeled >= self.n_required
        ece_ok = self.ece_upper_bound <= self.ece_tolerance
        cov_ok = self.conformal.get("coverage", 0.0) >= 1 - self.alpha - self.eps
        reasons.append(f"labeled budget {self.n_labeled} vs required "
                       f"{_fmt(self.n_required)} ({'met' if budget_ok else 'not met'})")
        reasons.append(f"certified ECE upper bound {self.ece_upper_bound:.3f} vs tolerance "
                       f"{self.ece_tolerance:.3f} ({'met' if ece_ok else 'not met'})")
        reasons.append(f"conformal coverage {self.conformal.get('coverage', float('nan')):.3f} "
                       f"vs {1 - self.alpha - self.eps:.3f} ({'met' if cov_ok else 'not met'})")
        annotation_flag = self.labeled_calibration_p < self.alpha
        if annotation_flag:
            reasons.append(f"labeled consistency test rejects calibration of the label-free "
                           f"correction (p = {self.labeled_calibration_p:.3f}): annotation or "
                           f"unmodelled shift suspected")
        prevalence_route = self.drift_verdict == "prevalence_shift" and not annotation_flag
        if budget_ok and ece_ok and cov_ok:
            status = "READY"
        elif prevalence_route or (
                math.isfinite(self.n_required) and self.n_labeled >= self.n_required / 2):
            status = "CONDITIONAL"
            if prevalence_route:
                reasons.append("drift explained by prevalence alone: label-free prior "
                               "correction applies; deploy with prevalence monitoring")
        else:
            status = "NOT_READY"
        self.status, self.reasons = status, reasons
        return self

    def to_dict(self) -> dict:
        d = asdict(self)
        d["n_required"] = self.n_required
        return d

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2, default=_json_default)

    def to_markdown(self) -> str:
        rows = "\n".join(f"| {k} | {_fmt(v)} |" for k, v in self.n_star.items())
        keys = ["accuracy", "auroc", "macro_f1", "ece", "brier", "nll"]
        met = "\n".join(f"| {k} | {self.metrics_before.get(k, float('nan')):.3f} | "
                        f"{self.metrics_after.get(k, float('nan')):.3f} |" for k in keys)
        why = "\n".join(f"- {r}" for r in self.reasons)
        return (f"## SiteCert certificate: {self.site}\n\n"
                f"**Status: {self.status}**  (eps = {self.eps}, delta = {self.delta}, "
                f"alpha = {self.alpha})\n\n"
                f"Drift verdict (unlabeled audit): `{self.drift_verdict}`; "
                f"recalibrator: `{self.recalibrator}`; labeled target cases: {self.n_labeled}\n\n"
                f"| N* component | required n |\n|---|---|\n{rows}\n\n"
                f"| metric | source-calibrated | site-recalibrated |\n|---|---|---|\n{met}\n\n"
                f"{why}\n")


def _fmt(v) -> str:
    if isinstance(v, float) and not math.isfinite(v):
        return "inf"
    return f"{int(v)}" if isinstance(v, (int, float)) and float(v).is_integer() else f"{v}"


def _json_default(o):
    if isinstance(o, float) and not math.isfinite(o):
        return str(o)
    if hasattr(o, "tolist"):
        return o.tolist()
    return str(o)
