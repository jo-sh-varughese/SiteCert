"""Monte Carlo study of ECE certificates: validity (coverage of the true binned ECE) and tightness.

    python reports/certificate_study.py   ->  results/certificates/study.json, printed table

Predictions follow a mildly overconfident classifier (temperature 0.8 relative to the truth),
the regime of a recalibrated site model. True binned ECE is computed on 2,000,000 draws.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from sitecert.certify.bounds import (ece_upper_bernstein, ece_upper_betting,
                                     ece_upper_hoeffding, _residual_matrix)

ROOT = Path(__file__).resolve().parents[1]
B, DELTA = 5, 0.05


def draw(n: int, rng: np.random.Generator, temp: float = 0.8, K: int = 4):
    z = rng.normal(scale=2.0, size=(n, K))
    p_true = np.exp(z) / np.exp(z).sum(1, keepdims=True)
    y = np.minimum((rng.random((n, 1)) > np.cumsum(p_true, 1)).sum(1), K - 1)
    p_model = np.exp(z / temp) / np.exp(z / temp).sum(1, keepdims=True)
    return p_model.max(1), p_model.argmax(1) == y


def main(reps: int = 200) -> None:
    rng = np.random.default_rng(0)
    conf, corr = draw(2_000_000, rng)
    Z = _residual_matrix(conf, corr, B)
    true_ece = float(np.abs(Z.mean(0)).sum())
    resid_var = float(((corr - conf) ** 2).mean())
    methods = {"hoeffding (Prop. 1)": ece_upper_hoeffding,
               "empirical Bernstein (Prop. 2)": ece_upper_bernstein,
               "betting (WSR 2024)": ece_upper_betting}
    out = {"true_ece": true_ece, "residual_variance": resid_var, "bins": B, "delta": DELTA, "rows": []}
    print(f"true binned ECE = {true_ece:.4f}; residual variance E[(1[correct]-conf)^2] = {resid_var:.3f}")
    print(f"{'n':>6} {'method':32s} {'coverage':>9} {'mean UCB':>9} {'slack':>7}")
    for n in (200, 500, 1000, 2000):
        for name, fn in methods.items():
            ucb = np.array([fn(*draw(n, rng), n_bins=B, delta=DELTA) for _ in range(reps)])
            row = {"n": n, "method": name, "coverage": float((ucb >= true_ece).mean()),
                   "mean_ucb": float(ucb.mean()), "slack": float(ucb.mean() - true_ece)}
            out["rows"].append(row)
            print(f"{n:6d} {name:32s} {row['coverage']:9.3f} {row['mean_ucb']:9.4f} {row['slack']:7.4f}")
    path = ROOT / "results" / "certificates" / "study.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
