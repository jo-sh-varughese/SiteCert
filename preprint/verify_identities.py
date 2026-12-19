"""Numerical checks of the identities the preprint states.

    python preprint/verify_identities.py  ->  preprint/generated/identities.json

1. Sign-vector form of the binned ECE (used by Propositions 1-3):
   sum_b |mean Z_b| == max_{s in {-1,1}^B} s . mean(Z).
2. Moment-matching non-identifiability (Proposition 5): for any orthogonal Q the affine map
   x -> C_s^{1/2} Q C_t^{-1/2} (x - mu_t) + mu_s sends (mu_t, C_t) to (mu_s, C_s).
3. Second-moment alignment does not recover the acquisition map even when the latent tissue
   distribution is identical: with C_t = M C_s M^T, the relative Frobenius gap between the
   symmetric alignment C_s^{1/2} C_t^{-1/2} and the true inverse M^{-1} is reported.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from sitecert import workspace
from sitecert.certify.bounds import _residual_matrix, _sign_vectors

workspace.activate()

OUT = Path(__file__).resolve().parent / "generated" / "identities.json"


def sqrtm(C: np.ndarray, inv: bool = False) -> np.ndarray:
    w, V = np.linalg.eigh(C)
    return (V * w ** (-0.5 if inv else 0.5)) @ V.T


def random_spd(d: int, rng: np.random.Generator) -> np.ndarray:
    A = rng.normal(size=(d, d))
    return A @ A.T / d + 0.5 * np.eye(d)


def main(trials: int = 200, d: int = 32) -> None:
    rng = np.random.default_rng(0)
    ece_err = moment_err = 0.0
    gaps = []
    for _ in range(trials):
        conf = rng.uniform(0.25, 1.0, 2000)
        correct = rng.random(2000) < conf ** 1.3
        for B in (5, 8):
            Z = _residual_matrix(conf, correct, B).mean(0)
            ece_err = max(ece_err, abs(np.abs(Z).sum() - (_sign_vectors(B) @ Z).max()))

        Cs, Ct = random_spd(d, rng), random_spd(d, rng)
        Q, _ = np.linalg.qr(rng.normal(size=(d, d)))
        W = sqrtm(Cs) @ Q @ sqrtm(Ct, inv=True)
        moment_err = max(moment_err, np.abs(W @ Ct @ W.T - Cs).max())

        # acquisition map of the synthetic generator: M = I + s (G + G^T) / 2
        G = rng.normal(size=(d, d)) / np.sqrt(d)
        M = np.eye(d) + 0.45 * (G + G.T) / 2
        Ct_true = M @ Cs @ M.T
        W_align = sqrtm(Cs) @ sqrtm(Ct_true, inv=True)
        Minv = np.linalg.inv(M)
        gaps.append(np.linalg.norm(W_align - Minv) / np.linalg.norm(Minv))
    out = {"trials": trials, "dim": d, "ece_signvector_max_abs_err": float(ece_err),
           "moment_match_max_abs_err": float(moment_err),
           "coral_vs_true_inverse_rel_gap": float(np.mean(gaps))}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
