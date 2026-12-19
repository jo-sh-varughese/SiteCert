"""Week 2: false-positive rate of the slide-level C2ST and MMD when both samples come from the
same site (random halves of IMP, 50 splits). A calibrated test rejects about 5% at alpha 0.05.
->  results/week2/within_site_null.json
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from reports.real_drift_audit import load_features, perm_c2st, site_key  # noqa: E402
from sitecert.drift.covariate import mmd_test  # noqa: E402


def main(site="PRT", n_split=50, n_perm=200):
    recs, X = load_features(ROOT / "data/features/week2_lunit_bt_rn50")
    Z = X[[i for i, r in enumerate(recs) if site_key(r) == site]]
    rng = np.random.default_rng(1)
    c_p, m_p = [], []
    for s in range(n_split):
        o = rng.permutation(len(Z))
        a, b = Z[o[: len(Z) // 2]], Z[o[len(Z) // 2:]]
        c_p.append(perm_c2st(a, b, n_perm=n_perm, seed=s)["p"])
        m_p.append(mmd_test(a, b, n_perm=n_perm, seed=s).p_value)
    c_p, m_p = np.array(c_p), np.array(m_p)
    out = {"site": site, "n": len(Z), "splits": n_split, "n_perm": n_perm,
           "c2st_reject_rate_0.05": float((c_p < 0.05).mean()),
           "mmd_reject_rate_0.05": float((m_p < 0.05).mean()),
           "c2st_p_median": float(np.median(c_p)), "mmd_p_median": float(np.median(m_p))}
    (ROOT / "results/week2/within_site_null.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out))


if __name__ == "__main__":
    main()
