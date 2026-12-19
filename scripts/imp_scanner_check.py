"""Week 2: do IMP slide embeddings encode the (undocumented) scanner? Scanner IDs come from the
Aperio headers (data/meta/imp/pilot_scanner_headers.json). Leave-one-out nearest-centroid
accuracy for scanner and for label, each with a 2,000-permutation null.
->  results/week2/imp_scanner_check.json
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from reports.real_drift_audit import load_features  # noqa: E402


def loo_centroid_acc(Z, g):
    hit = 0
    for i in range(len(Z)):
        m = np.ones(len(Z), bool); m[i] = False
        cls = [c for c in np.unique(g[m])]
        cent = np.stack([Z[m & (g == c)].mean(0) for c in cls])
        hit += cls[int(np.argmin(np.linalg.norm(cent - Z[i], axis=1)))] == g[i]
    return hit / len(Z)


def main():
    heads = {s: h for s, _, h in json.loads((ROOT / "data/meta/imp/pilot_scanner_headers.json").read_text())}
    out = {}
    for enc in ("lunit_bt_rn50",):
        recs, X = load_features(ROOT / f"data/features/week2_{enc}")
        idx = [i for i, r in enumerate(recs) if r["source"] == "imp" and r["slide_id"] in heads]
        Z = X[idx]
        Z = (Z - Z.mean(0)) / (Z.std(0) + 1e-6)
        scan = np.array([heads[recs[i]["slide_id"]]["ScanScope ID"] for i in idx])
        lab = np.array([recs[i]["label"] for i in idx])
        rng = np.random.default_rng(0)
        res = {"n": len(idx), "scanners": {s: int((scan == s).sum()) for s in np.unique(scan)}}
        for name, g in (("scanner", scan), ("label", lab)):
            obs = loo_centroid_acc(Z, g)
            null = np.array([loo_centroid_acc(Z, rng.permutation(g)) for _ in range(2000)])
            res[name] = {"loo_acc": obs, "chance_mean": float(null.mean()),
                         "p": float((1 + (null >= obs).sum()) / 2001)}
        out[enc] = res
        print(enc, json.dumps(res))
    (ROOT / "results/week2/imp_scanner_check.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
