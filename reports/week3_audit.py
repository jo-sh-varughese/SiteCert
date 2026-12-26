"""Week 3 (Wed-Thu): encoder timing, near-duplicate check, per-site stain and scanner statistics,
and the real-slide drift audit at full sample size.

    python reports/week3_audit.py [--encoders lunit_bt_rn50 phikon resnet50] [--n-perm 500]
    ->  results/week3/audit.json and .md, results/week3/site_stats.json

Changes from the Week 2 pilot audit (reports/real_drift_audit.py):

* slide embedding = mean over the tiles kept by QC (``data/tiles/qc.jsonl``); QC-excluded slides
  and pilot slides whose stored field of view is below 112 um (``data/tiles/fov.json``) are dropped;
* **conditional C2ST**: site labels are permuted *within diagnostic class*, so the null is
  "embedding independent of site given the class". A difference in class mix between sites is
  then part of the null and cannot produce a rejection; Week 2's Glasgow-vs-IMP result could not
  separate the two;
* multi-group (omnibus) tests for the eight Glasgow staining sites, the four Glasgow staining
  protocols and the IMP scanners: cross-validated balanced accuracy of a multinomial classifier,
  with the same within-class permutation null;
* every audit is run on each encoder and on the 4-d colour descriptor, which shows whether an
  embedding-level miss reflects encoder invariance or no acquisition difference.
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from reports.real_drift_audit import colour_descriptor, site_key  # noqa: E402
from sitecert.data.qc import load_keep  # noqa: E402
from sitecert.drift.covariate import mmd_test  # noqa: E402

TILES = ROOT / "data" / "tiles"
OUT = ROOT / "results" / "week3"
COLOUR = ["H_od", "E_od", "residual_od", "brightness"]


# --------------------------------------------------------------------------- data
def usable_records() -> tuple[list[dict], dict]:
    recs, seen = [], set()
    for line in (TILES / "index.jsonl").read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            if r["slide_id"] not in seen:
                seen.add(r["slide_id"])
                recs.append(r)
    qc = load_keep(TILES)
    fov = json.loads((TILES / "fov.json").read_text()) if (TILES / "fov.json").exists() else {}
    keep = [r for r in recs if r["slide_id"] in qc and not qc[r["slide_id"]]["excluded"]
            and fov.get(r["slide_id"], {}).get("action") != "exclude"]
    return keep, qc


def subsites(recs: list[dict]) -> None:
    """Attach Glasgow staining protocol and IMP scanner ID (in place)."""
    from sitecert.data.cervical import load_all
    meta = {s.slide_id: s.meta for s in load_all() if s.cohort == "glasgow"}
    heads_path = ROOT / "data" / "meta" / "imp" / "scanner_headers.json"
    heads = json.loads(heads_path.read_text()) if heads_path.exists() else {}
    for r in recs:
        if r["source"] == "glasgow":
            r["protocol"] = meta.get(r["slide_id"], {}).get("staining_protocol", "")
        if r["source"] == "imp":
            r["scanner"] = (heads.get(r["slide_id"]) or {}).get("ScanScope ID") or ""


def slide_embeddings(feat_dir: Path, recs: list[dict], qc: dict) -> np.ndarray:
    return np.stack([np.load(feat_dir / f"{r['slide_id']}.npy").astype(np.float32)
                     [qc[r["slide_id"]]["keep_idx"]].mean(0) for r in recs])


def colour_matrix(recs: list[dict], qc: dict) -> np.ndarray:
    """Colour descriptor over kept tiles, cached per slide in data/tiles/colour.json."""
    path = TILES / "colour.json"
    cache = json.loads(path.read_text()) if path.exists() else {}
    for n, r in enumerate(recs):
        if r["slide_id"] not in cache:
            t = np.load(TILES / r["source"] / f"{r['slide_id']}.npy")[qc[r["slide_id"]]["keep_idx"]]
            cache[r["slide_id"]] = [float(x) for x in colour_descriptor(t)]
            if n % 50 == 0:
                path.write_text(json.dumps(cache))
    path.write_text(json.dumps(cache))
    return np.array([cache[r["slide_id"]] for r in recs])


# --------------------------------------------------------------------------- tests
def _features(X: np.ndarray, n_comp: int, seed: int) -> np.ndarray:
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler
    Z = StandardScaler().fit_transform(X)
    return PCA(min(n_comp, Z.shape[1], len(Z) - 2), random_state=seed).fit_transform(Z)


def _perm_within(g: np.ndarray, strata: np.ndarray, rng) -> np.ndarray:
    out = g.copy()
    for s in np.unique(strata):
        ix = np.flatnonzero(strata == s)
        out[ix] = g[rng.permutation(ix)]
    return out


def cond_c2st(X: np.ndarray, groups: np.ndarray, strata: np.ndarray, n_perm: int = 500,
              n_comp: int = 8, seed: int = 0) -> dict:
    """Classifier two-sample (or k-sample) test with a within-stratum permutation null.

    Statistic: cross-validated AUROC (two groups) or balanced accuracy (more groups) of a
    logistic classifier on standardised PCA components (fitted without the group labels).
    Strata in which only one group occurs carry no information and are dropped."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import balanced_accuracy_score, roc_auc_score
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    groups, strata = np.asarray(groups), np.asarray(strata)
    informative = np.isin(strata, [s for s in np.unique(strata) if len(np.unique(groups[strata == s])) > 1])
    X, groups, strata = X[informative], groups[informative], strata[informative]
    labels, y = np.unique(groups, return_inverse=True)
    if len(labels) < 2 or np.bincount(y).min() < 3:
        return {"n": int(len(y)), "groups": {str(l): int(c) for l, c in zip(labels, np.bincount(y))},
                "stat": None, "p": None}
    Z = _features(X, n_comp, seed)
    folds = min(5, int(np.bincount(y).min()))
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=3000))
    binary = len(labels) == 2

    def stat(yy):
        cv = StratifiedKFold(folds, shuffle=True, random_state=seed)
        if binary:
            return roc_auc_score(yy, cross_val_predict(clf, Z, yy, cv=cv, method="predict_proba")[:, 1])
        return balanced_accuracy_score(yy, cross_val_predict(clf, Z, yy, cv=cv))
    obs = stat(y)
    rng = np.random.default_rng(seed)
    null = np.array([stat(_perm_within(y, strata, rng)) for _ in range(n_perm)])
    return {"n": int(len(y)), "groups": {str(l): int(c) for l, c in zip(labels, np.bincount(y))},
            "statistic": "AUROC" if binary else "balanced accuracy", "stat": float(obs),
            "null_mean": float(null.mean()), "p": float((1 + np.sum(null >= obs)) / (1 + n_perm))}


def pair_tests(X, groups, strata, names, n_perm, seed) -> list[dict]:
    out = []
    for a, b in itertools.combinations(names, 2):
        m = np.isin(groups, [a, b])
        c = cond_c2st(X[m], groups[m], strata[m], n_perm=n_perm, seed=seed)
        Xm = X[m]
        if X.shape[1] <= 16:    # colour descriptor: brightness (~190) would swamp the ODs (~0.02)
            Xm = (Xm - Xm.mean(0)) / Xm.std(0)
        mm = mmd_test(Xm[groups[m] == a], Xm[groups[m] == b], n_perm=n_perm, seed=seed)
        out.append({"a": a, "b": b, **c, "mmd_p": mm.p_value})
    for r in out:
        r["p_bonf"] = None if r["p"] is None else min(1.0, r["p"] * len(out))
        r["mmd_p_bonf"] = min(1.0, r["mmd_p"] * len(out))
    return out


# --------------------------------------------------------------------------- duplicates
def near_duplicates(recs: list[dict], X: np.ndarray, top: int = 10) -> dict:
    """Cosine similarity of centred slide embeddings. Positive control: Glasgow slides of the
    same case (filename prefix) should be closer than slides of different cases."""
    Z = X - X.mean(0)
    Z /= np.linalg.norm(Z, axis=1, keepdims=True)
    S = Z @ Z.T
    np.fill_diagonal(S, -np.inf)
    cohort = np.array([r["source"] for r in recs])
    case = np.array([r["slide_id"][:11] if r["source"] == "glasgow" else r["slide_id"] for r in recs])
    cross = cohort[:, None] != cohort[None]
    within_nn = np.array([S[i][~cross[i]].max() for i in range(len(S)) if (~cross[i]).sum() > 1])
    thr = float(np.quantile(within_nn, 0.99))
    iu = np.triu_indices(len(S), 1)
    pairs = [(float(S[i, j]), i, j) for i, j in zip(*iu) if cross[i, j]]
    pairs.sort(reverse=True)
    res = {"n_slides": len(recs), "threshold_within_cohort_nn_q99": thr,
           "cross_cohort_pairs_above": sum(s > thr for s, _, _ in pairs),
           "top_cross_cohort": [{"a": recs[i]["slide_id"], "b": recs[j]["slide_id"], "cos": round(s, 4)}
                                for s, i, j in pairs[:top]]}
    g = np.flatnonzero(cohort == "glasgow")
    if len(g) > 2:
        Sg, cg = S[np.ix_(g, g)], case[g]
        same = cg[:, None] == cg[None]
        iu = np.triu_indices(len(g), 1)
        s_same, s_diff = Sg[iu][same[iu]], Sg[iu][~same[iu]]
        res["glasgow_same_case"] = {"pairs": int(len(s_same)),
                                    "median_cos": float(np.median(s_same)) if len(s_same) else None,
                                    "median_cos_other_cases": float(np.median(s_diff))}
    return res


# --------------------------------------------------------------------------- stats
def site_stats(recs: list[dict], C: np.ndarray, qc: dict) -> dict:
    by = defaultdict(list)
    for i, r in enumerate(recs):
        by[site_key(r)].append(i)
    out = {}
    for s, ix in sorted(by.items()):
        rr = [recs[i] for i in ix]
        out[s] = {"slides": len(ix),
                  "labels": dict(sorted(Counter(r["label"] for r in rr).items())),
                  **{k: [round(float(C[ix, j].mean()), 4), round(float(C[ix, j].std()), 4)]
                     for j, k in enumerate(COLOUR)},
                  "base_mpp": round(float(np.median([r["base_mpp"] for r in rr])), 4),
                  "effective_mpp_before_crop": round(float(np.median([r["effective_mpp"] for r in rr])), 4),
                  "tile_px": dict(Counter(str(r["tile_px"][0]) for r in rr)),
                  "kept_tiles_median": int(np.median([len(qc[r["slide_id"]]["keep_idx"]) for r in rr])),
                  "scanners": dict(Counter(r["scanner"] for r in rr)) if rr[0]["source"] == "imp" else None,
                  "staining_sites": dict(sorted(Counter(r["subsite"] for r in rr).items()))
                  if rr[0]["source"] == "glasgow" else None}
    return out


# --------------------------------------------------------------------------- main
def audits(recs: list[dict], X: np.ndarray, n_perm: int, seed: int, min_site: int) -> dict:
    site = np.array([site_key(r) for r in recs])
    lab = np.array([r["label"] for r in recs])
    out = {}
    graded = [s for s in sorted(set(site)) if not s.startswith("TCGA") and (site == s).sum() >= min_site]
    m = np.isin(site, graded)
    out["graded_pairs"] = pair_tests(X[m], site[m], lab[m], graded, n_perm, seed)
    if len(graded) > 2:
        out["graded_omnibus"] = cond_c2st(X[m], site[m], lab[m], n_perm=n_perm, seed=seed)
    g = site == "GBR"
    if g.sum() >= 2 * 8:
        sub = np.array([r["subsite"] for r in recs])
        prot = np.array([r.get("protocol", "") for r in recs])
        out["glasgow_staining_sites"] = cond_c2st(X[g], sub[g], lab[g], n_perm=n_perm, seed=seed)
        out["glasgow_protocols"] = cond_c2st(X[g], prot[g], lab[g], n_perm=n_perm, seed=seed)
    imp = site == "PRT"
    scan = np.array([r.get("scanner", "") for r in recs])
    big = [s for s, c in Counter(scan[imp]).items() if s and c >= 10]
    mi = imp & np.isin(scan, big)
    if len(big) >= 2:
        out["imp_scanners"] = cond_c2st(X[mi], scan[mi], lab[mi], n_perm=n_perm, seed=seed)
    tc = np.isin(site, ["TCGA-C5", "TCGA-VS"]) & (lab == "cancer")
    if min(Counter(site[tc]).values() or [0]) >= 3 and len(set(site[tc])) == 2:
        out["tcga_C5_vs_VS_cancer"] = pair_tests(X[tc], site[tc], lab[tc], ["TCGA-C5", "TCGA-VS"],
                                                 n_perm, seed)[0]
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoders", nargs="+", default=["lunit_bt_rn50", "phikon", "resnet50"])
    ap.add_argument("--n-perm", type=int, default=500)
    ap.add_argument("--min-site", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    recs, qc = usable_records()
    subsites(recs)
    feats = {e: ROOT / "data" / "features" / f"week3_{e}" for e in args.encoders}
    recs = [r for r in recs if all((d / f"{r['slide_id']}.npy").exists() for d in feats.values())]
    print(f"{len(recs)} slides pass QC and are encoded by {', '.join(feats)}", flush=True)
    C = colour_matrix(recs, qc)
    res = {"n_slides": len(recs), "n_perm": args.n_perm, "min_site": args.min_site,
           "site_stats": site_stats(recs, C, qc), "encoders": {}, "audits": {}}
    # clean timing (idle CPU) from scripts/encoder_timing.py; the bulk-encode timings in
    # encoder.json ran alongside fetch workers and are reported only as a contended figure
    clean = ROOT / "results" / "week3" / "encoder_timing.json"
    clean = json.loads(clean.read_text())["encoders"] if clean.exists() else {}
    for e, d in feats.items():
        t = json.loads((d / "encoder.json").read_text()).get("timing", [])
        res["encoders"][e] = {"s_per_tile": (clean.get(e) or {}).get("s_per_tile"),
                              "s_per_tile_contended": round(sum(x["seconds"] for x in t) / max(sum(x["tiles"] for x in t), 1), 4),
                              "tiles_encoded": sum(x["tiles"] for x in t)}
    reps = {e: slide_embeddings(d, recs, qc) for e, d in feats.items()}
    res["near_duplicates"] = near_duplicates(recs, reps[args.encoders[0]])
    res["near_duplicates"]["encoder"] = args.encoders[0]
    reps["colour"] = C
    for name, X in reps.items():
        print(f"audit: {name}", flush=True)
        res["audits"][name] = audits(recs, X, args.n_perm, args.seed, args.min_site)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "audit.json").write_text(json.dumps(res, indent=1))
    (OUT / "audit.md").write_text(render(res), encoding="utf-8")
    print(render(res))


def _fmt_p(p):
    return "n/a" if p is None else ("< 0.002" if p < 0.002 else f"{p:.3f}")


def render(res: dict) -> str:
    L = [f"# Week 3 real-slide drift audit (generated by reports/week3_audit.py; {res['n_slides']} slides "
         f"after QC, {res['n_perm']} permutations)\n",
         "## Per-site stain and scanner statistics (mean ± SD over slides, kept tiles only)\n",
         "| site | slides | labels | H OD | E OD | brightness | base µm/px | effective µm/px before crop |",
         "|---|---|---|---|---|---|---|---|"]
    for s, v in res["site_stats"].items():
        L.append(f"| {s} | {v['slides']} | " + ", ".join(f"{k} {n}" for k, n in v["labels"].items())
                 + f" | {v['H_od'][0]:.3f} ± {v['H_od'][1]:.3f} | {v['E_od'][0]:.3f} ± {v['E_od'][1]:.3f} | "
                 f"{v['brightness'][0]:.0f} ± {v['brightness'][1]:.0f} | {v['base_mpp']} | {v['effective_mpp_before_crop']} |")
    L.extend(["\n## Encoder cost\n", "Idle-CPU timing from `results/week3/encoder_timing.json`; the bulk encode "
              "ran next to the fetch workers (contended figure).\n",
              "| encoder | s/tile (idle) | s/tile (contended bulk run) | tiles encoded |", "|---|---|---|---|"])
    for e, v in res["encoders"].items():
        L.append(f"| {e} | {v['s_per_tile']} | {v['s_per_tile_contended']} | {v['tiles_encoded']} |")
    nd = res["near_duplicates"]
    L.extend([f"\n## Near-duplicate check ({nd['encoder']}, centred cosine of slide embeddings)\n",
              f"- Cross-cohort pairs above the 99th percentile of within-cohort nearest-neighbour "
              f"similarity ({nd['threshold_within_cohort_nn_q99']:.3f}): {nd['cross_cohort_pairs_above']}.",
              "- Highest cross-cohort pairs: " + "; ".join(f"{p['a']} / {p['b']} ({p['cos']:.3f})"
                                                         for p in nd["top_cross_cohort"][:5]) + "."])
    if nd.get("glasgow_same_case"):
        g = nd["glasgow_same_case"]
        L.append(f"- Positive control: {g['pairs']} Glasgow same-case pairs, median cosine "
                 f"{g['median_cos'] if g['median_cos'] is None else round(g['median_cos'], 3)} vs "
                 f"{g['median_cos_other_cases']:.3f} for different cases.")
    L.extend(["\n## Audits\n",
              "Conditional C2ST: site labels permuted within diagnostic class (class mix is part of the "
              "null). Two groups: AUROC (chance 0.5); more groups: balanced accuracy (chance 1/k). "
              "MMD is unconditional and kept for comparison with Week 2. Pairwise p-values are "
              "Bonferroni-corrected within each family.\n",
              "| test | representation | n | statistic | null mean | p | MMD p |", "|---|---|---|---|---|---|---|"])
    names = {"graded_omnibus": "graded cohorts, omnibus", "glasgow_staining_sites": "Glasgow, 8 staining sites",
             "glasgow_protocols": "Glasgow, 4 staining protocols", "imp_scanners": "IMP scanners",
             "tcga_C5_vs_VS_cancer": "TCGA C5 vs VS (cancer only)"}
    for rep, a in res["audits"].items():
        for r in a.get("graded_pairs", []):
            L.append(f"| {r['a']} vs {r['b']} | {rep} | {r['n']} | {r['stat']:.3f} | {r['null_mean']:.3f} | "
                     f"{_fmt_p(r['p_bonf'])} | {_fmt_p(r['mmd_p_bonf'])} |" if r["stat"] is not None else
                     f"| {r['a']} vs {r['b']} | {rep} | {r['n']} | too few | | | |")
        for k, label in names.items():
            r = a.get(k)
            if not r:
                continue
            if r.get("stat") is None:
                L.append(f"| {label} | {rep} | {r['n']} | too few | | | |")
                continue
            p = r.get("p_bonf", r["p"])
            L.append(f"| {label} | {rep} | {r['n']} | {r['stat']:.3f} | {r['null_mean']:.3f} | {_fmt_p(p)} | "
                     f"{_fmt_p(r.get('mmd_p_bonf', r.get('mmd_p')))} |")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    main()
