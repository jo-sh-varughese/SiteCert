"""First unlabeled drift audit on real cervical slides (Week 2, Thu) and stress-test sensitivity.

    python reports/real_drift_audit.py --features data/features/week2_<encoder> [--tiles data/tiles]
    ->  results/week2/real_drift_audit.json and .md

Unit of analysis: the slide (mean of its K tile embeddings), never the tile, so tiles of one
slide cannot inflate the sample size. Each site pair is tested with
* a permutation C2ST: cross-validated AUROC of a logistic classifier on standardised PCA
  components fitted on the pooled pair (site-label-agnostic, so the permutation null is exact);
* MMD^2 with a Gaussian kernel at the median bandwidth and a permutation null.
p-values are Bonferroni-corrected over pairs. BBSD needs a trained source classifier, which does
not exist yet (Week 3-4), so it is not run on real data this week.

A colour descriptor computed from the raw tiles (mean optical density in the haematoxylin,
eosin and residual channels of Ruifrok-Johnston colour deconvolution, plus tissue brightness)
explains what the embedding-level tests detect.

Stress sensitivity (``--stress-site``) reports, per perturbation, a paired displacement ratio
(primary) and unpaired C2ST / MMD between halves of the site (secondary).
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sitecert.drift.covariate import mmd_test  # noqa: E402


def load_features(feat_dir: Path) -> tuple[list[dict], np.ndarray]:
    recs = [json.loads(l) for l in (feat_dir / "index.jsonl").read_text().splitlines() if l.strip()]
    recs = [r for r in recs if (feat_dir / f"{r['slide_id']}.npy").exists()]
    X = np.stack([np.load(feat_dir / f"{r['slide_id']}.npy").astype(np.float32).mean(0) for r in recs])
    return recs, X


def site_key(r: dict) -> str:
    return {"tcga_cesc": f"TCGA-{r['site']}", "glasgow": "GBR", "tissuenet": f"FRA-{r['site']}",
            "imp": "PRT"}[r["source"]]


def perm_c2st(X: np.ndarray, Y: np.ndarray, n_perm: int = 200, n_comp: int = 8,
              seed: int = 0) -> dict:
    from sklearn.decomposition import PCA
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    Z = np.vstack([X, Y])
    Z = StandardScaler().fit_transform(Z)
    Z = PCA(min(n_comp, len(Z) - 2), random_state=seed).fit_transform(Z)
    lab = np.r_[np.zeros(len(X)), np.ones(len(Y))].astype(int)
    folds = min(5, int(np.bincount(lab).min()))
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000))

    def auc(y):
        cv = StratifiedKFold(folds, shuffle=True, random_state=seed)
        return roc_auc_score(y, cross_val_predict(clf, Z, y, cv=cv, method="predict_proba")[:, 1])
    obs = auc(lab)
    rng = np.random.default_rng(seed)
    null = np.array([auc(rng.permutation(lab)) for _ in range(n_perm)])
    return {"auc": float(obs), "p": float((1 + np.sum(null >= obs)) / (1 + n_perm))}


def colour_descriptor(tiles: np.ndarray) -> np.ndarray:
    """Mean H, E, residual optical density over tissue pixels, and mean tissue brightness."""
    from skimage.color import rgb2hed

    from sitecert.data.stream import tissue_mask
    m = tissue_mask(tiles)
    hed = np.stack([rgb2hed(t) for t in tiles])
    v = hed[m] if m.any() else hed.reshape(-1, 3)
    bright = tiles[..., :3].mean(-1)[m].mean() if m.any() else np.nan
    return np.r_[v.mean(0), bright]


def audit_pairs(groups: dict[str, np.ndarray], n_perm: int, seed: int) -> list[dict]:
    pairs = list(itertools.combinations(sorted(groups), 2))
    out = []
    for a, b in pairs:
        c = perm_c2st(groups[a], groups[b], n_perm=n_perm, seed=seed)
        m = mmd_test(groups[a], groups[b], n_perm=n_perm, seed=seed)
        out.append({"a": a, "b": b, "n_a": len(groups[a]), "n_b": len(groups[b]),
                    "c2st_auc": c["auc"], "c2st_p": c["p"], "mmd2": m.statistic, "mmd_p": m.p_value})
    k = len(out)
    for r in out:
        r["c2st_p_bonf"] = min(1.0, r["c2st_p"] * k)
        r["mmd_p_bonf"] = min(1.0, r["mmd_p"] * k)
        r["shift_detected"] = min(r["c2st_p_bonf"], r["mmd_p_bonf"]) < 0.05
    return out


def stress_sensitivity(tile_dir: Path, recs: list[dict], encoder_name: str, site: str,
                       n_perm: int, seed: int) -> list[dict]:
    """Two views per stress condition at one site.

    * Paired (primary): every slide is encoded clean and perturbed; the mean displacement of a
      slide's embedding is divided by the mean distance between clean slides. A ratio near 0
      means the encoder ignores the perturbation; near 1 means it moves a slide as far as
      swapping it for another slide.
    * Unpaired (secondary): clean first half vs perturbed second half, C2ST and MMD. With about
      seven slides per half this is noisy (the clean-vs-clean row is the false-positive check)."""
    from sitecert.data.stream import Encoder
    from sitecert.data.stress import StressSpec, apply, single_factor_grid
    from sitecert.data.synthetic import _stable_hash
    enc = Encoder(encoder_name)
    mine = sorted([r for r in recs if site_key(r) == site], key=lambda r: r["slide_id"])
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(mine))
    half_b = {mine[i]["slide_id"] for i in order[len(mine) // 2:]}
    load = lambda r: np.load(tile_dir / r["source"] / f"{r['slide_id']}.npy")  # noqa: E731
    clean = np.stack([enc(load(r)).astype(np.float32).mean(0) for r in mine])
    in_b = np.array([r["slide_id"] in half_b for r in mine])
    iu = np.triu_indices(len(clean), 1)
    between = float(np.linalg.norm(clean[:, None] - clean[None], axis=-1)[iu].mean())
    rows = []
    for spec in [StressSpec()] + single_factor_grid():
        pert = np.stack([enc(apply(load(r), spec, seed=_stable_hash(r["slide_id"])))
                         .astype(np.float32).mean(0) for r in mine])
        ratio = float(np.linalg.norm(pert - clean, axis=1).mean() / between)
        c = perm_c2st(clean[~in_b], pert[in_b], n_perm=n_perm, seed=seed)
        m = mmd_test(clean[~in_b], pert[in_b], n_perm=n_perm, seed=seed)
        rows.append({"condition": spec.name, "n_slides": len(mine), "displacement_ratio": ratio,
                     "n_clean": int((~in_b).sum()), "n_perturbed": int(in_b.sum()),
                     "c2st_auc": c["auc"], "c2st_p": c["p"], "mmd_p": m.p_value})
        print(rows[-1], flush=True)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", required=True)
    ap.add_argument("--tiles", default="data/tiles")
    ap.add_argument("--n-perm", type=int, default=200)
    ap.add_argument("--min-slides", type=int, default=6)
    ap.add_argument("--min-cancer", type=int, default=3, help="descriptive below about 6")
    ap.add_argument("--stress-site", default=None)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    feat_dir, tile_dir = Path(args.features), Path(args.tiles)
    recs, X = load_features(feat_dir)
    encoder_name = json.loads((feat_dir / "encoder.json").read_text())["encoder"]
    by_site: dict[str, list[int]] = defaultdict(list)
    for i, r in enumerate(recs):
        by_site[site_key(r)].append(i)
    # all-site pairs only among cohorts with grade labels (an all-cancer TCGA site differs from a
    # precursor-lesion cohort by morphology, not only by site); TCGA is compared within cancer
    graded = {s: ix for s, ix in by_site.items() if any(recs[i]["label"] != "cancer" for i in ix)}
    groups = {s: X[ix] for s, ix in graded.items() if len(ix) >= args.min_slides}
    res = {"encoder": encoder_name, "n_slides": len(recs),
           "sites": {s: {"slides": len(ix), "labels": dict(sorted(
               {lab: sum(recs[i]["label"] == lab for i in ix) for lab in {recs[i]["label"] for i in ix}}.items()))}
               for s, ix in by_site.items()},
           "pairs": audit_pairs(groups, args.n_perm, args.seed)}
    # fixed-label comparison: cancer slides only, so prevalence cannot explain any difference
    cancer = {s: X[[i for i in ix if recs[i]["label"] == "cancer"]] for s, ix in by_site.items()}
    cancer = {s: v for s, v in cancer.items() if len(v) >= args.min_cancer}
    res["cancer_only_pairs"] = audit_pairs(cancer, args.n_perm, args.seed) if len(cancer) > 1 else []
    # colour descriptor per site
    desc = {}
    for s, ix in by_site.items():
        D = np.stack([colour_descriptor(np.load(tile_dir / recs[i]["source"] / f"{recs[i]['slide_id']}.npy"))
                      for i in ix])
        desc[s] = {"H_od": [float(D[:, 0].mean()), float(D[:, 0].std())],
                   "E_od": [float(D[:, 1].mean()), float(D[:, 1].std())],
                   "residual_od": [float(D[:, 2].mean()), float(D[:, 2].std())],
                   "brightness": [float(D[:, 3].mean()), float(D[:, 3].std())]}
    res["colour"] = desc
    if args.stress_site:
        res["stress_site"] = args.stress_site
        res["stress"] = stress_sensitivity(tile_dir, recs, encoder_name, args.stress_site,
                                           args.n_perm, args.seed)
    out = ROOT / "results" / "week2"
    out.mkdir(parents=True, exist_ok=True)
    (out / "real_drift_audit.json").write_text(json.dumps(res, indent=2))
    (out / "real_drift_audit.md").write_text(render(res), encoding="utf-8")
    print(render(res))


def render(res: dict) -> str:
    L = [f"# First real-slide drift audit (generated; encoder {res['encoder']}, {res['n_slides']} slides)\n",
         "| site | slides | labels |", "|---|---|---|"]
    for s, v in sorted(res["sites"].items()):
        L.append(f"| {s} | {v['slides']} | " + ", ".join(f"{k} {n}" for k, n in v["labels"].items()) + " |")

    def table(rows, title):
        L.extend([f"\n## {title}\n", "| pair | n | C2ST AUROC | C2ST p (Bonf.) | MMD p (Bonf.) | shift |",
                  "|---|---|---|---|---|---|"])
        for r in rows:
            L.append(f"| {r['a']} vs {r['b']} | {r['n_a']} / {r['n_b']} | {r['c2st_auc']:.2f} | "
                     f"{r['c2st_p_bonf']:.3f} | {r['mmd_p_bonf']:.3f} | {'yes' if r['shift_detected'] else 'no'} |")
    table(res["pairs"], "Site pairs among graded cohorts (slide-level mean embeddings)")
    if res["cancer_only_pairs"]:
        table(res["cancer_only_pairs"], "Cancer slides only (prevalence held fixed; descriptive at n < 6)")
    L.extend(["\n## Colour descriptor (mean ± SD over slides; Ruifrok-Johnston optical density)\n",
              "| site | H OD | E OD | residual OD | brightness |", "|---|---|---|---|---|"])
    for s, d in sorted(res["colour"].items()):
        L.append(f"| {s} | " + " | ".join(f"{d[k][0]:.3f} ± {d[k][1]:.3f}" if k != "brightness"
                                          else f"{d[k][0]:.0f} ± {d[k][1]:.0f}"
                                          for k in ("H_od", "E_od", "residual_od", "brightness")) + " |")
    if res.get("stress"):
        L.extend([f"\n## Stress-test sensitivity at {res['stress_site']}\n",
                  "Paired displacement ratio = mean shift of a slide's embedding under the perturbation "
                  "/ mean distance between clean slides (primary). Unpaired tests: clean half vs "
                  "perturbed half (secondary, small n).\n",
                  "| condition | displacement ratio | n (clean / perturbed) | C2ST AUROC | C2ST p | MMD p |",
                  "|---|---|---|---|---|---|"])
        for r in res["stress"]:
            L.append(f"| {r['condition']} | {r['displacement_ratio']:.3f} | {r['n_clean']} / {r['n_perturbed']} | "
                     f"{r['c2st_auc']:.2f} | {r['c2st_p']:.3f} | {r['mmd_p']:.3f} |")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    main()
