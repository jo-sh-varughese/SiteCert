"""Download manifest under a byte budget (Paper 1, cervical).

Access modes:
* ``tile-range`` -- TCGA slides on GDC and IMP slides (INESC TEC nginx server) are read tile by
  tile over HTTP range requests, so only the tile index and the sampled tiles are fetched
  (estimated per slide, not the file size);
* ``full-temp`` -- TissueNet (DEFLATE-compressed ZIP members) and Glasgow (iSyntax) slides must
  be downloaded whole, one at a time, to a temporary file that is deleted after extraction.

Allocation: TCGA-CESC and IMP (cheap, tile-range) and TissueNet S01 (smallest full-download
site) are taken in full; TissueNet S11 is class-stratified and Glasgow is stratified by staining
site x class (labels and staining sites come from the release spreadsheet, Week 2). The remaining budget is split
between S11 and Glasgow in proportion to ``weights``, subject to per-site minimums that keep
the coverage certificate (about 60 cases) and recalibration (100-300 cases) feasible.
"""
from __future__ import annotations

import csv
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from sitecert.data.cervical import Slide, load_all


@dataclass
class Item:
    source: str
    site: str
    slide_id: str
    label: str
    access: str
    url: str
    member: str
    bytes_est: int
    subsite: str = ""
    mpp: float = 0.0          # base um/px from the release metadata (0 = read from the file)


def _item(s: Slide) -> Item:
    sub = f"stain{s.meta['staining_site']}" if s.cohort == "glasgow" else ""
    return Item(s.cohort, s.site, s.slide_id, s.label or "", s.access, s.url, s.member,
                int(s.bytes_est), sub, float(s.meta.get("mpp", 0.0)))


def _stratified(items: list[Item], n: int, key, rng: np.random.Generator) -> list[Item]:
    """Proportional sample of ``n`` items within strata ``key(item)`` (largest remainder)."""
    groups: dict = {}
    for i in items:
        groups.setdefault(key(i), []).append(i)
    quota = {k: n * len(v) / len(items) for k, v in groups.items()}
    take = {k: int(q) for k, q in quota.items()}
    for k in sorted(quota, key=lambda k: quota[k] - take[k], reverse=True)[: n - sum(take.values())]:
        take[k] += 1
    out = []
    for k in sorted(groups, key=str):
        g = groups[k]
        out += [g[j] for j in rng.permutation(len(g))[: take[k]]]
    return out


def build(budget_gb: float, meta_root: str | Path = "data/meta", seed: int = 0,
          weights: tuple[float, float] = (0.5, 0.5), min_s11: int = 120,
          min_glasgow: int = 300, include_s11: bool = True,
          include_s15: bool = False) -> tuple[list[Item], dict]:
    rng = np.random.default_rng(seed)
    slides = [s for s in load_all(meta_root) if s.label is not None]
    items = [_item(s) for s in slides]
    tn = [i for i in items if i.source == "tissuenet"]
    gla = [i for i in items if i.source == "glasgow"]
    cheap = [i for i in items if i.access == "tile-range"]      # TCGA-CESC and IMP
    fixed = cheap + [i for i in tn if i.site == "S01" or (include_s15 and i.site == "S15")]
    s11 = [i for i in tn if i.site == "S11"] if include_s11 else []
    if not include_s11:
        min_s11, weights = 0, (0.0, 1.0)
    remaining = budget_gb * 1e9 - sum(i.bytes_est for i in fixed)
    mean_s11 = np.mean([i.bytes_est for i in s11]) if s11 else 0.0
    mean_gla = np.mean([i.bytes_est for i in gla])
    need_min = min_s11 * mean_s11 + min_glasgow * mean_gla
    if remaining < need_min:
        raise ValueError(f"budget {budget_gb} GB is below the minimum viable plan "
                         f"({(sum(i.bytes_est for i in fixed) + need_min) / 1e9:.0f} GB)")
    w = np.asarray(weights) / sum(weights)
    n_s11 = int(min(len(s11), max(min_s11, w[0] * remaining // mean_s11))) if s11 else 0
    n_gla = int(min(len(gla), max(min_glasgow, (remaining - n_s11 * mean_s11) // mean_gla)))

    # S11 is stratified by class; Glasgow by staining site x class, so that every staining site
    # keeps the cohort's balanced class mix (the controlled stain-variation design)
    pick_s11 = _stratified(s11, n_s11, lambda i: i.label, rng) if s11 else []
    pick_gla = _stratified(gla, n_gla, lambda i: (i.subsite, i.label), rng)
    pick_gla = [pick_gla[j] for j in rng.permutation(len(pick_gla))]   # trim at random below
    # the budget is a hard cap: drop the last random Glasgow picks if sampled files ran large
    over = sum(i.bytes_est for i in fixed + pick_s11 + pick_gla) - budget_gb * 1e9
    while over > 0 and len(pick_gla) > min_glasgow:
        over -= pick_gla.pop().bytes_est
    chosen = fixed + pick_s11 + pick_gla
    summary = {}
    for i in chosen:
        key = f"{i.source}:{i.site}" if i.source != "tcga_cesc" else "tcga_cesc"
        key = "imp" if i.source == "imp" else key
        s = summary.setdefault(key, {"slides": 0, "GB": 0.0, "access": i.access})
        s["slides"] += 1
        s["GB"] += i.bytes_est / 1e9
    summary = {k: {**v, "GB": round(v["GB"], 1)} for k, v in summary.items()}
    summary["TOTAL"] = {"slides": len(chosen), "GB": round(sum(i.bytes_est for i in chosen) / 1e9, 1)}
    return chosen, summary


def write(items: list[Item], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(asdict(items[0])))
        w.writeheader()
        w.writerows(asdict(i) for i in items)
