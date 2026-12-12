"""Download manifest under a byte budget (Paper 1, cervical).

Access modes:
* ``tile-range`` -- TCGA slides on GDC are read tile by tile over HTTP range requests, so only
  the tile index and the sampled tiles are fetched (estimated per slide, not the file size);
* ``full-temp`` -- TissueNet (DEFLATE-compressed ZIP members) and Glasgow (iSyntax) slides must
  be downloaded whole, one at a time, to a temporary file that is deleted after extraction.

Allocation: TCGA-CESC (cheap) and TissueNet S01 (smallest full-download site) are taken in
full; TissueNet S11 is class-stratified and Glasgow is sampled at random (labels unknown before
download, so random sampling keeps the natural prevalence). The remaining budget is split
between S11 and Glasgow in proportion to ``weights``, subject to per-site minimums that keep
the coverage certificate (about 60 cases) and recalibration (100-300 cases) feasible.
"""
from __future__ import annotations

import csv
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

TISSUENET = "https://oos.eu-west-2.outscale.com/hdh-datachallenge/Tissuenet"
GLASGOW = "https://ftp.ebi.ac.uk/biostudies/fire/S-BIAD/168/S-BIAD1168/Files/"
GDC = "https://api.gdc.cancer.gov/data/"
TILE_RANGE_MB = 15.0   # conservative per-slide estimate: tile index + K=200 tissue tiles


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


def _tissuenet(meta_dir: Path) -> list[Item]:
    items = []
    for part, folder in (("diagnosed_biopsies", "diagnosed_biopsies"),
                         ("annotated_biopsies", "fully_annotated_biopsies"),
                         ("diagnosed_conizations", "diagnosed_conizations")):
        meta = {r["filename"]: r for r in csv.DictReader(open(meta_dir / f"{part}_metadata.csv"))}
        zip_name = "fully_annotated_biopsies_images.zip" if part == "annotated_biopsies" else f"{part}_images.zip"
        for r in csv.DictReader(open(meta_dir / f"{part}_labels.csv")):
            y = [k for k in "0123" if r[k] == "1"]
            if len(y) != 1:
                continue
            fn = r["filename"]
            items.append(Item("tissuenet", fn.split("_")[0], fn, y[0], "full-temp",
                              f"{TISSUENET}/{folder}/{zip_name}", f"images/{fn}",
                              int(meta[fn]["tif_size"])))
    return items


def _glasgow(filelist: Path) -> list[Item]:
    d = json.loads(filelist.read_text())
    return [Item("glasgow", "GBR", Path(r["path"]).stem, "", "full-temp", GLASGOW + r["path"], "",
                 int(r["size"])) for r in d if r["path"].endswith(".isyntax")]


def _tcga(filelist: Path) -> list[Item]:
    rows = json.loads(filelist.read_text())
    return [Item("tcga_cesc", r["file_name"].split("-")[1], r["file_name"], "cancer", "tile-range",
                 GDC + r["file_id"], "", int(TILE_RANGE_MB * 1e6)) for r in rows]


def build(budget_gb: float, meta_root: str | Path = "data/meta", seed: int = 0,
          weights: tuple[float, float] = (0.5, 0.5), min_s11: int = 120,
          min_glasgow: int = 300, include_s11: bool = True,
          include_s15: bool = False) -> tuple[list[Item], dict]:
    root = Path(meta_root)
    rng = np.random.default_rng(seed)
    tn = _tissuenet(root / "tissuenet")
    tcga, gla = _tcga(root / "tcga_cesc_files.json"), _glasgow(root / "glasgow_cervical_filelist.json")
    fixed = tcga + [i for i in tn if i.site == "S01" or (include_s15 and i.site == "S15")]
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

    # class-stratified S11 sample (proportional to the site's class mix)
    by_cls: dict[str, list[Item]] = {}
    for i in s11:
        by_cls.setdefault(i.label, []).append(i)
    pick_s11 = []
    for cls, members in sorted(by_cls.items()):
        k = round(n_s11 * len(members) / len(s11))
        pick_s11 += [members[j] for j in rng.permutation(len(members))[:k]]
    pick_gla = [gla[j] for j in rng.permutation(len(gla))[:n_gla]]
    # the budget is a hard cap: drop the last random Glasgow picks if sampled files ran large
    over = sum(i.bytes_est for i in fixed + pick_s11 + pick_gla) - budget_gb * 1e9
    while over > 0 and len(pick_gla) > min_glasgow:
        over -= pick_gla.pop().bytes_est
    chosen = fixed + pick_s11 + pick_gla
    summary = {}
    for i in chosen:
        key = f"{i.source}:{i.site}" if i.source != "tcga_cesc" else "tcga_cesc"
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
