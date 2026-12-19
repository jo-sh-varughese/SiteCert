"""Cervical cohort loaders, label harmonisation and patient-level splits (Paper 1).

One ``Slide`` record per whole-slide image, built from the metadata the four releases publish
(``data/meta/``); no image is opened here. Every cohort is mapped onto
``CERVICAL_GRADE_CLASSES = (normal, LSIL, HSIL, cancer)``.

Label maps (two-tier LAST / SIL terminology):

* TissueNet: 0 benign -> normal, 1 low-grade -> LSIL, 2 high-grade -> HSIL, 3 invasive -> cancer.
* Glasgow (category / subcategory): normal_inflammation -> normal; low_grade (hpv, cin1) ->
  LSIL; high_grade (cin2, cin3) -> HSIL; malignant (squamous carcinoma, adenocarcinoma, other)
  -> cancer. **CGIN is filed under "malignant" in the release but is a glandular precursor
  (adenocarcinoma in situ), so the harmonised map sends it to HSIL.** ``glasgow_cgin="cancer"``
  keeps the release's own category for the sensitivity analysis.
* IMP: 0 non-neoplastic -> normal, 1 LSIL, 2 HSIL; 3 non-representative is excluded. IMP has
  no cancer class (label-set shift).
* TCGA-CESC: every diagnostic slide is invasive carcinoma -> cancer.

Site keys: TissueNet filename prefix (S01, S11, S15; site and scanner are confounded); TCGA
tissue-source site resolved to an institution through the GDC code table; Glasgow is one
centre and one scanner, with the staining site (1-8) and protocol kept as a sub-site; IMP is one
laboratory (two GT450 scanners, unidentified per slide).

Patient keys: TCGA barcode ``TCGA-XX-YYYY``; Glasgow case number ``IC-CX-#####`` (one case has
two slides). TissueNet and IMP publish no patient identifier, so each slide is its own group;
TissueNet biopsies (``B``) and conizations (``C``) may come from the same women, a leakage risk
that is reported rather than corrected.
"""
from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path

from sitecert.data.schema import CERVICAL_GRADE_CLASSES

TISSUENET = "https://oos.eu-west-2.outscale.com/hdh-datachallenge/Tissuenet"
GLASGOW = "https://ftp.ebi.ac.uk/biostudies/fire/S-BIAD/168/S-BIAD1168/Files/"
IMP = "https://open-datasets.inesctec.pt/6a4HTs0Y/slides/"
GDC = "https://api.gdc.cancer.gov/data/"
TILE_RANGE_BYTES = 15_000_000   # conservative per-slide estimate: tile index + K sampled tiles

TISSUENET_MAP = {"0": "normal", "1": "LSIL", "2": "HSIL", "3": "cancer"}
GLASGOW_MAP = {"normal_inflammation": "normal", "low_grade": "LSIL", "high_grade": "HSIL",
               "malignant": "cancer"}
IMP_MAP = {"0": "normal", "1": "LSIL", "2": "HSIL"}          # 3 = non-representative: excluded
COUNTRY = {"tissuenet": "FRA", "glasgow": "GBR", "imp": "PRT"}


@dataclass
class Slide:
    cohort: str
    site: str
    slide_id: str
    patient_id: str
    label: str | None          # harmonised class name, None if excluded or unknown
    raw_label: str
    access: str                # "tile-range" (zero disk) or "full-temp" (one temporary file)
    url: str
    member: str = ""
    bytes_est: int = 0
    meta: dict = field(default_factory=dict)

    @property
    def y(self) -> int | None:
        return None if self.label is None else CERVICAL_GRADE_CLASSES.index(self.label)

    def row(self) -> dict:
        d = asdict(self)
        d.update({f"meta_{k}": v for k, v in d.pop("meta").items()})
        return d


def load_tissuenet(meta_dir: str | Path) -> list[Slide]:
    meta_dir = Path(meta_dir)
    out = []
    for part, folder in (("diagnosed_biopsies", "diagnosed_biopsies"),
                         ("annotated_biopsies", "fully_annotated_biopsies"),
                         ("diagnosed_conizations", "diagnosed_conizations")):
        with open(meta_dir / f"{part}_metadata.csv", encoding="utf-8") as f:
            meta = {r["filename"]: r for r in csv.DictReader(f)}
        zip_name = ("fully_annotated_biopsies_images.zip" if part == "annotated_biopsies"
                    else f"{part}_images.zip")
        with open(meta_dir / f"{part}_labels.csv", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                y = [k for k in "0123" if r[k] == "1"]
                if len(y) != 1:
                    continue
                fn = r["filename"]
                m = meta[fn]
                out.append(Slide("tissuenet", fn.split("_")[0], fn, fn, TISSUENET_MAP[y[0]], y[0],
                                 "full-temp", f"{TISSUENET}/{folder}/{zip_name}", f"images/{fn}",
                                 int(m["tif_size"]),
                                 {"specimen": "conization" if "_C" in fn else "biopsy",
                                  "part": part, "mpp": round(float(m["resolution"]), 4),
                                  "magnification": m["magnification"]}))
    return out


def load_glasgow_annotations(xlsx: str | Path) -> list[dict]:
    import openpyxl
    wb = openpyxl.load_workbook(xlsx, read_only=True)
    rows = list(wb.worksheets[0].iter_rows(values_only=True))
    head = rows[0]
    return [dict(zip(head, r)) for r in rows[1:] if r[1]]


def load_glasgow(xlsx: str | Path, filelist: str | Path, glasgow_cgin: str = "HSIL") -> list[Slide]:
    sizes = {Path(r["path"]).name: int(r["size"])
             for r in json.loads(Path(filelist).read_text()) if r["path"].endswith(".isyntax")}
    out = []
    for r in load_glasgow_annotations(xlsx):
        if r["ExcludedFromAnnotation"]:
            continue
        fn = r["Filename"]
        label = glasgow_cgin if r["subCategory"] == "cgin" else GLASGOW_MAP[r["Category"]]
        out.append(Slide("glasgow", "GBR", Path(fn).stem, fn[:11], label,
                         f"{r['Category']}/{r['subCategory']}", "full-temp",
                         GLASGOW + "Cervical%20Images/" + fn, "", sizes.get(fn, 0),
                         {"staining_site": int(r["StainingSiteID"]),
                          "staining_protocol": r["StainingProtocol"],
                          "microtome": int(r["Microtome"]),
                          "thickness_um": int(str(r["Thickness"])[0]),
                          "revised": int(r["Revised"]), "batch": int(r["AnnotationBatch"]),
                          "official_split": r["train/valid/test"]}))
    return out


def load_imp(labels_csv: str | Path, index_html: str | Path | None = None) -> list[Slide]:
    sizes = {}
    if index_html and Path(index_html).exists():
        import re
        for name, size in re.findall(r'href="(cervix_\d+\.svs)".*?\s(\d+)\s*$',
                                     Path(index_html).read_text(), flags=re.M):
            sizes[name] = int(size)
    out = []
    with open(labels_csv, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            raw = r["slide_label"].strip()
            name = r["slide_name"].strip()
            out.append(Slide("imp", "PRT", name, name, IMP_MAP.get(raw), raw, "tile-range",
                             f"{IMP}{name}.svs", "", TILE_RANGE_BYTES,
                             {"file_bytes": sizes.get(f"{name}.svs", 0)}))
    return out


def tss_institutions(codes_json: str | Path) -> dict[str, str]:
    rows = json.loads(Path(codes_json).read_text())
    return {r[0]: r[1] for r in rows[1:]}


def load_tcga_cesc(files_json: str | Path, codes_json: str | Path) -> list[Slide]:
    inst = tss_institutions(codes_json)
    out = []
    for r in json.loads(Path(files_json).read_text()):
        tss = r["file_name"].split("-")[1]
        out.append(Slide("tcga_cesc", tss, r["file_name"], r["file_name"][:12], "cancer",
                         "invasive", "tile-range", GDC + r["file_id"], "", TILE_RANGE_BYTES,
                         {"institution": inst.get(tss, "unknown"),
                          "file_bytes": int(r.get("file_size", 0))}))
    return out


def load_all(meta_root: str | Path = "data/meta", glasgow_cgin: str = "HSIL") -> list[Slide]:
    root = Path(meta_root)
    return (load_glasgow(root / "glasgow" / "cervical_annotation_categories.xlsx",
                         root / "glasgow_cervical_filelist.json", glasgow_cgin)
            + load_tissuenet(root / "tissuenet")
            + load_imp(root / "imp" / "labels.csv", root / "imp" / "slides_index.html")
            + load_tcga_cesc(root / "tcga_cesc_files.json", root / "tcga_tss_codes.json"))


def site_table(slides: list[Slide]) -> list[dict]:
    """Slides, patients and harmonised class counts per (cohort, site)."""
    groups: dict[tuple[str, str], list[Slide]] = defaultdict(list)
    for s in slides:
        groups[(s.cohort, s.site)].append(s)
    rows = []
    for (cohort, site), ss in sorted(groups.items()):
        c = Counter(s.label for s in ss)
        row = {"cohort": cohort, "site": site, "slides": len(ss),
               "patients": len({s.patient_id for s in ss}),
               **{k: c.get(k, 0) for k in CERVICAL_GRADE_CLASSES}, "excluded": c.get(None, 0)}
        if cohort == "tcga_cesc":
            row["institution"] = ss[0].meta["institution"]
        rows.append(row)
    return rows


def _unit(key: str, seed: int) -> float:
    h = hashlib.sha256(f"{seed}:{key}".encode()).hexdigest()
    return int(h[:12], 16) / 16 ** 12


def patient_split(slides: list[Slide], fracs: tuple[float, ...] = (0.6, 0.2, 0.2),
                  names: tuple[str, ...] = ("train", "calib", "test"), seed: int = 0
                  ) -> dict[str, str]:
    """Deterministic patient-level split, stratified by (cohort, site, patient's worst label).

    Within each stratum, patients are ordered by a seeded hash and cut at the cumulative
    fractions, so every slide of a patient lands in the same split and adding new slides never
    moves existing patients. Returns ``{slide_id: split}``; slides without a label get
    ``"unlabeled"``.
    """
    if abs(sum(fracs) - 1) > 1e-9 or len(fracs) != len(names):
        raise ValueError("fracs must sum to 1 and match names")
    worst: dict[tuple[str, str], int] = {}
    for s in slides:
        if s.y is not None:
            key = (s.cohort, s.patient_id)
            worst[key] = max(worst.get(key, -1), s.y)
    strata: dict[tuple, list[tuple[str, str]]] = defaultdict(list)
    site_of = {(s.cohort, s.patient_id): s.site for s in slides}
    for key, y in worst.items():
        strata[(key[0], site_of[key], y)].append(key)
    assign: dict[tuple[str, str], str] = {}
    cuts = [sum(fracs[:i + 1]) for i in range(len(fracs))]
    for members in strata.values():
        members.sort(key=lambda k: _unit(f"{k[0]}/{k[1]}", seed))
        n = len(members)
        for rank, key in enumerate(members):
            pos = (rank + 0.5) / n
            assign[key] = names[next(i for i, c in enumerate(cuts) if pos <= c + 1e-12)]
    return {s.slide_id: assign.get((s.cohort, s.patient_id), "unlabeled") for s in slides}


def write_table(slides: list[Slide], path: str | Path, splits: dict[str, str] | None = None) -> None:
    rows = [s.row() | ({"split": splits[s.slide_id]} if splits else {}) for s in slides]
    keys = list(dict.fromkeys(k for r in rows for k in r))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
