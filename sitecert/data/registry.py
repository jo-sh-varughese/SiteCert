"""Registry of public histopathology cohorts for SiteCert.

Primary task (MICCAI paper): cervical biopsy grading across the UK, France, Portugal and USA.
Cross-cancer extension (journal paper): the same hospitals or health systems imaging other
cancers (Glasgow endometrial; TCGA tissue-source sites) and the oral cancer cohorts.
Entries record what Week 1 verified from the primary publication or dataset page; fields in
``to_confirm`` are checked against the data release in Week 2. See ``docs/datasets.md``.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class PublicDataset:
    key: str
    name: str
    cancer: str
    country: str
    modality: str
    labels: str
    role: str
    access: str
    citation: str
    size: str = ""
    to_confirm: tuple[str, ...] = ()


REGISTRY: tuple[PublicDataset, ...] = (
    # ---- primary: cervical grading ----
    PublicDataset("tissuenet", "TissueNet open dataset", "cervical", "FRA (sites S01, S11, S15)",
                  "WSI, H&E; pyramidal TIFF in DEFLATE ZIPs; S01 40x, S11 20x",
                  "benign / low / high malignant potential / invasive", "primary target",
                  "open (data.gouv.fr, CC BY / Licence Ouverte 2.0)", "lomenie2022tissuenet",
                  "759 labeled WSIs (S01 243, S11 501, S15 15); 1,272 incl. unlabeled",
                  ("site and scanner are confounded (prefix = site)",)),
    PublicDataset("glasgow_cervical", "Cervical WSI dataset (St Andrews / Glasgow)", "cervical",
                  "GBR (4 Glasgow hospitals)", "WSI, H&E; Philips UFS, 0.25 um/px, iSyntax",
                  "normal-inflammation / low-grade / high-grade / malignant (+ subcategories)",
                  "source candidate", "open (BioImage Archive S-BIAD1168, CC BY 4.0)",
                  "mohammadi2025cervical", "2,540 WSIs, 692 GB, single scanner",
                  ("hospital identifier (absent from filenames; check spreadsheet)",)),
    PublicDataset("imp_cervical", "IMP Whole-Slide Images of Cervical Samples 2024", "cervical",
                  "PRT", "WSI, H&E; Leica GT450, 40x, .svs",
                  "non-neoplastic / LSIL / HSIL (+ non-representative)", "target",
                  "portal, CC non-commercial", "oliveira2024imp", "600 WSIs (775 GB)",
                  ("specimen type per slide",)),
    PublicDataset("tcga_cesc", "TCGA-CESC diagnostic slides", "cervical",
                  "multi-site (mostly USA)", "WSI, H&E", "invasive carcinoma (label-set shift)",
                  "target / tissue-source-site study", "open (GDC)", "tcga2017cesc",
                  "279 slides, 29 TSS (Wisconsin 62, Barretos 54)"),
    # ---- cross-cancer extension ----
    PublicDataset("glasgow_endometrial", "Endometrial WSI dataset (St Andrews / Glasgow)",
                  "endometrial", "GBR (Glasgow)", "WSI, H&E; Philips iSyntax",
                  "malignancy detection (+ subcategories)", "cross-cancer, same health system",
                  "open (CC BY)", "mohammadi2025endometrial", "2,909 WSIs",
                  ("hospital and scanner overlap with the cervical cohort", "label taxonomy")),
    PublicDataset("tcga_ucec", "TCGA-UCEC diagnostic slides", "endometrial", "multi-site (mostly USA)",
                  "WSI, H&E", "endometrial carcinoma (histotype / grade)",
                  "cross-cancer tissue-source sites", "open (GDC)", "tcga2013ucec"),
    PublicDataset("tcga_hnsc", "TCGA-HNSC diagnostic slides (oral cavity)", "oral",
                  "multi-site (mostly USA)", "WSI, H&E", "OSCC grade G1-G3",
                  "cross-cancer tissue-source sites", "open (GDC)", "tcga2015hnsc"),
    PublicDataset("india_oscc", "Histopathological imaging database for oral cancer analysis",
                  "oral", "IND (2 institutions)", "H&E image tiles at x100 and x400",
                  "normal epithelium vs OSCC", "cross-cancer, Indian cohort",
                  "open (Mendeley Data)", "rahman2020oraldb", "1,224 images from 230 patients"),
    PublicDataset("ndb_ufes", "NDB-UFES", "oral", "BRA", "H&E images + patches, clinical metadata",
                  "leukoplakia without / with dysplasia / OSCC", "cross-cancer",
                  "open (Mendeley Data)", "ribeiro2023ndbufes", "237 images, 69 patients"),
    PublicDataset("multi_oscc", "Multi-OSCC", "oral", "CHN", "H&E images at x200, x400, x1000",
                  "OSCC differentiation and five further tasks", "cross-cancer",
                  "open (GitHub / IEEE DataPort)", "multioscc2025", "1,325 patients"),
)


def by_key(key: str) -> PublicDataset:
    for d in REGISTRY:
        if d.key == key:
            return d
    raise KeyError(key)
