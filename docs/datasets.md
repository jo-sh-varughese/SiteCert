# Public Cohort Audit: Cervical Primary Task and Cross-Cancer Extension (Week 1)

*Facts below come from the primary publications and official dataset pages, verified on
5 December 2026. Items marked **to confirm** are checked against the data releases in Week 2. The
machine-readable registry is `sitecert/data/registry.py`. Scope history: HER2 breast (v0.1), then
oral cancer (v0.2), then cervical primary with a cross-cancer extension (v0.3), chosen on data
alignment and research density (`lit/research_density.py`).*

## 1. Primary task: cervical biopsy grading (MICCAI paper)

| Cohort | Country | Material | Size | Labels | Access | Role |
|---|---|---|---|---|---|---|
| TissueNet open dataset [lomenie2022tissuenet] | France: two main sites (S01, S11) plus one 15-slide site (S15), identified by filename prefix | WSIs, H&E; pyramidal TIFF inside DEFLATE-compressed ZIPs; S01 40× 0.226 µm/px, S11 20× 0.243 µm/px | 759 labeled WSIs (1.17 TB; 1,272 including unlabeled) | benign / low / high malignant potential / invasive; pathologist-defined error-cost matrix | open, CC BY 3.0 / Licence Ouverte 2.0 (data.gouv.fr) | Multi-scanner target; cost matrix for conformal risk control |
| Glasgow cervical cohort [mohammadi2025cervical] | United Kingdom (four Glasgow hospitals; no hospital code in filenames) | WSIs, H&E; single Philips UFS scanner, 0.25 µm/px, iSyntax | 2,540 WSIs (692 GB), one per patient | normal-inflammation / low-grade / high-grade / malignant (+ subcategories); κ ≈ 0.90 for categories | open, CC BY 4.0 (BioImage Archive S-BIAD1168) | Source candidate (largest cohort); within-system hospital shift |
| IMP 2024 [oliveira2024imp; oliveira2023cervical] | Portugal | WSIs, H&E; Leica GT450, 40×, .svs | 600 WSIs (775 GB) | non-neoplastic / LSIL / HSIL (+ non-representative) | portal, CC non-commercial | Target (no cancer class: label-set shift) |
| TCGA-CESC [tcga2017cesc] | 29 tissue-source sites (Wisconsin 62, Barretos, Brazil 54, then smaller) | WSIs, H&E (.svs; range-readable) | 279 slides, 269 patients (238 GB) | invasive carcinoma | open (GDC) | Target for the cancer class; Barretos is an upper-middle-income-country site |

**Harmonised label space:** {normal, LSIL, HSIL, cancer}.
- TissueNet: benign → normal, low → LSIL, high → HSIL, invasive → cancer.
- Glasgow: normal-inflammation → normal, low-grade (HPV, CIN1) → LSIL, high-grade (CIN2/3) → HSIL; malignant → cancer, with CGIN to be confirmed with the advisor.
- IMP: three classes, with "non-representative" excluded.
- TCGA-CESC: cancer only.

Sites that lack a class are handled as label-set shift, and the restriction is reported.

## 2. Extension: cross-cancer SiteCert (journal paper)

| Resource | Cancer | Same-site link | Role |
|---|---|---|---|
| Glasgow endometrial cohort [mohammadi2025endometrial] (2,909 WSIs, Philips iSyntax, CC BY) | endometrial | same health system and author group as the Glasgow cervical cohort (shared hospitals and scanner **to confirm**) | cross-cancer pair at the same hospitals |
| TCGA institutions (pan-cancer) | 16 projects audited, incl. CESC, UCEC [tcga2013ucec], HNSC [tcga2015hnsc] | TSS codes are project-specific, so they are mapped to institutions through the GDC code table. 14 institutions contributed at least 40 slides to two or more cancers; CESC and UCEC share 13 institutions but none with 20 or more slides in both | H5 as an institution-effect (ICC) study |
| Indian oral repository [rahman2020oraldb] (1,224 images, 230 patients, 2 institutions) | oral | two Indian institutions | Indian cohort for the oral arm |
| NDB-UFES [ribeiro2023ndbufes] (237 images, 69 patients) | oral | single centre | oral arm with the dysplasia class |
| Multi-OSCC [multioscc2025] (1,325 patients, ×200–×1000) | oral | single centre | oral arm, magnification shift |

## 3. Compute plan (zero-cost, CPU only); pre-checked on 5 Dec 2026, see `docs/week2_precheck.md`

- **Volume.** About 4,400 cervical WSIs total roughly 2 TB (Glasgow ~731 GB, IMP 775 GB, TissueNet subset **to confirm**), which exceeds laptop storage.
- **Streaming.** Download one slide at a time, segment tissue, sample 100–200 tiles at 20×, and extract features with a compact pathology encoder (or ResNet-50 as the baseline). Store the features, then delete the slide.
- **Estimated CPU cost.** About 0.15 s per tile, so 4,400 × 200 tiles ≈ 37 hours. This is feasible as a background job over a week.
- **Prototyping.** TissueNet also provides down-sampled JPEGs for the pipeline before full-resolution extraction.
- **Readers.** iSyntax (Glasgow) needs an open-source reader (libisyntax) or the free Philips SDK; .svs/.ndpi/.mrxs are read with OpenSlide.


**Download tiers.** `python -m sitecert manifest --budget-gb {250 | 420 | 650}` writes the exact slide list under a hard byte cap: minimal 249 GB (UK + France S01 + TCGA-CESC), reduced 417 GB (+ 80 S11 slides), lean 645 GB (default). Details in `docs/week2_precheck.md` §5.

## 4. Gaps and risks

- **Site identifiers.** Per-centre IDs in the TissueNet open subset and per-hospital IDs in the Glasgow cohort must be confirmed. Scanner vendor is a fallback site proxy for TissueNet.
- **Storage and bandwidth.** These are the main practical risks. The streaming plan above keeps disk use to a few slides at a time.
- **Indian cervical data.** No public Indian cervical histology cohort was identified. A Kerala collaboration would require ethics approval (advisor discussion point). The Indian component of the project rests on the oral arm and on the burden motivation.
- **Licences.** IMP is non-commercial, which suits academic research; attribution is required for TissueNet and Glasgow.
