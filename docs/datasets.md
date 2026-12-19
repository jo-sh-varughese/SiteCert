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
| IMP 2024 [oliveira2024imp; oliveira2023cervical] | Portugal | WSIs, H&E; two Leica GT450 scanners, 40×, 0.263 µm/px, .svs | 600 WSIs (775 GB) | non-neoplastic 204 / LSIL 250 / HSIL 80 (+ 66 non-representative) | open directory, no registration (INESC TEC; CC non-commercial, no redistribution); **range-readable** (verified 19 Dec 2026) | Target (no cancer class: label-set shift) |
| TCGA-CESC [tcga2017cesc] | 29 tissue-source sites (Wisconsin 62, Barretos, Brazil 54, then smaller) | WSIs, H&E (.svs; range-readable) | 279 slides, 269 patients (238 GB) | invasive carcinoma | open (GDC) | Target for the cancer class; Barretos is an upper-middle-income-country site |

**Harmonised label space:** {normal, LSIL, HSIL, cancer}.
- TissueNet: benign → normal, low → LSIL, high → HSIL, invasive → cancer.
- Glasgow: normal-inflammation → normal, low-grade (HPV, CIN1) → LSIL, high-grade (CIN2/3) → HSIL; malignant (squamous carcinoma, adenocarcinoma, other) → cancer. The release files 92 CGIN slides under "malignant"; CGIN is a glandular precursor, so the harmonised map sends it to HSIL and the release's own category is kept as a sensitivity analysis (`--glasgow-cgin cancer`). Pathologist confirmation requested.
- IMP: three classes, with "non-representative" excluded.
- TCGA-CESC: cancer only.

Sites that lack a class are handled as label-set shift, and the restriction is reported.

### Week 2 verification (19 December 2026)

Code: `sitecert/data/cervical.py`; table: `python -m sitecert cohorts` → `data/meta/cervical_slides.csv` (4,177 slides, 4,111 labeled after harmonisation, patient-level 60/20/20 train/calibration/test splits stratified by cohort, site and worst label).

- **Glasgow annotation spreadsheet** (`Cervical image anootation categories.xlsx`, retrieved over the EBI FTP/HTTPS mirror): 2,539 annotated slides, none excluded; 2,538 cases (one case has two slides). There is **no hospital column**. Instead, every slide records a `StainingSiteID` (1–8, 306–331 slides each), a `StainingProtocol` (routine H&E at sites 1–2, paediatric at 3–4, neuro hand-staining at 5–6, muscle hand-staining at 7–8), the microtome (1–3), section thickness (3 or 4 µm), whether the label was revised (466 slides) and an official train/valid/test split. Class mix is nearly identical across staining sites, and every slide comes from one scanner, so the cohort is a **controlled stain-variation design at fixed prevalence and fixed scanner**: a positive control for acquisition-shift detection.
- **IMP:** the dataset page links to an open nginx directory (`open-datasets.inesctec.pt/6a4HTs0Y/`) with `labels.csv`, a README and 600 `.svs` files. No registration form exists. The server answers range requests (HTTP 206) and tifffile reads the pyramid remotely, so IMP moves from full download (775 GB) to zero-disk tile reads (~6 MB per slide at K = 64). The IMP licence forbids redistribution, so its metadata is not in this repository; fetch it with `mkdir -p data/meta/imp && for f in labels.csv README.md; do curl -so data/meta/imp/$f https://open-datasets.inesctec.pt/6a4HTs0Y/$f; done; curl -so data/meta/imp/slides_index.html https://open-datasets.inesctec.pt/6a4HTs0Y/slides/`.
- **TCGA-CESC institutions** resolved through the GDC code table: C5 Medical College of Wisconsin (62 slides), VS Barretos Cancer Hospital (54), EA Asterand (26), ZJ NCI HRE Branch (16), FU International Genomics Consortium (15).
- **TissueNet error-cost matrix** (Loménie et al., 2022): rows true, columns predicted, classes normal/LSIL/HSIL/cancer: [[0, 0.1, 0.7, 1.0], [0.1, 0, 0.3, 0.7], [0.7, 0.3, 0, 0.3], [1.0, 0.7, 0.3, 0]]; score = 1 − mean cost. Implemented as `TISSUENET_COST`, `cost_score` and `bayes_decision` in `sitecert/calibration/metrics.py`.
- **Patient identifiers:** TissueNet and IMP publish none, so each slide is its own group. TissueNet biopsies and conizations may come from the same women; this leakage risk is reported, not corrected.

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
- **Readers.** iSyntax (Glasgow) is read with `pyisyntax` 0.1.7 (libisyntax; Windows wheel) from a one-slide temporary file; .svs and TIFF are read with tifffile (remote range reads for TCGA and IMP).


**Download tiers (rebuilt 19 Dec 2026 with IMP as tile reads and Glasgow stratified by staining site × class).** `python -m sitecert manifest --budget-gb {260 | 430 | 650}`: minimal 259.9 GB (1,382 slides: Glasgow 326, TissueNet S01 243, IMP 534, TCGA-CESC 279), reduced 429.5 GB (1,477 slides: + 80 S11, Glasgow 341), lean 649.8 GB (2,015 slides: S11 120, Glasgow 839). The earlier 249 / 417 / 645 GB tiers predate the IMP access finding. Details in `docs/week2_precheck.md` §5.

## 4. Gaps and risks

- **Site identifiers (resolved 19 Dec 2026).** TissueNet: filename prefix (site and scanner confounded). Glasgow: no hospital field; one centre and scanner with eight recorded staining sites. TCGA: institution via the GDC code table. IMP: one laboratory, scanner per slide not recorded.
- **Storage and bandwidth.** These are the main practical risks. The streaming plan above keeps disk use to a few slides at a time.
- **Indian cervical data.** No public Indian cervical histology cohort was identified. A Kerala collaboration would require ethics approval (advisor discussion point). The Indian component of the project rests on the oral arm and on the burden motivation.
- **Licences.** IMP is non-commercial, which suits academic research; attribution is required for TissueNet and Glasgow.
