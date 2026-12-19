# Week 2 Report: Cervical Cohort Standardisation and Baseline Drift Audit (14–19 Dec 2026)

*All Week 2 tasks were executed on Saturday 19 December 2026 in one consolidated session; no work
was logged on Monday 14 to Friday 18 December. Numbers below are copied from generated files,
which are named in each section.*

## Summary

| Planned task (roadmap) | Status | Evidence |
|---|---|---|
| Mon: download tier, background downloads, Glasgow spreadsheet, IMP registration | done, tier awaiting the data-cap decision | `docs/datasets.md` §1 (Week 2 verification), `data/meta/glasgow/`, `data/meta/imp/`, `data/manifest/` |
| Tue: cervical loaders, label map, patient-level splits, site keys | done | `sitecert/data/cervical.py`, `python -m sitecert cohorts`, `tests/test_cervical.py` |
| Wed: remote tile sampler, encoder throughput, fix K and encoder | done | `results/week2/encoder_benchmark.json`, `results/week2/throughput.md` |
| Thu: first features, unlabeled drift audit, TissueNet error-cost matrix | done as a pilot (small n); BBSD deferred to after the Week 4 source model | `results/week2/real_drift_audit.md`, `sitecert/calibration/metrics.py` |
| Fri: stress-test specification, three-seed benchmark, unit tests | done | `sitecert/data/stress.py`, `results/week2/seed_stability.md`, 72 tests passing |
| Sat: wrap-up, advisor update, Week 3 plan | done | `docs/roadmap.json` (Week 3 daily plan), weekly update |

## 1. Data access (Mon)

- **Glasgow annotation spreadsheet retrieved** over the EBI FTP/HTTPS mirror (the HTTPS page
  had returned 403 in the pre-check). It has no hospital column. Each slide instead records a
  staining site (1–8), staining protocol (routine, paediatric, neuro and muscle hand-staining
  protocols, two sites each), microtome, section thickness, a "revised label" flag (466 slides)
  and an official split. Class mix is nearly identical across the eight staining sites and one
  scanner is used throughout. **The cohort is therefore a controlled stain-variation design at
  fixed prevalence and fixed scanner, a ready-made positive control for acquisition-shift
  detection (H2).**
- **IMP needs no registration.** The INESC TEC page links to an open directory with
  `labels.csv` and 600 `.svs` files. The server answers HTTP range requests and the slides are
  read tile by tile, so IMP moves from a 775 GB download to about 5 MB per slide.
- **Download tiers rebuilt** with IMP as tile reads and Glasgow stratified by staining site ×
  class: minimal 259.9 GB (1,382 slides), reduced 429.5 GB (1,477), lean 649.8 GB (2,015).
- **Tier decision deferred.** Measured throughput fell from about 4.4 MB/s (single stream,
  morning) to about 0.6 MB/s in total by 11:35, with traffic routed through a VPN tunnel. The
  tier depends on the monthly data cap, which only the researcher can confirm. A pilot of roughly
  3–4 GB (37 usable slides) was downloaded instead of a bulk tier.

## 2. Cohort standardisation (Tue)

`sitecert/data/cervical.py` builds one record per slide from the published metadata (no image is
opened): 4,177 slides, 4,111 labeled after harmonisation to normal / LSIL / HSIL / cancer.

| cohort | site key | slides | normal | LSIL | HSIL | cancer | excluded |
|---|---|---|---|---|---|---|---|
| Glasgow | GBR (8 staining sub-sites) | 2,539 | 590 | 782 | 733 | 434 | 0 |
| TissueNet | S01 / S11 / S15 | 243 / 501 / 15 | 76 / 154 / 1 | 70 / 138 / 0 | 53 / 139 / 2 | 44 / 70 / 12 | 0 |
| IMP | PRT | 600 | 204 | 250 | 80 | 0 | 66 non-representative |
| TCGA-CESC | 29 institutions (Wisconsin 62, Barretos 54, Asterand 26, ...) | 279 | 0 | 0 | 0 | 279 | 0 |

- **CGIN decision for review.** Glasgow files 92 CGIN slides under "malignant". CGIN is a
  glandular precursor, so the harmonised map sends it to HSIL; `--glasgow-cgin cancer` keeps
  the release's category for a sensitivity analysis.
- **Patient-level splits** (60/20/20 train/calibration/test) are deterministic, stratified by
  cohort, site and each patient's worst label, and stable when new slides are added. TissueNet
  and IMP publish no patient identifier, so each slide is its own group. TissueNet biopsies and
  conizations may share patients; this is reported as a leakage risk.

## 3. Sampler and encoder (Wed)

- **iSyntax reader.** `pyisyntax` 0.1.7 (libisyntax) installs from a Windows wheel. Reading
  over range requests was tested and rejected (181 s to open the header, against about 35 s to
  download a whole 95 MB slide), so Glasgow uses one temporary file per slide.
- **Common field of view.** Stored tiles differ by scanner (Aperio 240 px, GT450 and iSyntax
  256 px). Every patch is now centre-cropped to 224 px at 0.5 µm/px (112 µm). Otherwise the
  field of view would itself have been a site signal.
- **Resolution bug found and fixed.** TissueNet TIFFs carry a resolution tag that decodes to
  1000 µm/px. The sampler had trusted it and taken TissueNet patches at full resolution
  (0.23 µm/px, twice the magnification of the other sites). Implausible tags are now rejected,
  and the release metadata supplies the resolution. The three affected slides were purged and
  re-queued, and a regression test was added.
- **Encoder throughput** (64 real TCGA-CESC and 64 IMP tiles, laptop CPU under load):

| encoder | pretraining | s/tile | dim |
|---|---|---|---|
| ResNet-50 | ImageNet | 0.037 | 2048 |
| Lunit Barlow Twins ResNet-50 | 19M TCGA patches, self-supervised | 0.037 | 2048 |
| Phikon ViT-B/16 | 40M TCGA tiles, iBOT | 0.158 | 768 |

- **Decision: K = 64 tiles per slide, Lunit BT ResNet-50 as the primary encoder** (pathology
  pretraining at ResNet-50 cost), Phikon as the second encoder in Week 3, ImageNet ResNet-50 as
  the baseline. Encoding takes about 2.4 s per slide, against 25–750 s of network time, so the
  network is the bottleneck, not the CPU (the lean tier encodes in about 1.3 h). Both
  pathology encoders saw TCGA tiles during unlabeled pretraining, so TCGA-CESC results are
  flagged for a possible familiarity effect.
- **Tiles are cached** (uint8, about 9.6 MB per slide on F:), so encoders can be swapped and
  stress perturbations applied without re-downloading any slide.

**Measured throughput** (`results/week2/throughput.md`; one background job per source):

| source | slides fetched | median s/slide | data per slide |
|---|---|---|---|
| Glasgow (full iSyntax download) | 8 | 45 (23–133) | 1.68 MB/s while the link was healthy |
| IMP (tile reads) | 21 | 188 (93–750) | 5.0 MB |
| TCGA-CESC (tile reads, GDC rate-limited) | 7 | 1,451 (139–1,983) | 3.6 MB |
| TissueNet S01 (full ZIP-member download) | 1 valid | 1,936 | 0.26 MB/s after the slowdown |

Projected wall time for the lean tier is about 1.7 days at the morning throughput and about 18 days
at the degraded afternoon throughput. TissueNet and TCGA dominate. Encoding the lean tier takes
about 1.3 h. **The pilot slides (fetched before the fix below) carry a residual scale
difference** of effective 0.453 (TissueNet S01), 0.500 (Glasgow), 0.505 (TCGA) and 0.525 µm/px (IMP),
because integer pooling cannot reach 0.5 exactly. `physical_crop` now crops exactly 112 µm and
resizes to 224 px, for all later fetches.

## 4. First real-slide drift audit (Thu)

`results/week2/real_drift_audit.md`; encoder Lunit BT ResNet-50; unit = slide (mean of 64 tile
embeddings); permutation tests with 1,000 permutations, Bonferroni over pairs. This is a **pilot at
small n**, fetched under the degraded connection: GBR 8 (LSIL 4, HSIL 4), PRT 21 (normal 5, LSIL 11,
HSIL 5), TCGA Wisconsin 4, TCGA Barretos 3, TissueNet S01 1 (below the minimum, not tested).

| comparison | n | C2ST AUROC | C2ST p (Bonf.) | MMD p (Bonf.) |
|---|---|---|---|---|
| Glasgow vs IMP (graded cohorts) | 8 / 21 | 0.93 | 0.003 | 0.001 |
| Wisconsin vs Barretos (cancer only; descriptive) | 4 / 3 | 0.33 | 0.749 | 0.092 |

- **Glasgow vs IMP: a shift is detected but not yet attributable to site.** Three confounders
  remain: different label mixes (IMP includes normal slides), a 5% scale difference in the pilot
  tiles, and the small Glasgow sample.
- **Calibration of the tests** (`results/week2/within_site_null.json`). Over 50 random splits of
  the IMP slides into halves, the C2ST rejected at 4% (nominal 5%) and MMD at 12%. The C2ST is the
  primary test; MMD is mildly liberal under within-site heterogeneity.
- **IMP has four scanners, not two.** The Aperio headers of the 21 pilot slides show four
  ScanScope IDs (SS45010, SS45015, SS45108, SS45110), each with its own calibrated µm/px, and scan
  dates from November 2020 to June 2022. The README states two GT450 scanners. At n = 21 the
  embeddings did not predict the scanner (leave-one-out accuracy 0.33 vs 0.25 by chance,
  p = 0.28; `results/week2/imp_scanner_check.json`). The scanner ID is recorded as an IMP sub-site
  key for the full extraction.
- **Colour descriptor.** Barretos haematoxylin optical density is 2.7 times Wisconsin's (0.065
  vs 0.024), and Glasgow is the palest site (haematoxylin 0.006, brightness 193), yet the
  Wisconsin–Barretos embedding comparison shows no difference. This is consistent with the stain
  invariance measured below.
- **BBSD is not run on real slides yet**: it needs the Glasgow source classifier (roadmap Week 4).

**TissueNet error-cost matrix** (Loménie et al., 2022), rows true and columns predicted over
normal / LSIL / HSIL / cancer: [[0, 0.1, 0.7, 1.0], [0.1, 0, 0.3, 0.7], [0.7, 0.3, 0, 0.3],
[1.0, 0.7, 0.3, 0]]. Implemented as `TISSUENET_COST`, `cost_score` and the cost-minimising
decision `bayes_decision`, which is optimal only for calibrated probabilities. This links the
certificate to the clinical loss.

## 5. Stress test and seed stability (Fri)

- **Specification** (`sitecert/data/stress.py`): per-slide HED perturbation with σ = 0.05 / 0.1 /
  0.2 (HED-light and HED-strong are the published ranges of Tellez et al., 2019, verified in the
  paper's text), Gaussian defocus σ = 1 / 2 / 3 px at 0.5 µm/px, JPEG quality 80 / 50 / 20, and
  three illustrative prevalence scenarios (not population estimates). The grid has ten
  conditions plus the clean reference; every perturbation is deterministic in (slide, seed).

- **Sensitivity on real IMP tiles** (`results/week2/real_drift_audit.md`, 21 slides). Primary
  metric: the paired displacement ratio (mean shift of a slide's embedding under the perturbation
  divided by the mean distance between clean slides; 1 means the perturbation moves a slide as far
  as swapping it for another slide).

| perturbation | light / mild / q80 | medium / moderate / q50 | strong / severe / q20 |
|---|---|---|---|
| HED stain | 0.031 | 0.059 | 0.135 |
| defocus | 0.232 | 0.520 | 1.265 |
| JPEG recompression | 0.993 | 1.445 | 2.114 |
| combined (strong stain, moderate defocus, q50) | | 1.857 | |

- **The pathology encoder is largely stain-invariant.** HED-strong changes tile pixels by 15.2 grey
  levels on average, yet it moves Lunit embeddings by only 0.142 of the between-slide distance,
  against 0.592 for ImageNet ResNet-50 (4.2 times; `results/week2/stain_invariance_check.json`).
  Recompression and defocus, by contrast, move embeddings strongly. **Consequence for H2:** a
  feature-level audit with a pathology encoder under-detects pure stain drift. The colour
  descriptor is therefore reported next to every audit, and the stain arm of the stress test
  measures encoder robustness rather than audit power.

- **Semi-synthetic benchmark over seeds 0, 1, 2** (`results/week2/seed_stability.md`):

| site (true shift) | drift verdict (seeds 0 / 1 / 2) | coverage, nominal 0.90 | ECE before → after | N_required |
|---|---|---|---|---|
| GBR-B (prevalence only) | prevalence ×3 | 0.882 | 0.013 → 0.015 | 946 |
| FRA-A (acquisition only) | acquisition / acquisition / mixed | 0.849 | 0.019 → 0.017 | 953 |
| FRA-B (annotation + screening case mix) | mixed / prevalence / mixed | 0.798 | 0.111 → 0.067 | 1,201 |
| PRT-A | mixed ×3 | 0.845 | 0.028 → 0.016 | 1,037 |
| USA-A | mixed ×3 | 0.662 | 0.165 → 0.041 | 1,084 |

  Coverage, ECE and N_required vary by at most a few hundredths (or a few tens of labels)
  across seeds. The verdict that matters for the decision (explained by prevalence or not) is
  stable at 4 of 5 sites. At FRA-B the prevalence-residual test sits on the boundary (seeds 0, 1, 2: p = 0.033, 0.495, 0.020), so the audit cannot reliably tell annotation-plus-prevalence shift from
  prevalence shift. This is a caveat for H2, scheduled for Weeks 6–7 (an inconclusive band, or
  more power for the residual test).

## 6. Engineering fixes made this week

1. Resumable downloads that count only stalled attempts (EBI drops the connection every
   25–30 MB; a fixed retry limit of 6 failed on a 234 MB slide).
2. TissueNet ZIP members are fetched by resumable range requests and inflated locally, with a
   CRC check (a dropped connection previously discarded the whole member).
3. Rejection of implausible TIFF resolution tags (the TissueNet bug above).
4. Common 224 px field of view across scanners.
5. Shuffled fetch order, so that an interrupted pilot stays class-representative.
6. Exact 112 µm physical crop (`physical_crop`) to remove the residual 0.45–0.53 µm/px scale spread.

## 7. Open items for Week 3

- Data-cap confirmation, then the bulk fetch (`docs/roadmap.json`, Week 3).
- Real-slide audit at 20 or more slides per site; within-Glasgow staining-site audit as the
  positive control; Barretos versus Wisconsin on cancer slides only.
- BBSD and the prevalence-residual test on real slides need the Glasgow source model (Week 4).
- Retry the slides that failed this week (GDC throttling, EBI and TissueNet connection drops).
- A live end-to-end check of the new EBI resume path (verified so far by a unit test with a
  simulated dropped connection).
