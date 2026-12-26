# Week 3 Report: Cervical Feature Extraction at Scale (21–26 Dec 2026)

*The Monday and Tuesday tasks were executed on Tuesday 22 December. Work stopped at 11:58 that day
when all fetch jobs were halted because system memory ran low, and no work was logged on
Wednesday 23 or Thursday 24 December (Friday 25 December was a public holiday). The Wednesday and
Thursday tasks were executed overnight from 25 to 26 December. Numbers below are copied from
generated files, which are named in each section.*

## Summary

| Planned task (roadmap) | Status | Evidence |
|---|---|---|
| Mon: download tier, bulk resumable fetch, daily throughput | done; IMP stopped at 92 of 534 slides because its server became unreachable on 25 Dec | `results/week3/throughput.json`, `results/week3/logs/` |
| Tue: slide and tile QC, exclusion log, retry the Week 2 failures | done | `sitecert/data/qc.py`, `results/week3/qc_summary.md`, `results/week3/qc_exclusions.csv` |
| Wed: encode with three encoders, seconds per tile, near-duplicate check | done | `data/features/week3_*`, `results/week3/encoder_timing.json`, `results/week3/audit.md` |
| Thu: per-site stain and scanner statistics, within-Glasgow positive control, real-slide audit at ≥ 20 slides per site, Barretos vs Wisconsin | done | `results/week3/audit.md`, `results/week3/checks.md` |
| Sat: wrap-up, advisor update, Week 4 plan | done | `docs/roadmap.json` (Week 4 daily plan), weekly update |

## 1. Bulk fetch (Mon)

- **Tier.** The researcher fixed the data allowance at an audit subset of about 40 GB instead of
  the 260–650 GB tiers. The subset was all IMP and TCGA-CESC slides by tile reads, Glasgow
  stratified by staining site × class, and TissueNet S01. The first Glasgow estimate (160 slides,
  about 20 GB) was wrong: those slides total 43.8 GB, because the slide sizes are skewed (median
  125 MB). Glasgow was therefore cut to 64 slides (8 per staining site, 2 per class within each),
  or 18.1 GB. The stratified picks are nested, so the subset extends to 160 slides without
  re-downloading any slide. TissueNet S01 was raised from 20 to 24 slides so that at least 20
  remain after QC.
- **Network volume: 37.0 GB** for 259 new slides, plus an estimated 1.5 GB of partial downloads lost when
  jobs were stopped (`results/week3/throughput.json`).

| source | access | new slides | median s/slide (IQR) | median MB/slide | total GB |
|---|---|---|---|---|---|
| IMP | tile range reads | 71 | 130 (115–159) | 5.0 | 0.36 |
| TCGA-CESC (Wisconsin C5, Barretos VS) | tile range reads | 109 | 136 (96–221) | 3.9 | 0.36 |
| Glasgow | whole iSyntax file, temporary | 56 | 254 (163–415) | 129.8 | 17.39 |
| TissueNet S01 | whole ZIP member, temporary | 23 | 79 (45–267) | 534.0 | 18.93 |

- **Cache at the end of the week:** IMP 92, TCGA Wisconsin 62 (complete), TCGA Barretos 54
  (complete), Glasgow 64, TissueNet S01 24; 296 slides.
- **Interruptions.**
  1. All eight fetch workers were stopped on 22 Dec at 11:58 because system memory ran critically
     low (16.8 GB RAM). The overnight run on 25–26 Dec used five fetch workers at most.
  2. From about 23:45 on 25 Dec the IMP host (`open-datasets.inesctec.pt`) refused connections,
     while the rest of the INESC TEC site and GDC answered. No attempt was made to route around it.
     IMP therefore stops at 92 of 534 slides, which still meets the per-site target. The IMP
     headers cover 262 of 600 slides (scanner ID known for 49 of the 92 cached slides).
  3. TCGA throughput was 2–3 min per slide this week, against 24 min under GDC throttling in Week 2.
     The other 27 TCGA institutions were deferred.
- **Week 2 failures.** All six were re-fetched. One more failure mode was fixed: range reads now
  retry on a body cut short mid-transfer (`ChunkedEncodingError`) and on truncated bodies, which
  caused two failures. A regression test was added.

## 2. Slide and tile quality control (Tue)

`sitecert/data/qc.py` and `reports/week3_qc.py`. Each tile is flagged as

- **blank** if tissue covers less than 25% of it;
- **ink** if more than 2% of its pixels are marker ink (green/teal hue 70–200° with saturation
  above 0.25, or blue hue 200–235° with saturation above 0.4; haematoxylin lies at 236° or more);
- **blur** if the variance of its Laplacian is below 30. At every site, 95% of tiles blurred with
  σ = 2 px (the stress test's moderate defocus) fall below this cut-off. The 5th percentile of
  clean tiles is above 100 at Glasgow, IMP and TCGA. The calibration had only one TissueNet slide,
  and its many background tiles pulled that site's 5th percentile down to 4.

A slide is excluded with fewer than K = 64 tissue blocks or fewer than 32 kept tiles. Kept tiles
alone are pooled into slide embeddings.

| site | slides | excluded | blank | ink | blur | kept tiles |
|---|---|---|---|---|---|---|
| FRA-S01 | 24 | 2 | 14.3% | 0.0% | 4.9% | 80.9% |
| GBR | 64 | 1 | 1.4% | 0.1% | 1.1% | 97.4% |
| PRT | 92 | 0 | 0.1% | 0.2% | 0.4% | 99.3% |
| TCGA-C5 | 62 | 0 | 0.2% | 0.2% | 0.8% | 98.9% |
| TCGA-VS | 54 | 0 | 0.3% | 13.2% | 0.1% | 86.5% |

- **Exclusions** (`results/week3/qc_exclusions.csv`): one TissueNet slide with only 19 usable
  tiles; one Glasgow slide with 62 tissue blocks; and the Week 2 TissueNet pilot slide, whose
  stored field (101 µm) is narrower than 112 µm. The other 36 pilot slides were brought to the
  exact 112 µm field (24 re-cropped, 12 already exact; `scripts/recrop_pilot.py`).
- **QC is uneven across sites.** TissueNet loses about one tile in five, mostly background at the
  edges of small biopsies, and Barretos loses 13% to marker ink. Fewer tiles make an embedding
  noisier, not biased, but the rates are reported because uneven QC can itself create an apparent
  site difference.
- **Visual check** on flagged tiles from slides not used to tune the rules:
  - ink: 5 of 5 correct;
  - blank: 24 of 24 mostly background (7 keep a sliver of tissue at the edge);
  - blur: 12 of 18 clear artefacts, and 6 pale low-texture regions whose focus cannot be judged by
    eye.

  The ink rule matches all 16 hand-labelled tuning tiles, but that is agreement on its own training
  set, not a validation (`results/week3/qc_pen_check.json`).

## 3. Encoding and near-duplicate check (Wed)

Timing on an idle CPU, measured on 8 cached slides of 64 tiles each (`results/week3/encoder_timing.json`):

| encoder | s/tile | s per slide (K = 64) | dimension |
|---|---|---|---|
| Lunit Barlow Twins ResNet-50 (primary) | 0.045 | 2.9 | 2048 |
| Phikon ViT-B/16 | 0.177 | 11.3 | 768 |
| ImageNet ResNet-50 (baseline) | 0.047 | 3.0 | 2048 |

The bulk encode ran alongside the fetch workers, at about twice these times. These figures agree
with Week 2 (0.037 and 0.158 s/tile). All 296 cached slides were encoded with all three encoders
(18,942 tiles each).

**Near duplicates** (Lunit, centred cosine of slide embeddings). No pair of slides from different
cohorts exceeds the 99th percentile of within-cohort nearest-neighbour similarity (0.937). The
closest such pairs are IMP–TCGA, at 0.80 at most. The planned positive control (Glasgow slides of
the same case) could not be run, because the 64-slide sample contains no two slides from one case.
The check is therefore negative but its sensitivity is unproven. It will be repeated on TissueNet,
where biopsies and conizations may share patients, once that cohort grows.

## 4. Per-site stain and scanner statistics (Thu)

`results/week3/audit.md`; mean ± SD over slides, kept tiles only.

| site | slides | labels | H OD | E OD | brightness | base µm/px |
|---|---|---|---|---|---|---|
| FRA-S01 | 22 | normal 7, LSIL 6, HSIL 5, cancer 4 | 0.042 ± 0.012 | 0.026 ± 0.009 | 134 ± 11 | 0.226 |
| GBR | 63 | normal 16, LSIL 20, HSIL 18, cancer 9 | 0.011 ± 0.006 | 0.024 ± 0.009 | 190 ± 8 | 0.250 |
| PRT | 92 | normal 34, LSIL 41, HSIL 17 | 0.022 ± 0.005 | 0.007 ± 0.002 | 189 ± 6 | 0.263 |
| TCGA-C5 (Wisconsin) | 62 | cancer 62 | 0.023 ± 0.014 | 0.039 ± 0.011 | 132 ± 18 | 0.250 |
| TCGA-VS (Barretos) | 54 | cancer 54 | 0.056 ± 0.016 | 0.021 ± 0.005 | 122 ± 14 | 0.253 |

Every patch covers exactly 112 µm at 0.5 µm/px. The pre-crop resolution still differs by site
(TissueNet 0.453, IMP 0.526, the others 0.500–0.505 µm/px), so each site goes through a different
resampling path. This difference has not yet been ruled out as a contributor to the site signal
below.

## 5. Real-slide drift audit (Thu)

`reports/week3_audit.py`, 293 slides after QC, 500 permutations.

**Change of method.** The C2ST now permutes site labels within diagnostic class, so a difference
in class mix between sites is part of the null and cannot by itself produce a rejection. The Week 2
Glasgow-vs-IMP result could not separate the two.

**Calibration on real slides** (`results/week3/checks.md`). Over 40 random class-balanced halvings
of IMP (n = 92, 200 permutations each), the test rejected at exactly 0.050 (nominal 0.05).

Statistic: AUROC for two groups (chance 0.5), balanced accuracy for more groups (chance 1/k).
Pairwise p-values are Bonferroni-corrected over three pairs, so the smallest attainable value is
0.006.

| test | n | Lunit BT | Phikon | ImageNet RN50 | colour descriptor |
|---|---|---|---|---|---|
| GBR vs PRT, within class | 146 | 0.998 (p = 0.006) | 1.000 (0.006) | 1.000 (0.006) | 0.999 (0.006) |
| FRA-S01 vs GBR, within class | 85 | 1.000 (0.006) | 1.000 (0.006) | 1.000 (0.006) | 1.000 (0.006) |
| FRA-S01 vs PRT, within class | 110 | 1.000 (0.006) | 1.000 (0.006) | 1.000 (0.006) | 0.999 (0.006) |
| Glasgow, 4 staining protocols (chance 0.25) | 63 | 0.447 (< 0.002) | 0.732 (< 0.002) | 0.529 (< 0.002) | 0.593 (< 0.002) |
| Glasgow, 8 staining sites (chance 0.125) | 63 | 0.159 (0.112) | 0.361 (< 0.002) | 0.237 (0.004) | 0.148 (0.236) |
| IMP scanners SS45015 vs SS45110 | 38 | 0.730 (0.014) | 0.980 (< 0.002) | 0.761 (0.012) | 0.889 (< 0.002) |
| Barretos vs Wisconsin, cancer only | 116 | 0.929 (< 0.002) | 1.000 (< 0.002) | 0.986 (< 0.002) | 0.951 (< 0.002) |

- **The cohorts differ beyond class mix.** Glasgow, IMP and TissueNet S01 are almost perfectly
  separable within diagnostic class with every representation, including the 4-d colour
  descriptor. The Week 2 shift is therefore not explained by the label mix. It is not yet
  attributed to stain, scanner, resampling path or tissue preparation.
- **Within-Glasgow positive control: detected at the protocol level, not reliably at the site
  level.** The four staining protocols are separated by every representation. The colour
  descriptor shows why: haematoxylin optical density ranges from 0.005 (paediatric protocol) to
  0.017 (muscle protocol), while the two sites under one protocol are nearly identical (for example
  0.0142 vs 0.0141). The eight-site test therefore adds within-protocol site differences of about
  8 slides each, which the colour descriptor and Lunit do not detect (p = 0.24 and 0.11), whereas
  Phikon and ImageNet ResNet-50 do. Lunit separates the protocols less well (0.45 balanced
  accuracy) than Phikon (0.73). This repeats the Week 2 finding that Lunit is largely
  stain-invariant. **For H2, an audit run on Lunit features under-detects stain drift, so
  the audit should use a second encoder or the colour descriptor.**
- **IMP scanners are distinguishable but confounded with time.** SS45015 slides were scanned from
  November 2020 to April 2022 (median March 2022) and SS45110 slides from May to June 2022. The
  difference may therefore reflect a staining batch or period rather than the scanner. The Week 2
  pilot (n = 21) had not detected it.
- **Barretos vs Wisconsin, cancer slides only: a clear shift** (AUROC 0.93–1.00). Barretos
  haematoxylin optical density is 2.4 times Wisconsin's. The Week 2 null result (4 vs 3 slides)
  was underpowered. Two caveats remain: histological subtype (squamous vs adenocarcinoma) is not
  yet held fixed, and both pathology encoders saw TCGA tiles during pretraining.

## 6. Engineering changes this week

1. `sitecert/data/qc.py`: tile and slide QC. The NumPy HSV conversion is checked against skimage
   (maximum hue error 4 × 10⁻⁵ degrees) and is about 20 times faster.
2. `scripts/fetch_pilot.py`: `--shard i/n` for parallel workers and `--slides` for named retries.
3. Range reads retry on `ChunkedEncodingError` and truncated bodies.
4. `scripts/imp_scanner_headers.py` reads the Aperio header from the first IFD with three range
   requests per slide. Opening the file with tifffile instead also pulled the level-0 tile tables,
   which took minutes per slide.
5. `scripts/recrop_pilot.py`: exact 112 µm field for the pilot tiles, recorded in
   `data/tiles/fov.json`.
6. `encode_cache` records per-run timing; `scripts/encoder_timing.py` times the encoders on an idle CPU.
7. `reports/week3_audit.py` (conditional C2ST, omnibus tests, near-duplicate check, site
   statistics) and `reports/week3_checks.py` (within-site null, Glasgow colour by protocol, IMP
   scanner dates).
8. 9 new unit tests: 81 passing (76 in the public repository).

## 7. Open items for Week 4

- **Source-model data.** The roadmap trains the Week 4 source classifier on Glasgow, but only 63
  Glasgow slides passed QC (about 38 in a 60% training split). Extending Glasgow along the nested
  pick to 160 slides costs about 26 GB more. The alternative is IMP as the source once its server
  answers (tile reads, about 5 MB per slide, but no cancer class). This needs a decision on the
  data allowance.
- Resume the IMP fetch and the header reader when the server is reachable, and retry `cervix_041`.
- Hold histological subtype fixed for Barretos vs Wisconsin (GDC clinical data). Test whether the
  per-site resampling path contributes to the cross-cohort signal by re-sampling one cohort through
  another's path.
- BBSD and the prevalence-residual test on real slides once the source model exists.
