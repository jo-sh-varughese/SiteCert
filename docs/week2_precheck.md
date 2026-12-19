# Week 2 Risk Pre-Check (run 5 December 2026)

The three Week 2 risks (storage, site identifiers, Indian data) were tested against the live data
sources before Week 2 began. Raw outputs are in `data/meta/`; the streaming reader is
`sitecert/data/remote.py`.

## 1. Storage: can slides be processed without storing ~2 TB?

| Source | Delivery | Range requests | Random access inside a slide | Verdict |
|---|---|---|---|---|
| TCGA (GDC API) | individual `.svs` files | yes (HTTP 206) | **yes**: tifffile read a 1392 × 3930 pyramid level of a TCGA-CESC slide remotely in 21 s, with nothing written to disk | zero-disk streaming of thumbnails and tiles works |
| TissueNet (data.gouv.fr, S3-compatible object storage) | pyramidal TIFFs inside large ZIPs (diagnosed biopsies 187 GB; conizations 28 GB) | yes (`Accept-Ranges: bytes`); the ZIP central directory was read remotely in 3.2 s | **no**: TIFF members are DEFLATE-compressed (ZIP type 8), so a slide cannot be read without decompressing it from its start | stream one member at a time to a bounded temporary file, extract features, delete. Disk stays at one slide, but every byte must be downloaded (labeled subset: 1.17 TB) |
| Glasgow (BioImage Archive) | individual `.isyntax` files (2,540 slides, 692 GB, mean 272 MB) | HTTPS/FTP/Globus | iSyntax readers expect a local file | one slide at a time to a temporary file, then delete |

**Consequence.** Storage is solved (peak disk is a few GB). The binding constraint is now
**download volume and time**: about 1.17 TB (TissueNet labeled) + 0.69 TB (Glasgow) + 0.24 TB
(TCGA-CESC). At a sustained 50 Mbit/s that is roughly 4 days of continuous download. TCGA and
tile-level reads are cheaper because only the requested tiles are fetched. Features are stored
at about 2 KB per tile (1,024-d float16), so 4,400 slides × 200 tiles is under 2 GB.

**CPU budget.** A ViT-L encoder (UNI class) costs about 1 s per tile on a laptop CPU, or roughly
10 days for 880k tiles. A compact encoder (CTransPath class, or ResNet-50) is several times
faster. Week 2 measures the real throughput and then fixes K (tiles per slide) and the encoder.

## 2. Site identifiers

- **TissueNet open subset.** The metadata columns are `filename, width, height, resolution,
  magnification, tif_cksum, tif_size`. There is **no explicit centre or scanner field**, but the
  filename prefix identifies the contributing site, and each site has a unique resolution and
  magnification signature:

  | Site prefix | Labeled slides | Class counts (benign / low / high / invasive) | Resolution, magnification |
  |---|---|---|---|
  | S01 | 243 | 76 / 70 / 53 / 44 | 0.2263 µm/px, 40× |
  | S11 | 501 | 154 / 138 / 139 / 70 | 0.2425 µm/px, 20× |
  | S15 | 15 | 1 / 0 / 2 / 12 | 0.2532 µm/px, 40× |

  The open subset therefore contains **759 labeled slides** (1,272 including unlabeled ones) from
  **two usable French sites plus one very small site**. Within TissueNet, site and scanner are
  confounded.

- **TCGA.** The barcode's tissue-source-site (TSS) code identifies the contributing institution,
  but the codes are **specific to each cancer project**: CESC, UCEC and HNSC share zero codes.
  Mapping codes to institutions through the GDC code table (`data/meta/tcga_tss_codes.json`)
  recovers shared hospitals.
  - TCGA-CESC: 279 diagnostic slides, 269 patients, 29 TSS codes. Slides are concentrated: the
    Medical College of Wisconsin has 62 and Barretos Cancer Hospital (Brazil) has 54.
  - CESC and UCEC share 13 institutions, but none has at least 20 slides in both. Cervical
    versus endometrial transfer cannot be tested per hospital in TCGA.
  - **Pan-cancer:** 14 institutions contributed at least 40 diagnostic slides to two or more TCGA
    cancers (Pittsburgh: 7 cancers; MSKCC: kidney / breast / endometrial; Barretos: stomach /
    cervical). Any single cancer pair shares at most 3 such institutions.

- **Glasgow.** Filenames (`IC-CX-#####-##`) carry no hospital code, and every slide comes from
  one scanner (Philips UFS). The annotation-category spreadsheet could not be fetched over HTTPS
  (403, then a redirect) and will be retrieved via Globus/FTP. If it lacks a hospital column,
  Glasgow is treated as one large single-scanner reference centre.

## 3. Indian cervical data

No public Indian cervical histology cohort exists. Paper 1 is therefore framed around the four
real international cohorts, plus a **controlled low-resource acquisition stress test**: stain
perturbation in HED space within published augmentation ranges [tellez2019quantifying], defocus
blur standing in for lower-NA optics, JPEG recompression, and referral-population prevalence
scenarios. The test is reported as a simulation, not as a characterisation of Indian
laboratories. The real Indian cohort (the Assam oral repository [rahman2020oraldb]) remains
central to Paper 2.

## 4. Design changes adopted

1. **Paper 1 site structure:**
   - Glasgow is the source (2,540 slides, one scanner).
   - TissueNet S01 and S11 are two French target sites (different scanners and magnifications).
   - IMP is a Portuguese target (no cancer class).
   - TCGA-CESC adds US/Brazilian tissue-source sites for the cancer class, notably Barretos
     (54 slides) and Wisconsin (62).
2. **H5 (Paper 2) redesigned as an institution-effect study.** Instead of pairwise rank
   correlations between two cancers, H5 estimates the share of variance in drift magnitude and
   N\*\_fit that the institution explains, across all TCGA cancers and the 14 multi-cancer
   institutions (intraclass correlation with a cluster bootstrap). The Glasgow cervical and
   endometrial pair and the simulation provide additional evidence. N\* per (institution, cancer)
   requires one labeled task per cancer (histotype or grade from TCGA clinical data); this is
   specified in Week 11.
3. **Streaming.** TCGA uses zero-disk tile reads. TissueNet and Glasgow use one-slide-at-a-time
   temporary files. Download volume is the scheduled risk, run as a background job across
   Weeks 2–4.

## 5. Download tiers (lean manifest, `python -m sitecert manifest`)

> **Superseded on 19 Dec 2026.** IMP turned out to be range-readable and Glasgow labels became
> available, so the tiers were rebuilt at 260 / 430 / 650 GB; see `docs/datasets.md` and
> `docs/week2_report.md`. The table below is the 5 Dec version.

Download volume, not storage, is the constraint. TCGA-CESC is read tile by tile (~15 MB per
slide, conservative), TissueNet and Glasgow slides are downloaded whole, one at a time. The
manifest builder (`sitecert/data/manifest.py`) treats the budget as a hard cap, keeps
TissueNet S01 complete, stratifies S11 by class and samples Glasgow at random (natural
prevalence). The tiny S15 site is excluded.

| Tier | Command | Sites | Slides | Download |
|---|---|---|---|---|
| Minimal | `--budget-gb 250 --no-s11` | UK (Glasgow 300+), France S01 (243), TCGA-CESC (279) | 833 | 249 GB |
| Reduced | `--budget-gb 420 --min-s11 80` | + France S11 (80, stratified) | 965 | 417 GB |
| Lean (default) | `--budget-gb 650` | Glasgow 905, S01 243, S11 121, TCGA-CESC 279 | 1,548 | 645 GB |

Every tier keeps at least about 60 labeled verification cases per target site (the coverage
certificate at alpha = 0.10, eps = 0.05, delta = 0.10 needs 60) and enough cases to fit the
recalibration. The minimal tier loses the second French scanner site. The floor is set by
TissueNet S11 (2.0 GB per slide, full download required).

## 6. Scope decision (5 December 2026)

A rare-cancer alternative (TCGA sarcoma flagship plus thymic, testicular, mesothelioma and
pheochromocytoma tasks; about 15 GB via tile reads) was evaluated and **rejected** in favour
of the cervical + cross-cancer plan, for four reasons:
1. it relies on a single consortium (TCGA), a common reason for MICCAI rejection of
   domain-shift papers;
2. outside MSKCC (347) and Iowa (55), sarcoma sites hold 1–15 slides each, too few for
   reliable per-site ECE or coverage curves;
3. TCGA rare tumours were centrally reviewed, so real annotation shift is largely absent;
4. a fourth rewrite before Day 1 would cost Week 1 momentum.

Its key idea, certifying a rare-cancer model at a hospital by borrowing strength from that
hospital's common-cancer slides, is retained as future work for Paper 2's discussion.

## 7. Laptop storage (measured 5 December 2026)

| Drive | Device | Free | Role |
|---|---|---|---|
| C: | internal WD SN740 NVMe SSD, 309 GB | **6.8 GB (98% full)** | nothing from SiteCert may be written here |
| F: | external Seagate Backup Plus Slim USB HDD, 2 TB, exFAT | **1.7 TB** | project, caches, temporary slide, features |

- `sitecert.workspace.activate()` redirects Python temp files and the PyTorch, Hugging Face,
  pip and XDG caches to `F:\NIT CALICUT INTERNSHIP\.cache` for every SiteCert process.
- `disk_guard()` refuses any download that would leave under 20 GB free.
- **End-to-end demo** (`sitecert/data/stream.py`) on two real TCGA-CESC slides:

  | Slide | Size on server | Downloaded | Patches | Time |
  |---|---|---|---|---|
  | TCGA-C5-A1ME | 559 MB | 6.4 MB (148 merged range requests) | 128 at 0.50 µm/px | 224 s |
  | TCGA-C5-A1M7 | 2,007 MB | 7.4 MB (232 merged range requests) | 128 at 0.50 µm/px | 514 s |

  C: free space was unchanged (7.28 GB). The ResNet-18 weights (45 MB) went to `F:\...\.cache`.
  The features for both slides take 640 KB.
- **Peak disk use** is one temporary TissueNet slide (at most about 2 GB) plus the features (under
  2 GB for the whole project).
- **GDC behaviour.** The server drops reused connections and serves about one request per
  second, so the client sends `Connection: close`, retries at the transport level, uses 8
  workers, and merges nearby tile ranges. At about 4–9 minutes per slide, TCGA-CESC (279 slides)
  takes roughly 20–40 hours as a background job. K = 64 patches would halve that.
- **Practical rules:** keep F: connected during extraction (exFAT has no journal); back up `sitecert/`, `docs/`, `diary/` and `data/features/` (all small) to cloud storage or GitHub.
