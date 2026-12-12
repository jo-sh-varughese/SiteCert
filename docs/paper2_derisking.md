# Paper 2 De-Risking (6 December 2026)

Two risks were flagged for the journal paper. Both were addressed with checks against real
records and runnable code.

## 1. A labeled task per TCGA cancer: resolved by audit

GDC clinical records (`data/meta/tcga_label_audit.json`) provide a case-level histotype or grade
label for most TCGA cancers. Each label maps to that case's diagnostic slide.

| Cancer | Task for N\* | Counts |
|---|---|---|
| Breast (BRCA) | ductal vs lobular | 752 / 186 |
| Kidney clear cell (KIRC) | grade G2 / G3 / G4 | 195 / 171 / 54 |
| Prostate (PRAD) | Gleason primary + secondary | 471 cases |
| Head and neck (HNSC) | grade G1 / G2 / G3 | 51 / 247 / 100 |
| Endometrial (UCEC) | endometrioid vs serous (and grade G1–G3) | 386 / 115 |
| Stomach (STAD) | grade G2 vs G3 | 138 / 225 |
| Thyroid (THCA) | classical vs follicular variant | 341 / 102 |
| Cervical (CESC) | grade G2 vs G3 | 117 / 101 |
| Liver (LIHC) | grade G1 / G2 / G3 | 42 / 122 / 85 |
| Colon (COAD) | adenocarcinoma vs mucinous | 330 / 56 |

Grade gives one task family across eight cancers (low vs high grade), which keeps N\*
comparable across organs for H5. Features come from the zero-disk tile reader (about 7 MB per
slide). Throughput is the cost: GDC serves about one request per second, so capping each
(institution, cancer) cell at 40 slides keeps the H5 set near 1,500–1,700 slides, about 3–7 days
of background extraction across Weeks 11–15.

## 2. A tighter calibration certificate: implemented and validated

The worst-case certificate (Proposition 1) assumes unit variance for the calibration residual.
Two variance-adaptive certificates were implemented in `sitecert/certify/bounds.py`:
`ece_upper_bernstein` (Proposition 2, empirical Bernstein [maurer2009empirical]) and
`ece_upper_betting` (betting confidence bounds [waudbysmith2024betting]).

**Monte Carlo** (`reports/certificate_study.py`, 200 repetitions, true binned ECE
0.051, residual variance 0.186):

| n | Hoeffding slack | Empirical Bernstein slack | Betting slack | Coverage (all) |
|---|---|---|---|---|
| 200 | 0.269 | 0.296 | 0.126 | 1.000 |
| 500 | 0.168 | 0.143 | 0.079 | 1.000 |
| 1000 | 0.116 | 0.087 | 0.054 | 1.000 |
| 2000 | 0.082 | 0.054 | 0.038 | 1.000 |

The betting certificate at n = 500 is as tight as the worst-case certificate at n = 2,000,
about a fourfold reduction in labels. On the semi-synthetic benchmark, certified ECE bounds were
0.030–0.075, and the planning requirement fell from 2,020 to 787–1,002
verification cases per site.

**What remains as Paper 2 theory.** All certificates covered the true ECE in every repetition,
so they are still conservative: the union over 2^B sign vectors is loose. Candidate
improvements are a direct betting bound on the maximum, anytime-valid certificates for
sequential labeling, and hierarchical pooling across sites. These would improve a certificate
that already works; nothing depends on them.
