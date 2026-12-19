# First real-slide drift audit (generated; encoder lunit_bt_rn50, 37 slides)

| site | slides | labels |
|---|---|---|
| FRA-S01 | 1 | normal 1 |
| GBR | 8 | HSIL 4, LSIL 4 |
| PRT | 21 | HSIL 5, LSIL 11, normal 5 |
| TCGA-C5 | 4 | cancer 4 |
| TCGA-VS | 3 | cancer 3 |

## Site pairs among graded cohorts (slide-level mean embeddings)

| pair | n | C2ST AUROC | C2ST p (Bonf.) | MMD p (Bonf.) | shift |
|---|---|---|---|---|---|
| GBR vs PRT | 8 / 21 | 0.93 | 0.003 | 0.001 | yes |

## Cancer slides only (prevalence held fixed; descriptive at n < 6)

| pair | n | C2ST AUROC | C2ST p (Bonf.) | MMD p (Bonf.) | shift |
|---|---|---|---|---|---|
| TCGA-C5 vs TCGA-VS | 4 / 3 | 0.33 | 0.749 | 0.092 | no |

## Colour descriptor (mean ± SD over slides; Ruifrok-Johnston optical density)

| site | H OD | E OD | residual OD | brightness |
|---|---|---|---|---|
| FRA-S01 | 0.038 ± 0.000 | 0.019 ± 0.000 | 0.024 ± 0.000 | 155 ± 0 |
| GBR | 0.006 ± 0.003 | 0.028 ± 0.005 | 0.016 ± 0.002 | 193 ± 7 |
| PRT | 0.024 ± 0.005 | 0.007 ± 0.001 | 0.015 ± 0.002 | 185 ± 7 |
| TCGA-C5 | 0.024 ± 0.010 | 0.035 ± 0.015 | 0.066 ± 0.027 | 131 ± 19 |
| TCGA-VS | 0.065 ± 0.023 | 0.017 ± 0.002 | 0.042 ± 0.006 | 120 ± 12 |

## Stress-test sensitivity at PRT

Paired displacement ratio = mean shift of a slide's embedding under the perturbation / mean distance between clean slides (primary). Unpaired tests: clean half vs perturbed half (secondary, small n).

| condition | displacement ratio | n (clean / perturbed) | C2ST AUROC | C2ST p | MMD p |
|---|---|---|---|---|---|
| stain=none,blur=none,jpeg=none | 0.000 | 10 / 11 | 0.83 | 0.030 | 0.045 |
| stain=light,blur=none,jpeg=none | 0.031 | 10 / 11 | 0.82 | 0.030 | 0.045 |
| stain=medium,blur=none,jpeg=none | 0.059 | 10 / 11 | 0.81 | 0.040 | 0.045 |
| stain=strong,blur=none,jpeg=none | 0.135 | 10 / 11 | 0.80 | 0.046 | 0.039 |
| stain=none,blur=mild,jpeg=none | 0.232 | 10 / 11 | 0.98 | 0.001 | 0.007 |
| stain=none,blur=moderate,jpeg=none | 0.520 | 10 / 11 | 1.00 | 0.001 | 0.001 |
| stain=none,blur=severe,jpeg=none | 1.265 | 10 / 11 | 1.00 | 0.001 | 0.001 |
| stain=none,blur=none,jpeg=q80 | 0.993 | 10 / 11 | 1.00 | 0.001 | 0.001 |
| stain=none,blur=none,jpeg=q50 | 1.445 | 10 / 11 | 1.00 | 0.002 | 0.001 |
| stain=none,blur=none,jpeg=q20 | 2.114 | 10 / 11 | 0.99 | 0.001 | 0.001 |
| stain=strong,blur=moderate,jpeg=q50 | 1.857 | 10 / 11 | 0.98 | 0.001 | 0.001 |
