# SiteCert deployment certificates (semi-synthetic benchmark)

## SiteCert certificate: GBR-B

**Status: READY**  (eps = 0.05, delta = 0.1, alpha = 0.1)

Drift verdict (unlabeled audit): `prevalence_shift`; recalibrator: `bcts`; labeled target cases: 2801

| N* component | required n |
|---|---|
| recalibration_fit | 150 |
| ece_verification | 787 |
| conformal_verification | 110 |

| metric | source-calibrated | site-recalibrated |
|---|---|---|
| accuracy | 0.889 | 0.893 |
| auroc | 0.985 | 0.985 |
| macro_f1 | 0.886 | 0.890 |
| ece | 0.010 | 0.010 |
| brier | 0.162 | 0.158 |
| nll | 0.288 | 0.278 |

- labeled budget 2801 vs required 937 (met)
- certified ECE upper bound 0.030 vs tolerance 0.100 (met)
- conformal coverage 0.902 vs 0.850 (met)

## SiteCert certificate: FRA-A

**Status: READY**  (eps = 0.05, delta = 0.1, alpha = 0.1)

Drift verdict (unlabeled audit): `acquisition_shift`; recalibrator: `temperature`; labeled target cases: 2800

| N* component | required n |
|---|---|
| recalibration_fit | 150 |
| ece_verification | 834 |
| conformal_verification | 110 |

| metric | source-calibrated | site-recalibrated |
|---|---|---|
| accuracy | 0.860 | 0.860 |
| auroc | 0.978 | 0.978 |
| macro_f1 | 0.833 | 0.833 |
| ece | 0.015 | 0.013 |
| brier | 0.199 | 0.199 |
| nll | 0.356 | 0.355 |

- labeled budget 2800 vs required 984 (met)
- certified ECE upper bound 0.035 vs tolerance 0.100 (met)
- conformal coverage 0.900 vs 0.850 (met)
- labeled consistency test rejects calibration of the label-free correction (p = 0.056): annotation or unmodelled shift suspected

## SiteCert certificate: FRA-B

**Status: READY**  (eps = 0.05, delta = 0.1, alpha = 0.1)

Drift verdict (unlabeled audit): `mixed_shift`; recalibrator: `bcts`; labeled target cases: 2800

| N* component | required n |
|---|---|
| recalibration_fit | 150 |
| ece_verification | 1002 |
| conformal_verification | 110 |

| metric | source-calibrated | site-recalibrated |
|---|---|---|
| accuracy | 0.797 | 0.794 |
| auroc | 0.911 | 0.912 |
| macro_f1 | 0.760 | 0.757 |
| ece | 0.113 | 0.054 |
| brier | 0.333 | 0.325 |
| nll | 0.871 | 0.626 |

- labeled budget 2800 vs required 1152 (met)
- certified ECE upper bound 0.075 vs tolerance 0.100 (met)
- conformal coverage 0.901 vs 0.850 (met)
- labeled consistency test rejects calibration of the label-free correction (p = 0.003): annotation or unmodelled shift suspected

## SiteCert certificate: PRT-A

**Status: READY**  (eps = 0.05, delta = 0.1, alpha = 0.1)

Drift verdict (unlabeled audit): `mixed_shift`; recalibrator: `bcts`; labeled target cases: 2801

| N* component | required n |
|---|---|
| recalibration_fit | 300 |
| ece_verification | 833 |
| conformal_verification | 110 |

| metric | source-calibrated | site-recalibrated |
|---|---|---|
| accuracy | 0.847 | 0.867 |
| auroc | 0.975 | 0.975 |
| macro_f1 | 0.820 | 0.840 |
| ece | 0.028 | 0.018 |
| brier | 0.218 | 0.193 |
| nll | 0.377 | 0.336 |

- labeled budget 2801 vs required 1133 (met)
- certified ECE upper bound 0.040 vs tolerance 0.100 (met)
- conformal coverage 0.900 vs 0.850 (met)
- labeled consistency test rejects calibration of the label-free correction (p = 0.003): annotation or unmodelled shift suspected

## SiteCert certificate: USA-A

**Status: READY**  (eps = 0.05, delta = 0.1, alpha = 0.1)

Drift verdict (unlabeled audit): `mixed_shift`; recalibrator: `bcts`; labeled target cases: 2800

| N* component | required n |
|---|---|
| recalibration_fit | 100 |
| ece_verification | 962 |
| conformal_verification | 110 |

| metric | source-calibrated | site-recalibrated |
|---|---|---|
| accuracy | 0.684 | 0.805 |
| auroc | 0.899 | 0.920 |
| macro_f1 | 0.656 | 0.748 |
| ece | 0.157 | 0.042 |
| brier | 0.479 | 0.295 |
| nll | 1.070 | 0.553 |

- labeled budget 2800 vs required 1062 (met)
- certified ECE upper bound 0.060 vs tolerance 0.100 (met)
- conformal coverage 0.899 vs 0.850 (met)
- labeled consistency test rejects calibration of the label-free correction (p = 0.003): annotation or unmodelled shift suspected
