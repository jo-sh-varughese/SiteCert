# SiteCert deployment certificates (semi-synthetic benchmark)

## SiteCert certificate: GBR-B

**Status: READY**  (eps = 0.05, delta = 0.1, alpha = 0.1)

Drift verdict (unlabeled audit): `prevalence_shift`; recalibrator: `bcts`; labeled target cases: 2801

| N* component | required n |
|---|---|
| recalibration_fit | 200 |
| ece_verification | 772 |
| conformal_verification | 110 |

| metric | source-calibrated | site-recalibrated |
|---|---|---|
| accuracy | 0.894 | 0.902 |
| auroc | 0.986 | 0.987 |
| macro_f1 | 0.890 | 0.898 |
| ece | 0.013 | 0.023 |
| brier | 0.158 | 0.149 |
| nll | 0.277 | 0.261 |

- labeled budget 2801 vs required 972 (met)
- certified ECE upper bound 0.040 vs tolerance 0.100 (met)
- conformal coverage 0.897 vs 0.850 (met)

## SiteCert certificate: FRA-A

**Status: READY**  (eps = 0.05, delta = 0.1, alpha = 0.1)

Drift verdict (unlabeled audit): `mixed_shift`; recalibrator: `bcts`; labeled target cases: 2800

| N* component | required n |
|---|---|
| recalibration_fit | 100 |
| ece_verification | 801 |
| conformal_verification | 110 |

| metric | source-calibrated | site-recalibrated |
|---|---|---|
| accuracy | 0.858 | 0.883 |
| auroc | 0.977 | 0.981 |
| macro_f1 | 0.834 | 0.865 |
| ece | 0.021 | 0.014 |
| brier | 0.204 | 0.169 |
| nll | 0.370 | 0.302 |

- labeled budget 2800 vs required 901 (met)
- certified ECE upper bound 0.035 vs tolerance 0.100 (met)
- conformal coverage 0.901 vs 0.850 (met)
- labeled consistency test rejects calibration of the label-free correction (p = 0.003): annotation or unmodelled shift suspected

## SiteCert certificate: FRA-B

**Status: READY**  (eps = 0.05, delta = 0.1, alpha = 0.1)

Drift verdict (unlabeled audit): `mixed_shift`; recalibrator: `bcts`; labeled target cases: 2800

| N* component | required n |
|---|---|
| recalibration_fit | 300 |
| ece_verification | 1008 |
| conformal_verification | 110 |

| metric | source-calibrated | site-recalibrated |
|---|---|---|
| accuracy | 0.805 | 0.800 |
| auroc | 0.917 | 0.917 |
| macro_f1 | 0.773 | 0.766 |
| ece | 0.115 | 0.078 |
| brier | 0.325 | 0.325 |
| nll | 0.865 | 0.608 |

- labeled budget 2800 vs required 1308 (met)
- certified ECE upper bound 0.095 vs tolerance 0.100 (met)
- conformal coverage 0.901 vs 0.850 (met)
- labeled consistency test rejects calibration of the label-free correction (p = 0.003): annotation or unmodelled shift suspected

## SiteCert certificate: PRT-A

**Status: READY**  (eps = 0.05, delta = 0.1, alpha = 0.1)

Drift verdict (unlabeled audit): `mixed_shift`; recalibrator: `bcts`; labeled target cases: 2801

| N* component | required n |
|---|---|
| recalibration_fit | 150 |
| ece_verification | 810 |
| conformal_verification | 110 |

| metric | source-calibrated | site-recalibrated |
|---|---|---|
| accuracy | 0.866 | 0.872 |
| auroc | 0.979 | 0.979 |
| macro_f1 | 0.841 | 0.847 |
| ece | 0.024 | 0.019 |
| brier | 0.193 | 0.178 |
| nll | 0.339 | 0.313 |

- labeled budget 2801 vs required 960 (met)
- certified ECE upper bound 0.035 vs tolerance 0.100 (met)
- conformal coverage 0.899 vs 0.850 (met)
- labeled consistency test rejects calibration of the label-free correction (p = 0.007): annotation or unmodelled shift suspected

## SiteCert certificate: USA-A

**Status: READY**  (eps = 0.05, delta = 0.1, alpha = 0.1)

Drift verdict (unlabeled audit): `mixed_shift`; recalibrator: `bcts`; labeled target cases: 2800

| N* component | required n |
|---|---|
| recalibration_fit | 75 |
| ece_verification | 962 |
| conformal_verification | 110 |

| metric | source-calibrated | site-recalibrated |
|---|---|---|
| accuracy | 0.676 | 0.808 |
| auroc | 0.896 | 0.919 |
| macro_f1 | 0.643 | 0.749 |
| ece | 0.170 | 0.049 |
| brier | 0.492 | 0.296 |
| nll | 1.130 | 0.560 |

- labeled budget 2800 vs required 1037 (met)
- certified ECE upper bound 0.070 vs tolerance 0.100 (met)
- conformal coverage 0.902 vs 0.850 (met)
- labeled consistency test rejects calibration of the label-free correction (p = 0.003): annotation or unmodelled shift suspected
