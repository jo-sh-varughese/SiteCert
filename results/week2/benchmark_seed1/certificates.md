# SiteCert deployment certificates (semi-synthetic benchmark)

## SiteCert certificate: GBR-B

**Status: READY**  (eps = 0.05, delta = 0.1, alpha = 0.1)

Drift verdict (unlabeled audit): `prevalence_shift`; recalibrator: `bcts`; labeled target cases: 2801

| N* component | required n |
|---|---|
| recalibration_fit | 150 |
| ece_verification | 779 |
| conformal_verification | 110 |

| metric | source-calibrated | site-recalibrated |
|---|---|---|
| accuracy | 0.890 | 0.899 |
| auroc | 0.986 | 0.986 |
| macro_f1 | 0.886 | 0.895 |
| ece | 0.015 | 0.013 |
| brier | 0.158 | 0.153 |
| nll | 0.272 | 0.264 |

- labeled budget 2801 vs required 929 (met)
- certified ECE upper bound 0.035 vs tolerance 0.100 (met)
- conformal coverage 0.899 vs 0.850 (met)

## SiteCert certificate: FRA-A

**Status: READY**  (eps = 0.05, delta = 0.1, alpha = 0.1)

Drift verdict (unlabeled audit): `acquisition_shift`; recalibrator: `temperature`; labeled target cases: 2800

| N* component | required n |
|---|---|
| recalibration_fit | 150 |
| ece_verification | 824 |
| conformal_verification | 110 |

| metric | source-calibrated | site-recalibrated |
|---|---|---|
| accuracy | 0.876 | 0.876 |
| auroc | 0.980 | 0.980 |
| macro_f1 | 0.857 | 0.857 |
| ece | 0.020 | 0.023 |
| brier | 0.184 | 0.185 |
| nll | 0.330 | 0.331 |

- labeled budget 2800 vs required 974 (met)
- certified ECE upper bound 0.045 vs tolerance 0.100 (met)
- conformal coverage 0.899 vs 0.850 (met)

## SiteCert certificate: FRA-B

**Status: READY**  (eps = 0.05, delta = 0.1, alpha = 0.1)

Drift verdict (unlabeled audit): `prevalence_shift`; recalibrator: `bcts`; labeled target cases: 2800

| N* component | required n |
|---|---|
| recalibration_fit | 150 |
| ece_verification | 994 |
| conformal_verification | 110 |

| metric | source-calibrated | site-recalibrated |
|---|---|---|
| accuracy | 0.811 | 0.809 |
| auroc | 0.917 | 0.917 |
| macro_f1 | 0.777 | 0.767 |
| ece | 0.104 | 0.068 |
| brier | 0.317 | 0.315 |
| nll | 0.830 | 0.602 |

- labeled budget 2800 vs required 1144 (met)
- certified ECE upper bound 0.085 vs tolerance 0.100 (met)
- conformal coverage 0.901 vs 0.850 (met)
- labeled consistency test rejects calibration of the label-free correction (p = 0.003): annotation or unmodelled shift suspected

## SiteCert certificate: PRT-A

**Status: READY**  (eps = 0.05, delta = 0.1, alpha = 0.1)

Drift verdict (unlabeled audit): `mixed_shift`; recalibrator: `bcts`; labeled target cases: 2801

| N* component | required n |
|---|---|
| recalibration_fit | 200 |
| ece_verification | 818 |
| conformal_verification | 110 |

| metric | source-calibrated | site-recalibrated |
|---|---|---|
| accuracy | 0.861 | 0.877 |
| auroc | 0.979 | 0.979 |
| macro_f1 | 0.837 | 0.853 |
| ece | 0.032 | 0.011 |
| brier | 0.200 | 0.183 |
| nll | 0.349 | 0.319 |

- labeled budget 2801 vs required 1018 (met)
- certified ECE upper bound 0.030 vs tolerance 0.100 (met)
- conformal coverage 0.899 vs 0.850 (met)
- labeled consistency test rejects calibration of the label-free correction (p = 0.003): annotation or unmodelled shift suspected

## SiteCert certificate: USA-A

**Status: READY**  (eps = 0.05, delta = 0.1, alpha = 0.1)

Drift verdict (unlabeled audit): `mixed_shift`; recalibrator: `bcts`; labeled target cases: 2800

| N* component | required n |
|---|---|
| recalibration_fit | 200 |
| ece_verification | 953 |
| conformal_verification | 110 |

| metric | source-calibrated | site-recalibrated |
|---|---|---|
| accuracy | 0.675 | 0.804 |
| auroc | 0.903 | 0.923 |
| macro_f1 | 0.650 | 0.743 |
| ece | 0.169 | 0.030 |
| brier | 0.489 | 0.290 |
| nll | 1.089 | 0.541 |

- labeled budget 2800 vs required 1153 (met)
- certified ECE upper bound 0.055 vs tolerance 0.100 (met)
- conformal coverage 0.900 vs 0.850 (met)
- labeled consistency test rejects calibration of the label-free correction (p = 0.003): annotation or unmodelled shift suspected
