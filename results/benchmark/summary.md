# Semi-synthetic benchmark summary (generated)

Source site SRC-GBR: accuracy 0.907, AUROC 0.987, ECE 0.011 after source temperature scaling (T = 2.19). Runtime 112.5 s on CPU.

| site | audit verdict | C2ST AUC | acc. | ECE source-cal. | ECE label-free | ECE site-recal. | cov. source split | cov. site split | CRC risk | N*fit | N*total | status |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| GBR-B | prevalence_shift | 0.623 | 0.889 | 0.010 | 0.006 | 0.010 | 0.878 ± 0.007 | 0.902 ± 0.012 | 0.099 | 150 | 937 | READY |
| FRA-A | acquisition_shift | 0.736 | 0.860 | 0.015 | 0.020 | 0.013 | 0.842 ± 0.007 | 0.900 ± 0.010 | 0.099 | 150 | 984 | READY |
| FRA-B | mixed_shift | 0.564 | 0.797 | 0.113 | 0.116 | 0.054 | 0.789 ± 0.007 | 0.901 ± 0.012 | 0.099 | 150 | 1152 | READY |
| PRT-A | mixed_shift | 0.836 | 0.847 | 0.028 | 0.031 | 0.018 | 0.831 ± 0.006 | 0.900 ± 0.011 | 0.100 | 300 | 1133 | READY |
| USA-A | mixed_shift | 0.887 | 0.684 | 0.157 | 0.104 | 0.042 | 0.663 ± 0.008 | 0.899 ± 0.014 | 0.101 | 100 | 1062 | READY |

Configuration: alpha = 0.1, delta = 0.1, eps_recal = 0.02, eps_ece = 0.08, certified-ECE bins = 5, labeled fitting budget = 300, conformal splits = 50, learning-curve replicates = 100. Coverage is mean ± SD over repeated calibrate/evaluate halves.


## Cross-cancer transfer study (H5, generated)

| organ-specific shift | drift-rank agreement (Spearman, C2ST) | N*-rank agreement | C2ST gain: own-cancer CORAL | C2ST gain: transferred CORAL | ECE change: own-cancer CORAL |
|---|---|---|---|---|---|
| 0.0 | 0.93 | 0.67 | 0.399 | 0.034 | +0.049 |
| 0.15 | 0.93 | -0.13 | 0.406 | 0.020 | +0.049 |
| 0.6 | 0.50 | 0.33 | 0.488 | -0.050 | +0.045 |

Cancers: cervical, oral, endometrial; 5 target hospitals sharing hospital-level acquisition maps. Positive ECE change means worse calibration.
