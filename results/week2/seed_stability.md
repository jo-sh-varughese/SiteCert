# Benchmark seed stability (3 seeds, generated)

Seeds: 0, 1, 2. Mean [min, max] over seeds. Drift verdicts identical across seeds at 3 of 5 sites.

| site | drift verdict | stable | coverage, source-calibrated (nominal 0.90) | ECE before | ECE after | N*_fit | N_required |
|---|---|---|---|---|---|---|---|
| GBR-B | prevalence_shift | yes | 0.882 [0.878, 0.885] | 0.013 [0.010, 0.015] | 0.015 [0.010, 0.023] | 167 [150, 200] | 946 [929, 972] |
| FRA-A | acquisition_shift / acquisition_shift / mixed_shift | no | 0.849 [0.842, 0.861] | 0.019 [0.015, 0.021] | 0.017 [0.013, 0.023] | 133 [100, 150] | 953 [901, 984] |
| FRA-B | mixed_shift / prevalence_shift / mixed_shift | no | 0.798 [0.789, 0.805] | 0.111 [0.104, 0.115] | 0.067 [0.054, 0.078] | 200 [150, 300] | 1201 [1144, 1308] |
| PRT-A | mixed_shift | yes | 0.845 [0.831, 0.853] | 0.028 [0.024, 0.032] | 0.016 [0.011, 0.019] | 217 [150, 300] | 1037 [960, 1133] |
| USA-A | mixed_shift | yes | 0.662 [0.661, 0.663] | 0.165 [0.157, 0.170] | 0.041 [0.030, 0.049] | 125 [75, 200] | 1084 [1037, 1153] |
