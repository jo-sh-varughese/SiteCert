# Measured throughput, 19 Dec 2026 (generated)

| source | slides fetched | median s/slide [min, max] | MB fetched/slide (tile reads) | MB/s (full downloads) | effective um/px |
|---|---|---|---|---|---|
| glasgow | 8 | 45 [23, 133] | nan | 1.68 | 0.500 |
| imp | 21 | 188 [93, 750] | 5.0 | nan | 0.525, 0.526, 0.527 |
| tcga_cesc | 7 | 1451 [139, 1983] | 3.6 | nan | 0.500, 0.505, 0.505 |
| tissuenet | 1 | 1936 [1936, 1936] | 2.4 | 0.26 | 0.453 |

| encoder | s/tile (CPU) | dim |
|---|---|---|
| resnet50 | 0.037 | 2048 |
| lunit_bt_rn50 | 0.037 | 2048 |
| phikon | 0.158 | 768 |

## Projected fetch time per tier (one job per source in parallel, K = 64)

| tier | slides | glasgow | imp | tcga_cesc | tissuenet | wall time | encoding (Lunit) |
|---|---|---|---|---|---|---|---|
| minimal 260 GB | 1382 | 15 h | 28 h | 112 h | 170 h | 7.1 days | 0.9 h |
| reduced 430 GB | 1477 | 17 h | 28 h | 112 h | 344 h | 14.3 days | 1.0 h |
| lean 650 GB | 2015 | 40 h | 28 h | 112 h | 431 h | 17.9 days | 1.3 h |
