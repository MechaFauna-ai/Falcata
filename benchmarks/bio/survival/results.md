# Feature 5: Survival Parity & Performance Benchmark

## Environment

- **CPU:** Intel(R) Core(TM) Ultra 9 285K (24 threads)
- **GPU:** NVIDIA GeForce RTX 5090
- **Versions:** Falcata `1.5.0`, `ranger 0.18.0`, `scikit-survival 0.28.0`, `xgboost 3.5.0`

## Part 1: Clinical Survival Datasets (5-fold CV x 10 seeds = 50 fits, 200 trees)

| Dataset | Method | Harrell C (mean +/- std) | Uno IPCW C | IBS | Median Fit (s) |
| --- | --- | ---: | ---: | ---: | ---: |
| GBSG2 (686x9) | `falcata_rsf_logrank_cpu` | 0.6932 +/- 0.0295 | 0.6858 | 0.1695 | 0.0152 |
| GBSG2 (686x9) | `falcata_rsf_logrank_cuda` | 0.6932 +/- 0.0295 | 0.6858 | 0.1695 | 0.0371 |
| GBSG2 (686x9) | `falcata_rsf_cindex_cuda` | 0.6870 +/- 0.0306 | 0.6807 | 0.1711 | 0.0314 |
| GBSG2 (686x9) | `falcata_rsf_maxstat_cuda` | 0.6933 +/- 0.0290 | 0.6860 | 0.1698 | 0.0278 |
| GBSG2 (686x9) | `sksurv_rsf_cpu` | 0.6928 +/- 0.0298 | 0.6849 | 0.1696 | 0.3241 |
| GBSG2 (686x9) | `ranger_logrank_cpu` | 0.6864 +/- 0.0307 | — | — | 0.0820 |
| veterans_lung_cancer (137x8) | `falcata_rsf_logrank_cpu` | 0.7070 +/- 0.0607 | 0.7009 | 0.1257 | 0.0021 |
| veterans_lung_cancer (137x8) | `falcata_rsf_logrank_cuda` | 0.7070 +/- 0.0607 | 0.7009 | 0.1257 | 0.0137 |
| veterans_lung_cancer (137x8) | `falcata_rsf_cindex_cuda` | 0.7014 +/- 0.0606 | 0.6943 | 0.1278 | 0.0123 |
| veterans_lung_cancer (137x8) | `falcata_rsf_maxstat_cuda` | 0.7035 +/- 0.0598 | 0.6972 | 0.1259 | 0.0118 |
| veterans_lung_cancer (137x8) | `sksurv_rsf_cpu` | 0.7029 +/- 0.0603 | 0.6966 | 0.1310 | 0.2591 |
| veterans_lung_cancer (137x8) | `ranger_logrank_cpu` | 0.7039 +/- 0.0604 | — | — | 0.0140 |
| whas500 (500x14) | `falcata_rsf_logrank_cpu` | 0.7706 +/- 0.0322 | 0.7722 | 0.1647 | 0.0076 |
| whas500 (500x14) | `falcata_rsf_logrank_cuda` | 0.7706 +/- 0.0322 | 0.7722 | 0.1647 | 0.0272 |
| whas500 (500x14) | `falcata_rsf_cindex_cuda` | 0.7643 +/- 0.0344 | 0.7664 | 0.1662 | 0.0201 |
| whas500 (500x14) | `falcata_rsf_maxstat_cuda` | 0.7675 +/- 0.0337 | 0.7697 | 0.1646 | 0.0199 |
| whas500 (500x14) | `sksurv_rsf_cpu` | 0.7701 +/- 0.0315 | 0.7726 | 0.1695 | 0.2775 |
| whas500 (500x14) | `ranger_logrank_cpu` | 0.7696 +/- 0.0319 | — | — | 0.0540 |
| flchain (7874x38) | `falcata_rsf_logrank_cpu` | 0.9299 +/- 0.0025 | 0.9295 | 0.0514 | 0.0619 |
| flchain (7874x38) | `falcata_rsf_logrank_cuda` | 0.9299 +/- 0.0025 | 0.9295 | 0.0514 | 0.2748 |
| flchain (7874x38) | `falcata_rsf_cindex_cuda` | 0.9175 +/- 0.0040 | 0.9174 | 0.0627 | 0.0683 |
| flchain (7874x38) | `falcata_rsf_maxstat_cuda` | 0.8331 +/- 0.0086 | 0.8326 | 0.0911 | 0.0619 |
| flchain (7874x38) | `sksurv_rsf_cpu` | 0.9282 +/- 0.0029 | 0.9278 | 0.0530 | 1.1868 |
| flchain (7874x38) | `ranger_logrank_cpu` | 0.9322 +/- 0.0024 | — | — | 4.1860 |

## Part 2: Wide Multi-Omics TCGA-Style Survival (800 train / 200 test x 10,000 features, 5 omics blocks)

| Method | Median Fit (s) | Harrell C | Uno IPCW C | IBS |
| --- | ---: | ---: | ---: | ---: |
| `falcata_rsf_logrank_cpu` | 1.5755 | 0.6324 | 0.6335 | 0.1320 |
| `falcata_rsf_logrank_cuda` | 0.3979 | 0.6324 | 0.6335 | 0.1320 |
| `falcata_rsf_cindex_cpu` | 0.1949 | 0.6205 | 0.6184 | 0.1344 |
| `falcata_rsf_cindex_cuda` | 0.2467 | 0.6205 | 0.6184 | 0.1344 |
| `falcata_rsf_maxstat_cpu` | 0.1910 | 0.6343 | 0.6327 | 0.1331 |
| `falcata_rsf_maxstat_cuda` | 0.2646 | 0.6343 | 0.6327 | 0.1331 |
| `falcata_blockforest_logrank_cuda` | 0.8067 | 0.7425 | 0.7469 | 0.1045 |
| `ranger_logrank_cpu` | 43.8060 | 0.6193 | — | — |
| `falcata_gbdt_cox_cpu` | 1.8285 | 0.6155 | — | 0.1388 |
| `falcata_gbdt_cox_cuda` | 0.4338 | 0.6160 | — | 0.1388 |
| `xgboost_cox_cpu` | 14.2746 | 0.6613 | — | — |
| `xgboost_cox_cuda` | 0.3149 | 0.6733 | — | — |
