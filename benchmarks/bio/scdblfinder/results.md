# Feature 10 Benchmark: `scDblFinder` Doublet Detection Engine Swap

> **Data:** every dataset here is simulated by the script, not one of the 16 labelled datasets of Xi and Li (2021).

- **CPU**: `Intel(R) Core(TM) Ultra 9 285K` (24 threads)
- **GPU**: `NVIDIA GeForce RTX 5090`
- **Reference**: `xgboost` `3.5.0`

| Dataset | Method | AUPRC | Boost Time (s) | kNN Prep (s) | End-to-End (s) | Boost Share |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `sc_3k_pbmc_like` | `xgboost_cpu` | 0.8776 | 0.1909 | 0.2659 | 0.4568 | 41.8% |
| `sc_3k_pbmc_like` | `xgboost_cuda` | 0.8867 | 0.2207 | 0.2659 | 0.4866 | 45.4% |
| `sc_3k_pbmc_like` | `falcata_cpu` | 0.8761 | 2.0737 | 0.2659 | 2.3396 | 88.6% |
| `sc_3k_pbmc_like` | `falcata_cuda` | 0.8695 | 0.0773 | 0.2659 | 0.3432 | 22.5% |
| `sc_15k_atlas_like` | `xgboost_cpu` | 0.9338 | 0.1959 | 1.1471 | 1.3430 | 14.6% |
| `sc_15k_atlas_like` | `xgboost_cuda` | 0.9339 | 0.1736 | 1.1471 | 1.3207 | 13.1% |
| `sc_15k_atlas_like` | `falcata_cpu` | 0.9314 | 2.5966 | 1.1471 | 3.7437 | 69.4% |
| `sc_15k_atlas_like` | `falcata_cuda` | 0.9382 | 0.1025 | 1.1471 | 1.2496 | 8.2% |
| `sc_50k_large_like` | `xgboost_cpu` | 0.9094 | 0.3431 | 1.7346 | 2.0776 | 16.5% |
| `sc_50k_large_like` | `xgboost_cuda` | 0.9083 | 0.1800 | 1.7346 | 1.9145 | 9.4% |
| `sc_50k_large_like` | `falcata_cpu` | 0.9120 | 3.0354 | 1.7346 | 4.7700 | 63.6% |
| `sc_50k_large_like` | `falcata_cuda` | 0.9108 | 0.1431 | 1.7346 | 1.8777 | 7.6% |
