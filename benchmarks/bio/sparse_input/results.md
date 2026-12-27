# Feature 6: Sparse Input Without Densifying Benchmark

## Environment

- **CPU:** Intel(R) Core(TM) Ultra 9 285K (24 threads)
- **GPU:** NVIDIA GeForce RTX 5090
- **Versions:** Falcata `1.5.0`, `xgboost 3.5.0`, `anndata 0.13.5`

| Dataset | Method | End-to-End (s) | Binning (s) | Train (s) | Peak Host RSS (MiB) | Peak GPU (MiB) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| PBMC68k_2k_HVG (68,000x2,000, 94.2% sparse) | `falcata_anndata_sparse_cpu` | 6.9195 | 0.1287 | 6.7923 | 397.9 | — |
| PBMC68k_2k_HVG (68,000x2,000, 94.2% sparse) | `falcata_anndata_sparse_cuda` | 0.3650 | 0.0601 | 0.3007 | 852.4 | 1700.0 |
| PBMC68k_2k_HVG (68,000x2,000, 94.2% sparse) | `falcata_unbundled_sparse_cuda` | 0.4016 | 0.0504 | 0.3386 | 891.1 | 1702.0 |
| PBMC68k_2k_HVG (68,000x2,000, 94.2% sparse) | `falcata_dense_cpu` | 7.0544 | 0.2401 | 6.8159 | 1414.1 | — |
| PBMC68k_2k_HVG (68,000x2,000, 94.2% sparse) | `falcata_dense_cuda` | 0.4796 | 0.1301 | 0.3496 | 2720.7 | 1683.0 |
| PBMC68k_2k_HVG (68,000x2,000, 94.2% sparse) | `xgboost_csr_cpu` | 2.6020 | 0.0476 | 2.5621 | 2490.6 | — |
| PBMC68k_2k_HVG (68,000x2,000, 94.2% sparse) | `xgboost_csr_cuda` | 0.1931 | 0.0413 | 0.1518 | 2434.6 | 1745.0 |
| PBMC68k_10k_genes (68,000x10,000, 96.1% sparse) | `falcata_anndata_sparse_cpu` | 16.6473 | 0.8251 | 15.7877 | 2725.8 | — |
| PBMC68k_10k_genes (68,000x10,000, 96.1% sparse) | `falcata_anndata_sparse_cuda` | 2.2837 | 0.3854 | 1.8834 | 3640.3 | 2354.0 |
| PBMC68k_10k_genes (68,000x10,000, 96.1% sparse) | `falcata_unbundled_sparse_cuda` | 2.1458 | 0.2352 | 1.9550 | 3794.4 | 2360.0 |
| PBMC68k_10k_genes (68,000x10,000, 96.1% sparse) | `xgboost_csr_cpu` | 19.7747 | 0.1372 | 19.6383 | 4861.6 | — |
| PBMC68k_10k_genes (68,000x10,000, 96.1% sparse) | `xgboost_csr_cuda` | 0.5305 | 0.1316 | 0.3997 | 4458.2 | 1790.0 |
| CELLxGENE_1M_2k_HVG (1,000,000x2,000, 95.1% sparse) | `falcata_anndata_sparse_cpu` | 9.6524 | 0.5499 | 9.1282 | 4860.7 | — |
| CELLxGENE_1M_2k_HVG (1,000,000x2,000, 95.1% sparse) | `falcata_anndata_sparse_cuda` | 3.0671 | 0.4185 | 2.6530 | 5470.6 | 3637.0 |
| CELLxGENE_1M_2k_HVG (1,000,000x2,000, 95.1% sparse) | `falcata_unbundled_sparse_cuda` | 3.0265 | 0.3650 | 2.6615 | 5484.0 | 3614.0 |
| CELLxGENE_1M_2k_HVG (1,000,000x2,000, 95.1% sparse) | `xgboost_csr_cpu` | 18.6649 | 0.5561 | 18.1088 | 7119.6 | — |
| CELLxGENE_1M_2k_HVG (1,000,000x2,000, 95.1% sparse) | `xgboost_csr_cuda` | 0.9676 | 0.4644 | 0.4929 | 5910.2 | 2007.0 |
