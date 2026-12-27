# Feature 11 Benchmark Results: Isolation Forest (Parity & 100M-Row Scoring)

> **Data:** the first three datasets are built from scikit-learn's bundled data. The variant annotations are generated, not extracted with GATK.

- **Hardware:** Intel(R) Core(TM) Ultra 9 285K (24 cores) · NVIDIA GeForce RTX 5090, 32607 MiB
- **Versions:** Falcata `1.5.0`, scikit-learn `1.9.1`

## 1. Parity vs `sklearn.ensemble.IsolationForest` (10 seeds, 300 trees, `max_samples=256`)

| Dataset | Shape | sklearn AUROC (mean ± std) | Falcata CPU AUROC | Falcata CUDA AUROC | Spearman vs sklearn | sklearn seed-to-seed Spearman |
|---|---|---:|---:|---:|---:|---:|
| `breastw_like` | 396×30 | 0.9332 ± 0.0032 | 0.9318 | 0.9318 | **0.9830** | 0.9854 |
| `digits_outlier` | 1703×64 | 0.3538 ± 0.0129 | 0.3550 | 0.3550 | **0.9526** | 0.9545 |
| `wine_outlier` | 142×13 | 0.8766 ± 0.0129 | 0.8838 | 0.8838 | **0.9744** | 0.9720 |
| `synthetic_variant_annotations_10k` | 10000×8 | 0.9990 ± 0.0002 | 0.9989 | 0.9989 | **0.9785** | 0.9786 |

## 2. Training (1M × 8) and 100M-Row Scoring Throughput (300 trees, `max_samples=256`)

| Workload | `sklearn` (24 CPU threads) | Falcata CPU (24t) | Falcata CUDA (RTX 5090) | Speedup (CUDA vs sklearn) |
|---|---:|---:|---:|---:|
| Fit 1,000,000 × 8 (s) | 1.6479s | 0.002s | **0.0026s** | **643.3×** |
| Score 100,000,000 × 8 (s) | 1355.6s *(extrap. from 1M: 13.556s)* | 151.01s *(extrap. from 10M: 15.101s)* | **1.192s** *(actual 100M)* | **1136.8×** |
| Scoring throughput (rows/s) | 73,770 | 662,200 | **83,864,326** | **1136.8×** |
