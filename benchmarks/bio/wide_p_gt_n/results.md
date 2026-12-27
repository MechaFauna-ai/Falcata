# Feature 8: Ultra-Wide (`p >> n`) Omics Benchmark

- **CPU:** Intel(R) Core(TM) Ultra 9 285K (24 threads)
- **GPU:** NVIDIA GeForce RTX 5090
- **Versions:** Falcata `1.5.0`, `ranger 0.18.0`

## 1. Methylation-Scale Synthetic Benchmark (400 train / 100 test x 500,000 features, 50 planted, 100 trees, mtry=707)

| Method | Train Median (s) | Bin (s) | Test MSE | Planted Recovered (top 100) |
| --- | ---: | ---: | ---: | ---: |
| `falcata_rf_cpu` | 9.8924 | 3.9306 | 77.0070 | 0/50 |
| `falcata_rf_cuda_resident` | 8.7027 | 2.9616 | 75.7790 | 1/50 |
| `falcata_rf_cuda_streaming` | 8.9700 | 2.8859 | 75.7790 | 1/50 |
| `ranger_cpu_24t` | 25.1070 | — | 78.3923 | 1/50 |

## 2. Training Time Scaling vs `mtry` at Fixed Width (`n=300, p=20,000`, 100 trees)

| `mtry` | Falcata CPU (s) | Falcata CUDA (s) | `ranger` 24t (s) |
| ---: | ---: | ---: | ---: |
| 50 | 3.2188 | 0.4370 | 0.7390 |
| 141 | 3.2936 | 0.4657 | 0.7820 |
| 500 | 3.6527 | 0.6559 | 0.9550 |
| 1000 | 3.9772 | 0.9179 | 1.1710 |
| 2000 | 5.3013 | 1.5499 | 1.6520 |

## 3. Training Time Scaling vs Total Width `p` at Fixed `mtry=150` (`n=300`, 100 trees)

| Total Width `p` | Falcata CPU (s) | Falcata CUDA (s) | `ranger` 24t (s) |
| ---: | ---: | ---: | ---: |
| 5,000 | 3.2776 | 0.3214 | 0.2530 |
| 20,000 | 3.2914 | 0.4649 | 0.7870 |
| 100,000 | 4.2370 | 1.7086 | 3.6180 |
| 250,000 | 5.7157 | 3.7897 | 8.9510 |
