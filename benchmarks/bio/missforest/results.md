# Feature 4 Benchmark: Chained-Forest Imputation (`falcata.impute.missforest`)

- **CPU**: `Intel(R) Core(TM) Ultra 9 285K` (24 threads)
- **GPU**: `NVIDIA GeForce RTX 5090`

| Dataset | MCAR | Method | NRMSE | Ref NRMSE | Time (s) | Ref Time (s) | Speedup |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| `iris_150x4` | 10% | `falcata_jacobi_cpu` | 0.2212 | 0.1534 | 0.025 | 3.578 | **144.53x** |
| `iris_150x4` | 10% | `falcata_jacobi_cuda` | 0.2212 | 0.1534 | 0.151 | 3.578 | **23.68x** |
| `iris_150x4` | 10% | `falcata_sequential_cpu` | 0.2216 | 0.1534 | 0.067 | 3.578 | **53.76x** |
| `iris_150x4` | 20% | `falcata_jacobi_cpu` | 0.2722 | 0.1611 | 0.022 | 3.650 | **168.11x** |
| `iris_150x4` | 20% | `falcata_jacobi_cuda` | 0.2722 | 0.1611 | 0.149 | 3.650 | **24.56x** |
| `iris_150x4` | 20% | `falcata_sequential_cpu` | 0.2694 | 0.1611 | 0.047 | 3.650 | **77.23x** |
| `iris_150x4` | 30% | `falcata_jacobi_cpu` | 0.2676 | 0.1931 | 0.021 | 3.562 | **167.23x** |
| `iris_150x4` | 30% | `falcata_jacobi_cuda` | 0.2676 | 0.1931 | 0.151 | 3.562 | **23.54x** |
| `iris_150x4` | 30% | `falcata_sequential_cpu` | 0.2490 | 0.1931 | 0.055 | 3.562 | **64.75x** |
| `breast_cancer_569x30` | 10% | `falcata_jacobi_cpu` | 0.0976 | 0.0356 | 0.420 | 29.558 | **70.34x** |
| `breast_cancer_569x30` | 10% | `falcata_jacobi_cuda` | 0.0976 | 0.0356 | 1.293 | 29.558 | **22.86x** |
| `breast_cancer_569x30` | 10% | `falcata_sequential_cpu` | 0.0987 | 0.0356 | 5.376 | 29.558 | **5.50x** |
| `breast_cancer_569x30` | 20% | `falcata_jacobi_cpu` | 0.2042 | 0.1477 | 0.378 | 27.190 | **71.94x** |
| `breast_cancer_569x30` | 20% | `falcata_jacobi_cuda` | 0.2042 | 0.1477 | 1.224 | 27.190 | **22.22x** |
| `breast_cancer_569x30` | 20% | `falcata_sequential_cpu` | 0.2056 | 0.1477 | 5.102 | 27.190 | **5.33x** |
| `breast_cancer_569x30` | 30% | `falcata_jacobi_cpu` | 0.1079 | 0.1116 | 0.377 | 27.354 | **72.63x** |
| `breast_cancer_569x30` | 30% | `falcata_jacobi_cuda` | 0.1079 | 0.1116 | 1.166 | 27.354 | **23.46x** |
| `breast_cancer_569x30` | 30% | `falcata_sequential_cpu` | 0.0979 | 0.1116 | 4.565 | 27.354 | **5.99x** |
| `wide_omics_500x500` | 15% | `falcata_jacobi_cpu` | 0.6120 | — | 12.628 | — | — |
| `wide_omics_500x500` | 15% | `falcata_jacobi_cuda` | 0.6120 | — | 38.919 | — | — |
