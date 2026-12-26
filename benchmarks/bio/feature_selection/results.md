# Feature 3 Benchmark: Boruta, Altmann, and Vita (`falcata.select`)

- **CPU**: `Intel(R) Core(TM) Ultra 9 285K` (24 threads)
- **GPU**: `NVIDIA GeForce RTX 5090`
- **Reference**: R `ranger::importance_pvalues` (24 threads)

| Dataset | Method | Sensitivity | FDR | Falcata (s) | Reference (s) | Speedup |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `degenhardt_500x200` | `altmann_cpu` | 1.00 | 0.41 | 3.095 | 8.592 | **2.78x** |
| `degenhardt_500x200` | `altmann_cuda` | 1.00 | 0.41 | 9.792 | 8.592 | **0.88x** |
| `degenhardt_500x200` | `boruta_cpu` | 1.00 | 0.47 | 28.146 | — | — |
| `degenhardt_500x200` | `boruta_cuda` | 1.00 | 0.47 | 35.516 | — | — |
| `degenhardt_500x200` | `vita_cpu` | 1.00 | 0.64 | 4.882 | 0.101 | **0.02x** |
| `degenhardt_500x200` | `vita_cuda` | 1.00 | 0.64 | 5.313 | 0.101 | **0.02x** |
