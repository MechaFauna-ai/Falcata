# Feature 3 Benchmark: Boruta, Altmann, and Vita (`falcata.select`)

- **CPU**: `Intel(R) Core(TM) Ultra 9 285K` (24 threads)
- **GPU**: `NVIDIA GeForce RTX 5090`
- **Reference**: R `ranger::importance_pvalues` (24 threads)

| Dataset | Method | Sensitivity | FDR | Falcata (s) | Reference (s) | Speedup |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `degenhardt_500x200` | `altmann_cpu` | 1.00 | 0.41 | 3.085 | 9.166 | **2.97x** |
| `degenhardt_500x200` | `altmann_cuda` | 1.00 | 0.41 | 9.789 | 9.166 | **0.94x** |
| `degenhardt_500x200` | `boruta_cpu` | 1.00 | 0.47 | 28.263 | — | — |
| `degenhardt_500x200` | `boruta_cuda` | 1.00 | 0.47 | 35.528 | — | — |
| `degenhardt_500x200` | `vita_cpu` | 1.00 | 0.64 | 4.873 | 0.098 | **0.02x** |
| `degenhardt_500x200` | `vita_cuda` | 1.00 | 0.64 | 5.294 | 0.098 | **0.02x** |
