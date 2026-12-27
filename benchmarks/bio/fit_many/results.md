# Shared `fit_many` Primitive Benchmark Results

- **Hardware:** Intel(R) Core(TM) Ultra 9 285K (24 cores) · NVIDIA GeForce RTX 5090, 32607 MiB
- **Versions:** Falcata `1.5.0`, NumPy `2.5.5`

## DREAM5-sized (`800 × 300`, `50` trees, depth 3, `max_features=0.1`)

- **Bin once:** `0.0077s` · **Loop vs batched per-model max diff:** `0.00e+00`

| T | Loop CUDA e2e (s) | `fit_many` CPU train (s) | `fit_many` CUDA train (s) | `fit_many` CUDA e2e (s) | CUDA models/s | Peak GPU (MiB) | Speedup vs Loop e2e | Speedup vs CPU |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 100 | 3.37 | 0.156 | **0.374** | **0.382** | **267.6** | 4.0 | **8.8×** | **0.42×** |
| 1,000 | 33.73 | 1.465 | **3.572** | **3.580** | **279.9** | 12.0 | **9.4×** | **0.41×** |
| 10,000 | 337.29 | 14.810 | **35.168** | **35.175** | **284.4** | 12.0 | **9.6×** | **0.42×** |

## Single-cell-sized (`50,000 × 2,000`, `20` trees, depth 3, `max_features=0.05`)

- **Bin once:** `0.8428s` · **Loop vs batched per-model max diff:** `0.00e+00`

| T | Loop CUDA e2e (s) | `fit_many` CPU train (s) | `fit_many` CUDA train (s) | `fit_many` CUDA e2e (s) | CUDA models/s | Peak GPU (MiB) | Speedup vs Loop e2e | Speedup vs CPU |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 100 | 90.28 | 16.773 | **0.972** | **1.815** | **102.8** | 210.0 | **49.7×** | **17.25×** |
| 1,000 | 902.80 | 189.026* | **9.068** | **9.911** | **110.3** | 210.0 | **91.1×** | **20.85×** |
| 10,000 | 9028.02 | 1879.702* | **95.751** | **96.594** | **104.4** | 210.0 | **93.5×** | **19.63×** |
