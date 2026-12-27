# Feature 14 Benchmark Results: Count Objectives, Deviance Metrics & Exposure/Offset

- **Hardware:** Intel(R) Core(TM) Ultra 9 285K (24 cores) · NVIDIA GeForce RTX 5090, 32607 MiB
- **Versions:** Falcata `1.5.0`, XGBoost `3.5.0`

## 1. Synthetic Counts & Positive GLMs (200,000 × 30, 200 trees; 10-seed held-out deviance on 20k/5k)

| Objective | Falcata CPU Dev (10s) | Falcata CUDA Dev (10s) | XGBoost CPU Dev (10s) | Falcata CPU e2e (s) | Falcata CUDA e2e (s) | XGB CPU e2e (s) | XGB CUDA e2e (s) | CUDA vs XGB CPU |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `poisson` | 1.24104 ± 0.00270 | 1.24116 ± 0.00259 | 1.20087 ± 0.00555 | 14.7890 | **0.1486** | 2.2375 | 0.2211 | **15.06×** |
| `tweedie` | 1.47506 ± 0.00396 | 1.47455 ± 0.00267 | 1.48110 ± 0.00391 | 12.7971 | **0.1506** | 1.0148 | 0.2219 | **6.74×** |
| `gamma` | 0.38406 ± 0.00175 | 0.38482 ± 0.00146 | 0.39015 ± 0.00164 | 12.8579 | **0.1486** | 2.8943 | 0.2149 | **19.47×** |
| `negative_binomial` | 1.16016 ± 0.00420 | 1.16024 ± 0.00304 | *(N/A)* | 12.0151 | **0.2588** | — | — | — |

Negative Binomial auto-estimated dispersion (`true_r = 2.0`): Falcata CPU = `3.9245`, Falcata CUDA = `3.9139`.

## 2. Single-Cell Gene UMI Count Regression with Library-Size Exposure Offset (50k train / 10k test × 20)

| Model | Held-out NB Deviance | Held-out Poisson Deviance | CPU e2e (s) | CUDA e2e (s) |
|---|---:|---:|---:|---:|
| Falcata `poisson` + `exposure` | 1.08291 | 4.37844 | 6.3928 | **0.1304** |
| Falcata `negative_binomial` (auto `r=1.65`, true `1.5`) + `exposure` | **1.05849** | 4.32385 | 6.0457 | **0.1865** |
| XGBoost `count:poisson` + `base_margin` | 1.06248 | 4.31495 | 0.6883 | 0.1738 |
