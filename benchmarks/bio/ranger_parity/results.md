# Feature 2 Benchmark: `ranger` Parity for Random Forests

- **CPU**: `Intel(R) Core(TM) Ultra 9 285K` (24 threads)
- **GPU**: `NVIDIA GeForce RTX 5090`
- **Reference**: R `ranger` `0.18.0` (24 threads)

| Dataset | Shape | Trees | `ranger` OOB err (sd) | Falcata CPU OOB err | Falcata CUDA OOB err | Top-100 Imp Spearman (CUDA) | `ranger` CPU (s) | Falcata CPU (s) | Falcata CUDA (s) | CUDA vs `ranger` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `breast_cancer_prob` | 569x30 | 500 | 0.0318 (±0.0003) | 0.0650 | 0.0653 | 0.9933 | 0.0230 | 0.0088 | 0.1104 | **0.21x** |
| `digits_cls` | 1797x64 | 500 | 0.0213 (±0.0011) | 0.0228 | 0.0224 | 0.9910 | 0.0660 | 0.0261 | 0.3232 | **0.20x** |
| `diabetes_reg` | 442x10 | 500 | 3228.3352 (±27.2443) | 3232.6651 | 3231.3186 | 0.9636 | 0.0190 | 0.0105 | 0.1491 | **0.13x** |
| `quantreg_80pct` | 1200x15 | 300 | cov80=0.940 | cov80=0.938 | cov80=0.938 | — | 0.1220 | 0.0188 | 0.1309 | **0.93x** |
| `wide_expression_500x20k` | 500x20000 | 500 | 18.2985 (±0.0704) | 18.3211 | 18.2903 | 0.5328 | 1.9300 | 0.5961 | 1.0488 | **1.84x** |
| `genotype_10kx100k` | 10000x100000 | 100 | 6.3276 | 6.4832 | 6.5325 | — | 53.0970 | 7.6977 | 5.8148 | **9.13x** |
