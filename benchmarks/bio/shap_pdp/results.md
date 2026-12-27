# Feature 13 Benchmark Results: TreeSHAP, Partial Dependence & `gbm.step`

- **Hardware:** Intel(R) Core(TM) Ultra 9 285K (24 cores) · NVIDIA GeForce RTX 5090, 32607 MiB
- **Versions:** Falcata `1.5.0`, XGBoost `3.5.0`, SHAP `0.54.1`

## 1. TreeSHAP & SHAP Interactions (100,000 rows × 50 features, 300 trees, depth 6)

| Metric | Falcata CUDA | Falcata CPU | XGBoost CUDA (GPUTreeShap) | XGBoost CPU | `shap.TreeExplainer` CPU |
|---|---:|---:|---:|---:|---:|
| TreeSHAP throughput (rows/s) | **122,661.0** (0.8153s) | 26,910.5 (3.716s) | 572,204.6 (0.1748s) | 21,477.0 (4.6561s) | 21,731.8 |
| SHAP Interactions 4k rows (rows/s) | **15,784.5** (0.2534s) | 15,845.8 (0.2524s) | 150,590.5 (0.0266s) | 14,950.8 (0.2675s) | — |

**Parity:** CPU↔CUDA SHAP max diff = `0.00e+00`, efficiency error = `6.39e-14`, interaction row-sum error = `8.08e-14`, vs `shap.TreeExplainer` = `1.61e-05`.

## 2. Partial Dependence 1D & 2D (100,000 rows × 30 features, 300 trees)

| Workload | `sklearn` brute (CPU 24t) | Falcata brute (CPU) | Falcata brute (CUDA) | Falcata recursion (CPU) | Falcata recursion (CUDA) |
|---|---:|---:|---:|---:|---:|
| 1D PDP (50 grid pts) | 0.096s | 1.7804s | **0.0321s** (3.0×) | 0.00218s | **0.00036s** (265.5×) |
| 2D PDP (10×10 = 100 pts) | 28.0165s | 3.3337s | **0.0624s** (448.6×) | 0.00203s | **0.00034s** (81927.6×) |

**Parity:** brute CPU vs sklearn = `1.78e-15`, brute CUDA vs sklearn = `8.88e-16`, recursion CPU vs CUDA = `1.87e-14`.

## 3. Ecology Workflow (`dismo` *Anguilla australis*, source: synthetic_fallback_eel_shape)

| Backend | Wall Time (s) | Best Trees | 1-SE Trees | Eval AUROC | Eval Deviance | SHAP Efficiency Err |
|---|---:|---:|---:|---:|---:|---:|
| Falcata CPU | 38.783 | 283 | 150 | 0.8232 | 0.9506 | `5.33e-15` |
| Falcata CUDA | 1.362 | 287 | 150 | 0.8234 | 0.9472 | `5.33e-15` |
