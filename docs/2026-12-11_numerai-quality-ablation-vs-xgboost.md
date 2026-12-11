# Numerai Quality-Gap Ablation: Falcata vs. XGBoost 3.4.2

> **Dated benchmark report, 11 December 2026** (Workstream 4 of [#851](https://github.com/MechaFauna-ai/Falcata/issues/851)).
> **Reproducible script:** [`benchmarks/numerai_quality_ablation.py`](../benchmarks/numerai_quality_ablation.py)
> **Raw records (merged from both library runs):** [`docs/2026-12-11_numerai-quality-ablation-vs-xgboost.json`](2026-12-11_numerai-quality-ablation-vs-xgboost.json)

## Motivation

Historical single-seed Numerai v5 runs in [`docs/performance.md`](performance.md) and [`docs/blog/falcata-1.1/framework-table.md`](blog/falcata-1.1/framework-table.md) showed Falcata `stochastic` beating XGBoost on `numerai-deep` (`0.02385` vs. `0.02345`), while trailing XGBoost by `-0.00029` CORR on the 2,000-round `numerai` example regime (`0.01943` `stoch` / `0.01931` `noquant` vs. `0.01972` XGBoost), with `fixedpoint` lower than `stochastic` across the 1.1 v5 Numerai regimes (`0.01896`, `0.02332`, `0.01979`).

To determine whether that difference comes from **gradient quantization**, **unaligned regularization / leaf-size defaults** (`lambda_l2=0` vs. `lambda=1`, `min_data_in_leaf=20` vs. `min_child_weight=1`), **tree growth policy** (`leaf-wise` vs. `depth-wise`), or **feature-sampling variance** (`colsample=0.1`), we ran a controlled factorial ablation comparing Falcata against XGBoost 3.4.2 on the identical float32 Numerai v6.0 cache.

## Experimental Setup

- **Hardware:** NVIDIA GeForce RTX 5090 (32 GiB, `sm_120`), CUDA 13.5.37.
- **Software:** Falcata `origin/master` @ `78338965d` vs. XGBoost `3.4.2` (`device="cuda"`, `tree_method="hist"`).
- **Dataset:** Numerai v6.0 (`train+validation`, `feature_country` dropped): `6,922,926` rows × `1,039` float32 features, era-ordered with `5,573,322` training rows and the last `200` eras (`1,349,604` rows) held out behind a `10`-era embargo (`2003-01-03` to `2026-08-21`).
- **Base regime:** L2 regression (`regression` / `reg:squarederror`), `learning_rate=0.01`, `max_depth=5`, `num_leaves=32`, `max_bin=255`, `2,000` rounds, `colsample=0.1` across 3 seeds (`42, 43, 44`), plus a zero-sampling control (`colsample=1.0`, `500` rounds, `lambda_l2=1.0`, `min_data=1`, seed `42`).
- **Evaluation metric:** Official per-era Numerai correlation (`rank -> gaussianize -> power 1.5 -> Pearson`) aggregated across all 200 test eras (`corr_mean`, `corr_std`, `sharpe = corr_mean / corr_std`), plus overall `rmse`.
- **Dataset ingest time (measured once per process):** Falcata `Dataset.construct()` on `X_tr` took **10.77 s**. In the recorded XGBoost run, the `354.41 s` setup timer wrapped both `xgb.QuantileDMatrix(X_tr, max_bin=255)` and `xgb.DMatrix(X_te)` (`1.35M × 1,039`), so it includes test-matrix construction; the checked-in `benchmarks/numerai_quality_ablation.py` times `QuantileDMatrix(X_tr)` alone for future apples-to-apples ingest measurements.
- *Note on `feature_pre_filter`:* The recorded Falcata runs reused a single pre-constructed `Dataset` built with default `feature_pre_filter=True`; the checked-in `benchmarks/numerai_quality_ablation.py` passes `feature_pre_filter=False` on dataset construction to avoid the pre-filter warning when varying `min_data_in_leaf` across runs.

## 1. Multi-Seed Summary (`2,000` rounds, `colsample=0.1`)

| Configuration | Train Time (mean) | Speedup vs. XGB def | Mean CORR | Seed Range (`42 / 43 / 44`) | Mean Sharpe | Mean RMSE |
| --- | ---: | ---: | ---: | --- | ---: | ---: |
| **Falcata `stochastic` (4-bin, `l2=0, md=20`)** | **6.45 s** | **20.6×** | **0.031041** | `0.031029 / 0.030676 / 0.031417` | **1.6129** | **0.223577** |
| **Falcata `noquant` (`l2=1, md=1`, XGB defaults)** | **11.88 s** | **11.2×** | **0.030883** | `0.030777 / 0.031153 / 0.030720` | **1.5846** | **0.223579** |
| **Falcata `noquant` (`l2=0, md=20`, FLC defaults)** | **13.54 s** | **9.8×** | **0.030770** | `0.030731 / 0.030802 / 0.030778` | **1.5634** | **0.223579** |
| **XGBoost 3.4.2 (`l2=1, md=1`, XGB defaults)** | **132.59 s** | 1.0× | **0.030617** | `0.030729 / 0.030394 / 0.030729` | **1.5912** | **0.223579** |
| **XGBoost 3.4.2 (`l2=0, md=20`, FLC defaults)** | **119.99 s** | 1.1× | **0.030282** | `0.030939 / 0.029806 / 0.030100` | **1.5625** | **0.223582** |

*(XGBoost's first timed call `xgb_def_s42` took `158.47 s`; subsequent 2,000-round calls settled at `119.5–121.3 s`, so steady-state speedup of Falcata `stochastic` 4-bin is **18.6×**.)*

## 2. Single-Seed Factor Isolation (`2,000` rounds, `colsample=0.1`, seed `42`)

| Run | Library | Quantization | `lambda_l2` | `min_data` | Policy | Train (s) | CORR | Sharpe | RMSE |
| --- | --- | --- | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| `flc_stoch4_def_s42` | Falcata | `stochastic` (4-bin) | 0.0 | 20 | leaf-wise | **6.53** | **0.031029** | **1.6346** | 0.223579 |
| `flc_stoch4_xgbdef_s42` | Falcata | `stochastic` (4-bin) | 1.0 | 1 | leaf-wise | 7.72 | 0.030780 | 1.6036 | 0.223580 |
| `flc_stoch4_renew_def_s42` | Falcata | `stochastic` (4-bin) + `renew_leaf` | 0.0 | 20 | leaf-wise | 15.16 | 0.030663 | 1.5683 | 0.223579 |
| `flc_stoch64_def_s42` | Falcata | `stochastic` (64-bin) | 0.0 | 20 | leaf-wise | 6.37 | 0.030393 | 1.6047 | 0.223583 |
| `flc_fixed64_def_s42` | Falcata | `fixedpoint` (64-bin) | 0.0 | 20 | leaf-wise | 6.85 | 0.030534 | 1.6145 | 0.223583 |
| `flc_fixed64_xgbdef_s42` | Falcata | `fixedpoint` (64-bin) | 1.0 | 1 | leaf-wise | 6.84 | 0.030194 | 1.5272 | 0.223586 |
| `flc_noquant_def_s42` | Falcata | `none` | 0.0 | 20 | leaf-wise | 12.76 | 0.030731 | 1.6148 | 0.223582 |
| `flc_noquant_l2=1_md=20_s42` | Falcata | `none` | 1.0 | 20 | leaf-wise | 11.07 | 0.030756 | 1.5972 | 0.223581 |
| `flc_noquant_l2=0_md=1_s42` | Falcata | `none` | 0.0 | 1 | leaf-wise | 14.97 | 0.030592 | 1.5362 | 0.223584 |
| `flc_noquant_xgbdef_s42` | Falcata | `none` | 1.0 | 1 | leaf-wise | 10.94 | 0.030777 | 1.6197 | 0.223582 |
| `xgb_def_s42` | XGBoost | none | 1.0 | 1 | depth-wise | 158.47 | 0.030729 | 1.5798 | 0.223578 |
| `xgb_lossguide_def_s42` | XGBoost | none | 1.0 | 1 | `lossguide` | 121.32 | 0.030729 | 1.5798 | 0.223578 |
| `xgb_l2=1_md=20_s42` | XGBoost | none | 1.0 | 20 | depth-wise | 119.46 | 0.030749 | 1.5754 | 0.223578 |
| `xgb_l2=0_md=1_s42` | XGBoost | none | 0.0 | 1 | depth-wise | 119.69 | 0.030934 | 1.5320 | 0.223577 |
| `xgb_flcdef_s42` | XGBoost | none | 0.0 | 20 | depth-wise | 119.70 | 0.030939 | 1.5798 | 0.223576 |

## 3. Zero-Sampling Control (`500` rounds, `colsample=1.0`, `lambda_l2=1.0`, `min_data=1`, seed `42`)

Removing `colsample=0.1` eliminates feature-sampling RNG differences completely so every engine evaluates the exact same 1,039 features on every tree:

| Run | Library | Quantization | Train (s) | CORR | Sharpe | RMSE |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| `flc_stoch4_cs1_l2=1_md=1_500r` | Falcata | `stochastic` (4-bin) | **9.59** | **0.023468** | **1.2298** | **0.223607** |
| `xgb_cs1_l2=1_md=1_500r` | XGBoost | none | 30.51 | 0.023186 | 1.2089 | 0.223608 |
| `flc_fixed64_cs1_l2=1_md=1_500r` | Falcata | `fixedpoint` (64-bin) | 9.60 | 0.023167 | 1.1801 | 0.223608 |
| `flc_noquant_cs1_l2=1_md=1_500r` | Falcata | `none` | 19.21 | 0.023083 | 1.1860 | 0.223609 |

## Key Conclusions

1. **4-bin stochastic quantization imposes no Numerai correlation penalty — it matches or slightly edges out both `noquant` and XGBoost within seed noise.**
   Across 3 seeds with `colsample=0.1`, Falcata `stochastic` (4-bin) achieved **0.031041** mean CORR (Sharpe **1.6129**, **6.45 s**), `+0.000270` above Falcata `noquant` (**0.030770**) and `+0.000423` above XGBoost 3.4.2 default (**0.030617**, **18.6× faster** steady-state). Because the 3-seed spread on `stoch4` itself is `0.000741` (with seed 43 at `0.030676`, below all three `noquant` seeds), the multi-seed data proves parity-or-better rather than a statistically decisive gain on its own — reinforced by the zero-sampling `colsample=1.0` control where `stoch4` (**0.023468**, Sharpe **1.2298**) also finished ahead of both XGBoost (**0.023186**) and Falcata `noquant` (**0.023083**).
2. **Single-seed `colsample=0.1` variance easily covers the historical v5 difference.**
   Across just three seeds, `colsample=0.1` spread CORR by **0.00074** on Falcata `stoch4` (`0.030676–0.031417`), **0.000335** on XGBoost defaults (`xgb_def_*`: `0.030394–0.030729`), and **0.00113** on XGBoost with Falcata defaults (`xgb_flcdef_*`: `0.029806–0.030939`). The historical single-seed `-0.00029` difference on v5 `numerai` (`0.01943` vs. `0.01972`) lies comfortably inside single-seed column-sampling noise.
3. **Aligning both regularization defaults together (`lambda_l2=1.0, min_data=1`) shifted 3-seed means upward on both engines.**
   Moving from Falcata defaults (`l2=0, md=20`) to XGBoost defaults (`l2=1, md=1`) lifted 3-seed mean CORR and Sharpe for both Falcata `noquant` (`0.030770 -> 0.030883`, Sharpe `1.5634 -> 1.5846`) and XGBoost (`0.030282 -> 0.030617`, Sharpe `1.5625 -> 1.5912`). Individual single-seed flips at seed 42 were smaller than seed noise (`xgb_l2=1_md=20_s42` was `0.030749` vs. `0.030939` at `l2=0`), so isolating `lambda_l2` vs. `min_data` cleanly would require multi-seed runs for each single-factor cell.
4. **Tree growth policy (`depth-wise` vs. `lossguide`) was identical here** (`xgb_def_s42` and `xgb_lossguide_def_s42` produced identical `0.030729` CORR / `1.5798` Sharpe because `num_leaves = 32 = 2^5`).
5. **64-bin quantized variants (`fixedpoint` and `stoch64`) trailed `stoch4` on single-seed `colsample=0.1`, but not on the `colsample=1.0` control.**
   At seed 42 (`colsample=0.1`), `fixedpoint` 64-bin (`0.030534` default / `0.030194` XGB-defaults) and `stochastic` 64-bin (`0.030393`) both scored below `stoch4` (`0.031029`), consistent with the 1.1 v5 `fixedpoint` numbers, whereas in the `colsample=1.0` control `fixedpoint` 64-bin (`0.023167`) slightly exceeded `noquant` (`0.023083`) and roughly tied XGBoost (`0.023186`). For Numerai workloads, `quant_mode="stochastic"` (4-bin default) gives the strongest speed/quality tradeoff, with `quant_mode="none"` (`lambda_l2=1.0`) as a close full-precision alternative.

## Reproduction

```bash
export FALCATA_BENCH_ROOT=/path/to/bench

# Falcata (19 runs)
$FALCATA_BENCH_ROOT/env-falcata/bin/python benchmarks/numerai_quality_ablation.py \
    --library falcata --out-json numerai_ablation_falcata.json

# XGBoost (10 runs)
$FALCATA_BENCH_ROOT/env-competitors/bin/python benchmarks/numerai_quality_ablation.py \
    --library xgboost --out-json numerai_ablation_xgboost.json
```
