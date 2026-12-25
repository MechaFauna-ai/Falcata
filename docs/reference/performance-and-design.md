# Performance & Design Notes

Falcata is developed with strict performance gates, bit-identity verification, and published benchmark methodology. This page summarizes headline results and links directly to the in-repo engineering documents.

---

## Headline Benchmarks (Falcata 1.5.0)

- **TabArena-Lite 51-dataset AutoML benchmark (`r0f0`, 1× NVIDIA RTX 5090, 0% imputed)**:
  - `DiverseEnsemble` (`preset="max"`) reaches **1458 Elo** (**50.5 s/1K** median train, **0.107 s/1K** median predict), beating RealMLP (1425 Elo, 2,792 s/1K), TabM-A (1408 Elo, 6,016 s/1K), CatBoost tuned+ensembled on **72.5%** (37/51), XGBoost tuned+ensembled on **76.5%** (39/51), LightGBM tuned+ensembled on **66.7%** (34/51), and TabM tuned+ensembled on **52.9%** (27/51).
  - Pure-tree `preset="standard"` breaks **1403 Elo** in **13.9 s/1K** median train and **0.035 s/1K** median predict (beating CatBoost tuned+ensembled on **58.8%**, 30/51), while pure-tree `preset="fast"` reaches **1367 Elo** in **4.7 s/1K** train and **0.019 s/1K** predict.
- **Imbalanced classification (10 datasets, `selector="pr_auc_blend"`, 240 s time limit, one split each)**:
  - Pure-tree `preset="standard"` has a higher PR-AUC than a single 5-fold Falcata GBDT on **8 of 10** datasets (median gain 1.0%). The presets were tuned on these datasets, so this is a development result. The comparison with other AutoML systems is being rerun under the [comparison rules](https://github.com/MechaFauna-ai/Falcata/blob/master/benchmarks/README.md#comparing-against-other-automl-systems).
- **QuickScorer & AutoCompressor small-batch/wide-forest acceleration (#1028, #1029)**:
  - L1 active-feature super-tiling, adaptive L2 tree-chunking (`block_size=0` auto), and bit-exact block-parallel execution accelerate 8-thread `v-QuickScorer` on 3,000-tree ensembles by **2.1×–6.0×** at small batches (`N=1..64`) and up to **1.33×** on wide 90-feature forests (`N=1000`), while small-batch CPU calibration in `auto`/`dynamic` prevents `N=1` GPU routing regressions (up to **23×** faster `N=1`).
- **FPGA Verilog RTL export feasibility (#956)**:
  - End-to-end Yosys + nextpnr place-and-route and Verilator/Icarus simulation across XC7, ECP5, and Gowin Tang Nano 20K targets show deterministic **single-digit to tens-of-nanosecond** pipelined inference with bit-exact C++/RTL parity. See [`docs/2026-12-20_fpga-export-feasibility-report.md`](https://github.com/MechaFauna-ai/Falcata/blob/master/docs/2026-12-20_fpga-export-feasibility-report.md).

---

## Headline Benchmarks (Falcata 1.4.0)

Falcata 1.4.0 adds single-GPU pure-tree diverse ensembling (`DiverseEnsemble`) and unified C++ lossless forest compression (`falcata.compress`), alongside broad GPU/CPU speedups:

- **Pure-tree AutoML vs. SOTA AutoML (10 OpenML tabular benchmarks, exact 90:10 splits, 1× RTX 5090 vs. 24-core Intel Core Ultra 9 285K)**:
  - `DiverseEnsemble` (`automl` preset) beats a single tuned 5-fold GPU GBDT on **10/10 datasets** (-1.46% median loss) and live 24-core FLAML 2.8.0 on **8/10 datasets** (-1.64% median loss), while landing within +1.13% / +2.09% median loss of AutoGluon 1.6.3 `medium_quality` / `best_quality` — and winning outright on the largest task (539K-row `airlines`).
  - Compiled into a single self-contained native `Booster` + `.flca` archive (`9–88 MB`, **52.6× smaller** than AutoGluon `best_quality` training directories), delivering **6,705× faster `N=1` latency** (`0.039–0.815 ms`), **14,338× faster `N=64` batch latency**, and **779× faster full test-set inference** (`auto`/CUDA; **21.5× faster** even on 24-thread CPU).
- **Lossless forest compression (`compression="dynamic"`)**: Verified `< 5e-7` max abs diff across all benchmarked datasets, accelerating pure-CPU scoring up to **2.36×** via AVX2 `v-QuickScorer` and **1.26×** via per-tree `Hybrid` CPU partitioning, while shrinking `.txt → .flca` by **8.5×–13.6×** (1.18×–1.22× smaller than `.falb` on axis-aligned diverse ensembles via Painsky & Rosset entropy coding).
- **Kernel & CPU inference improvements**: Non-quantized sparse batched GPU histograms eliminate the 22.5× slowdown on sparse / `feature_fraction_bynode` workloads; RF/ERT level-wise depth capping delivers 2×–6× faster `fast` preset training; adaptive OpenMP barrier-wake probing accelerates small-batch CPU prediction by **2.1×–8.6×** on spinning OpenMP runtimes with bit-identical outputs.

See the [Falcata 1.4.0 Release Notes](../release-notes/1.4.0.md) and the full reproducible report [`docs/2026-12-13_diverse-trees-vs-sota-automl.md`](https://github.com/MechaFauna-ai/Falcata/blob/master/docs/2026-12-13_diverse-trees-vs-sota-automl.md).

---

## Headline Benchmarks (Falcata 1.3.0)

On a single **NVIDIA RTX 5090** (locked clocks, full fit from host `float32` arrays, 500 trees, up to 1,023 leaves, depth 10, 255 bins):

- **GBDT vs other GPU libraries**: Faster across all six `gbm-bench` workloads (`fraud`, `covtype`, `higgs`, `epsilon`, `year`, `airline`), by a geometric mean of:
  - **9.3×** faster than XGBoost 3.4.2 (`device=cuda`, `hist`, leaf-wise — ranging from 2.8× on `fraud` to 54× on `covtype`),
  - **26×** faster than CatBoost 1.2.10 (`task_type=GPU`, Lossguide),
  - **27×** faster than LightGBM 4.7.0 CUDA,
  - with held-out AUC / accuracy within `0.003` of XGBoost and `year` RMSE within `0.02`.
- **Large-scale wide data (Numerai, 30,000 trees, 10% column sampling)**: **245 s** vs XGBoost's **3,869 s** (~15.8× faster).
- **Random Forests (`boosting="rf"`) vs cuML 26.10**: Faster across all six `gbm-bench` workloads (1.2× on `epsilon`, 2.1× on `covtype`, 6.2× on `year`, 11.4× on `airline`, 12.0× on `fraud`, 17.5× on `higgs`), with equal or better held-out accuracy — plus native missing-value support (e.g., Numerai in 14.8 s).

See the [Falcata 1.3.0 Release Notes](../release-notes/1.3.0.md) for the complete breakdown of what landed in 1.3.0.

---

## Engineering & Design Documents in the Repository

Detailed benchmark logs, kernel-level ablations, failed optimization attempts, and architecture design specs live directly in the GitHub repository:

### Performance & Benchmarking
- [`docs/2026-12-20_fpga-export-feasibility-report.md`](https://github.com/MechaFauna-ai/Falcata/blob/master/docs/2026-12-20_fpga-export-feasibility-report.md) — Synthesis, place-and-route, resource fit, comparator sharing, and latency benchmarks for `export_fpga` across XC7, ECP5, and Gowin targets.
- [`docs/2026-12-13_diverse-trees-vs-sota-automl.md`](https://github.com/MechaFauna-ai/Falcata/blob/master/docs/2026-12-13_diverse-trees-vs-sota-automl.md) — 10-dataset 90:10 benchmark of Falcata `DiverseEnsemble` & `falcata.compress` against AutoGluon 1.6.3, FLAML 2.8.0, and AMLB 1h/4h leaderboards.
- [`docs/2026-12-13_diverse-tree-ensemble-automl-analysis.md`](https://github.com/MechaFauna-ai/Falcata/blob/master/docs/2026-12-13_diverse-tree-ensemble-automl-analysis.md) — Ablation analysis of diverse tree families, native selectors, and single-Booster compilation.
- [`docs/performance.md`](https://github.com/MechaFauna-ai/Falcata/blob/master/docs/performance.md) — End-to-end CUDA optimization diary, ablations, quantized vs non-quantized comparisons, predictor cost model calibration (section 8), Random Forest benchmarks (sections 10m/10r/10u), and vector-leaf measurements (section 11).
- [`docs/perf-dead-ends.md`](https://github.com/MechaFauna-ai/Falcata/blob/master/docs/perf-dead-ends.md) — Documented optimizations that were implemented, measured, and rejected (and why).
- [`docs/blog/falcata-1.1.md`](https://github.com/MechaFauna-ai/Falcata/blob/master/docs/blog/falcata-1.1.md) — Architecture deep dive on Falcata's GPU coordination, joint-histogram codewords, and stability.

### Architecture Design Specs
- [`docs/design/static-planner-tier0.md`](https://github.com/MechaFauna-ai/Falcata/blob/master/docs/design/static-planner-tier0.md) — Static CUDA execution planner (`cuda_plan`) design.
- [`docs/design/pack-codecs.md`](https://github.com/MechaFauna-ai/Falcata/blob/master/docs/design/pack-codecs.md) — Lossless compact-view bit-packing and mixed-radix code words.
- [`docs/design/construct-partition-reduction.md`](https://github.com/MechaFauna-ai/Falcata/blob/master/docs/design/construct-partition-reduction.md) — Histogram partition reduction architecture.
- [`docs/design/batched-forest.md`](https://github.com/MechaFauna-ai/Falcata/blob/master/docs/design/batched-forest.md) — Concurrent multi-slot CUDA Random Forest trainer (`CUDAForestTrainer`).
- [`docs/design/forest-count-histograms.md`](https://github.com/MechaFauna-ai/Falcata/blob/master/docs/design/forest-count-histograms.md) — Exact integer count histograms for non-quantized Random Forests.
- [`docs/design/multi-target-training.md`](https://github.com/MechaFauna-ai/Falcata/blob/master/docs/design/multi-target-training.md) & [`docs/design/vector-leaf-plan.md`](https://github.com/MechaFauna-ai/Falcata/blob/master/docs/design/vector-leaf-plan.md) — Shared-structure vector-leaf multi-target regression.
- [`docs/design/nccl-level-allreduce-plan.md`](https://github.com/MechaFauna-ai/Falcata/blob/master/docs/design/nccl-level-allreduce-plan.md) — Multi-GPU NCCL level all-reduce design.
- [`docs/design/binary-model-format-plan.md`](https://github.com/MechaFauna-ai/Falcata/blob/master/docs/design/binary-model-format-plan.md) — `.falb` binary model format specification.
- [`docs/design/format-compatibility.md`](https://github.com/MechaFauna-ai/Falcata/blob/master/docs/design/format-compatibility.md) — LightGBM interchange invariants and versioning rules.
- [`docs/design/fpga-export.md`](https://github.com/MechaFauna-ai/Falcata/blob/master/docs/design/fpga-export.md) — First-class FPGA Verilog-2001 RTL exporter IR, comparator sharing, pipelining, and reload architecture.
- [`docs/design/cuda-metadata-compatibility.md`](https://github.com/MechaFauna-ai/Falcata/blob/master/docs/design/cuda-metadata-compatibility.md) — CUDA metadata compatibility notes.

### Release PR Audits
- [`docs/release-notes/1.5.0-pr-audit.csv`](https://github.com/MechaFauna-ai/Falcata/blob/master/docs/release-notes/1.5.0-pr-audit.csv) — Every PR in 1.5.0 classified by model-change impact.
- [`docs/release-notes/1.4.0-pr-audit.csv`](https://github.com/MechaFauna-ai/Falcata/blob/master/docs/release-notes/1.4.0-pr-audit.csv) — Every PR in 1.4.0 classified by model-change impact.
- [`docs/release-notes/1.3.0-pr-audit.csv`](https://github.com/MechaFauna-ai/Falcata/blob/master/docs/release-notes/1.3.0-pr-audit.csv) — Every PR in 1.3.0 classified by model-change impact.
- [`docs/release-notes/1.2.0-pr-audit.csv`](https://github.com/MechaFauna-ai/Falcata/blob/master/docs/release-notes/1.2.0-pr-audit.csv) — Every PR in 1.2.0 classified by model-change impact.
