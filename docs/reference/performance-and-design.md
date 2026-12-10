# Performance & Design Notes

Falcata is developed with strict performance gates, bit-identity verification, and published benchmark methodology. This page summarizes headline results and links directly to the in-repo engineering documents.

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
- [`docs/design/cuda-metadata-compatibility.md`](https://github.com/MechaFauna-ai/Falcata/blob/master/docs/design/cuda-metadata-compatibility.md) — CUDA metadata compatibility notes.

### Release PR Audits
- [`docs/release-notes/1.3.0-pr-audit.csv`](https://github.com/MechaFauna-ai/Falcata/blob/master/docs/release-notes/1.3.0-pr-audit.csv) — Every PR in 1.3.0 classified by model-change impact.
- [`docs/release-notes/1.2.0-pr-audit.csv`](https://github.com/MechaFauna-ai/Falcata/blob/master/docs/release-notes/1.2.0-pr-audit.csv) — Every PR in 1.2.0 classified by model-change impact.
