# Falcata GPU benchmark suite

Reproducible comparison of **Falcata** (this repo, `device_type=cuda`) against
**upstream LightGBM** (CUDA build), **XGBoost** (`device=cuda`,
`tree_method=hist`) and **CatBoost** (`task_type=GPU`) — training speed *and*
model quality on a single GPU.

## Datasets

The classic GBDT speed suite (NVIDIA gbm-bench lineage) plus Numerai:

| dataset | shape | task | split |
|---|---|---|---|
| fraud (OpenML creditcard) | 285K × 29 | binary, imbalanced | stratified 20% |
| covtype (UCI) | 581K × 54 | 7-class | stratified 20% |
| year (UCI YearPredictionMSD) | 515K × 90 | regression | canonical last 51,630 |
| higgs (UCI) | 11M × 28 | binary | canonical last 500K |
| epsilon (LIBSVM) | 500K × 2000 | binary | official train/test |
| airline (Ikonomovska) | 115M × 13 | binary (ArrDelay>0) | random 20%, seed 42 |
| airline-cat | as airline | binary | as airline |
| numerai (v5 "all data", optional) | 6.8M × 3,555 | regression + era metrics | last 200 eras, 10-era embargo |

`airline-cat` is the same data as `airline`, but `UniqueCarrier`/`Origin`/`Dest`
are declared **categorical** instead of being read as ordered integers, so the
engines take their categorical split paths. Origin/Dest carry ~300 airports
each, past the suite-wide 255-bin budget, so they are recoded by descending
train-set frequency with the tail beyond the top 254 collapsed into one rare
bucket (ranking uses the train split only).

All datasets are cached as float32 arrays so every library trains from
identical bits. Numerai requires the v5 training parquet (get it with
`numerapi`) via the `NUMERAI_PARQUET` env var; its quality metrics are the
official Numerai correlation (rank → gaussianize → power 1.5 → Pearson),
per-era mean/std/Sharpe and max drawdown.

## Run matrix

Ten library configs:

| config | what it is |
|---|---|
| `falcata-stoch` | Falcata, `quant_mode=stochastic` (the default) |
| `falcata-fixed` | Falcata, `quant_mode=fixedpoint` |
| `falcata-noquant` | Falcata, `quant_mode=none` (full-precision gradients) |
| `falcata-stoch64` | stochastic rounding at fixedpoint's 64-bin budget; isolates the rounding scheme from the bin count (`numerai-deep` only) |
| `lightgbm` | upstream LightGBM, CUDA backend |
| `lightgbm-quant` | upstream + `use_quantized_grad` |
| `lightgbm-ocl` | upstream, legacy OpenCL backend — the reference wherever its CUDA backend crashes |
| `xgboost` | `device=cuda`, `tree_method=hist`, depth-wise |
| `xgboost-lossguide` | same, `grow_policy=lossguide` with the LightGBM family's `(num_leaves, max_depth)` pair — the leaf-wise apples-to-apples cell |
| `catboost` | `task_type=GPU`, symmetric trees |

across the hyperparameter regimes (gbm-bench convention: 500 rounds, lr 0.1,
255 bins):

- **shallow**: depth 6 / 63 leaves
- **deep**: depth 10 / 1023 leaves
- **numerai**: Numerai's `hello_numerai` notebook model (2000 trees, lr 0.01, depth 5, 32 leaves, colsample 0.1). 32 = 2^max_depth, matching the convention in Numerai's documented parameter sets; the notebook itself writes 2^5−1 = 31 (see common.py)
- **numerai-deep**: Numerai's published [`deep_lgbm_params`](https://docs.numer.ai/numerai-tournament/models#deep-lgbm-params), the v5 benchmark-model parameters (30k trees, lr 0.001, depth 10, 1024 leaves, colsample 0.1, min_data 10k)
- **numerai-leaf**: ours, not Numerai's — numerai-deep with the depth cap lifted, so the 1024-leaf budget is what binds (min_data 1000)

Structural caveat: the LightGBM family grows leaf-wise (`num_leaves` +
`max_depth` cap), XGBoost depth-wise (`max_depth`), CatBoost symmetric
(`depth`) — the regimes align the tree budget, not the tree shape.

**Check every engine's defaults before comparing engines.** Any parameter a
regime leaves unset takes that engine's own default, and the engines disagree
on settings that change model quality:

| setting | Falcata | LightGBM | XGBoost | CatBoost |
|---|---|---|---|---|
| L2 leaf penalty | `lambda_l2=0` | `lambda_l2=0` | `lambda=1` | `l2_leaf_reg=3` |
| minimum leaf size | `min_data_in_leaf=20`, `min_sum_hessian_in_leaf=1e-3` | same as Falcata | `min_child_weight=1` (Hessian sum; equals a row count only for squared error) | `min_data_in_leaf=1` (Depthwise/Lossguide only; ignored by default `SymmetricTree`) |

These are not small. In the
[Numerai ablation](../docs/2026-12-11_numerai-quality-ablation-vs-xgboost.md),
the Falcata `noquant` vs. XGBoost 3-seed mean gap is 0.00049 on Falcata's
defaults but 0.00027 on XGBoost's — aligning just these two shifts the measured
gap by ~0.0002, on the same order as the cross-library differences being
studied. So before any cross-library comparison, set them explicitly for every
engine that honours them (or dump each engine's resolved config — the
`parameters:` section of `Booster.model_to_string()` for Falcata/LightGBM,
`Booster.save_config()` for XGBoost, and `get_all_params()` for CatBoost), diff
the configs, and record them with the results. A quality gap is not a finding
until the configs have been compared.

The gbm-bench convention this suite follows does not align L2, so every number
in `docs/performance.md` is measured on each engine's own default.
`bench.py --align-l2` sets the L2 penalty to 1.0 for Falcata, LightGBM, XGBoost
and CatBoost alike for the stricter comparison. It does not touch minimum leaf
size: `numerai-deep` (`min_data: 10000`) and `numerai-leaf` (`min_data: 1000`)
already set leaf size explicitly, while `shallow`, `deep`, and `numerai` leave
it unset. On those unset regimes, you can pass `--set min_data=N` to align
squared-error regression/Numerai leaf sizes across Falcata, LightGBM, and
XGBoost (note that for classification log loss XGBoost's `min_child_weight` is
a Hessian sum rather than a row count — per-row Hessian $p(1-p) \le 0.25$ for
binary and $2p(1-p) \le 0.5$ for multiclass — and CatBoost ignores
`min_data_in_leaf` under its default `SymmetricTree` growth policy). Results
from `--align-l2` or non-default `--set` runs will **not** match
`docs/performance.md` (`--set` runs are stamped with an `overrides` field).

Each cell runs 1 discarded warmup + 3 timed repeats (median reported) + 1
`curve` run that evaluates the held-out set periodically for time-to-quality
plots. The two 30k-round Numerai regimes run a single timed cell instead —
repeats there cost days. Every run is an isolated subprocess; peak GPU memory
and host RSS are polled throughout. See the docstring in `bench.py` for exact
timing semantics.

A run whose held-out quality fails a sanity floor is recorded with status
`insane` rather than `ok`, so a model that trained fast by learning nothing can
never enter the speed tables.

**Timings are only as quiet as the machine.** Contention on the host moved
medians by 18–55% in our own measurements, which is larger than most of the
effects being measured. Run the suite on an otherwise idle box.

## Comparing against other AutoML systems

Any table, plot or sentence that ranks Falcata against AutoGluon, FLAML or another AutoML system follows these rules.
`fair_comparison.py` enforces the ones marked **(checked)**: its report refuses to put runs that break them in one table.

1. **Same goal (checked).** Every system optimises the metric it is ranked by. A second metric is a second contest, with
   its own runs. Never rank by PR-AUC when one system was told to optimise log loss.
2. **Same budget (checked).** The same time limit, CPU threads and GPU access for every system. Report the time used too.
3. **Same data (checked).** The same datasets and splits, with at least 3 splits per dataset (`--split-seed`).
4. **Recorded versions (checked).** Every result file stores the version of the system that produced it.
5. **Held-out datasets.** Freeze Falcata first, then compare on datasets nobody tuned it on. Results on datasets used
   during development are for spotting regressions. If they are published, say that Falcata was tuned on them.
6. **Uncertainty.** Publish wins and losses and the 95% interval next to every mean. Write "beats" only when the interval
   excludes zero (`clear? yes`). Otherwise write "level with".
7. **Defaults for everyone.** Use each system's own preset, and do not tune Falcata's settings for the benchmark.
8. **Fully working (checked for AutoGluon).** AutoML systems skip a model that crashes (missing package, version clash)
   and still exit cleanly. Install every optional model (`pip install "autogluon.tabular[tabarena]"`), and do one
   untimed run first so that model weights are not downloaded inside the time limit. AutoGluon 1.6.4's FastAI model
   crashes with `plum-dispatch` 2.10 and later; 2.9.0 works.

Why: the first Falcata 1.5 imbalanced table said `DiverseEnsemble` beat AutoGluon `best_quality` by 0.0005 to 0.0007 mean
PR-AUC. Falcata had selected its models on PR-AUC while AutoGluon and FLAML had selected on log loss, FLAML had half
the time, only Falcata used the GPU, there was one split per dataset, and Falcata's presets had been tuned on the same ten
test sets. The claim was withdrawn before release.

`imbalanced_vs_automl.py` follows these rules. Run one job per (dataset, arm, split), then build the table:

```bash
python benchmarks/imbalanced_vs_automl.py --metric pr_auc --dataset isolet --arm autogluon_best --split-seed 0 --out OUT
python benchmarks/imbalanced_vs_automl.py --metric pr_auc --report --group held_out --baseline autogluon_best --out OUT
```

To compare another system, add its name for each metric to `METRICS` in `fair_comparison.py` and an arm to the script.

## Reproducing

```bash
# 1. build both environments (needs CUDA toolkit + driver, cmake, compiler)
./benchmarks/setup_envs.sh

# 2. download + preprocess datasets (largest: airline ~6GB download, ~30GB RAM)
./benchmarks/workspace/env-competitors/bin/python benchmarks/datasets.py all
NUMERAI_PARQUET=/path/to/v5_all_data.parquet \
  ./benchmarks/workspace/env-competitors/bin/python benchmarks/datasets.py numerai   # optional

# 3. run the matrix (resumable — interrupt and relaunch freely)
python3 benchmarks/orchestrate.py

# 4. aggregate results into workspace/report/REPORT.md + charts
./benchmarks/workspace/env-competitors/bin/python benchmarks/report.py
```

To reproduce one cell rather than the matrix, call `bench.py` directly with the
venv that owns the library:

```bash
export FALCATA_BENCH_ROOT=/big/disk/falcata-bench
$FALCATA_BENCH_ROOT/env-falcata/bin/python benchmarks/bench.py \
    --library falcata-stoch --dataset covtype --regime deep --kind timed1
$FALCATA_BENCH_ROOT/env-competitors/bin/python benchmarks/bench.py \
    --library xgboost --dataset covtype --regime deep --kind timed1
```

Each call appends one JSON record to `<workspace>/results/runs.jsonl` and
prints it. `--regime smoke` (10 trees) is the fastest way to confirm all four
engines really are on the GPU before committing to a long run.

Everything lands under `benchmarks/workspace/` (override with
`FALCATA_BENCH_ROOT`; point it at a big disk — the full cache is ~200GB).
`FALCATA_CUDA_ARCHS` overrides
`CMAKE_CUDA_ARCHITECTURES` (default `native`; e.g. `120-real;120-virtual` for
Blackwell). Expect ~25GB of downloads and, with all datasets, a day-plus of
GPU time for the full matrix; `--only fraud,covtype,year` gives a quick
signal in under an hour.

## Native int8 ingestion (optional, Falcata-only)

The matrix feeds every library identical float32 bits, so Falcata's native
small-int path (int8/int16 matrices pass zero-copy through the C API and are
binned via per-column LUTs — bins byte-identical to the float path) is
measured separately:

```bash
./benchmarks/workspace/env-competitors/bin/python benchmarks/datasets.py numerai-int8
./benchmarks/workspace/env-falcata/bin/python benchmarks/ingest_bench.py
```

Reference (RTX 5090, commit 9c0f5ffa, medians of 3): construct 38.9s (f32-fed)
vs **15.8s** (int8-fed), peak host RSS 86.4GB vs **43.9GB**; Booster create and
per-tree times identical, models md5-identical.

## Feature attribution (leave-one-out ablation)

`ablation.py` measures what each `cuda_plan` key buys: for each (dataset,
regime) cell it runs the full auto plan, then flips every key off (or on, for
default-off keys) one at a time, reporting the throughput delta per key and
verifying the bit-identity contract — identity-key flips must reproduce the
baseline tree md5 exactly (a mismatch is flagged as a correctness bug);
growth/tie-break keys are judged on quality delta instead.

```bash
benchmarks/ablation.py --list                 # show the cells
benchmarks/ablation.py                        # full sweep (JSONL + tables)
benchmarks/ablation.py --cells covtype-deep-quant numerai-deep-quant
```

## Numerai quality-gap ablation vs. XGBoost

`numerai_quality_ablation.py` runs a controlled multi-seed and zero-sampling
(`colsample=1.0`) ablation comparing Falcata (`none`, `stochastic` 4-bin /
64-bin, `quant_train_renew_leaf`, `fixedpoint` 64-bin) against XGBoost
(`tree_method=hist`, depth-wise and `lossguide`) across aligned and default
`lambda_l2` / `min_data_in_leaf` settings on the shared float32 Numerai cache:

```bash
$FALCATA_BENCH_ROOT/env-falcata/bin/python benchmarks/numerai_quality_ablation.py --library falcata
$FALCATA_BENCH_ROOT/env-competitors/bin/python benchmarks/numerai_quality_ablation.py --library xgboost
```

See the dated RTX 5090 Numerai v6.0 report and raw records in
[`docs/2026-12-11_numerai-quality-ablation-vs-xgboost.md`](../docs/2026-12-11_numerai-quality-ablation-vs-xgboost.md)
and [`docs/2026-12-11_numerai-quality-ablation-vs-xgboost.json`](../docs/2026-12-11_numerai-quality-ablation-vs-xgboost.json).
