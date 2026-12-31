# What makes Falcata fast — and how we know

**Falcata 1.2** (measured 24-25 November 2026 on `efd9f502` against the v1.1.0 tag, one RTX 5090): the steady-state time
per boosting round is 11% to 71% lower on 13 of the 16 GPU workloads of the release speed matrix and not significantly
different on the other three. Of the matrix's 135 gated comparisons, 42 are significantly faster, 68 show no significant
change and 25 are inconclusive; none is a statistically significant slowdown. GPU prediction runs on Falcata's own CUDA
predictor, faster than NVIDIA FIL's default configuration on all 113 benchmark cells with device input (median 2.84x,
§8). Per-workload numbers: [Falcata 1.2 against 1.1.0](#falcata-12-against-110).

**Falcata 1.1 (measured 21 October 2026 on `1408ee79`; release candidate `49c5622a`):** the [1.1 article](blog/falcata-1.1.md)
and its [benchmark companion](blog/falcata-1.1/benchmarks.md) compare the release
candidate with the 12 October master `a65d34e8` and with the launch archive below.
The 2026-10-10 [five- versus six-state Numerai measurement](2026-10-10_numerai-six-state-throughput.md)
predates the mixed-radix pair-code view (§10g) and is dated history.

**Launch build, August 2026** (sweep of all four libraries on one RTX 5090,
7 August 2026 on `724e9358`, a few Falcata cells re-run on later pre-launch
builds): **2.4× faster than XGBoost, 14.8× faster than LightGBM, 4.8× faster
than CatBoost.** All libraries training on the same GPU (CUDA; LightGBM's
Numerai cell via OpenCL, the only backend that completed it); geometric mean of
competitor time over falcata-stochastic time across the seven deep workloads
(six for LightGBM, which has no valid fraud time). These are the values the
plot below is rendered from: the committed snapshot
`perf-plots/data/runs.jsonl`, whose covtype Falcata rows were re-run on
8 October (`0b170e0a`); the untouched August snapshot (`8c28184f`) gives 2.2× /
13.1× / 4.3×. Stochastic falcata was the fastest library on every one of the
seven workloads, but not at matched-or-better held-out quality on all of them
(footnote ⁷).

**Falcata 1.1** (measured 21 October 2026 on `1408ee79`) is 1.3–7× faster
than the launch build on the same workloads; against the August competitor
archive, which was not re-run, the same geometric means are **5.8× (XGBoost),
38× (LightGBM) and 11.6× (CatBoost)** (see the
[framework table](blog/falcata-1.1/framework-table.md)).⁷

![cross library deep](perf-plots/cross_library_deep.png)

⁷ Caveats on both headlines. LightGBM's covtype-deep cell is marked
FAIL / incomplete in the archive (accuracy .499); without it the 1.1 LightGBM
mean is 34.9×. Numerai input differs: float32 at launch, int8 for 1.1.
Quality exceptions: stochastic fraud-deep (AUC .9564 at launch, .9630 for 1.1)
and covtype-deep (accuracy .9581 in the committed snapshot's 8 October re-run
and in 1.1; the untouched August snapshot had .9649, above XGBoost) are below
XGBoost's .9747 and .9631, which
only fixed point matches; no falcata mode matches XGBoost's epsilon-deep .9440,
at launch (.9429) or for 1.1 (best .9432); 1.1's fixed-point fraud-deep model
(AUC .9774, changed by #146 and #154) is below CatBoost's .9785, as are year
and epsilon (footnote ⁴); 1.1's Numerai leaf CORR .01999 is below XGBoost's
.02012; LightGBM's higher higgs and airline AUCs are its depth-cap bug
(footnote ⁵). Taking the fastest 1.1 mode that does match, the means are 5.6×
over six workloads (XGBoost) and 11.0× over four (CatBoost).

Falcata's `quant_mode` is a user-facing dial, so the comparisons below quote
the variant that matches or beats the competitor's quality where one exists;
where none does, the footnotes say so (⁴, ⁷). Method, regimes and
reproduction steps: [How this was measured](#how-this-was-measured).

**The flagship workload — numerai (5.46M-row training split × 3,555 features;
float32 input at launch, int8 for 1.1; regimes defined under
[How this was measured](#how-this-was-measured)).** Competitor times are the
August archive in both rows; only falcata was re-measured for 1.1.

| regime | build | falcata (stoch) | XGBoost | CatBoost | upstream LightGBM |
|---|---|---|---|---|---|
| example | launch (Aug 2026) | **31 s**, corr .0194 | 286 s (9.2×), .0197 | 112 s (3.6×), .0180 | CUDA OOM; OCL broken¹ |
| example | 1.1 (21 Oct 2026) | **5.37 s**, corr .01943 | 286 s (53.3×), .01972 | 112 s (20.9×), .01800 | as launch |
| deep | launch (Aug 2026) | **12.4 min**, corr .0238 | 1 h 57 m (9.4×), .0235 | 1 h 27 m² (7.1×), .0217 | CUDA OOM; OCL 2 h 53 m (14×), .0238 |
| deep | 1.1 (21 Oct 2026) | **1.8 min** (105.8 s), corr .02385 | 1 h 57 m (66.2×), .02345 | 1 h 27 m² (49.5×), .02171 | OCL 2 h 53 m (97.9×), .02384 |
| leaf | launch (Aug 2026) | **30 min**, corr .0201 | 2 h 48 m (5.6×), .0201 | CUDA-702² | CUDA OOM |
| leaf | 1.1 (21 Oct 2026) | **4.0 min** (239.7 s), corr .01999 (below XGBoost) | 2 h 48 m (42.1×), .02012 | CUDA-702² | CUDA OOM |

¹ a display-driver update broke upstream's OpenCL path on this dataset
shape (error −9999); its one working numerai-deep run is quoted where it
exists.
² CatBoost's 30k-round cells die to the desktop display watchdog (CUDA 702);
the deep number is a successful retry, the leaf retry died again.

**Classic gbm-bench datasets, deep regime** (best sane falcata mode vs each
competitor; quality in parentheses):

Each dataset has a launch row (August 2026 sweep) and a 1.1 row (measured
21 October 2026 on `1408ee79`, from the
[framework table](blog/falcata-1.1/framework-table.md)); the competitor times
and quality are the August archive in both. Where the framework table gives
the archive's LightGBM quality as a range (higgs .8499–.8505, covtype
.4461–.5346), the launch rows quote the upper end and the 1.1 rows the
framework table's headline value (.8499, .4990).

| dataset | build | falcata | vs XGBoost | vs upstream LightGBM (CUDA) | vs CatBoost |
|---|---|---|---|---|---|
| fraud (fixed) | launch (Aug 2026) | 0.56 s, AUC .9846 | 0.93× (.9747) | diverged³ | 10.5× (.9785) |
| fraud (fixed) | 1.1 (21 Oct 2026) | 0.323 s, AUC .9774 | 1.60× (.9747) | diverged³ | 18.1× (.9785⁴) |
| covtype (fixed) | launch (Aug 2026) | 5.7 s, acc .969⁶ | 1.5× (.963) | 21× (acc .535³) | 1.7× (.918) |
| covtype (fixed) | 1.1 (21 Oct 2026) | 2.060 s, acc .9687 | 4.22× (.9631) | 57.1× (acc .499, FAIL / incomplete³) | 4.74× (.9177) |
| year (fixed) | launch (Aug 2026) | 2.0 s, RMSE 8.97 | 2.9× (9.01) | 30× (9.03) | 2.7× (8.93⁴) |
| year (fixed) | 1.1 (21 Oct 2026) | 0.706 s, RMSE 8.971 | 8.20× (9.009) | 86.1× (9.031) | 7.71× (8.931⁴) |
| higgs (stoch) | launch (Aug 2026) | 4.2 s, AUC .8489 | 2.3× (.8484) | 12× (.8505⁵) | 4.6× (.8373) |
| higgs (stoch) | 1.1 (21 Oct 2026) | 2.101 s, AUC .8486 | 4.61× (.8484) | 24.6× (.8499⁵) | 9.20× (.8374) |
| epsilon (fixed) | launch (Aug 2026) | 39 s, AUC .9429 | 1.3× (.9440⁴) | 12× (.9432) | 2.6× (.9507⁴) |
| epsilon (fixed) | 1.1 (21 Oct 2026) | 10.373 s, AUC .9432 | 5.04× (.9440⁴) | 44.6× (.9432) | 9.78× (.9508⁴) |
| airline (stoch) | launch (Aug 2026) | 30 s, AUC .8640 | 1.3× (.8633) | 3.9× (.8782⁵) | 4.7× (.8223) |
| airline (stoch) | 1.1 (21 Oct 2026) | 22.098 s, AUC .8641 | 1.80× (.8633) | 5.20× (.8782⁵) | 6.26× (.8222) |

³ upstream's CUDA learner produced diverged/garbage models on those cells.
⁶ covtype fixedpoint quality is the ridge build's (PR #68: a four-quanta
hessian ridge for fixedpoint training with per-row hessians). The sweep's
.971 came from a robust-scale guard that misfired on softmax and clipped the
rare-class gradients; without that accident the cell collapses to .88 (and
the full-precision CPU reference to .89), so .969 is the honest figure. The
launch timing column stays the August sweep's 5.7 s; the ridge does not change
speed. (The committed plot snapshot holds the 8 October re-run on `0b170e0a`,
2.80 s.)
⁴ CatBoost reaches slightly better endpoint quality on year and epsilon at
2.6–2.7× the time at launch (7.7–9.8× for 1.1); falcata-noquant closes most of
the year gap. Since #146 and #154 changed the fixed-point fraud-deep model,
CatBoost's fraud AUC (.9785) is also above 1.1's .9774. XGBoost's epsilon-deep
AUC (.9440) was never matched either: launch .9429, 1.1 at best .9432 (fixed
point). On epsilon,
most of CatBoost's lead is default regularization, not the algorithm: the
regimes run each engine's default L2, and CatBoost ships `l2_leaf_reg=3`
where the LightGBM family ships 0. Sweeping L2 on epsilon-deep (August 2026
build) closes the gap from .0079 to .0015 (falcata .9499 at `lambda_l2=300` in 42 s vs
CatBoost's plateau .9514 at 109 s; XGBoost tracks falcata within .0006 at
every L2). The residual .0015 is the oblivious-tree structure itself —
CatBoost gains almost nothing from extra L2 because its level-wide shared
splits already are the constraint. Reproduce with `bench.py --set l2=N`.
⁵ upstream's higher AUC here is its `max_depth` bug: its CUDA learner does
not enforce the depth cap (measured depth 14.7 avg / 20 max under
`max_depth=6`), so those cells train much bigger trees than configured. At
equal semantics falcata matches it to the 5th decimal (see ROADMAP,
upstream-bugs).

**Time-to-quality** (launch build, August 2026) — the whole quality-vs-time
frontier, not just endpoints (falcata reaches every intermediate quality level
first on both):

![time to quality](perf-plots/time_to_quality.png)

Two endpoints on this chart need reading carefully, and neither changes the
frontier claim above — reaching each quality level first is a separate
statement from where the curves stop.

*Upstream ends above falcata on higgs* (.8505 vs .8485). That is the
`max_depth` bug of footnote ⁵: the deep regime asks for 1023 leaves inside
depth 10, and upstream's CUDA learner places them wherever gain is best, so it
trains a deeper, more expressive model than the one configured — which is also
why its curve sits so far right. Given the same semantics (`max_depth=-1`)
falcata matches it to the 5th decimal at 1.7–3.7× the speed (August 2026 build).

*XGBoost and CatBoost end above falcata on epsilon*, and that is real but
smaller than it looks: footnote ⁴ quantifies it with an L2 sweep — at matched
regularization the CatBoost lead shrinks from .0079 to .0015, the residual
being its oblivious-tree structure. It is a cross-family difference rather
than a falcata regression: at launch `falcata-noquant` landed at .94307 against
upstream LightGBM's .94320, so the two implementations of the same algorithm
agree to 1e-4, and quantization cost a further ~4e-4 (§5); 1.1's epsilon-deep
endpoints are .9430 (non-quantized), .9424 (stochastic) and .9432 (fixed
point). The frontier claim is
about reaching each quality level first, which falcata does up to the point
where its curves end.

**Resources** (launch build, August 2026) — falcata's 4-bit rowdata + compact
view keep it the smallest or tied-smallest footprint of the CUDA libraries,
where CatBoost pre-allocates the whole card. (The asterisked OpenCL bar is
smaller only because that backend keeps the training data host-side — the same
reason it was 14× slower than the launch build on Numerai deep, 97.9× slower
than 1.1):

![gpu memory](perf-plots/gpu_memory.png)

**Archived competitor failure ledger** (all recorded per-cell in the launch
benchmark report): upstream LightGBM 4.7.0's CUDA backend OOMs on every numerai
regime, diverges on fraud-deep, and produces a low-quality covtype-deep model;
its quantized mode is 0-for-sweep (CUDA crashes on higgs/airline, invalid
models elsewhere); its OpenCL fallback lost most datasets to a
display-driver regression. CatBoost's 30k-round cells fight the display watchdog (CUDA
702). Falcata's own airline fixedpoint cells run at the auto-clamped 23
bins — the int32 histogram guard bounds the bin count on 92M rows (§5).

### Classification Newton-step stability

The historical unbounded, non-quantized deep recipe also collapses in Falcata
on CPU and FP64 CUDA, and in upstream LightGBM on CPU. Recomputing gradients
and Hessians from the actual rows of failing leaves reproduces the enormous
outputs: on fraud at iteration 2, `G=27.9989`, `H=0.00112228` gives the stored
update of approximately `-2494.82` after the `0.1` learning rate. The Newton
formula `-G / (H + lambda_l2)` becomes unsafe when confident classification
predictions have tiny curvature. Additional floating-point precision does not
make that step appropriate.

Falcata now defaults to `max_delta_step=-1` (automatic). For non-quantized binary, softmax
multiclass and one-vs-all classification with GBDT (including GOSS) or DART,
it bounds the learned score update in constant-leaf trees to one unit, scaled by `sigmoid` for binary
and OVA. The initial class-prior offset is excluded. Existing constrained
leaf-output and split-gain math applies the policy on CPU and CUDA; partial
learning-rate resets recompute the raw cap, and model serialization preserves
the automatic policy. Fitted linear leaf predictions are not bounded by this constant-output limit.
Quantized training, regression, custom objectives and random forests remain
unconstrained. Explicit `0` restores historical behavior; positive values keep
their existing manual raw-output-cap meaning.

Single-seed validation on the cached stratified splits, 500 rounds, learning
rate `0.1`, depth `10`, 1023 leaves, 255 bins, no sampling and zero L2
(12 October 2026, before #122 and #154 changed the non-quantized CUDA models;
the release candidate's 20-seed ranges are in
[stability.md](blog/falcata-1.1/stability.md), e.g. FP64 CUDA fraud AUC
0.9697–0.9850 and covtype accuracy 0.9694–0.9704):

| backend (non-quantized) | fraud raw-score AUC | covtype accuracy | covtype logloss |
|---|---:|---:|---:|
| CPU, automatic step limit | 0.97481 | 0.96991 | 0.08894 |
| FP64 CUDA, automatic step limit | 0.97560 | 0.96932 | 0.08943 |

These are stability checks, not a replacement for the repeated performance
sweep above. Large steps can be reduced and more rounds may be needed; this
bounded update does not guarantee monotonically decreasing loss. It changes
non-quantized classification models and can change split ties even when the cap is inactive.

The [broader stability report](blog/falcata-1.1/stability.md) extends this
single-seed check to 66 guarded CPU configurations plus eight tiny-leaf seed cases
(12 October, all 500 rounds) and 66 FP64 CUDA configurations, rerun on the 1.1
release candidate because the deterministic non-quantized construct (§10v) and the
bundled-column sampling fix change those models. The CPU half was also repeated
on `1408ee79` (21 October): 74 of 74 cases passed and 2 of 2 uncapped controls
reproduced. Uncapped controls
reproduce runaway margins. The sweep also exposed two separate CPU empty-child
assertions; PR #93 fixes them by checking the actual partition before committing
a split. Per-case native hashes distinguish the original sweep, fix reruns and
final-build regression checks. These are quality/stability results, not new
performance measurements.

Historical benchmark reproduction therefore requires explicit
`--set max_delta_step=0`; new benchmark runs must record their step policy.

## Falcata 1.2 against 1.1.0

The 1.2.0 release speed matrix: master `efd9f502` against the v1.1.0 tag (`4e532f2f`), both installed from their wheels,
on one RTX 5090, each run a fresh process that builds the Dataset, trains the cell's rounds and predicts its test rows,
the two builds interleaved; 6 pairs per workload (24 for the first and third production fits). Each value is the change
in time, 1.2.0 against 1.1.0, as the geometric mean of the paired ratios (negative is faster). **Bold**: faster,
significant after a Holm adjustment over all 135 gated tests. Plain: no significant change. *Italic*: inconclusive, a
geometric mean of paired ratios of +3% or more that is not significant; none of these has its 95% interval wholly above
zero.

- *iteration*: the steady-state time per boosting round;
- *time to first tree*: Dataset construction, Booster creation and round 0;
- *full fit*: Dataset construction, Booster creation and every round of the cell;
- *prediction*: `predict` of the test rows from a numpy array with `device=None` (1.1.0 predicted them on the CPU;
  1.2.0 uses the GPU where its cost estimate expects it to win, §8).

Startup is judged by the cumulative times. The stages inside them can move work between each other: on the 6,460-column
production fit, 1.2.0 spends less time in Booster creation and more in round 0. The two together are an estimated 16.2%
faster (unadjusted 95% interval -26.8% to -4.0%), but that is not significant after the Holm adjustment, so the gate's
verdict for them is no significant change; the fit's time to first tree and full fit are significantly faster.

| workload (rounds) | iteration | time to first tree | full fit | prediction |
|---|---:|---:|---:|---:|
| year shallow, fp32 (regression, 63 leaves / depth 6) (100) | **-30.0%** | -16.4% | -19.5% | -11.3% |
| covtype deep, quantized (7 classes, 1023 / 10) (100) | **-11.3%** | -4.7% | -8.6% | **-91.1%** |
| covtype shallow, non-quantized (7 classes, 63 / 6) (100) | **-28.7%** | +2.8% | **-16.2%** | **-74.8%** |
| Numerai example, quantized (32 / 5, `feature_fraction` 0.1) (100) | -0.3% | -0.5% | -0.7% | *+10.8%* |
| Numerai, non-quantized fp32 (32 / 5, 0.1) (100) | **-12.5%** | +1.2% | -2.2% | -2.9% |
| Numerai h60, sparse (250 / 12, 5 bins) (60) | +0.5% | -2.5% | -1.7% | not measured |
| higgs deep, quantized (1023 / 10) (100) | -7.2% | -10.4% | -12.8% | **-83.4%** |
| fraud deep (1023 / 10) (200) | **-23.2%** | *+7.5%* | -11.9% | *+7.7%* |
| synthetic 727,000 x 2,568, 5 classes (40) | **-71.0%** | *+12.7%* | -25.0% | *+20.0%* |
| synthetic 735,000 x 2,000, 9 classes (30) | **-53.3%** | *+30.6%* | -9.0% | *+32.0%* |
| synthetic 693,000 x 222, 16 classes (30) | **-47.3%** | *+10.0%* | -25.0% | **-73.2%** |
| synthetic 704,000 x 63, 3 classes (150) | **-42.3%** | -10.9% | **-26.1%** | -55.4% |
| synthetic 178,000 x 122, 5 classes (100) | **-13.8%** | -1.7% | -6.3% | **-66.4%** |
| production 67,753 x 6,460, 6 classes (300) | **-13.9%** | **-39.4%** | **-33.3%** | -8.2% |
| production 124,609 x 222, 16 classes (300) | **-13.7%** | -17.4% | **-13.7%** | **-94.6%** |
| production 129,813 x 63, 3 classes (300) | **-18.5%** | -19.6% | **-20.3%** | **-60.9%** |
| covtype shallow on the CPU (63 / 6) (50) | *+7.1%* | -9.1% | *+6.6%* | -55.5% |

The host CPUs were busy with other builds while the matrix ran, so its host-side stages (construction, prediction,
startup, training on the CPU) were about three times noisier than in the release candidate's run, which is why 25 values
are inconclusive (10 in that run), while the GPU-bound iteration times stayed tight. A second run of the five noisiest
workloads with 12 pairs (the first, second and third synthetic fits, Numerai example and fraud deep) found no
significant change or a speedup in prediction and time to first tree, except time to first tree on the 2,568- and
222-column synthetic fits: 5.3% and 4.4% slower as geometric means of paired ratios, inconclusive after Holm adjustment.
Dataset construction on those two fits was 6.1% and 7.5% slower than 1.1.0's in that run, also as geometric means of
paired ratios (unadjusted 95% intervals -2.9% to +15.9% and +0.6% to +14.8%), and also inconclusive after Holm
adjustment. A follow-up on a quieter host found no significant change in Dataset construction: on the 2,568-column
fit +2.1% (-5.5% to +10.3%, 15 pairs, the quietest of three runs), on the 222-column fit +1.9% (-4.6% to +8.8%, 42
pairs pooled over the runs). The code they run in construction is the same as in the release candidate, which measured
+2.3% on the 222-column fit in a quieter window.

Memory (medians of each run's peak, in GiB): training wide data needs less device memory: the peak falls from 9.45 to
4.14 GiB on the 2,568-column synthetic fit, from 6.35 to 3.56 GiB on the 2,000-column one and from 4.18 to 1.66 GiB on
the 6,460-column production fit, whose host peak, reached in Dataset construction, falls from 11.17 to 7.36 GiB. No
other peak is more than 0.15 GiB above 1.1.0's except Numerai example's host peak (36.73 against 35.90 GiB, +2%).

---

## How this was measured

Two instruments, both shipped in this repository:

- **The cross-library sweep** ([`benchmarks/`](../benchmarks/README.md)) —
  falcata against upstream LightGBM, XGBoost and CatBoost on the gbm-bench
  datasets plus the real numerai workload: 628 records in the committed
  snapshot (`perf-plots/data/runs.jsonl`), medians of 3
  where affordable, every failure recorded rather than averaged away.
- **Leave-one-out ablation** (`benchmarks/ablation.py`) — train with the full
  auto plan, then turn each feature off one at a time. "+300%" below means
  *turning the feature off makes training 4× slower*, i.e. the feature is worth
  4×. Because every mechanical feature is required to produce bit-identical
  models, the ablation doubles as a correctness gate. The figures quoted in
  §1–§4 are the 1.1 battery, measured 21 Oct 2026 on `a82336d8`
  (`benchmarks/ablation_2026-10-21.txt`): 97 keys on seven cells and the 47
  keys that apply on numerai-deep, 73 min of GPU time (the August 2026 battery,
  `benchmarks/ablation_2026-08-09.txt`, had 19 keys and took 13.6 min; the
  plots in §1–§4 still render the August battery). No identity key changes a
  model when flipped. The numerai-deep cell's baseline run, the first run in
  the cell, came out 7% slow (1.792 s against a 1.675 s median over 38
  no-effect keys), so its percentages below are corrected for that, and its
  raw −7% readings on keys with no effect are zero, not speedups.

Datasets: **covtype** (581k×54, 7-class), **year** (515k×90 regression),
**fraud** (285k×28, imbalanced binary), **higgs** (11M×28 binary), **epsilon**
(500k×2000 binary), **airline** (115M×13 binary), **numerai** (5.46M-row
training split × 3,555 features, regression, the production workload; float32
input at launch, int8 for 1.1).

Every cell is one of five **regimes** — the exact training configuration behind
shorthand like "deep" or "30k trees":

| regime | trees | learning rate | leaves / depth | extras |
|---|---|---|---|---|
| shallow | 500 | 0.1 | 63 / 6 | gbm-bench convention, `max_bin` 255 |
| deep | 500 | 0.1 | 1023 / 10 | gbm-bench convention, `max_bin` 255 |
| numerai example | 2 000 | 0.01 | 32 / 5 | `colsample_bytree` 0.1 |
| numerai deep | 30 000 | 0.001 | 1024 / 10 | `colsample_bytree` 0.1, `min_data_in_leaf` 10k |
| numerai leaf | 30 000 | 0.001 | 1024 / unbounded | `colsample_bytree` 0.1, `min_data_in_leaf` 1k — leaf-wise growth where the 1024-leaf budget binds (maps to lossguide on XGBoost/CatBoost) |

The numerai regimes come from Numerai, not from us, so the configuration is
public and not tuned to favour any library here. *numerai deep* is their
published `deep_lgbm_params` — the parameters behind the v5 benchmark models —
from [the Numerai docs](https://docs.numer.ai/numerai-tournament/models#deep-lgbm-params).
*numerai example* is the model in their `hello_numerai` notebook. Numerai's
own two sources disagree by one leaf here: every parameter set on the docs page
uses `num_leaves = 2**max_depth` (64 at depth 6, 1024 at depth 10), while the
notebook writes `2**5-1` = 31. We use 32 at depth 5, following the docs. *numerai leaf* is ours — the
deep parameters with the depth cap lifted, so the leaf budget is what binds.
The two 30k-tree regimes are single timed runs (repeats are unaffordable at
2–3 h per competitor cell); everything else is a median of 3.

### Reproducing any number on this page

That harness is the only copy, and it is the one that produced these numbers.
It builds the four engines into their own environments, caches every dataset as
identical float32 bits, and runs each cell in an isolated subprocess:

```bash
export FALCATA_BENCH_ROOT=/big/disk/falcata-bench   # ~200GB when fully cached
./benchmarks/setup_envs.sh                          # build all four engines
$FALCATA_BENCH_ROOT/env-competitors/bin/python benchmarks/datasets.py all
python3 benchmarks/orchestrate.py                   # resumable; --only fraud,covtype for a quick pass
python3 docs/perf-plots/generate.py                 # re-render these plots
```

Two things to know before comparing your numbers to ours. Each engine is run
on **its own default L2 leaf penalty** (they differ: 0, 1 and 3), following the
gbm-bench convention rather than aligning them — `bench.py --align-l2` does
align them and will move the quality figures. And timings need a **quiet
machine**: host contention alone moved our medians by 18–55%, which is larger
than several of the effects discussed below.

The plots are rendered from those two measured sources by
[perf-plots/generate.py](perf-plots/generate.py). Failed ideas are deliberately
not here — they live in [perf-dead-ends.md](perf-dead-ends.md); open ideas in
[../ROADMAP.md](../ROADMAP.md).

---

The rest of this document explains where that speed comes from, one feature at
a time.

## 1. Hybrid level-batched growth — the biggest single win

**The problem.** A leaf-wise GBDT learner classically grows a tree one split
at a time: build histograms for one leaf, find its best split, tell the CPU,
apply the split, repeat. On a GPU each of those steps is a separate kernel
launch plus a CPU⇄GPU synchronization. The GPU spends most of its time
waiting for the next tiny instruction rather than computing — the loop is
*latency-bound*.

**The idea.** While the leaf budget cannot yet bind, every profitable leaf
will eventually be split anyway — so the ORDER of splits doesn't change the
final tree. Falcata therefore grows whole *levels* of sibling pairs at once:
one batched histogram pass, one batched split search, one batched apply per
level. Dozens of launches and syncs collapse into three. The resulting tree
is provably identical to the leaf-wise tree (and the ablation verifies the
models match).

![how hybrid growth works](perf-plots/hybrid_growth_diagram.png)

**Measured (leave-one-out battery, 21 Oct 2026 on `a82336d8`; "what turning
it off costs"; values within ±5% are run-to-run noise; numerai-deep corrected
for its slow baseline run, see [How this was measured](#how-this-was-measured)):**

| numerai-deep | covtype-deep | numerai-example | covtype-shallow | fraud-deep | year | epsilon | higgs |
|---|---|---|---|---|---|---|---|
| +3085% | +2929% | +1828% | +878% | +703% | +580% | +205% | +194% |

The August 2026 battery on the pre-launch build had +1239% covtype-deep, +386%
fraud-deep, +382% numerai-deep, +370% covtype-shallow, +251% numerai-example,
+235% year, +80% higgs and +78% epsilon: the rest of the pipeline has since
become fast enough that the per-split launches the hybrid flow removes are a
much larger share of what remains.

Deep trees benefit most (more levels, more launches saved); higgs least (its
huge rows make each kernel long enough that launch latency matters less).

![hybrid ablation](perf-plots/hybrid_ablation.png)

(The plot is the August 2026 battery.)

Two sub-features extend the same idea (1.1 battery, 21 Oct 2026 on `a82336d8`):

(The keys `batch_kernels`, `batch_apply` and `selective` were removed in 1.2: their off values reached flows nothing
else used; the three features are always on.)

- **Batched split kernels (`batch_kernels`)** — one find/sync launch per
  level instead of per pair: +2370% numerai-deep, +1419% numerai-example,
  +710% covtype-deep, +207% fraud-deep, +190% covtype-shallow, +132% year,
  +114% epsilon, +33% higgs (August 2026: +28% to +254%).
- **Batched apply (`batch_apply`)** — the split-application phase batched the
  same way: +1627% covtype-deep, +428% covtype-shallow, +305% numerai-deep,
  +300% fraud-deep, +168% year, +148% numerai-example, +82% higgs, +12%
  epsilon (August 2026: +49% to +716%). (The batched path numbers new leaves
  level-wise, the per-split fallback in split order — equivalent trees,
  verified prediction-bit-identical, but different file md5; the ablation
  classifies it as a renumber key.)
- **Selective grow-then-prune (`selective`)** and the **speculative one-sync
  pipeline (`one_sync`)** extend level batching to budget-limited and
  non-quantized configurations; on shapes where they don't apply they cost
  nothing (1.1 battery: −2.8% to +3.2% in every cell, numerai-deep within
  noise after the baseline correction), which is exactly why they can default
  on.

  Selective is what keeps the batching exact once the budget *can* bind — the
  case the diagram above explicitly sets aside. A whole level is grown
  speculatively, the candidates are ranked by gain (which is the order leaf-wise
  would have used), and everything past the budget is collapsed again, its leaf
  ids recycled. The `numerai-leaf` regime is exactly this
  shape: 1024 leaves, unbounded depth.

  ![selective grow-then-prune](perf-plots/hybrid_selective_prune.png)

## 2. CUDA-graph level loops (`graph_loop`, removed in 1.2)

**The problem.** Even batched, each level's launch sequence is issued by the
CPU. For shallow trees the levels are so short that CPU launch overhead
returns.

**The idea, and what replaced it.** CUDA lets you record a sequence of kernel
launches once (a "graph") and replay it. The 1.0/1.1 graph level loops
captured the per-level sequence and let a device-side controller resize and
replay it (`graph_quant` for quantized trees, `graph_loop` / `graph_det` for
non-quantized ones). Both were removed in 1.2: the complete device tree
("Complete bounded device trees by default", below) runs every level on the
device for both precisions, and its levels are cached CUDA graphs too
(`device_level_graph`, section 10w). Non-quantized trees inside the graph
loop's bound train the same models on it.

**Measured before the removal (leave-one-out battery, 21 Oct 2026 on
`a82336d8`):** the non-quantized graph loop read between −2.3% and +1.0% on
every cell, inside the noise floor; the August 2026 battery's largest readings
(+9.3% covtype-deep, +4.5% numerai) were within its 12% / 5% noise bands.

## 3. Per-tree compact column view (`compact_quant`)

**The problem.** With `feature_fraction < 1`, each tree randomly samples a
subset of columns. But the bin matrix is row-major: even if a tree uses 10%
of the columns, reading a row drags the other 90% through the memory system,
because unused columns share the same cache lines.

**The idea.** Once per tree, gather ONLY the sampled columns into a dense
"compact" matrix. Histogram passes then read purely useful bytes. The gather
costs one pass; the histogram kernels run 11+ passes per tree over the
result.

**Measured (leave-one-out battery, 21 Oct 2026 on `a82336d8`):** +1987% on
numerai-deep, +1394% on numerai-example — the two feature-sampled workloads;
neutral elsewhere (it only activates when sampling is on). August 2026:
+249% and +177%. The win scales with the excluded fraction. On the numerai-deep
regime truncated to 2,000 trees (stochastic, medians of 2 interleaved
fresh-process pairs, 21 Oct 2026 on `a82336d8`) the compact view is 29.7×
faster end to end at `feature_fraction=0.1`, 4.25× at 0.3 and 2.33× at 0.6,
with the same model on and off. (July 2026, before the pair-code views of §10d
and §10g: ~3.4× at 0.1, ~1.1× at 0.6.)

![compact view ablation](perf-plots/ablation_compact_quant.png)

(The plot is the August 2026 battery.)

## 4. GPU-native ingestion (`gpu_construct`, `fast_rowdata`, `efb_precheck`, `rowdata_4bit`)

**The problem.** Before training starts, raw features must be binned and laid
out for the GPU. Upstream does this on the CPU, then uploads — minutes of
setup for large datasets (numerai Booster creation was 13.9s even after
earlier fixes, July 2026; originally far worse). Except for the `fast_rowdata`
battery figures, the figures in this subsection up to the host-array
construct below are July–August 2026 measurements on pre-launch builds.

**The ideas.**
- **`gpu_construct`**: dense binning runs on the device; CuPy /
  `__cuda_array_interface__` inputs never round-trip through host memory.
- **`fast_rowdata`**: build the row-major training matrix directly from
  column bins, skipping the CPU multi-value-bin machinery. 1.1 battery
  (21 Oct 2026 on `a82336d8`), training throughput only: +1932% on
  numerai-example, +89% epsilon, +25% fraud-deep, +21% higgs, +12% year;
  construct time is reported separately (key off: 2.30 s faster on
  numerai-example, within 0.02 s elsewhere). The August 2026 figures (+342%
  numerai-example, +49% epsilon, +39% fraud-deep, +29% year, +24% higgs)
  folded construct time into the throughput, so the two are not directly
  comparable.

  ![fast rowdata ablation](perf-plots/ablation_fast_rowdata.png)

  (The plot is the August 2026 battery.)
- **`efb_precheck`**: a cheap density check that skips Exclusive Feature
  Bundling's ~7.7s no-op search on provably-unbundlable dense data.
- **`rowdata_4bit`**: datasets whose features all fit 16 bins store two
  values per byte, halving the training matrix (numerai: 19GB → 9.5GB on the
  current cache) and the bytes every kernel reads.

What it buys on the workload ingestion was built for — the numerai matrix,
the largest in the suite (GPU ingestion is a bandwidth play, so this is
where the effect lives; on sub-GB datasets all libraries construct in
under a second and the comparison is noise):

![construct time](perf-plots/construct_time.png)

Upstream LightGBM's `Dataset` construction is CPU binning regardless of
training backend — 3.4× slower than our GPU-native construct. Catboost's
low bar is partly an accounting artifact — its Pool build is a host copy,
with quantization deferred into `fit()` where it lands in the train timer.

**Construction from host arrays: host memory, not binning (`pin_bins`, `construct_staging_pool`, `construct_h2d_overlap`).**
A construct of the Numerai benchmark split from its in-RAM int8 matrix (5.46M rows × 3,555 features, 3,525 feature
groups, 9.6 GB of 4-bit bins) took 5.6 s, with the GPU busy for 1.9 s of it (the binning kernel 1.04 s, uploads
0.84 s, downloads 0.37 s). Most of the rest was host memory management:
- **Page-locking the bins (`pin_bins`).** Every group's bin buffer came from `cudaHostAlloc`: 3,525 buffers, about
  2 s. Page-locked bins only speed up the device copies that read them. CUDAColumnData's per-column copies are skipped
  above `kCUDAPerColumnMaxBytes` (8 GB), which leaves the column-major store uploaded at the first `train()`.
  `pin_bins:auto` (the default) page-locks the bins only when groups × rows ≤ 8 GB; larger ones are pageable and
  aligned to the kernel's transparent huge page. The store upload then reads pageable memory: about +0.35 s at the
  first `train()` on Numerai. `pin_bins:always` page-locks at every size, as before.
  Huge pages are requested for these buffers only on ARM, where a GPU that shares the host's memory can use them in
  place. On x86 the request made every first touch compact memory once free memory was fragmented (Linux's default
  `defrag=madvise`).
- **A zero-filled buffer the GPU path never uses.** A 4-bit bin also allocated an odd-nibble buffer of its own size for
  the host binning path, and zero-filled it: another 9.6 GB of memset and page faults before the binner started. It is
  calloc'd now, so its zero pages arrive on first touch, and the GPU path touches none of them. The binary-file loader
  never frees it, so there it was 9.6 GB of resident zeros for the Dataset's lifetime: loading the Numerai binary
  now takes 4.4 s instead of 5.5 s and holds 11.2 GB resident instead of 18.3 GB.
- **The staging ring, page-locked per construct (`construct_staging_pool`).** The binner page-locked and freed its
  ring (2 × 512 MB in, 2 × 265 MB out) in every construct: 0.35 s. The blocks now stay in a process-wide pool (best
  fit) for the next construct, so the ring stays page-locked for the rest of the process.
- **One stream for upload and kernel (`construct_h2d_overlap`).** Each chunk's upload waited for the previous chunk's
  bin kernel. It now runs on its own stream.

| numerai53bench-construct (in-RAM int8, 5.46M × 3,555) | master | this | |
|---|---|---|---|
| construct, 2nd–4th in a process (6 interleaved pairs) | 5.72 s | 4.06 s | 1.41x [1.31, 1.52] |
| first construct in a process | 6.31 s | 4.84 s | 1.30x [1.15, 1.51] |
| construct + 500-round train (numerai53bench-deep-stoch params) | 8.49 s | 7.13 s | 1.19x [1.16, 1.22] |
| covtype-construct (581k × 54 float32), 2nd–6th / first construct | 0.135 / 0.206 s | 0.079 / 0.195 s | 1.70x / 1.06x |

Every construct saves the same binary and trains the same model as master's. Each key off restores master's handling
of that buffer. `pin_bins:always` alone keeps 1.11x and master's first `train()`. With all three keys off only the
calloc is left, and it measures 1.01x [0.95, 1.08]: the zero-fill costs construct time only once the bins are pageable
(presumably because page-locking kept the group-creation threads waiting anyway). The upload stream is worth 1.03x
[1.01, 1.04] on top of the rest.

**The int8 binning kernel's reads (`construct_tile_bin`, default on).** The bin kernel reads row-major input one
element per thread at a row stride (one thread per row pair and feature group), so on int8 input a warp fetched 32
sectors for 32 useful bytes: about 1.04 s of GPU time per Numerai construct for 19.4 GB of input. For row-major int8 /
uint8 input whose feature groups are one column each (the LUT encode), a block of 256 threads now stages 64 rows × 128
columns in shared memory with coalesced reads (a warp walks consecutive columns of one row), then encodes each
(column, row pair) from shared memory and writes the group's output exactly as the gather kernel does; other inputs keep
the gather kernel. Kernel 1.04 s → 0.04 s (the search's nsys). Same binary, key off against on, numerai53bench-construct
(in-RAM int8, 5.46M × 3,555; constructs 2-4 of each process timed, 3 interleaved pairs): 3.77 s → 3.63 s, 1.038x; the
saved binary and the 50-round model are md5-identical in every construct and to master's. Lattice: int8wide (400
columns: three full tiles and a partial one) with the key off. The tile's rows and the block's threads are keys,
`construct_tile_rows` (default 64, an even number up to 384: the tile is 128 × rows bytes of shared memory, within the
48 KB every device grants without opt-in) and `construct_tile_threads` (default 256, a power of two in [32, 1024]);
the 128 columns are not: one 128-byte line of an int8 input row, the unit the coalesced reads fetch. Every value bins
the same bytes (each (column, row pair) is encoded once, whatever the tile).

**Construction from host arrays: the host work around the binner.** A first construct in a process of epsilon
(400k × 2,000 float32, in the page cache) took 2.8-3.4 s, and the binner was 0.43 s of it: sampling took 0.9 s, bin
finding 1.1-1.5 s, and the first CUDA call, which creates the context, 0.13-0.2 s. A float matrix with a categorical
column (airline-cat, 92M × 13 float32, three categorical columns) never reached the binner at all.
- **Categorical columns of float matrices bin on the device.** The float/double kernel bins numerical columns only, so
  one categorical column sent the whole matrix to the host push loops: 2.9 s for airline-cat against 1.0 s for the
  same matrix without the categorical declaration. The kernel now looks categorical columns up in a per-column table
  holding the host `BinMapper::ValueToBin` of every category id up to the column's largest. NaN, values at or below -1,
  and ids past the table's end go to bin 0, and fractional values truncate toward zero, as on the host. Category ids
  that would need more than 2^24 table entries keep the host path.
- **Bin finding uses a radix sort.** `BinMapper::FindBin` stable-sorted each column's 200,000 sampled doubles. It
  drops NaN before the sort and the samplers leave zeros out. Without NaN and ±0, no two distinct bit patterns compare
  equal, so the ascending order is unique, and an LSD radix sort over the order-preserving 64-bit keys writes the same
  array. It skips the byte positions all keys share, which are most of them for float32-sourced and small-int data.
  If a zero does reach the sort, `std::stable_sort` runs as before. Epsilon's bin finding went from 1.1-1.5 s to
  0.6-0.7 s; Numerai's (four distinct non-zero values per column) from 0.55-0.7 s to 0.42-0.54 s.
- **The CUDA context is created while the construct samples.** The construct's first CUDA call (the page-locked bins,
  or the binner) created the context: 0.13 s on fraud, about 0.2 s on epsilon. A helper thread now creates it as the
  construct starts, overlapping sampling, bin finding and bundling. The first CUDA call of fraud's construct went from
  0.135 s to 0.068 s, epsilon's from 0.42 s to 0.19 s. Freeing epsilon's sample also became cheap (0.13-0.16 s before,
  0 after) once the context existed before the sample was allocated. The mechanism, glibc's raised mmap threshold
  after the driver's own allocations, is inferred and not measured.
- **The sampler's gathered rows are not zero-filled.** Both dense samplers copy the sampled rows into one block before
  their column passes. The block was a value-initialized `std::vector`, a single-threaded pass over n × ncol values
  that the copy then overwrote: 0.37 s for epsilon's 1.6 GB block, 0.7 s for the Numerai float32 split's 2.8 GB one.

| first construct in a process (5 interleaved pairs; numerai 3-4), exclusive GPU, inputs in the page cache | master | this | |
|---|---|---|---|
| fraud (228k × 29 float32) | 0.233 s | 0.171 s | 1.36x |
| covtype (465k × 54 float32) | 0.250 s | 0.189 s | 1.32x |
| year (464k × 90 float32) | 0.394 s | 0.265 s | 1.48x |
| higgs (10.5M × 28 float32) | 0.548 s | 0.461 s | 1.19x |
| epsilon (400k × 2,000 float32) | 2.800 s | 1.939 s | 1.44x |
| airline (92M × 13 float32) | 1.004 s | 0.887 s | 1.13x |
| airline-cat (same, 3 categorical columns) | 2.851 s | 0.890 s | 3.20x |
| numerai split, int8 (5.46M × 3,555) | 4.082 s | 3.678 s | 1.11x |
| numerai split, float32 | 8.091 s | 7.388 s | 1.10x |

These are medians. Every dataset saves the same binary as master's (saved-binary md5), the CUDA lattice passes under
`FALCATA_VERIFY=1` (which also byte-compares the device bins with the host path's), and the canonical locks hold. In
`bench.py` cells the train times did not move (epsilon 2.54-2.55 s, airline-cat 15.55-15.58 s), so no work moved into
`train()`.

What is left on the Numerai split is mostly memory traffic. The float32 binner copies 77.7 GB from the memmap into the
staging ring at about 19 GB/s (4.1 s). With the GPU's reads of the ring and the scatter of the 9.6 GB of bins
(1.1-1.4 s), that comes to an estimated 50-57 GB/s of host memory traffic, close to what this two-channel DDR5 host
sustains. The int8 twin moves a quarter of the bytes (copy 1.0 s). The other remaining items:
- creating the feature groups, most of it zero-filling the pageable bins the binner then overwrites: 0.65 s
  float32, 0.7-1.1 s int8;
- sampling's column passes: 0.7-1.0 s;
- page-locking the staging ring in a process's first construct: about 0.4 s.

A float32 memmap that does not fit in the page cache next to the process is a different regime. With 80-87% of the
train range resident, construct took 12-15 s; at 29%, 23.5 s.

## 5. Quantized training: `quant_mode` (the speed/quality dial)

**The problem.** Histogram accumulation is the hot loop, and accumulating
double-precision gradient/hessian pairs is memory-heavy.

**The idea.** Quantize gradients to small integers (a published technique —
see the NeurIPS'22 reference in the README) and accumulate integers instead.
Falcata ships two modes: `stochastic` (seeded stochastic rounding — the
aggressive end) and `fixedpoint` (deterministic rounding with an
outlier-robust gradient scale — the near-lossless end). Bin count is the
`quant_bins` dial for both modes (defaults: 4 stochastic, 64 fixedpoint;
any value in [2, 65534]). Both are
bit-reproducible — run to run, across GPU models, and across host
machines: stochastic rounding noise is Philox-generated in-kernel as a pure
function of (seed, tree, row) — an idea borrowed from XGBoost 3.3's Philox
sampling — so machine-independence holds by construction (no tables; also
freed 8 bytes/row of VRAM and their per-tree reads, worth ~+4% on
numerai-deep). Integer atomics make results order-invariant, which is what
lets the md5 regression gates exist and makes them portable to any machine
(cross-arch verified sm_89 vs sm_120 on the table-era build; Philox is pure
integer math and inherits the guarantee).

**Measured (numerai-deep regime; launch rows from the August 2026 cross-library
sweep with float32 input; 1.1 rows with int8 input, the quantized ones measured
21 October 2026 on `1408ee79` for the
[benchmark companion](blog/falcata-1.1/benchmarks.md), the non-quantized one
21 Oct 2026 on `a82336d8`, which differs from `1408ee79` only by
non-model-changing PRs (#139 code move, #145 dead code, #157 wheel
architectures, docs); the same job's stochastic run took 105.9 s):**

| build | mode | train | trees/s | holdout corr | sharpe |
|---|---|---|---|---|---|
| launch (Aug 2026) | stochastic | 12.4 min | 40.4 | 0.0238 | 1.407 |
| launch (Aug 2026) | fixedpoint | 12.7 min | 39.3 | 0.0237 | 1.405 |
| launch (Aug 2026) | none | 26.1 min | 19.2 | 0.0238 | 1.402 |
| 1.1 (21 Oct 2026) | stochastic | 1.8 min (105.8 s) | — | 0.02385 | — |
| 1.1 (21 Oct 2026) | fixedpoint | 2.1 min (127.4 s) | — | 0.02332 | — |
| 1.1 (21 Oct 2026, `a82336d8`) | none | 25.3 min (1518 s) | 19.8 | — | — |

At launch, quantized training ran at 2× (2.1×) the speed of full precision at
equal quality on Numerai deep. On 1.1 it is 14.3×. Full precision itself takes
about what it took at launch (25.3 against 26.1 min); the gap widened because
stochastic training got faster, not because full precision got slower.
Elsewhere on 1.1 the gap is mostly wider than 2× as well: non-quantized over
stochastic time is 10.4× on Numerai example and 5.0× by geometric mean over the
six classic deep workloads (3.9× over all thirteen measured rows of the
[framework table](blog/falcata-1.1/framework-table.md)). The outlier-robust scale is
what makes fixedpoint safe on imbalanced data: without it, fraud/deep AUC
drops 0.9825 → 0.8001. Across every deep cell of the sweep:

![quant modes](perf-plots/quant_modes.png)

The covtype rows of this snapshot (all three Falcata modes, both regimes)
are re-measured on the ridge build 0b170e0a; every other row is the sweep's.

The suite exposed one real stochastic defect, since fixed: at a flat
4-bin auto default, big datasets driving many small leaves
(year/epsilon deep, ~400 rows/leaf) *declined* in test quality
mid-training — the trees were fitting rounding noise (year-deep peaked at
iteration 75, then lost +4.9 MSE). The rounding scheme was innocent
(stochastic@64 exactly matches fixedpoint@64); the resolution was simply
too coarse for small per-leaf sums. The stochastic auto
default therefore raises itself to 64 bins (constant-hessian) / 16 (others) when
`num_data ≥ 100k` and expected rows/leaf < 4096 — measured drift now +0.17
MSE / 0.0000 AUC, at fixedpoint's cost on those shapes and no change
anywhere else. Two deliberate exclusions, both measured: small datasets
keep 4 bins (there the rounding noise is regularization and finer bins
hurt), and ≥50:1-imbalanced binary keeps 4 bins (fraud-deep measured AUC
.956@4 → .870@16 — the no-robust-scale failure mode; use fixedpoint for
imbalanced data, its robust scale is built for exactly this). Multiclass keeps
4 bins too, for the same reason (covtype accuracy .9184 at 4 bins against .9151
raised to 16).

Bin count is also bounded above by the int32 histogram guard
(`num_data × bins < 2^31`, the hessian lane is binding): the fixedpoint
*auto* default clamps itself to the dataset-safe ceiling
with a warning (airline's 92M rows → 23 bins) instead of refusing; an
explicitly-set unsafe `quant_bins` still fails loudly rather than silently
wrap.

## 6. Precision modes (`cuda_precision=fp32`)

For non-quantized training, storing global histograms as float pairs halves
histogram traffic compared with double pairs. With `cuda_precision=fp32`, dense
numeric workloads can use this layout when `nonquant_hist_cost` chooses float
atomics. Multi-target vector leaves use it too, with fp64 gain math, except for
the cases that the [advanced features guide](guides/advanced-features.md) lists
(e.g. missing labels and monotone constraints). The fixed-point construct stores
fp64 histograms and keeps fp32 gain math. It is used when the cost rule selects
it or when run-to-run determinism is requested with `deterministic=true` and
`quant_mode=none` (or `use_quantized_grad=false`), or with
`cuda_plan=auto,nonquant_deterministic:on` (section 10v).
Measured per-tree wins of the float layout at equal-or-better quality (July
2026, before #122): epsilon-deep −36% time, year −18%, covtype −16%,
fraud-deep −14%, higgs-deep −12%; numerai neutral (sampling-dominated).
Section 10v compares the fp32 atomic and fixed-point constructs with fp32 gain
math on the #636 benchmark shapes.

A second, separately-measured mechanism: on DEEP trees the
histogram pool halves from ~248MB (doesn't fit the 5090's 96MB L2) to
~124MB (mostly fits), so subtraction's parent-histogram re-reads start
hitting cache. Isolated on covtype non-quant: fp32 gains **+26% deep** vs
+1.7% shallow — the cache cliff, not bandwidth, dominates the deep win.
Practical guidance: on deep non-quantized configs, `cuda_precision=fp32` was
the single highest-leverage switch at the time of these measurements (July
2026); since 1.2 it changes the histogram layout by itself again (from #122 to
1.2 it needed `cuda_plan=auto,nonquant_deterministic:off` as well).

## 7. Memory-layout micro-optimizations (each small, all free)

Unless a bullet names its own master or date, the percentages in this section
are leave-one-out ablations of July–August 2026 on pre-launch builds
(`benchmarks/ablation_*.txt` and dedicated batteries of that period). Where a
bullet adds a figure from the 1.1 battery (21 Oct 2026 on `a82336d8`,
numerai-deep corrected for its slow baseline run) it says so.

- **`gh_interleave`** — gradient and hessian interleaved as one float2 so a
  row costs one scattered 32-byte read instead of two: +21% numerai-deep.
- **`split_packed_read`** — split kernels read the 4-bit packed matrix
  directly instead of materializing a ~1.5GB per-tree column copy: +12%
  numerai-deep when introduced (the 1.1 battery, 21 Oct 2026 on `a82336d8`:
  +163% numerai-deep, +130% numerai-example). Sparse-encoded columns are served per column from their own
  materialized buffer (their encoding spells the most-frequent bin as 0, which
  never matches the row matrix); a per-tree fallback here is a trap — with the
  sparse columns concentrated in one EFB bundle, `feature_fraction` 0.15
  samples the bundle on ~99% of trees, which silently un-ships the read
  (measured −27% trees/s on the numerai h60 shape). Guarded by the throughput
  ratio in `tests/gates/sparse_column_view.py`.
- **`split_packed_read8`** — the 8-bit counterpart: with 8-bit row data
  (`max_bin` above 16) under feature sampling, the batched apply and the
  out-of-bag traversal read each split column as one byte per row straight
  from the compact (or full) row matrix (descriptor `kStrided8ColumnBitType`)
  instead of a per-tree column-major gather of every sampled column followed
  by a device synchronisation. **`compact_dense_wide_skip`** — 8-bit rows
  skip the per-tree compact view when a tree samples more than 40% of the
  columns: the fill then costs more than the narrower construct saves. Both
  bit-identical. Multiclass, 178k–735k rows, 46–1,525 sampled columns
  (17 Nov 2026 on `370df221`, RTX 5090, ms per tree): 16.7 → 4.7 at 1,525
  sampled of 2,568 columns, 10.9 → 4.8 at 875 of 2,000, 2.73 → 1.44 at 172
  of 222, 1.00 → 0.57 at 60 of 63, 0.42 → 0.38 at 46 of 122.
  **`split_packed_read8_cost`** (1.2, #637) keeps the gather where it moves
  fewer bytes per row and tree than the strided read: a sector per level
  against the source row, the sampled columns written and a contiguous byte
  per level. The strided read stays wherever the row matrix fits in L2. On
  higgs at `feature_fraction` 0.9 (10.5M x 28, depth 10, 18 Nov 2026 on
  `a60880d6`, RTX 5090, ms per iteration), the strided read on every sampled
  tree took 6.78, the gather 5.02 and the rule 5.04. At 2M rows (56 MB, in
  L2) the rule keeps the strided read: 1.11 against the gather's 1.38. The
  #613 shapes and the v6 folds keep the strided read and its speed, within
  ±3%.
- **`batch_reghist`** — for ≤8-bin datasets, accumulate a thread's rows in
  registers and flush once instead of two shared-memory atomics per row.
- **`batch_wide`** — wide-shape batched search for many-column datasets
  (+9.9% on epsilon in the smoke ablation), plus wide leaf-splits init
  batching. (Always on since 1.2; the key was removed.)
- **`small_leaf_construct`** — a cheaper construct body for very small
  leaves. Extended to quantized training: when a deep level's
  largest sibling pair is under 1024 rows, a dedicated kernel adds packed
  integer gradients straight to the global histogram — the shared-memory
  zero + sync + merge (whose cost is proportional to partition *bins*, not
  rows) is skipped entirely: **+11.2% covtype-deep**, neutral on numerai
  (its 10k-row min-leaf never triggers it). Bit-identical by integer
  order-invariance — unlike the float direct body, which remains permanently
  disabled. Kept as a separate kernel deliberately: an in-kernel branch
  version cost the never-taken numerai path measurable register pressure.

Four more (measured in a dedicated battery; all
bit-identical in every cell):

- **`wide_partitions`** — on datasets wider than 504 columns, each construct
  thread handles two columns, halving the partition count and its per-partition
  zero/merge overhead: **+8.8% numerai-deep**; mechanically inert on narrower
  data.
- **`l2_policy`** — pins the gradient/hessian and data-index buffers into a
  persisting L2 window so each level's bin-matrix stream stops evicting them
  (the construct kernel is latency-bound on exactly those scattered re-reads):
  +2.8% numerai-deep and covtype-deep at the original fixed 64MB carve-out,
  improved to **+5.3%** once the carve-out was sized to the buffer actually
  pinned (device-proportional sizing — a fixed carve
  stranded 42MB of L2 the streaming reads could have used); neutral on year
  at real run lengths. Its companion: bin-matrix loads are marked
  **evict-first** (`__ldcs`) since bin bytes have no intra-level reuse —
  deprioritizing them frees L2 for histogram-subtraction re-reads: +8%
  covtype-deep, +10% year via the dense-path loads, and **+9.7%
  numerai-deep** once extended to the compact-view pack-codec reads (the
  per-tree compact matrix re-reads 11+ passes/level against a 96MB L2 —
  streaming priority stops it evicting the pinned gradient window).
  (Prediction inverted by measurement: the win is largest on the "already
  L2-resident" shapes.)
- **`colmajor_fill`** — a one-time column-major copy of the packed bin matrix
  serves as the compact-fill gather source, so the per-tree fill reads
  contiguous columns instead of dragging ~10× its bytes through row-major
  cache lines: +2.2% numerai-deep when introduced (the 1.1 battery, 21 Oct 2026
  on `a82336d8`: +280% numerai-deep, +265% numerai-example). The per-cell fill kernel that reads it moves
  one byte per thread and runs at ~24% of DRAM bandwidth, latency-bound rather
  than bandwidth-bound; `tiled_fill` below is the kernel that uses the
  contiguous columns fully. The copy is as large as the 4-bit row data and
  optional, so it is decided late and against measured memory: before the
  second tree, when everything sized by the data already exists (row data,
  training and validation columns, scores and gradients for every class, the
  partition, the first tree's views and level buffers), it is made only if
  free memory then covers it plus what can still grow — the split finder's
  per-level buffers up to `num_leaves / 2 + 2` pairs, the bit-change scratch,
  the compact view's partition padding, and 256 MiB. Otherwise training keeps
  the row-major source with a warning (same model); `FALCATA_DEBUG=diag` logs
  an engagement. The first tree always fills from the row-major matrix. This
  decision is `colmajor_direct:off`'s (and that of data whose columns cannot
  be uploaded directly); by default there is no copy to decide on.
- **`colmajor_direct`** (with `view_mode`, `view_mask_ff`, `view_pair_rule`) — the column-major
  copy above holds, byte for byte, the Dataset's 4-bit columns laid end to
  end, so it is uploaded straight from them and the device keeps **one** copy
  of the bin matrix: no row-major matrix at Init, no host pack, no transpose,
  no memory rule. Which copy depends on the training regime, decided per
  `train()` from `feature_fraction` (again on `update(train_set=...)` and on a
  `feature_fraction` reset):
  - **compact** (`feature_fraction` < `view_mask_ff`, default 0.85; above it
    too wherever the pair-joint construct serves the compact view,
    `view_pair_rule`, below): the column-major store; every tree fills its
    compact view of the sampled columns from it (`tiled_fill` reads it).
  - **mask** (`feature_fraction` ≥ 0.85 where the pair-joint construct cannot
    serve the view, every column sampled, or `compact_quant:off`): one full
    view in the row-major layout, filled once from the columns through a
    256 MiB staging chunk (never the whole store next to it); no tree copies
    anything, and the kernels apply the per-tree sample through the column
    masks they already take (`is_feature_used_bytree`, `bin_used`).

  Against `colmajor_fill`'s decision (numerai53, RTX 5090): the first round
  of every `train()` is **1.85 s shorter** (2.49 → 0.64 s: no 11 GiB host
  pack, upload and transpose), steady state is unchanged (16.4 ms per round
  on numerai53-deep, 8.3 on the example config, identical models), and peak
  device memory drops by **11.3 GiB** at `feature_fraction` 0.1 and 1.0 and by
  10.2 GiB at 0.9 (table below).
  `view_mode:compact|mask` forces a regime; `colmajor_direct:off` restores the
  row-major matrix and `colmajor_fill`'s decision. The threshold is the
  measured crossover below (2026-10-03, before the pair-joint construct; the
  2026-10-15 calibration of `view_pair_rule` follows it); `feature_fraction_bynode` does not enter (the
  views hold the per-tree sample, the per-node draw happens in the split
  finder either way). Quantized training is bit-identical in every regime
  (the same bytes, and integer histograms for the masked kernels), so the
  regime may change between any two trees without changing the model —
  which is what makes the live choice below legal. Float histograms are not
  order-invariant (the full-matrix kernels group rows by the partition's
  column count), so non-quantized training takes the mask regime only when
  every tree samples every column, and otherwise stays compact, which never
  holds more than `colmajor_direct:off` did. Quantized training outside the
  hybrid level flow (per-node sampling, forced splits, two leaves, ...)
  takes the mask regime at any `feature_fraction`: its per-leaf construct
  reads every column of the row-major layout, so a compact view would serve
  nothing.

  **Live regime choice.** Rules on top of the threshold, all under
  `view_mode:auto`:
  - *memory:* the compact regime is taken only if its store, its compact view
    (sized from `feature_fraction` and the partitions' packed widths, the
    fill's own arithmetic), the one-byte split view of the sampled columns
    whenever the tree learner will build it (its own predicate: no packed
    split read, i.e. no hybrid flow, categorical features,
    `split_packed_read:off`, forced splits) and the
    reserve (the split finder's level output and bit-change
    scratch for `num_leaves / 2 + 2` pairs, the booster's per-row state,
    256 MiB) fit in free device memory at decision time; otherwise mask, with
    a diag line saying why. Deterministic: sizes against `cudaMemGetInfo`.
    Quantized training only (see above).
  - *pair rule* (`view_pair_rule`, default on): at or above the threshold
    the compact regime is kept where the pair-joint construct (`pair_hist`
    and the code views it reads) serves the compact view, since there it
    wins by a wide margin, and mask is taken where the trees would fall back
    to the per-column construct, which loses to the masked full matrix. The
    construct's own gate is a joint table of at most 48 KB of shared memory
    per partition (span(lo) × span(hi) cells per byte of two columns, odd
    strides padded) and a block within the kernel's thread limit; the rule
    predicts both before the first tree from each partition's sampled
    columns and the table every column would build, scaled to that share.
    The count is tested at its expectation plus two standard deviations
    (a tree's count in a partition is hypergeometric, and one partition past
    the bound sends the whole tree to the per-column construct), so a
    prediction of "served" means nearly every tree runs the pair-joint
    construct. Exact for uniform spans. Never served under a pack codec
    (`pack_bit3`, `pack_radix5`–`7`), where the construct always declines. A training that samples every column builds no
    compact view and stays mask. Below the threshold, from 0.5, an unserved
    view takes mask where every partition has at most 504 columns
    (calibration below).
    Deterministic, no timing; `FALCATA_DEBUG=diag` logs the prediction
    (partitions, sampled columns, table KB, block threads). Calibration
    below.
  - *probe* (removed 2026-10-15 with the runtime tuner, below): the tuner
    used to time five trees in each regime for a `feature_fraction` in
    [0.5, 0.95] and cache the faster one in its wisdom file. At or above the
    threshold the pair rule picked what the probe measured on every shape of
    the calibration below; below it, see the low-`feature_fraction` rule in
    the calibration.
- **`tiled_fill`** — the 4-bit compact fill stages 128 rows of every byte slot
  in a shared-memory `[row][slot]` tile, reading each source column
  contiguously, then writes each partition's rows as one contiguous run with
  16-byte streaming stores: fill 2.01 → 0.52 ms on the 2.75M-row Numerai train
  set (ff 0.1, 132–133 byte slots), ~91% of DRAM bandwidth, **+10.2%
  numerai-deep**, +19.3% on the 32-leaf numerai example config. The
  host picks it when the source is column-major and at most 256 byte slots are
  sampled; row-major sources and wider samples keep the per-cell kernel.
  Bit-identical (the same bytes).
- **`warp_find`** — the quantized per-level split finder runs one warp per
  (feature, leaf) instead of a 256-thread block. The block kernel spent most
  of its time in block-wide scans, reductions and `__syncthreads` (about 36%
  of stall cycles at barriers), and on numerai every feature has 5 bins, so
  251 of 256 threads held nothing. Each lane now owns 8 scan positions: a
  register prefix sum plus a warp shuffle scan, and a shuffle reduction that
  keeps the lowest-position tie-break. On 255-bin features the remaining cost
  is the fp64 gain math, so an fp32 bound on each threshold's closed-form gain
  skips the fp64 evaluation of thresholds that cannot win or tie. **+6.3%
  numerai-deep, +22.7% year-deep, +18.8% epsilon-shallow** end to end.
  Scope: quantized levels launched from the host (not the CUDA-graph loop)
  with fp64 gains, and only when every task of the dataset is a numerical
  feature of at most 256 bins without zero-as-missing handling. NaN features
  are covered whether or not their most-frequent bin is stored; when bin 0 is
  not (non-negative data), the forward scan rebuilds it from the leaf total
  as the block kernel does. One ineligible feature keeps the whole dataset on
  the block kernel. CUDA only. Bit-identical. Two tiers by scan width, chosen
  per task with no key (§7c): tasks of at most 8 scan positions run eight per
  warp as 4-lane groups, wider tasks a warp each.
- **`row_batch`** — the batched quantized construct walks a leaf's rows
  through a dependent chain (row index, then the packed gradient and the bin
  byte at that index) and was latency-bound on it: ~92% occupancy but ~20% of
  issue slots busy and 77% of stall cycles waiting on those loads. With one
  column per thread, each thread now loads 8 rows' indices, then all 16
  gradient and bin loads, before their shared atomics, and prefetches the next
  8 indices meanwhile; the flush skips empty bins. **+46.1%
  numerai-deep, +16.9% higgs-deep** at 100 rounds; against the construct JIT
  (300 rounds; §7b, since removed) +26.1% numerai-deep, +7.7% higgs-deep. Wide
  partitions (two columns per thread) keep the unbatched loop. Bit-identical.
- **`tuner`** (removed 2026-10-15 in #114) — a per-tree timing bandit over two
  schedule-only knobs: the batched construct's saturation floor (candidates
  80–640 with an elastic bracket out to 10–5120) and the quantized
  small-leaf row threshold (0, 256, 1024, 4096). It took 130+ probe trees
  per training, re-probed every 3000 trees, cached its picks per (shape,
  device) in `~/.cache/falcata/wisdom.txt`, and from 2026-10-03 also timed
  the `colmajor_direct` view regime. Measured at introduction: +2.1%
  numerai-deep, +2.7% year. An audit on master 43a2e35c (RTX 5090, steady
  ms per round and total seconds, interleaved pairs, every arm
  md5-identical) found it within noise of the fixed defaults:

  | cell (rounds) | default (tuner on) | `tuner:off` | tuner on / off, total time |
  |---|---|---|---|
  | numerai53bench-deep-stoch (30000) | 108.85 s | 105.89 s | 1.028 (off faster) |
  | higgs-deep-stoch (30000) | 44.63 s | 44.52 s | 1.002 |
  | hidden nanbin 3.58M × 238 (30000) | 153.57 s | 159.32 s | 0.964 |
  | numerai53bench-deep-stoch (3000) | 10.76 s | 10.79 s | 0.997 |
  | hidden nanbin (3000) | 15.57 s | 15.65 s | 0.995 |
  | hidden fewbin 2.86M × 315 (3000) | 11.69 s | 11.98 s | 0.976 |
  | covtype-deep-fixed (1000) | 3.797 ms | — | 1.00 |

  The pair spreads were 2–7% (the nanbin cell ±5% by phase), and the tuner
  chose floors from 40 to 5120 and small-leaf thresholds from 0 to 4096 for
  the same cell from run to run: it was choosing among noise. Its view
  probe was the one real gain, and `view_pair_rule` replaced it. What
  stays is static: the floor 160, scaled by the device's SM count / 170
  (the 5090 it was tuned on) and clamped to [10, 5120], the tuner's old
  seed rule; small-leaf threshold 1024. Plan strings with `tuner:` or
  `view_probe_lo:` / `view_probe_hi:` log a warning and are ignored. (A
  histogram-pipeline-count knob was considered and rejected earlier: it
  only affects the per-pair fallback path.)

**Device memory model of the 4-bit bin matrix under `colmajor_direct`**
(Numerai v5.3, 6.79M rows × 3,555 features; the matrix is 11.24 GiB in
either layout):

| | layout | lifetime | ff 0.1 | ff 1 |
|---|---|---|---|---|
| store (compact regime) | the Dataset's 4-bit columns, column-major (column c from nibble c × rows, rows rounded up to even) | the training | 11.24 GiB | — |
| compact view (compact regime) | the tree's sampled columns, row-major | refilled from the store every tree | 1.13 GiB | — |
| full view (mask regime) | every column, row-major (the old row-major matrix's bytes and layout) | the training | — | 11.24 GiB |

Peak device memory over idle on numerai53-deep (30 rounds; nvidia-smi
`memory.used`, 500 ms sampling), against `colmajor_fill`'s decision:

| feature_fraction | 0.1 | 0.5 | 0.9 | 1.0 |
|---|---|---|---|---|
| `colmajor_direct:off` (master) | 25.0 GiB: matrix + copy + view | 18.2 GiB: matrix + view (copy declined) | 22.8 GiB: matrix + view (copy declined) | 24.0 GiB: matrix + copy no tree reads |
| `colmajor_direct` (auto) | **13.7 GiB**: store + view (compact) | 18.2 GiB: store + view (compact) | **12.6 GiB**: full view (mask) | **12.6 GiB**: full view (mask) |

A compact-regime reader that needs every column in the row-major layout (a
tree that happens to sample every column, the split view of a pack-codec
tree) gets the full view filled from the store, kept while consecutive trees
read it and released on the first that does not; that is the one case with
two copies, and the default regimes never reach it on numerical data.

**Where the regimes cross.** numerai53-deep, `view_mode:compact` against
`view_mode:mask`, 200 rounds, two interleaved fresh-process pairs per point;
identical model md5 at every `feature_fraction`:

| feature_fraction | 0.1 | 0.2 | 0.35 | 0.5 | 0.7 | 0.8 | 0.85 | 0.9 | 0.99 | 1.0 |
|---|---|---|---|---|---|---|---|---|---|---|
| compact, ms/round | **16.4** | **33.5** | **59.0** | **133.8** | **175.1** | **189.5** | 246.2 | 251.3 | 262.9 | 210.9 |
| mask, ms/round | 177.3 | 185.9 | 218.4 | 220.5 | 222.5 | 224.5 | **224.2** | **224.8** | **223.3** | **210.7** |
| compact, peak GiB over idle | 13.8 | 14.9 | 16.6 | 18.3 | 20.6 | 21.7 | 22.3 | 22.8 | 23.9 | 23.9 |
| mask, peak GiB over idle | 12.7 | 12.9 | 13.0 | 12.7 | 12.7 | 12.7 | 12.7 | 12.7 | 12.7 | 12.7 |

The masked full-matrix kernels read every column of every row, whatever the
sample, so their time barely moves with `feature_fraction`; the compact view
pays a per-tree fill but reads only the sampled bytes. They cross between
0.80 and 0.85, hence `view_mask_ff` 0.85. Under auto there is no step at
0.99 → 1.0 any more (mask 223 → 211 ms); before, 0.99 paid a per-tree copy
of 99% of the matrix that 1.0 did not (263 → 211 ms). At ff 1 the compact
column is the full view next to the store, the same kernels with twice the
memory.

![colmajor_direct regimes across feature_fraction](perf-plots/view_regime_crossover.png)

**The live choice on numerai53-deep** (2026-10-03; the probe was removed
2026-10-15; RTX 5090, `tuner:on`, 130 rounds, a
fresh wisdom file per run, two pairs; "static" is the same plan with the
probe band emptied, `view_probe_lo:2`; identical model md5 in every pair):

| feature_fraction | 0.1 | 0.8 | 0.85 | 0.9 | 1.0 |
|---|---|---|---|---|---|
| regime (probe medians, ms/tree) | compact (outside band) | **compact** (157–159 vs 183–184) | **mask** (205 vs 187–191) | **mask** (206–207 vs 187) | mask (outside band) |
| same as the static rule | yes | yes | yes | yes | yes |
| first 130 trees, static → probe | 2.72 → 2.72 s | 21.53 → 22.45 s | 25.30 → 26.16 s | 25.32 → 26.23 s | 23.94 → 23.94 s |
| peak device memory over idle, static / probe | 13.8 / 13.8 GiB | 21.8 / 21.6 GiB | 12.6 / 22.1 GiB | 12.6 / 22.7 GiB | 12.6 / 12.7 GiB |

The probe costs ~0.9 s once per (shape, device, `feature_fraction`): two
regime switches and five trees in the slower regime. A cached decision costs
nothing. On this shape it confirms the threshold. Its memory cost is the
probed regime's own footprint: above the threshold the five compact trees
hold the store plus an 85–90% view (22 GiB); the switch itself never holds
both layouts (a store plus a full view plus that view would not have fit at
all). After the first `train()`, wisdom skips the probe and the peak is the
mask regime's 12.6 GiB.

**`view_pair_rule` calibration** (2026-10-15, master 9cbbfd44, RTX 5090,
interleaved fresh-process pairs with an empty wisdom file, steady ms per round
over rounds 100 to R; model md5 identical across the arms of every row).
The probe it replaces always chose compact on numerai, but not on the NaN
cell or on a 15-bin shape; forced compact lost wherever the pair-joint
construct did not run (`FALCATA_DEBUG=diag` names the construct kernel):

| shape, `feature_fraction` | compact | mask | probe (default) | pair-joint | rule |
|---|---|---|---|---|---|
| numerai53bench 0.85 (500 r) | **76.8** | 125.3 | 71.5 (compact) | served | compact |
| numerai53bench 0.95 (500 r) | **89.1** | 125.1 | 89.2 (compact) | served | compact |
| numerai53bench 0.96 (300 r) | **81.2** | 119.4 | — (static mask) | both kernels (est. ~3/4 pair_hist) | mask (margin) |
| numerai53bench 0.965 (300 r) | 158.3 | **123.7** | — (static mask) | both kernels (est. mostly row_batch) | mask |
| numerai53bench 0.97 (300 r) | 157.1 | **119.1** | — (static mask) | not served | mask |
| numerai53bench 0.99 (500 r) | 165.9 | **121.1** | — (static mask) | not served | mask |
| numerai53bench 1.0 (500 r) | 118.9 | 119.6 | — (static mask) | no compact view | mask |
| numerai53bench-nan 0.85 (500 r) | 168.6 | **142.7** | 148.5 (mask) | not served | mask |
| numerai53bench-nan 0.95 (500 r) | 174.8 | **144.5** | 143.3 (mask) | not served | mask |
| numerai53bench-nan 0.99 (500 r) | 181.4 | **141.2** | 136.3 (static mask) | not served | mask |
| numerai53bench-nan 1.0 (500 r) | 129.5 | 131.9 | — (static mask) | no compact view | mask |
| 15-bin 1M × 1500 0.85 (300 r) | 9.52 | **6.16** | 6.18 (mask) | not served | mask |
| 15-bin 1M × 1500 0.95 (300 r) | 10.78 | **6.38** | 6.36 (mask) | not served | mask |

The numerai partitions hold up to 1008 five-bin columns, 25-cell joint
tables per byte: 958 expected sampled columns (ff 0.95) need 47.2 KB, 978
(0.97) 48.2 KB, past the 48 KB the construct allows. A tree's own count
varies by about 5 columns per partition, and one partition past the bound
sends the whole tree to the per-column construct, so the rule tests the
expected count plus two standard deviations (0.95: 970, 47.8 KB, served;
0.96: 979, 48.3 KB, not served). That gives up 0.96, where an estimated three
quarters of the trees still ran the pair-joint construct (compact 85.2 vs
mask 124.1 ms in a second run), to avoid 0.962 to 0.967, where most trees
decline (0.965: compact 158.3 vs mask 123.7). The NaN cell's 6-bin columns
need 37 cells per byte (odd-padded) and pass 48 KB from about 0.69.
Against the default plan before it (300 rounds, two pairs, same models): numerai ff 0.9 and
0.95 and NaN 0.9 and 0.95 run at the same steady speed, each `train()`
0.6–0.8 s shorter (no probe trees) and, on the NaN cell, 8.2 GiB lower in
peak device memory (the probe no longer builds the compact store to time
it); 0.1, 0.97 and 0.99 are unchanged. At ff 1.0 the compact regime is the
full view next to the store (twice the memory, the same kernels), so the
rule keeps mask. The epsilon-like 473,663 × 1843 shape (40 bins, 8-bit) has
no view regime. Non-quantized training keeps its own rule (compact unless
every column is sampled), which this does not touch.

**Below the threshold** (2026-10-15, with the tuner's removal: the probe
used to catch these). From `feature_fraction` 0.5 up, where the pair-joint
construct does not serve the view, both regimes run the per-column
construct, and what decides is whether the masked full matrix fits one
column per thread. If every partition has at most 504 columns, it does; the
compact view then only adds its per-tree fill, so the rule takes mask.
Wider partitions put two columns per thread on the full matrix, and the
compact view's narrower rows win, so compact as before. 1M × 1500 shapes
of one bin count each (the bin budget sets the partition width), master
36709f05, compact vs mask forced, 300 rounds, two pairs, steady ms per
round, md5-identical arms:

| values per column (partition columns) | ff 0.5 compact / mask | ff 0.7 compact / mask | rule |
|---|---|---|---|
| 8 (768) | **5.38** / 9.65 (partly served) | 10.98 / **10.25** (3 pairs) | compact |
| 10 (614) | **6.04** / 9.24 | **10.02** / 11.20 | compact |
| 12 (512) | **5.94** / 10.66 | **8.10** / 11.83 | compact |
| 13 (472) | 6.07 / **5.51** | 8.74 / **6.88** | mask |
| 14 (438) | 5.98 / **5.42** | 8.81 / **6.86** | mask |
| 15 (409) | 5.89 / **4.81** | 8.45 / **6.05** | mask |
| 16 (384) | 5.83 / **4.91** | 8.52 / **6.40** | mask |

On Numerai-shaped data compact stays right even where the view is not
served (1008-column partitions: numerai53bench with `pair_hist:off` at 0.5,
79.4 vs 118.8 ms; the NaN cell at 0.7, 114.6 vs 138.6). The one measured
miss is 8 values at 0.7 (compact 7% slower; both regimes there run two
columns per thread). Below 0.5 compact wins even on 15 values (0.3: 2.36
vs 4.56 ms; 0.4: 4.91 vs 4.63, about even), so the rule starts at 0.5, the
low edge of the band the probe measured.

Against master (300 rounds, default plan, a fresh wisdom file per run, three
pairs, identical models): at `feature_fraction` 0.1 steady state is
unchanged (16.40 vs 16.42 ms per round, n.s.); at 0.9 it is **5.7% faster**
(204.9 → 193.2 ms, CI [11.3, 12.2] ms saved), since master fills a 90%
compact view from its row-major matrix every tree. The first round is 1.8 s
shorter at both.

`wide_partitions`, `l2_policy`, `colmajor_fill` and `tuner` composed, before
the tuner was removed in #114: **+10.5% on numerai-deep combined** (July
2026). A methodology note the
battery re-taught us: 100-round probe cells on fast datasets (year runs 0.4s)
sit inside clock/thermal noise — the year "regressions" the battery first
reported all vanished under interleaved A/B at 500 rounds.

The ablation shows each of these within noise on shapes they don't target —
the planner's "default on, individually ablatable" contract in action.

**On 6.8M rows the fill and finder paths were off.** `colmajor_fill`,
`tiled_fill` and `warp_find` were measured on smaller Numerai caches. On the
6.79M × 3555 v5.3 training set none of them engaged: the column-major
copy's old Init-time rule wanted 19.1 GiB free (copy + per-tree view +
max(2 GiB, copy / 2)) where a 32 GB card had 17.8 GiB, so every fill read the
row-major matrix with the per-cell kernel; and the warp finder skipped the
dataset because its NaN features (1,972 of 3,555, all non-negative) do not
store bin 0. With the copy decided before the second tree against measured
memory (it engages with 16.3 GiB free: an 11.2 GiB copy plus a 1.2 GiB
reserve, of which training then used 70 MiB) and the finder covering those
features, numerai-deep on that set drops from 29.6 to 18.3 ms per round
(**1.62x**) and numerai-example from 17.0 to 9.0 ms (**1.90x**), identical
models (interleaved fresh-process A/B, 300 rounds, RTX 5090).

## 7b. Runtime-JIT construct kernels (removed 2026-10-15)

From July to October 2026 an NVRTC JIT (`construct_jit`) compiled the quantized dense and compact construct at
runtime, self-tested it bit-identical against a synthetic reference and launched it in place of the AOT kernel. It
baked in only the shared-histogram size and the 4-/8-bit packing, which the AOT kernel already takes as template
parameters; its body was the unbatched row loop without the mask, graph and wide-partition branches. Once `row_batch`
(§7) beat it, `auto` resolved it off, and it ran only with `construct_jit:on` or with `row_batch:off` on quantized
runs of 300+ rounds. An audit (kernel-evo `runs/jit_audit/ANALYSIS.md`, RTX 5090, master 43a2e35c) found it
slower everywhere when forced: +0.17-0.19 s start-up and 11-270% slower per round, with no break-even round count.
Default T over forced-JIT T (500 / 1000 / 30000 rounds; models md5-identical in every arm):

| shape | default (first call s / steady ms per round) | JIT forced | ratio |
|---|---|---|---|
| higgs 255 leaves d8 | 0.149 / 1.474 | 0.332 / 2.095 | 0.64 / 0.67 / 0.70 |
| numerai53bench-deep-stoch | 0.404 / 3.507 | 0.590 / 13.013 | 0.30 / 0.29 / 0.27 |
| numerai53bench-nan-deep-stoch | 0.418 / 4.038 | 0.604 / 13.880 | 0.32 / 0.31 / 0.29 |
| covtype-deep-fixed | 0.118 / 3.797 | 0.291 / 4.228 | 0.84 / 0.87 / 0.90 |
| higgs-deep-stoch | 0.155 / 1.897 | 0.338 / 2.753 | 0.64 / 0.66 / 0.69 |
| hidden1 few-bin (2.86M x 315, 4 bins) | 0.165 / 3.851 | 0.347 / 6.834 | 0.56 / 0.56 / 0.56 |
| hidden2 NaN-bin (3.58M x 238, 6 bins) | 0.168 / 5.111 | 0.354 / 7.903 | 0.63 / 0.64 / 0.65 |

Against the unbatched loop it was written to beat (both `row_batch:off`) it still gained 0-19% on higgs-like and
few-bin dense shapes but lost 73-74% on Numerai (it displaced `pair_code5`). It was removed with the `CUDA::nvrtc`
link (lib_falcata.so no longer needs libnvrtc) and the `nvidia-cuda-nvrtc-cu12` dependency; a plan string with
`construct_jit:` logs a warning and is otherwise ignored. `row_batch:off` users on higgs-like and few-bin dense shapes
lose the 5-19% the JIT had over the unbatched loop there; `row_batch` (the default) is 31-44% faster than either.

## 7c. The warp split finder's two tiers, on mixed-bin and wide-bin data

`warp_find` (§7) splits a dataset's quantized levels with one 32-lane kernel family, `WarpFindBest`, in two tiers
picked per task by its scan width (positions 0 .. bins − stored-most-frequent-bin offset + NaN shift − 1), with no
`cuda_plan` key:

- **Few-position tier** (at most 8 positions: Numerai's 5- and 6-bin columns, 2-bin indicators): eight tasks per
  warp as 4-lane groups, 2 positions per lane, strided over the lanes (lane `l` holds `l` and `l + 4`), so a 5-bin
  task's candidates fill one fp64 slot and warps skip the other; the exact prune's unpack is reused by the gain loop;
  the selection is an exact first maximum in integer compares of the gain bits.
- **Wide tier** (more than 8 positions: covtype's 255-bin columns, higgs- and year-like floats, an epsilon-like 40-bin
  shape, a 12-bin column): one warp per task, `warp_find_mid_ppl`'s 2, 4 or 8 positions per lane, with the five
  keys below.
- A dataset that mixes both (covtype: 44 binary and 10 numeric columns) runs them in **one launch**: per tree the
  used tasks are ordered narrow first (eight per warp), then wide (a warp each); a dataset of one kind keeps its
  used-task list as is. The level kernel is instantiated twice (with and without wide units, so the few-position
  datasets do not carry the wide code's registers and shared memory), `WarpFindBest` 16 times (scan direction ×
  16/32-bit histograms × 4 tier/PPL shapes), down from 5 kernels and 44 `WarpFindBest` instances.
  `FALCATA_DEBUG=diag` names the tier: `split finder: warp kernel for this tree's quantized levels (tier: wide)`.

In the wide tier the cost was fp64 work per scan position, at 1/64 rate on the RTX 5090: covtype's find kernel was
41% of its round, higgs' 16% (nsys). An agentic search scored across eight datasets and training regimes (`jit1`: four
named, four drawn from a generator) added keys to that tier, all default on and bit-identical (identity keys in
`ablation.py`, flip cells in the lattice, flip tests in `test_warp_find.py`):

- **`warp_find_mid_ppl`:** a task runs 2 positions per lane up to 64 positions, 4 up to 128, else 8, instead of 8
  for every task. The search's ladder was ceil(positions / 32) (2 to 8); powers of two run fewer distinct bodies in a
  launch that mixes widths, which matters more than the slots saved. Same binary, power-of-two vs the full ladder,
  3 pairs: the lattice's mixwidth columns at scale 1.10x per round (find kernel 559 → 330 µs per round, CUPTI),
  covtype 1.009x (find 832 → 800 µs), uniform 70- and 150-value generator shapes 0.996x and 0.995x (find +1.5%,
  +4%); every other cell has one tier only.
- **`find_prune_fp32`:** the prune bounds come from the prefix's int32 halves in fp32; each lane offers one lower
  bound, verified exactly before it prunes; an exact-safe screen drops positions that fail a gate by a margin, an
  empty bin is skipped (it cannot beat its neighbour), and the exact fp64 gains run over a per-lane work list of
  the survivors.
- **`find_prune_sure`:** `find_prune_fp32`'s lower bound comes from every position whose fp32 sums pass the exact
  gates with a sure margin (2^-20 relative on the hessians and the rounded count, 2^-8 absolute on the count; the
  fp32 values are within 2^-22 of the exact doubles), instead of one position per lane verified with the exact fp64
  unpack: the prune issues no fp64 at all and its threshold is the largest valid bound of the warp. A position that
  is not sure sets no bound; the exact gain loop decides it as before. The sure test runs only when the float
  `min_sum_hessian_in_leaf` and the count factor are normal floats (≥ FLT_MIN), so the margin proof holds in the
  kernel itself; otherwise the per-lane verified bound is used.
- **`find_select_int`:** the cross-lane best-split reduction compares the gains' bit patterns as integers (keeping
  the fp64 tie-break's rule that an infinite gain never wins).
- **`find_compact_survivors`:** every lane's survivors go into one per-warp shared list (9 KB of static shared
  memory per 128-thread block) and the warp takes them 32 at a time: usually one round of the exact gain instead of
  as many as its busiest lane holds.

Both tiers share one body per piece: one exact gain-and-compare block, one cross-lane reduction (offsets G/2 .. 1,
integer or fp64 keys), one output record (the winner lane and its partner compute the two children side by side),
one load routine; the strided layout is a compile-time property of the 4-lane tier's scan and prune.

**Removed keys** (2026-10, `kevo/unify_find`; each removal measured on the build before it, same binary, key off vs
on, ratio = T(off) / T(on) at 30000 rounds, 2 pairs unless noted, models identical in every run). A `cuda_plan`
string that still names one of them (`warp_find_narrow`, `warp_find_spread`, `warp_find_strided`,
`find_loads_batched`, `find_pack_narrow`) now stops Dataset or Booster construction with the fatal error
`cuda_plan: unknown key "<key>"`; every value of these keys trained the same model, so such a plan can drop the entry.

| key | what it switched | decision | measurement |
|---|---|---|---|
| `warp_find_narrow` | 8-lane groups (one position per lane) for datasets whose tasks all have ≤ 8 bins | removed: the few-position tier covers them | reachable only with `warp_find_spread` off; that launch measured below |
| `warp_find_spread` | the 4-lane tier for ≤ 8 positions; one position per lane for ≤ 32 on the 32-lane kernel | the 4-lane tier is the tier choice; the one-per-lane wide tier is gone (2 per lane) | numerai-deep 1.012, numerai-nan 1.011 (vs the 8-lane launch); ≤ 32-position tasks, T(2 per lane) / T(1 per lane): covtype 1.006, mixwide 0.990, a 24-bin generator cell 1.000 |
| `warp_find_strided` | the 4-lane groups' positions strided instead of blocked | strided kept as the only layout | numerai-deep 1.007, numerai-nan 1.011 |
| `find_loads_batched` | the 4-lane tier's loads in dependency levels | removed: one load routine for both tiers | numerai-deep 0.9985, numerai-nan 0.9981 (neutral) |
| `find_pack_narrow` | (default off) a mixed dataset's ≤ 8-position tasks as 8-lane groups, four per warp | made the default with no key, as the 4-lane tier's groups (eight per warp) | key on vs off: mixwide 1.056, and 1.038 at 4 pairs (every on-run faster), covtype 1.006, a hidden#1-like 4-value shape with 10% float columns 0.999; the 4-lane version vs no packing: mixwide 1.033 (4 pairs) |

(mixwide: the lattice's `mixwidth` columns ×4, 1M rows, 1023 leaves; `runs/integrate_master/unify_find_cells.py`.)

| (default plan, tuner on, rounds 100.. timed; per round) | master (3d72b5c5) | this branch | |
|---|---|---|---|
| covtype deep (fixedpoint, 581k × 54, 1000 rounds, 3 pairs) | 4.94 ms | 4.27 ms | 1.157x |
| higgs-like deep (stochastic, 4M × 28) | 2.89 ms | 2.63 ms | 1.094x |
| epsilon-like (388k × 2,321, 40 values, 255 leaves) | 9.41 ms | 6.44 ms | 1.459x |
| year-like (fixedpoint, 3.4M × 93 floats) | 4.34 ms | 3.91 ms | 1.109x |
| numerai53 benchmark split (30000 rounds timed from 200, 4 pairs) | 3.964 ms | 3.976 ms | 0.997x |

- **The same model on every run**, with any one key off and with all of them off.
- **Per commit** (covtype, same job): `find_prune_fp32` is most of it (1.13x), the integer selection +1%, survivor
  compaction +2.4%. On the 40-bin shape the PPL tiers alone are 1.27x, but on top of the work list they add 0.6%.
- **`find_prune_sure`** (ported from the search's second split-finder lineage, `j007`, onto the four keys above;
  master `a65d34e8`): same binary, key off vs on, the epsilon-like 40-bin shape 6.475 → 6.280 ms per round
  (median of 4 pairs, 1.03x; the cells score vs master 1.030x [1.023, 1.036]); covtype, higgs-like, year-like and
  the Numerai shapes within ±0.7% (noise). The rest of that lineage was already here or did not gain on this
  code: its per-lane gain work list is `find_prune_fp32`'s, `find_compact_survivors` goes further; a tighter bound
  margin (2^-16 instead of 2e-4) was 1.000x on the 40-bin shape (5 pairs) and is not a key. (The lineage's sure
  prune on tasks of at most 32 positions, then one position per lane under `warp_find_spread`, measured 1.002x on
  covtype and was not adopted then. Since `kevo/unify_find` those tasks of 9 to 32 positions run 2 per lane, like
  every wide task of at most 64 positions (`warp_find_mid_ppl`), with `find_prune_fp32`, `find_prune_sure` and `find_compact_survivors` engaged. The winner is
  the same: the fp64 tie tolerance is 0 (`GainTieRelTol<double>()`), so every grouping of positions into lanes picks
  the exact (maximum gain, then lowest position) first maximum, and the prune drops only positions that cannot win
  or tie. covtype's binary columns, which that measurement cited, are in the few-position tier now.)
- **Datasets whose tasks all fit 8 positions** (Numerai, the 4- and 6-bin generator shapes) never reach the wide
  tier and run at master's speed. The guard workloads: year deep 1.32x, missing deep 1.23x, covtype 1.20x, higgs
  1.09x, numerai53-example 1.00x per round.

## 7d. The non-quantized finder and fix after CPU bit-parity

`quant_mode=none` finds splits with one 256-thread block per (feature, leaf) over fp64 histograms. The 1.0.4
CPU-bit-parity merge (`d53aa45c`) made two of its folds CPU-order sequential: the finder's gradient and hessian
threshold prefixes, and FixHistogram's sum of the non-most-frequent bins. Each is a dependent chain of up to 255
fp64 adds in one or two lanes while the rest of the block waits, and on the RTX 5090 fp64 runs at 1/64 of fp32 with
every warp instruction costing its issue slots however few lanes are active. The 2026-10-08 sweep had
`falcata-noquant` at 0.60–0.81× of 1.0.0 on the deep fraud, epsilon, year and covtype cells (the quantized arms
were unaffected), and all of it lands at the parity merge: year deep 3.41 → 4.64 s, epsilon deep 59.6 → 99.2 s.
nsys on year deep (100 rounds) has the level find kernel at 212 → 419 ms and the fused fix + subtract at
57 → 136 ms, with every other kernel unchanged.

Four changes, all bit-identical (the lattice's non-quant deterministic cells and the canonical locks pin them, and
a 30-round year model on the deterministic host loop keeps its md5), none a plan key:

- **One chain per lane.** The paired CPU-order folds (gradient and hessian prefixes, the NaN-missing head's
  subtraction chains, FixHistogram's two sums) run in lanes 0 and 1 of one warp instead of interleaved in thread
  0, so one warp instruction per fold step serves both chains.
- **Integer keys for the best-threshold reduction.** A found gain is positive, and with every found gain finite the
  fp64 tie-break's zero tolerance makes the block reduction the exact maximum of (gain, then lower thread): 64-bit
  keys of the gains' bit patterns give the same winner without the fp64 compares, fmax and tolerance multiply at
  every shuffle step (the counterpart of the quantized finder's `find_select_int`).
- **fp32 bounds before the fp64 gain.** Where the gain is sl_g² / (sl_h + λ) + sr_g² / (sr_h + λ) (no L1,
  smoothing, `max_delta_step`, monotone constraints or extra_trees), each candidate threshold first bounds its gain
  in fp32 inside a range where every intermediate is a normal fp32 value (worst observed error 2^-21.5 of the gain
  against a 2^-16 margin). A candidate whose upper bound lies below the block's best lower bound by more than 2^-20
  of it can neither win nor tie the winner, also after both subtract `min_gain_shift`, and skips the two fp64
  divisions (the counterpart of `find_prune_fp32`).
- **Eight need-fix features per fix block.** The fused small-leaf fix + subtract stages eight need-fix features 32
  bins at a time and folds their 16 sums in 16 lanes of one warp, instead of one feature per 512-thread block.

| (median of timed1-3, idle GPU, `train_s`) | 1.0.0 | master `b4da8135` | this | vs master | vs 1.0.0 |
|---|---|---|---|---|---|
| year deep, noquant | 3.60 s | 5.07 s | 3.85 s | 1.32x | 0.93x |
| epsilon deep, noquant | 60.2 s | 98.2 s | 58.7 s | 1.67x | 1.03x |
| year deep, stoch | 2.28 s | 1.44 s | 1.52 s | (spread 1.31-1.54 vs 1.44-1.57) | |
| epsilon deep, stoch | 37.6 s | 11.73 s | 11.76 s | 1.00x | |

The three builds ran interleaved per cell, on a host shared with a 22-core CPU job that inflates the short year
cells (stoch on master 1.31-1.54 s here, 1.00 s in the sweep); a quieter run had year deep noquant at 3.45 / 4.69 /
3.52 s. The quantized kernels are not touched. Quality is unchanged (epsilon AUC 0.94331 on master and here).

Cumulative, one relaxed-class run each (year deep / epsilon deep noquant `train_s`): master 4.69 / 97.3 s; one
chain per lane 4.32 / 77.2; + integer keys 4.06 / 68.9; + fp32 bounds 3.65 / 66.8; + eight features per fix block
3.52 / 57.9. On the 100-round year profile the find kernel drops back to 227 ms and the fix + subtract to 86 ms
before the last change.

Not taken: tree-shaped shuffle scans for the threshold prefixes on trees whose level construct is the
order-dependent atomic one (the default graph loop); see `perf-dead-ends.md`.

## 8. GPU inference: the native CUDA predictor

**The problem.** `Booster.predict()` reached the GPU only through cuML's Forest Inference Library (FIL): a Treelite
handoff per iteration slice, host slabs of 2**29 cells around FIL's 32-bit offsets, and fp32 routing by default that
sends rows near a threshold to another leaf, with exact routing (fp64) at half the speed.

**The idea.** Falcata's own predictor (`src/boosting/cuda/cuda_predictor.*`). Its routing is exact: a float32 input is
compared with the largest float not above each double threshold, which decides `(double)x <= t` exactly for every
float x, so every row reaches the CPU predictor's leaves, and leaf indices and TreeSHAP contributions are
bit-identical. What is left is how each output adds its leaf values, and the predictor has two modes for that:

- **Default (fast).** One fixed pairwise order: the iterations of the range in groups of 8, each group added in tree
  order from 0.0, then the group sums by the complete binary tree over the group index (a missing partner counts as
  0.0, which changes nothing, since no partial sum is ever -0.0). One row's trees can then be spread over many
  threads, and because the order is set by the iteration range alone, a row gets the same bits in any batch, in any
  call, from host or device memory and on any GPU. It differs from the in-order sum by rounding only: at most
  1.2e-13 on the matrix below.
- **Deterministic** (`predict(..., deterministic=True)`, the C API's `deterministic` argument). Each output adds its
  leaf values in tree order, as `GBDT::PredictRawInRange` does, so raw scores and normal predictions are bit-identical
  to the CPU predictor. On small batches its chain of dependent additions per row sets its speed.

**The default mode's kernel** (`PredictPairwiseKernel`, plan `ChoosePairwisePlan`). A block takes a tile of rows (8 by
default; up to 32 when the rows alone fill the device and 32 staged rows fit in 16 KiB), one output, and an aligned
span of groups. A task walks a unit of groups for one (row, output): 8 consecutive groups (64 trees) when a span holds
them without wasting much of its last wave, adding each group's trees in order and the 8 group sums by the aligned
tree in registers, with 8 walks in flight per thread. Warp shuffles add aligned segments of unit sums, and a
binary-counter stack per (row, output) in shared memory keeps the aligned subtree sums across waves. Small batches
spread a group's 8 trees over 2, 4 or 8 lanes instead, chaining the in-order sum through them by shuffles. When the
row tiles alone do not fill the device (about 16 blocks per multiprocessor), each tile's groups are cut into spans that
run in their own blocks, and a second kernel adds the spans' sums by the same tree; a request that is a single tile
can instead run as one block of up to 512 threads. Rows are staged in shared memory, over the model's features so that
staged reads need no bounds check, when the block's walks read at least twice the features staging copies; other rows
are read through the L1 cache. Wide rows (thousands of columns) get their own tiles: 1-2 staged rows with 2 lanes per
group (4 for a single row), all outputs of a multi-output model in one block when that still fills the device, and
unstaged 8-row tiles with 2 lanes when only some of the outputs could share a staged row. The trees are walked in a
compact breadth-first layout (8-byte slots holding the threshold and feature, 16 bytes for double thresholds, a node's
two children adjacent, a leaf's slot holding its value, each output's trees contiguous); models with linear or vector
leaves keep the node layout. No shape changes a bit of the result: `tests/cpp_tests/test_cuda_predictor.cpp` checks the default mode
against a reference of the pairwise sum built from the CPU predictor's per-iteration scores, in both layouts and
dtypes and under every kernel shape forced through `FALCATA_DEBUG` (`predict_tile_rows`, `predict_group_lanes`,
`predict_spans`, `predict_task_groups`, `predict_stage`, `predict_compact` and others).

Each of these rules was measured on the matrix shapes below against the alternative (RTX 5090, device input):

| rule | measured on | effect |
|---|---|---|
| groups per task a template (1 or 8), not a runtime loop | every default-mode kernel | the loop cost 14-16 registers (4 instead of 6 blocks of 256 threads per multiprocessor) |
| 8 groups per task | 15-leaf and 13-output models | 1.1-1.5x |
| one output per block | real model 0204 (13 outputs), 100k rows; 13-class synthetic | 1.6x; 1.5x |
| stage rows only at enough reuse | real model 0010 (6,287 columns), 100k rows | 2.1x |
| breadth-first compact layout | large batches | the depth-first compact layout lost to the node layout |
| up to 32 rows per block, not 64 | 100 x 15 leaves at 1M rows | 64 lost 1.3x |
| 8 walks in flight at every batch size | real models at 100k rows | 4 walks gained 1.1-1.2x on synthetic 15-leaf trees, lost 1.1-1.25x on the real models |
| one-row blocks keep their wave size | 13 one-row cells | shrinking them toward a warp lost in 12 (down to 0.58x on 20,000 trees) |
| partly bundled wide multi-output rows unstaged, 2 lanes | real model 0017 (9 outputs, 6,339 columns), 400 and 1k rows | 1.23x and 1.23x over 3 staged outputs per block |
| single-tile blocks only up to 512 threads | one-row 1k-tree models | 1024-thread single blocks lost 1.25-1.35x to 32-group spans |

Measured and dropped: tasks over the real groups only (padding groups without a task), and refilling a finished walk's
slot with the next tree of its task (both slower on the matrix).

**The deterministic mode's kernel** (`kTileWs`). It walks the same breadth-first `CompactSlot` layout and
`fast_nan_missing` compare as the pairwise mode (falling back to `PackedNode` when linear leaves or layout limits
require it) and stages 8 rows (4 for small batches) in shared memory over `max(num_col, num_feature)` columns so reads
need no bounds check; warp 0 keeps their running sums, lane r adding row r's leaf values in tree order, while seven
warps walk the next tile of 56 trees (112 for 4-row tiles with at least 224 trees, matching one full 224×2 worker pass
without a sparse tail) for every (row, tree) pair, two walks in flight per thread; the tiles' leaf values are
double-buffered, so the chains run beside the walks. Wide rows (2,000+ columns) stage as many rows as fit in 48 KiB
when the walks read more features than the staging copies (1.4-2.4x on those rows over 8 rows read from global memory).

**The deterministic kernel's speed rounds** (RTX 5090 on a rented box: driver 595.91.07, AMD Ryzen 9 9950X, 16 threads
for the CPU predictor; device input, rows per second; every variant exact against the CPU predictor):

| round | change | 1k trees x 15 leaves, 50 feat., 1M rows | 1k x 63, 500 feat., 1M rows | 1k x 63, 500, 1k rows | real model 0151 (20k x 21, 248), 100k rows | real model 0204 (125k x 5, 13 classes, 533), 100k rows |
|---|---|---:|---:|---:|---:|---:|
| 1 | a thread per row, gathers from global memory | 36.4M | 4.1M | 0.34M | 1.40M | 0.09M |
| 1 | + 2-8 tree walks in flight per thread | 36.4M | 4.1M | 0.34M | - | - |
| 2 | 8 rows staged in shared memory, threads over trees, a barrier then one thread per row sums | 90.5M | 41.0M | 8.7M | 3.28M | 0.35M |
| 3 | + a summing warp beside the walking warps (32 rows) | 50.2M | 15.4M | 9.8M | 1.03M | 0.33M |
| 4 | summing warp with 8 rows (4 below two blocks per multiprocessor) | 88.9M | 42.4M | 9.8M | 3.21M | 0.67M |
| 4 | + 8-byte depth-first nodes (left child implicit) | 79.2M | 37.0M | 9.3M | 2.93M | 0.60M |
| 5 | + tree nodes staged in shared memory per tile | 18.3M | 7.6M | 4.9M | - | - |
| 6 | + summing warp and nodes in shared memory | 51.5M | 16.1M | 5.8M | 1.40M | - |
| 7 | two passes for small batches (all leaf values, then the sums) | - | - | 4.9M | 1.64M | 0.24M at 1k rows (0.20M) |

Round 4's kernel without the 8-byte nodes is the plan: the best or within 3% of the best on every shape measured
except the 100k-row narrow case of round 3's 32-tree tiles (91.5M against 88.9M). Rounds 5-7 gained nothing on the
large shapes (the two-pass variant only on the smallest batches of tiny-tree models, 1.2-2x, not worth a third kernel),
so the rounds stopped there; the measured losers are not kept.

**Many small predictions** (`falcata.predict_many`, C: `FLC_BoostersPredictForMatCUDA`). A daily scoring run predicts
thousands of (model, iteration count) jobs of a few hundred rows each. One call takes them all: each job keeps its own
plan, the one its own `predict` would run, so its result is that call's; jobs share a launch over a job table when they
have the same layout, staging, categorical kernel, shared-memory class, groups per task and threads per block, and the
device buffers, page-locked staging and host-side lists are kept across calls. Jobs in the deterministic mode, or with
vector or linear leaves, run one after the other. (Spans sized for the batch as a whole, so that every block did about
the same rows x trees, gave each job of a large batch 1-2 spans, and jobs with deep or wide trees formed a tail:
1.07-1.45x slower than a loop of `predict` calls on 500-row jobs of 32-99 real models.)

**The matrix** (RTX 5090; single-output cells measured on the squashed predictor source before the rebase (2580e070, the
same predictor code), multiclass cells and spot re-checks on the rebased head's code. The cells: 16 synthetic shapes and
11 real models of a downstream walk-forward run, from 1 to 10M rows (10M only for 50 features, 1M only up to 1,000
features), inputs drawn inside each model's threshold ranges with 10% NaN, from device memory. FIL is nvforest 26.10
through Treelite in its default configuration (no `optimize()`): fp32 is its default float32 routing, fast but inexact,
fp64 routes exactly; both are the best of three timings, a classifier timed for its raw outputs (`predict_proba`). "/
FIL" is the native mode's rows per second over FIL's; every deterministic result was compared with the CPU predictor bit
for bit):

| model (trees x leaves, features) | rows | FIL fp32 | FIL fp64 | default | / FIL fp32 | / FIL fp64 | deterministic | det. / FIL fp64 | max abs default - det. |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 100 x 15 leaves, 50 feat. | 1 | 45.9k | 30.1k | 71.2k | 1.55 | 2.37 | 66k | 2.20 | 1.4e-17 |
| 100 x 15 leaves, 50 feat. | 1,000 | 33.7M | 21.4M | 49.3M | 1.46 | 2.30 | 54.5M | 2.54 | 2.2e-16 |
| 100 x 15 leaves, 50 feat. | 100,000 | 890M | 351M | 967M | 1.09 | 2.76 | 668M | 1.90 | 3.6e-16 |
| 100 x 15 leaves, 50 feat. | 1,000,000 | 982M | 355M | 1.1G | 1.12 | 3.11 | 726M | 2.05 | 5.0e-16 |
| 100 x 15 leaves, 50 feat. | 10,000,000 | 1.02G | 360M | 1.16G | 1.13 | 3.21 | 751M | 2.09 | 4.4e-16 |
| 1k x 15, 50 | 1 | 7.52k | 5.04k | 60.1k | 8.00 | 11.93 | 22.8k | 4.52 | 1.1e-16 |
| 1k x 15, 50 | 1,000 | 5.18M | 3.38M | 32.6M | 6.29 | 9.62 | 14.8M | 4.36 | 1.4e-15 |
| 1k x 15, 50 | 100,000 | 111M | 47.9M | 154M | 1.38 | 3.22 | 86.2M | 1.80 | 2.4e-15 |
| 1k x 15, 50 | 1,000,000 | 122M | 51.9M | 187M | 1.53 | 3.60 | 87.8M | 1.69 | 4.0e-15 |
| 1k x 15, 50 | 10,000,000 | 124M | 52.6M | 189M | 1.53 | 3.59 | 85.5M | 1.63 | 4.7e-15 |
| 1k x 63, 500 | 1 | 5.81k | 6.46k | 60.1k | 10.35 | 9.30 | 17.7k | 2.73 | 6.9e-18 |
| 1k x 63, 500 | 1,000 | 3.53M | 4.67M | 23.4M | 6.62 | 5.00 | 10.9M | 2.32 | 1.7e-15 |
| 1k x 63, 500 | 100,000 | 19.6M | 12.9M | 64.1M | 3.27 | 4.96 | 41.4M | 3.20 | 2.7e-15 |
| 1k x 63, 500 | 1,000,000 | 20.2M | 13.2M | 65M | 3.22 | 4.91 | 42.4M | 3.20 | 4.2e-15 |
| 1k x 255, 500 | 1 | 4.86k | 5.45k | 58.1k | 11.96 | 10.66 | 15k | 2.76 | 1.7e-16 |
| 1k x 255, 500 | 1,000 | 2.89M | 3.97M | 19.9M | 6.89 | 5.01 | 8.86M | 2.23 | 1.3e-15 |
| 1k x 255, 500 | 100,000 | 16M | 10.8M | 41.8M | 2.61 | 3.88 | 26.5M | 2.46 | 2.7e-15 |
| 1k x 255, 500 | 1,000,000 | 16.5M | 11.1M | 42.8M | 2.60 | 3.86 | 27M | 2.43 | 4.7e-15 |
| 1k x 255 balanced, 500 | 1 | 4.91k | 6.11k | 57.9k | 11.78 | 9.47 | 18.4k | 3.01 | 1.4e-17 |
| 1k x 255 balanced, 500 | 1,000 | 3.74M | 5.09M | 17.8M | 4.76 | 3.50 | 10.7M | 2.10 | 1.8e-15 |
| 1k x 255 balanced, 500 | 100,000 | 20.3M | 13.4M | 34.8M | 1.72 | 2.59 | 30.8M | 2.29 | 3.1e-15 |
| 1k x 255 balanced, 500 | 1,000,000 | 21.2M | 14.2M | 35.2M | 1.66 | 2.48 | 30.5M | 2.15 | 4.4e-15 |
| 1k x 255 deep, 500 | 1 | 6.47k | 7.28k | 56k | 8.65 | 7.69 | 18.8k | 2.58 | 9.4e-17 |
| 1k x 255 deep, 500 | 1,000 | 3.6M | 4.68M | 25.7M | 7.14 | 5.48 | 11.6M | 2.49 | 1.6e-15 |
| 1k x 255 deep, 500 | 100,000 | 20.2M | 13M | 81.6M | 4.05 | 6.28 | 45.4M | 3.49 | 2.6e-15 |
| 1k x 255 deep, 500 | 1,000,000 | 20.7M | 13.2M | 84M | 4.06 | 6.35 | 46.4M | 3.50 | 3.3e-15 |
| 300 x 1023, 500 | 1 | 12.7k | 13.6k | 58.4k | 4.58 | 4.30 | 30.7k | 2.26 | 1.5e-16 |
| 300 x 1023, 500 | 1,000 | 7.33M | 9.84M | 20.9M | 2.85 | 2.12 | 19.8M | 2.01 | 6.7e-16 |
| 300 x 1023, 500 | 100,000 | 39.8M | 25.6M | 91.1M | 2.29 | 3.56 | 65.7M | 2.57 | 1.0e-15 |
| 300 x 1023, 500 | 1,000,000 | 40.9M | 26.3M | 97.9M | 2.39 | 3.72 | 68M | 2.58 | 1.2e-15 |
| 2k x 1023 deep, 500 | 1 | 3.09k | 3.59k | 57.5k | 18.60 | 16.03 | 10.2k | 2.85 | 3.3e-16 |
| 2k x 1023 deep, 500 | 1,000 | 1.74M | 2.38M | 16.4M | 9.43 | 6.90 | 5.89M | 2.47 | 4.2e-15 |
| 2k x 1023 deep, 500 | 100,000 | 9.81M | 6.55M | 38.3M | 3.90 | 5.84 | 21.6M | 3.30 | 6.0e-15 |
| 2k x 1023 deep, 500 | 1,000,000 | 10.1M | 6.71M | 39.6M | 3.92 | 5.89 | 22.2M | 3.30 | 8.4e-15 |
| 5k x 31, 5000 | 1 | 18.8k | 14.2k | 53.5k | 2.84 | 3.76 | 4.84k | 0.34 | 1.1e-16 |
| 5k x 31, 5000 | 1,000 | 3.83M | 2.55M | 4.88M | 1.28 | 1.92 | 2.35M | 0.92 | 1.1e-14 |
| 5k x 31, 5000 | 100,000 | 4.37M | 2.45M | 6.36M | 1.46 | 2.59 | 3.11M | 1.27 | 1.9e-14 |
| 1k x 63, 5000 | 1 | 47k | 32.7k | 52.8k | 1.12 | 1.61 | 16.3k | 0.50 | 2.2e-16 |
| 1k x 63, 5000 | 1,000 | 13.9M | 6.84M | 16.6M | 1.19 | 2.42 | 7.98M | 1.17 | 2.8e-15 |
| 1k x 63, 5000 | 100,000 | 17.7M | 5.84M | 23.7M | 1.34 | 4.06 | 10.2M | 1.75 | 3.3e-15 |
| 2k it. x 5 classes x 63, 500 | 1 | 606 | 713 | 54.9k | 90.66 | 77.10 | 2.25k | 3.16 | 3.7e-16 |
| 2k it. x 5 classes x 63, 500 | 1,000 | 375k | 517k | 5.34M | 14.26 | 10.34 | 1.27M | 2.46 | 3.9e-15 |
| 2k it. x 5 classes x 63, 500 | 100,000 | 2.12M | 1.44M | 6.18M | 2.92 | 4.28 | 3.38M | 2.34 | 8.2e-15 |
| 2k it. x 5 classes x 63, 500 | 1,000,000 | 2.19M | 1.49M | 6.27M | 2.87 | 4.22 | 3.46M | 2.33 | 8.9e-15 |
| 5k it. x 13 classes x 7, 500 | 1 | 2.7k | 1.96k | 45.2k | 16.75 | 23.08 | 429 | 0.22 | 1.8e-15 |
| 5k it. x 13 classes x 7, 500 | 1,000 | 550k | 473k | 1.71M | 3.11 | 3.62 | 378k | 0.80 | 1.4e-14 |
| 5k it. x 13 classes x 7, 500 | 100,000 | 614k | 511k | 2.37M | 3.85 | 4.64 | 1.08M | 2.11 | 2.0e-14 |
| 5k it. x 13 classes x 7, 500 | 1,000,000 | 614k | 511k | 2.28M | 3.71 | 4.46 | 1.1M | 2.15 | 2.5e-14 |
| 1k x 63, 200, 20% categorical | 1 | 4.47k | 4.08k | 50k | 11.19 | 12.26 | 10.2k | 2.50 | 5.0e-16 |
| 1k x 63, 200, 20% categorical | 1,000 | 2.4M | 2.26M | 16.6M | 6.92 | 7.36 | 5.71M | 2.53 | 2.0e-15 |
| 1k x 63, 200, 20% categorical | 100,000 | 27.6M | 12.2M | 42.8M | 1.55 | 3.50 | 29.3M | 2.40 | 2.7e-15 |
| 1k x 63, 200, 20% categorical | 1,000,000 | 28.8M | 12.8M | 45.3M | 1.57 | 3.55 | 30.3M | 2.37 | 4.4e-15 |
| 20k x 15, 250 | 1 | 387 | 260 | 41.8k | 107.91 | 160.66 | 1.54k | 5.91 | 2.7e-15 |
| 20k x 15, 250 | 1,000 | 273k | 179k | 4.48M | 16.40 | 25.00 | 915k | 5.11 | 5.1e-14 |
| 20k x 15, 250 | 100,000 | 3.04M | 985k | 7.31M | 2.40 | 7.42 | 4.1M | 4.17 | 7.5e-14 |
| 20k x 15, 250 | 1,000,000 | 3.22M | 1.04M | 7.61M | 2.36 | 7.29 | 4.22M | 4.04 | 7.5e-14 |
| 20k x 63, 250 | 1 | 305 | 206 | 41k | 134.30 | 198.84 | 1.16k | 5.60 | 1.2e-14 |
| 20k x 63, 250 | 1,000 | 190k | 135k | 2.97M | 15.58 | 22.02 | 643k | 4.78 | 5.4e-14 |
| 20k x 63, 250 | 100,000 | 2.13M | 729k | 4.7M | 2.21 | 6.45 | 2.5M | 3.43 | 5.8e-14 |
| 20k x 63, 250 | 1,000,000 | 2.25M | 768k | 4.89M | 2.17 | 6.37 | 2.51M | 3.27 | 8.1e-14 |
| 20k x 255, 250 | 1 | 257 | 172 | 40.6k | 157.98 | 235.68 | 954 | 5.54 | 4.7e-15 |
| 20k x 255, 250 | 1,000 | 153k | 73.1k | 2.04M | 13.34 | 27.96 | 364k | 4.98 | 2.9e-14 |
| 20k x 255, 250 | 100,000 | 1.7M | 375k | 3.13M | 1.84 | 8.33 | 1.37M | 3.65 | 6.4e-14 |
| 20k x 255, 250 | 1,000,000 | 1.8M | 387k | 3.32M | 1.85 | 8.57 | 1.4M | 3.61 | 7.5e-14 |
| real model 0151 (20,000 trees, 248 feat.) | 1 | 352 | 228 | 40.9k | 116.16 | 179.58 | 1.27k | 5.60 | 8.7e-18 |
| real model 0151 (20,000 trees, 248 feat.) | 400 | 91.7k | 60.9k | 2.82M | 30.72 | 46.26 | 303k | 4.98 | 2.1e-15 |
| real model 0151 (20,000 trees, 248 feat.) | 1,000 | 230k | 153k | 3.71M | 16.14 | 24.34 | 755k | 4.94 | 2.2e-15 |
| real model 0151 (20,000 trees, 248 feat.) | 100,000 | 2.56M | 826k | 4.54M | 1.77 | 5.49 | 3.17M | 3.84 | 3.7e-15 |
| real model 0151 (20,000 trees, 248 feat.) | 1,000,000 | 2.73M | 870k | 4.83M | 1.77 | 5.56 | 3.25M | 3.74 | 3.7e-15 |
| real model 0204 (125,593 trees, 13 outputs, 533 feat.) | 1 | 1.72k | 1.21k | 37.4k | 21.67 | 30.95 | 223 | 0.18 | 3.1e-14 |
| real model 0204 (125,593 trees, 13 outputs, 533 feat.) | 400 | 648k | 213k | 1.14M | 1.76 | 5.36 | 83.8k | 0.39 | 5.1e-14 |
| real model 0204 (125,593 trees, 13 outputs, 533 feat.) | 1,000 | 840k | 317k | 1.14M | 1.36 | 3.60 | 202k | 0.64 | 5.2e-14 |
| real model 0204 (125,593 trees, 13 outputs, 533 feat.) | 100,000 | 1.15M | 306k | 1.55M | 1.35 | 5.06 | 669k | 2.19 | 6.2e-14 |
| real model 0204 (125,593 trees, 13 outputs, 533 feat.) | 1,000,000 | 1.15M | 305k | 1.57M | 1.37 | 5.14 | 682k | 2.23 | 6.3e-14 |
| real model 0010 (559 trees, 6,287 feat.) | 1 | 42.9k | 29.8k | 45.4k | 1.06 | 1.52 | 14.8k | 0.49 | 3.0e-18 |
| real model 0010 (559 trees, 6,287 feat.) | 400 | 8.05M | 4.44M | 9.12M | 1.13 | 2.05 | 3.22M | 0.72 | 1.2e-17 |
| real model 0010 (559 trees, 6,287 feat.) | 1,000 | 12.6M | 5.69M | 15.1M | 1.20 | 2.66 | 7.79M | 1.37 | 1.4e-17 |
| real model 0010 (559 trees, 6,287 feat.) | 100,000 | 15M | 4.75M | 21.1M | 1.41 | 4.45 | 13.9M | 2.93 | 2.0e-17 |
| real model 0137 (14,792 trees, 60 feat.) | 1 | 541 | 351 | 46.9k | 86.64 | 133.42 | 2.19k | 6.23 | 3.7e-16 |
| real model 0137 (14,792 trees, 60 feat.) | 400 | 187k | 114k | 5.67M | 30.24 | 49.54 | 542k | 4.74 | 6.5e-16 |
| real model 0137 (14,792 trees, 60 feat.) | 1,000 | 468k | 286k | 6.37M | 13.62 | 22.31 | 1.35M | 4.74 | 7.5e-16 |
| real model 0137 (14,792 trees, 60 feat.) | 100,000 | 9.37M | 4.03M | 13.7M | 1.47 | 3.40 | 6.84M | 1.70 | 1.4e-15 |
| real model 0137 (14,792 trees, 60 feat.) | 1,000,000 | 10.1M | 4.34M | 15.4M | 1.53 | 3.56 | 7M | 1.61 | 1.7e-15 |
| real model 0268 (61,730 trees, 5 outputs, 2,511 feat.) | 1 | 1.37k | 1.03k | 32.2k | 23.46 | 31.40 | 288 | 0.28 | 4.1e-14 |
| real model 0268 (61,730 trees, 5 outputs, 2,511 feat.) | 400 | 254k | 172k | 337k | 1.33 | 1.95 | 66.3k | 0.38 | 5.9e-14 |
| real model 0268 (61,730 trees, 5 outputs, 2,511 feat.) | 1,000 | 252k | 260k | 344k | 1.37 | 1.32 | 166k | 0.64 | 8.2e-14 |
| real model 0268 (61,730 trees, 5 outputs, 2,511 feat.) | 100,000 | 290k | 287k | 404k | 1.39 | 1.41 | 240k | 0.84 | 1.2e-13 |
| real model 0174 (16,111 trees, 694 feat.) | 1 | 294 | 330 | 39.2k | 133.25 | 118.83 | 1.02k | 3.11 | 3.0e-16 |
| real model 0174 (16,111 trees, 694 feat.) | 400 | 65.3k | 88.8k | 1.48M | 22.67 | 16.67 | 218k | 2.46 | 5.4e-16 |
| real model 0174 (16,111 trees, 694 feat.) | 1,000 | 162k | 222k | 1.87M | 11.49 | 8.42 | 538k | 2.43 | 6.7e-16 |
| real model 0174 (16,111 trees, 694 feat.) | 100,000 | 917k | 618k | 2.09M | 2.28 | 3.38 | 1.43M | 2.32 | 9.9e-16 |
| real model 0174 (16,111 trees, 694 feat.) | 1,000,000 | 944k | 635k | 2.13M | 2.26 | 3.36 | 1.46M | 2.31 | 1.4e-15 |
| real model 0064 (312 trees, 8,405 feat.) | 1 | 46.9k | 32.9k | 49.6k | 1.06 | 1.51 | 21.7k | 0.66 | 6.9e-18 |
| real model 0064 (312 trees, 8,405 feat.) | 400 | 7.83M | 4.89M | 11.2M | 1.43 | 2.29 | 5.07M | 1.04 | 7.6e-17 |
| real model 0064 (312 trees, 8,405 feat.) | 1,000 | 10.4M | 5.87M | 15.1M | 1.46 | 2.57 | 11.4M | 1.94 | 9.0e-17 |
| real model 0064 (312 trees, 8,405 feat.) | 100,000 | 8.63M | 4.68M | 15.9M | 1.84 | 3.39 | 11.7M | 2.50 | 1.7e-16 |
| real model 0081 (25,840 trees, 16 outputs, 222 feat.) | 1 | 3.2k | 2.3k | 50.1k | 15.67 | 21.76 | 721 | 0.31 | 1.4e-14 |
| real model 0081 (25,840 trees, 16 outputs, 222 feat.) | 400 | 542k | 298k | 1.64M | 3.02 | 5.48 | 153k | 0.51 | 4.3e-14 |
| real model 0081 (25,840 trees, 16 outputs, 222 feat.) | 1,000 | 550k | 364k | 1.75M | 3.18 | 4.80 | 371k | 1.02 | 3.7e-14 |
| real model 0081 (25,840 trees, 16 outputs, 222 feat.) | 100,000 | 653k | 396k | 2.33M | 3.57 | 5.90 | 1.62M | 4.09 | 4.9e-14 |
| real model 0081 (25,840 trees, 16 outputs, 222 feat.) | 1,000,000 | 654k | 395k | 2.38M | 3.64 | 6.04 | 1.65M | 4.19 | 5.3e-14 |
| real model 0017 (37,656 trees, 9 outputs, 6,339 feat.) | 1 | 3.1k | 2.16k | 46.4k | 14.94 | 21.48 | 653 | 0.30 | 2.0e-14 |
| real model 0017 (37,656 trees, 9 outputs, 6,339 feat.) | 400 | 425k | 295k | 567k | 1.34 | 1.92 | 243k | 0.82 | 5.6e-14 |
| real model 0017 (37,656 trees, 9 outputs, 6,339 feat.) | 1,000 | 507k | 340k | 620k | 1.22 | 1.82 | 303k | 0.89 | 5.5e-14 |
| real model 0017 (37,656 trees, 9 outputs, 6,339 feat.) | 100,000 | 538k | 373k | 557k | 1.03 | 1.49 | 324k | 0.87 | 7.5e-14 |
| real model 0225 (4,553 trees, 2,426 feat.) | 1 | 2.96k | 11k | 48.5k | 16.38 | 4.41 | 3.48k | 0.32 | 1.7e-17 |
| real model 0225 (4,553 trees, 2,426 feat.) | 400 | 895k | 2.38M | 3.52M | 3.93 | 1.48 | 794k | 0.33 | 3.5e-16 |
| real model 0225 (4,553 trees, 2,426 feat.) | 1,000 | 2.24M | 2.73M | 4.09M | 1.82 | 1.50 | 1.93M | 0.71 | 2.6e-16 |
| real model 0225 (4,553 trees, 2,426 feat.) | 100,000 | 3.17M | 3.01M | 5.06M | 1.60 | 1.68 | 2.8M | 0.93 | 4.9e-16 |
| real model 0091 (35,835 trees, 5 outputs, 2,568 feat.) | 1 | 5.06k | 3.65k | 46.8k | 9.26 | 12.82 | 777 | 0.21 | 1.4e-14 |
| real model 0091 (35,835 trees, 5 outputs, 2,568 feat.) | 400 | 1.24M | 607k | 1.44M | 1.16 | 2.37 | 283k | 0.47 | 3.1e-14 |
| real model 0091 (35,835 trees, 5 outputs, 2,568 feat.) | 1,000 | 1.2M | 921k | 1.48M | 1.23 | 1.61 | 700k | 0.76 | 2.9e-14 |
| real model 0091 (35,835 trees, 5 outputs, 2,568 feat.) | 100,000 | 1.34M | 985k | 1.66M | 1.24 | 1.68 | 965k | 0.98 | 4.1e-14 |

**What it shows.** The default mode is faster than FIL's fp32 routing in 113 of 113 cells (min 1.03x, real model 0017 at
100,000 rows; median 2.84x; max 158x) and faster than its exact fp64 routing in 113 of 113 (min 1.32x, median 4.80x).
The deterministic mode, bit-identical to the CPU predictor in 113 of 113 cells, is faster than FIL fp64 in 84 of 113
(median 2.32x); on small batches of models with many trees its in-order chain per row sets the pace (down to 0.18x FIL
fp64, real model 0204 at 1 row). The largest difference between the two modes is 1.2e-13. The CPU predictor was 10-500x
slower than the deterministic kernel on the 2026-11-17 matrix.

**A daily scoring run** (the production cell: the downstream run's 508 GBDT models, 4,332,962 trees in all, 500 rows
each, device input, the median of 5 passes after a warm-up pass that packs each model; each model also at its 9
checkpoints, 4,563 jobs):

| | seconds | / FIL fp32 loop |
|---|---:|---:|
| FIL fp32, one call per model (raw outputs) | 1.3174 | 1.00 |
| FIL fp64, one call per model (raw outputs) | 1.3938 | 0.95 |
| default mode, one `predict` per model | 0.0804 | 16.4 |
| default mode, one `predict_many` per chunk | 0.0788 | 16.7 |
| default mode, `predict_many` from host (numpy) input | 0.1783 | 7.4 |
| checkpoints: one `predict` per job | 0.4302 | - |
| checkpoints: one `predict_many` per chunk | 0.3668 | - |

`predict_many` matched the per-model calls bit for bit in every chunk, at every checkpoint too. FIL's largest difference
from the default mode over the corpus was 1.3 in fp32 and 0.81 in fp64; FIL's fp64 routing is not exact on every model
either (up to 4e-3 on real model 0064 in the matrix), and the corpus run does not compare with the CPU predictor. FIL
has no iteration ranges, so the checkpoint workload would need one converted model per checkpoint; the warm-up (packing,
or FIL's conversion) is paid once per model and day and is not in these times.

### Host arrays and `device=None`

**The problem.** In the first 1.2.0 candidate, `predict(device=None)` sent every 2-D numpy array of a
`device_type="cuda"` model to the CUDA predictor. The 1.2.0 speed matrix against 1.1.0 (which predicted these on the
CPU) found four cells slower: year-shallow +171%, Numerai nonquant +48%, a synthetic 100,000 x 2,568 cell +50% and
Numerai example +34%, and the two Numerai cells held 0.85 GB more device memory, all of it during `predict`. Measured
on the first GPU prediction of a process (RTX 5090, nsys, fresh processes):

| cost | measured |
|---|---|
| loading the predictor's kernels (`cuLibraryLoadData`, once per process; the module is 54 MB) | 44-87 ms |
| the first launch of a kernel | 5-17 ms |
| copying the rows to the device (pageable memory) | 10-14 GB/s: 2 ms for year (19 MB), 131 ms for Numerai (1.4 GB) |
| device allocations | under 0.5 ms |
| the kernel | 0.08-1.4 ms on these cells |

So the regressions had two causes. Year's trees are cheap (550 split nodes per row): the CPU predictor finishes in
about 20-40 ms, less than the GPU's one-time kernel load. Numerai's and the synthetic cell's rows are wide (2,568-3,555
columns) and their trees shallow: copying the rows costs about as much as the CPU predictor's whole job (67-135 ms),
and the predictor keeps two 512 MiB chunk buffers, the extra device memory. Deep or long models are the other way
round: 0.05-0.13 s on the GPU against 0.2-1.4 s on the CPU, even on the first call.

**The rule.** `predict(device=None)` on a host array of a `device_type="cuda"` model now estimates both predictors'
time and picks the GPU only when its estimate times 1.3 is below the CPU's and the call's device buffers (its rows and
result, one chunk) are at most 256 MiB and at most a tenth of the free device memory (`basic._auto_cuda_estimate`,
constants in `src/boosting/predict_device_router.hpp`). A tenth rather than the predictor's own single-chunk limit of an eighth leaves
room for the model it packs before it sizes the chunk. CUDA is touched last: a request over 256 MiB, or one the
CPU wins even against a warm GPU with the model packed, is decided from the model and the array without any CUDA call
(not even the probe for a usable device), so a process that predicts on the CPU never initializes CUDA and can still
fork children that use the GPU; a request headed for the GPU initializes it, as `device="cuda"` does. A device whose free
memory cannot be read (an invalid `gpu_device_id`, an exclusive-mode device in use, no memory for a context) means the
CPU, with no CUDA error left behind. Feature contributions (`pred_contrib`) stay on the CPU under `device=None`:
TreeSHAP's cost is not the split count, and its device scratch (up to 1 GiB) is outside the buffer cap.

- CPU: rows x (split nodes per row x 11 ns + columns x 3 ns), over the predictor's threads (at most one per row);
- GPU: 70 ms if no CUDA prediction has run in the process yet, 10 us per tree if the model is not packed on the
  device yet, 3 ms per call, (rows + result bytes) / 10 GB/s, and rows x split nodes per row / 1e11 per second.

The split nodes per row come from the model (`FLC_BoosterCUDAPredictCostInputs`): per tree, the training rows through
its split nodes over the rows at its root, summed over the predicted iterations. **These constants were measured on one
machine** (an RTX 5090 with a 16-core Ryzen 9 9950X3D); on other hardware the rule can miss a speedup or, less likely
with the margin, pick the slower side. NVIDIA Tegra SoCs (Jetson), recognized from sysfs without touching CUDA, have
their own constants, measured on a Jetson AGX Thor: 8 ns per split node and 0.5 ns per value on the CPU; 200 ms for the
first prediction of a process that has not trained on the GPU (2 ms after training, not counted), 0.3 ms per call
(0.08 ms while the GPU is busy, about 1 ms once its clock has dropped between calls), 50 GB/s and 1e10 split nodes per
second. `FLC_GetAutoCudaCostDefaults` returns the constants in use. `device="cuda"` and `device="cpu"` choose explicitly and are unchanged:
`device="cuda"` runs on the GPU for any size, in the default (pairwise) mode.

When the rule picks the GPU it uses the deterministic mode (in-order sum) unless `deterministic=False` is passed, so
`device=None` returns the CPU predictor's result bit for bit whichever predictor ran. Before, the first candidate's
automatic GPU predictions differed from the CPU predictor's in the last bits (602,471 of 813,421 values on covtype-deep,
up to 2.6e-12 on year). The deterministic mode is about as fast as the default on these cells (warm: 6.9 against 7.1 ms
on covtype-deep, 23 against 39 ms on the 4,800-tree fit, 10 against 6 ms on higgs-deep).

What the rule chooses on the probed cells (first prediction of a process, so with the kernel load; the measured times
are medians of fresh processes on a host other jobs were also loading, so the CPU times are noisier than the matrix's):

| cell (rows x columns, trees) | split nodes per row | CPU estimate / measured | GPU estimate / measured | chosen |
|---|---:|---:|---:|---|
| year-shallow fp32 (51,630 x 90, 100) | 550 | 0.020 / 0.077 s | 0.076 / 0.133 s | CPU |
| Numerai nonquant fp32 (100,000 x 3,555, 100) | 480 | 0.100 / 0.122 s | 0.217 / 0.205 s | CPU (also over 256 MiB) |
| Numerai example quant (100,000 x 3,555, 100) | 480 | 0.100 / 0.109 s | 0.217 / 0.255 s | CPU (also over 256 MiB) |
| synthetic, 5 classes (100,000 x 2,568, 200) | 500 | 0.083 / 0.067 s | 0.179 / 0.199 s | CPU (also over 256 MiB) |
| synthetic, 9 classes (100,000 x 2,000, 270) | 1,303 | 0.127 / 0.164 s | 0.158 / 0.191 s | CPU (also over 256 MiB) |
| fraud-deep (56,962 x 29, 200) | 1,569 | 0.062 / 0.050 s | 0.077 / 0.111 s | CPU |
| downstream fit, 6 classes (60,484 x 6,460, 1,800) | 4,062 | 0.242 / 0.621 s | 0.250 / 0.441 s | CPU (also over 256 MiB) |
| higgs-deep quant (500,000 x 28, 100) | 1,000 | 0.346 / 0.303 s | 0.085 / 0.082 s | GPU |
| covtype-deep quant (116,203 x 54, 700) | 6,484 | 0.519 / 0.645 s | 0.091 / 0.052 s | GPU |
| covtype-shallow nonquant (116,203 x 54, 700) | 3,215 | 0.258 / 0.218 s | 0.087 / 0.059 s | GPU |
| synthetic, 3 classes (100,000 x 63, 450) | 2,242 | 0.155 / 0.100 s | 0.083 / 0.047 s | GPU |
| synthetic, 5 classes (100,000 x 122, 500) | 1,769 | 0.124 / 0.137 s | 0.085 / 0.083 s | GPU |
| synthetic, 16 classes (100,000 x 222, 480) | 2,897 | 0.203 / 0.225 s | 0.091 / 0.063 s | GPU |
| downstream fit, 3 classes (60,484 x 63, 900) | 5,032 | 0.210 / 0.182 s | 0.087 / 0.065 s | GPU |
| downstream fit, 16 classes (60,484 x 222, 4,800) | 34,680 | 1.445 / 1.433 s | 0.148 / 0.125 s | GPU |

The one cell where the rule gives up a measured gain is the 6,460-column fit (0.44 against 0.62 s, with 1 GB more
on the device): on a first call both the margin (0.250 x 1.3 > 0.242 s) and the 256 MiB cap keep it on the CPU, on
later calls the cap alone; `device="cuda"` still takes it. Once a process has loaded the predictor, the 70 ms term drops out and
smaller requests go to the GPU too (year: 5 ms estimated, 4 ms measured, against 20-40 ms on the CPU).

**Why not the CPU by default.** Predicting host arrays on the CPU unless `device="cuda"` is passed would also have
removed the regressions, with no estimate at all, but it gives up 2-11x on the deep and long models above (the GPU
cells of the table, and -45% to -94% in the 1.2.0 matrix), which users of `device_type="cuda"` models get without
changing their code.

**Checked against 1.1.0** (RTX 5090, 6 repetitions, each run a fresh process that trains the cell and times its
first `predict` on host rows, the arms interleaved: this change, 1.1.0, and the first 1.2.0 candidate; medians, and
the paired ratio to 1.1.0 with its 95% interval):

| cell | this change | 1.1.0 | first 1.2.0 candidate | change / 1.1.0 | device memory peak (change / 1.1.0 / candidate) |
|---|---:|---:|---:|---|---:|
| year-shallow fp32 | 0.026 s | 0.033 s | 0.053 s | -15% (-34% to +9%) | 1.01 / 1.19 / 1.03 GB |
| Numerai nonquant fp32 | 0.187 s | 0.245 s | 0.397 s | -16% (-40% to +17%) | 10.98 / 11.13 / 11.98 GB |
| synthetic, 5 classes, 2,568 columns | 0.085 s | 0.087 s | 0.146 s | +1% (-15% to +20%) | 4.91 / 9.45 / 5.91 GB |
| Numerai example quant | 0.158 s | 0.227 s | 0.439 s | -16% (-63% to +91%) | 10.69 / 10.82 / 11.69 GB |
| covtype-deep quant | 0.064 s | 0.780 s | 0.059 s | -92% (-93% to -91%) | 0.69 / 0.68 / 0.69 GB |
| higgs-deep quant | 0.130 s | 0.550 s | 0.123 s | -78% (-84% to -70%) | 1.91 / 1.90 / 1.90 GB |
| synthetic, 16 classes, 222 columns | 0.063 s | 0.226 s | 0.066 s | -71% (-75% to -65%) | 1.74 / 1.74 / 1.74 GB |
| downstream fit, 16 classes, 4,800 trees | 0.102 s | 1.674 s | 0.066 s | -94% (-95% to -92%) | 0.82 / 0.83 / 0.82 GB |

No cell is slower than 1.1.0 (no interval lies above zero), and no device-memory peak is more than 0.01 GB (the
sampling noise) above 1.1.0's. On the GPU
cells the change is within noise of the first candidate except the 4,800-tree fit, 36 ms slower in the median (+41%,
interval -2% to +102%): the price of the in-order sum on its first call. The desktop was in use during the run, so
these intervals are wider than the release matrix's.

## 8b. Model size: the FALB binary format

**The problem.** The upstream text model format is enormous — a 45k-tree
numerai production model is 471.6 MB of ASCII, and even gzip only takes it
to 148 MB, because numbers-as-text compress poorly and the leaf values are
f64 noise to an entropy coder.

**The idea.** A sectioned binary container: typed
arrays instead of text, zlib-6 per section, a byte-plane shuffle before
compression so the coder sees the near-constant high-order bytes first
(worth ~4 MB alone), and thresholds stored as per-feature dictionaries of
the distinct doubles. zlib over zstd deliberately: standard RFC-1950/1951
streams stay interoperable everywhere (now backed by Falcata's self-contained
codec with zero external dependency), and zstd's ~5–10% edge isn't worth a
build dependency.

**Measured (real production artifact, 45k trees × 3555 features; August 2026,
pre-launch FALB v1):**

![model size](perf-plots/model_size.png)

The default is **10.3×** smaller than the text format with **bit-identical
predictions** and a faster load (0.188 s → 0.160 s); gzip-of-text manages
only 3.2×. The remaining lever is the f64 leaf-value array (54.8% of the
raw file, incompressible at 1.15× even shuffled) — hence the opt-in f32
leaves at 15.9× for ~3e-08 relative error, the one knob that trades
exactness. The format reserves `leaf_dim` and dtype tags per array so
vector leaves (multi-target) and new precisions arrive without a v2.

## 9. Categorical features on the hybrid fast paths

Categorical datasets previously fell back to the classic one-split-at-a-time
loop for every hybrid stage, and quantized training refused them outright.
Four pieces lifted the whole class:

- **Batched apply** (1a): variable-length categorical bitsets travel through
  the fixed-size batched split inputs via a per-level side-band INNER-bitset
  arena in the data partition. The arena-build kernel constructs bitsets and
  patches most-frequent-bin default directions on device, removing the
  classic flow's three per-split D2H round trips. Tree recording interleaves
  per-split categorical recording with numerical SplitBatch chunks.
- **Selective (grow-then-prune) flow** (1b): applied-record snapshots of the
  inner threshold bins (the finder's per-leaf slab is recycled before
  finalize) plus a categorical replay branch in RebuildFromHostSplits with
  host-built bitsets. Selective vs classic produces identical structure and
  categorical bitsets (leaf-value fp noise only, same class as numerical).
- **Quantized training** (2a): the categorical search runs its per-bin math
  in double either way, so one reader-templatized body serves both
  pipelines; quantized readers unpack the packed int32/int64 integer bins
  per bin (exact) and the writers fill the packed int64 child totals the
  quantized pipeline seeds child leaves from. fixedpoint-vs-none rmse delta
  at 200k rows with card-3 + card-120 categoricals: 0.198356 vs 0.198346.
- **Batched level kernels** (2b): both level find kernels (non-quantized and
  discretized) run the categorical body per (task, pair, role) block; the
  per-slot categorical-threshold slabs grow with the level output buffer.

Measured (1 August 2026, pre-launch build; 400k rows x (5 numeric + card-3 +
card-150 categorical), 63 leaves, 200 rounds, identical rmse and categorical
split counts across all flows):

| flow | train time |
|---|---|
| classic loop | 1.76s |
| hybrid, per-pair fallback (after 1b) | 1.45s |
| hybrid, batched level kernels (after 2b) | **0.48s (3.7x)** |

Still excluded for categoricals: the graph loop (its captured body cannot
run the per-split host bitset path; the two-sync batched flow carries the
win). The one-sync speculative prefix, excluded when this section was
written, admits categorical datasets since the second airline-cat round
(§10). >256-category features use
the 255 most frequent categories per split on the shared-memory finder
(Init warns) because upstream never wrote a global-memory discretized
finder. Open items tracked on the ROADMAP.

---

## 10. Batched-apply partition overhaul: deferred leaf map + flat-grid kernels

Profiling the 92M-row airline-cat deep regime (1023 leaves, depth 10) showed
the level-batched apply's partition kernels at 77% of GPU time -- the
data-partition-memory-bound class first profiled on higgs. Two structural
fixes, both bit-parity (canonical md5 locks reproduce identically):

- **Deferred row->leaf map.** The gen-bit-vector kernel wrote
  `data_index_to_leaf_index` for every row at every level: a 4-byte random
  scatter, one full DRAM sector per row, ~55% of the kernel's traffic at deep
  levels. Every consumer of the map is a tree-end operation, so it is now
  written once per tree by `MaterializeLeafMapKernel` from the final leaf
  windows (the selective flow materializes from the final classic layout,
  replacing its remap).
- **Flat-grid apply kernels.** The 2D `(largest leaf's blocks x num_splits)`
  grid is mostly empty blocks at skewed deep levels (millions per launch).
  Host-launched levels now run a 1D grid-stride loop over the level's real
  chunk count with a binary-searched `(descriptor, local block)` mapping
  (`flat_block_start` prefix in the descriptor). The graph-captured device
  loop keeps the controller-resized 2D form.

Airline-cat, 500 rounds (1 August 2026, pre-launch build; xgboost
native-categorical as reference):

| regime | falcata-noquant | falcata-stoch | xgboost |
|---|---|---|---|
| deep (1023 leaves) | 95.1s -> **47.0s** | 93.4s -> **41.7s** | 43.8s |
| shallow (63 leaves) | 28.7s -> **23.5s** | 26.8s -> **20.5s** | 22.8s |

Per-level partition cost fell from ~17.4ms to ~2.2ms. A second round
removed the next three bottlenecks: the interleaved categorical
recording ran ~6 launches + TWO blocking length readbacks per categorical
split (~432/deep tree -- also the source of +-2.3s run-to-run jitter), now
ONE batched bitset kernel + ONE readback per level; the known-final level
writes the row->leaf map inline in split-inner (with explicit leaf-cache
invalidation for its never-searched children -- the subtle correctness pair
the lattice fingerprints caught) and skips a wasted next-level search; and
the one-sync prefix admits categorical datasets. A third pass replaced the
gen/aggregate byte hand-off with packed ballot bits.

**Categorical record per level** (`cuda_plan` key `cat_level_record`, default on, October 2026; the key was removed
in 1.2 with the per-split record loop it switched back to, and the complete device tree records categorical levels
the same way on the device, see "Categorical device trees" below). After the
learner-owned record buffers of #170 (no reallocation per split), the level loop still recorded each categorical split
on its own: a blocking readback of the level's bitset lengths, then per split one `SplitCategoricalKernel` launch and
two blocking 4-byte D2D copies (the append of the real-value and the inner bitset). The per-level idle fit on
categorical-control was 31 µs + 7.1 µs per categorical split. Now one SplitBatch launch applies the level's numerical
splits and one kernel its categorical ones: each block records its node as before and appends its two bitsets at the
record end (the boundary array's last entry, on the device) plus the summed lengths of the level's earlier categorical
splits. No length is read back during the tree; at the tree end one pack kernel and one copy bring the whole record
(both boundary arrays, both bitsets) to the host instead of four copies. The record buffers must hold the level's worst
case (every split at the per-split bitset stride) before the launch: the host keeps an upper bound of the words
recorded so far, and only when that bound plus the level's worst case passes the capacity does it read the exact
counts back (two ints) and grow by doubling; a record whose word bound is above 64Ki words at the tree end
(high-cardinality features) keeps the four-copy readback. Vector leaves keep the per-split loop. The same words, boundaries and nodes in the same
order: bit-identical (lattice 441/441, categorical cells md5-equal to master). `FALCATA_DEBUG=diag` prints a
`cat_level_record` line per tree with the launches, copies and readbacks saved.

The same change fixes the per-split real-value bitset stride: `(max_cat_value + 31) / 32` words is one short when the
largest category value is a positive multiple of 32, so the level bitset kernel wrote that word into the next split's
slab region or past the slab (a categorical feature whose largest value is 64 failed with an invalid-argument copy).

Master (5bec2574) vs this change, default plan, RTX 5090, 6 interleaved pairs of 1000 rounds each, model md5 equal per
arm:

| cell | master ms/tree | `cat_level_record` ms/tree | ratio |
|---|---|---|---|
| categorical-control (3 classes, 32 leaves / depth 5) | 0.695 | 0.594 | 1.170x |
| same at 255 leaves / depth 8 | 1.249 | 1.061 | 1.177x |
| airline-cat deep (92M rows, 3 categorical columns, 1023 / 10, stochastic quant) | 45.17 | 42.68 | 1.058x |
| covtype deep (no categorical features, control) | 0.572 | 0.569 | 1.004x |

Per tree under nsys (categorical-control / airline-cat deep): blocking `cudaMemcpy` 55.1 -> 15.0 / 968 -> 21, of them
D2D 35.2 -> 3.1 / 940 -> 3.7 and D2H 9.0 -> 1.0 / 11.8 -> 1.0; kernels 87 -> 73 / 829 -> 127 (the per-split record
launches and the numerical SplitBatch chunks between categorical splits); `cudaDeviceSynchronize` and event syncs
unchanged (7 and 4 / 12 and 9).

**Official numbers of the 1 August 2026 build** (FAIR interleaved protocol: quiet
desktop, per regime one warmup round-robin then 3 timed rounds with the four
engines interleaved per round — earlier mixed-condition numbers had up to
+-10% desktop-GPU-contention noise, spreads now 0.0-0.5% shallow / 2.5-9.8%
deep; catboost from the prior pass, not re-run at 925.6s/1838.3s):

| regime | falcata-stoch | falcata-noquant | xgboost | lightgbm CUDA | margin vs best other |
|---|---|---|---|---|---|
| shallow | **18.8s** | 20.4s† | 22.6s | 35.4s | **19.8% faster** |
| deep | **33.9s** | 36.7s† | 44.8s | 144.6s | **31.9% faster** |
| deep, 1.1 (21 Oct 2026 on `a82336d8`) | **26.68s** (AUC 0.8722) | 255.2s (AUC 0.8727) | not re-run | not re-run | |

The 1.1 row is one timed run after a warmup (`bench.py`), 500 rounds, 1023
leaves, depth 10; the competitor columns were not re-run.

† Treat the launch table's non-quantized airline-cat times as suspect (not
reproduced) rather than as a baseline that 1.1 regressed from. 1.1's 255.2 s
is 7× the 36.7 s above, but the checked-in August archive
(`perf-plots/data/runs.jsonl`, plain airline deep without categorical columns,
falcata-noquant) has 136–147 s on the launch sweep, and the October A/B found
only a 6% full-precision slowdown on airline deep (133 s -> 141 s), nowhere near
7× ([mode appendix](blog/falcata-1.1/appendix-table.md)).

Time-to-quality (report/aircat_time_to_quality.png in the bench workspace;
curve cells + extended falcata runs): falcata-stoch rides the top envelope at
small budgets (shallow @10s: 0.8224 vs xgboost 0.8206 vs lightgbm 0.8072;
deep @33s: 0.8675 vs 0.8661 vs 0.8565) and at large budgets it passes every
competitor's TERMINAL quality -- deep 0.8852 @154s vs lightgbm's 0.8837
there, 0.8873 @210s beyond lightgbm's 0.8863 endpoint; shallow 0.8541 @72s
vs their 0.850/0.845 bests. In a narrow band around xgboost's own endpoint
it is tied-to-slightly-ahead (within ~0.004) before its curve stops. The
upstream-lightgbm AUC outlier at fixed rounds is
its CUDA deviating from its own CPU spec (inflated split gains, first-tree
divergence analysis; our engine matches lightgbm-CPU node for node) -- at
equal wall time the outlier disappears.

## 10b. The Numerai round after the pair-joint construct: occupancy, the tree boundary, level pruning

After the pair-joint construct and the fused root fill, a numerai53 benchmark-split round (5.46M rows, 3,555 4-bit
features, `feature_fraction` 0.1, 1024 leaves at depth 10, `min_data_in_leaf` 10k) was about 6.0 ms: the pair-joint
construct 2.5 ms (40%), the fused fill 1.5 ms (DRAM-bound at ~1.3 TB/s), the small level kernels ~1.3 ms, and
0.7-0.8 ms of GPU idle. A second overnight agentic search took about 9% off that round with eight `cuda_plan` keys,
all default on, each bit-identical (identity keys in `ablation.py`, flip cells in the lattice), none adding device
memory.

**Construct occupancy (`pair_block_rows`, `pair_capped_rows`).** The whole-row construct is latency-bound: 57% of
its stall samples wait on the index -> gradient / packed-byte gather. At 64 registers its block took the
per-partition kernel's 4 rows of the 178-byte interleaved row (712 threads, 23 warps), the only block on its SM.
- `pair_block_rows` sizes the whole-row block by resident warps at the kernel's register count: 5 rows, 28 warps
  (construct -5.6% in nsys).
- `pair_capped_rows` adds a `__maxnreg__(48)` build of the same body with 15 rows in flight (12 for the root's
  direct-read instantiation, both spill-free) and takes it, in 2-row blocks three per SM (36 warps, 34.5 measured),
  where the occupancy API says it keeps strictly more warps resident. Left alone, the driver gave those blocks the
  100 KB shared-memory carveout their tables could use, cutting the gathers' L1 to a quarter and making every
  variant slower; the carveout is now set to the resident blocks' tables (the 64 KB tier), and shapes that would need
  more than 64% of the SM's shared memory keep the default build. Construct -5.6% again. Needs CUDA 12.4.
- Measured and not kept: a 40-register cap (48 warps) spills; `__launch_bounds__(768, 2)` with an 8-row batch (92%
  occupancy) is 4% slower, the same loads in flight with less L1; 1-row blocks are capped at 30 warps by the tables.

**The tree boundary (`async_tree_start`).** About 0.2 ms of the idle sat at the tree start and end: ~13 synchronous
pageable `cudaMemcpy` of KB-scale fill metadata before the fill, a `cudaStreamSynchronize` on the 1.5 ms fill before
the root level was prepared, device syncs between the gradient discretizer's default-stream kernels, the quantized
root-sum readback in `InitValues`, and host waits after the leaf-map pass and the score update. None of these waits
was needed where it stood: the uploads became `cudaMemcpyAsync` on the same legacy default stream (GPU order
unchanged), the fill's readers are ordered by the stream or by the legacy stream's implicit synchronization, the root
sums are read where the level prefix first needs them, and the tree's host copy is read before the leaf-map pass.
Function-local upload sources are copied and kept until the tree end (the CUDA documentation promises a staged
pageable source on return only for `cudaMemcpy`). nsys: GPU idle 715 -> 545 us per round. Off with
`compact_prefill`.

**Level pruning (`skip_unsplittable`, `skip_empty_tail`).** With `min_data_in_leaf` 10k, deep levels hold many leaves
whose `n` rows cannot give both children `min_data_in_leaf` rows; every split-finder count gate needs both, so their
histograms and split searches have no reader. They are no longer constructed or searched (4% of the construct's rows,
16% at depth 9; construct -4.3%). And when the level prefix ends on a complete final level, the leaf-wise tail's
best-of-all-leaves search can only report no split, so it does not run.

**Level apply bookkeeping (`gap_copy_once`, `early_leaf_map`, `leaf_map_small_blocks`).** Leaves that stop early
become terminal index ranges. The batched apply swaps its two index buffers every level, so a range copied into the
out buffer at level k-1 is still in what is the out buffer again at level k: each terminal range is now copied once
(gap copy 64 -> 22 us per round). The residual-leaf map pass goes out with the final level's apply instead of after
the tree end's readbacks, and the map and gap kernels use 256-thread blocks (most of a 1024-thread block had no row).

| step (cumulative) | numerai53 benchmark split, 30k trees | peak device memory |
|---|---|---|
| master (4befcfb2) | 160.2 trees/s | 11,422 MiB |
| + `pair_block_rows` | 166.0 | 11,422 MiB |
| + `pair_capped_rows` | 170.0 | 11,422 MiB |
| + `async_tree_start` | 169.5 | 11,422 MiB |
| + `skip_unsplittable` | 174.6 | 11,422 MiB |
| + `skip_empty_tail`, `gap_copy_once`, `early_leaf_map`, `leaf_map_small_blocks` | 175.6 (1.096x) | 11,422 MiB |

Single 30k-tree runs of the search's candidates (master itself spanned 157-163 trees/s over the session; the
`async_tree_start` step is inside that noise there and measured 1.028x in a same-binary A/B); every run trained the
identical model (holdout corr 0.0239, sharpe 1.40). With the tuner on, 500 rounds timed from round 200 and 6
interleaved fresh-process pairs, the merged keys take a numerai53 benchmark-split round from 5.95 to 5.38 ms
(1.105x [1.099, 1.111]); switching any one key off, or all eight, trains the same model. Of the eight, `async_tree_start`
(+2.7% when off), `pair_capped_rows` (+2.3%) and `skip_unsplittable` (+2.0%) carry most of it; `pair_block_rows`
is inert where the capped build is taken and remains the fallback where it is not. The benchmark's other cells
(`falcata-stoch`, 500 rounds) gain 1.01-1.07x with identical models: covtype 1.05x deep / 1.07x shallow, year
1.04x / 1.04x, fraud 1.05x / 1.06x, higgs 1.02x / 1.01x, epsilon 1.02x / 1.01x.

## 10c. The Numerai round after #56: the fill engages, the level kernels shrink, the host round trips go

After §10b a numerai53 benchmark-split round was about 5.5 ms on the GPU timeline, of which:
- the pair-joint construct 2.1 ms (40%) and the fused root fill 1.5 ms (27%), both near their DRAM ceilings;
- the small level kernels (split finder, level sync, fix/subtract, the apply chain) about 0.9 ms;
- 0.5 ms of GPU idle, mostly the host round trips of every level and of the tree boundary.

A third overnight agentic search took about 12% off that round with nineteen `cuda_plan` keys and one number. All are default on and bit-identical: identity keys in `ablation.py`, flip cells in the lattice. None adds device memory beyond a few KB of staging.

**The fill engages its fast path (`colmajor_align`, `root_hist_l2_prefetch`, `root_hist_short_blocks`, `root_hist_block_rounds`).**
- `root_hist_prefetch`'s word staging needs every column of the column-major store to start on a 4-byte word. With an odd half row count (Numerai's 5,463,797 rows) the store's pitch was odd, so the fill silently ran its byte path.
- Columns now start on 32-byte sectors (at most 31 pad bytes each), and a block prefetches the tile after its next one into L2.
- Blocks take the tiles over 48 rounds of the resident blocks (3 tiles here) instead of always 16, which shortens the kernel's tail.
- Fill 1.50 → 1.33 ms per round, at 83% of DRAM: the rate a plain device-to-device copy of the same bytes reaches.

**Level split search (`warp_find_strided`, `find_loads_batched`, `sync_copy_batched`).**
- The 4-lane quantized finder holds positions `l` and `l + 4` per lane, so a 5-bin task's candidates fill one fp64 slot and warps skip the other; it reuses the prune's unpack and splits the child outputs over two lanes. Find 161 → 94 µs per round. (Both finder keys are gone since: the strided layout is the few-position tier itself, and the batched loads measured neutral per round; §7c.)
- The level sync, a single block's latency chain, loads its winner whole before storing it. When every gain is finite, it reduces on integer keys in the fp64 tie-break's order (the tie tolerance is 0). Sync 82 → 28 µs per round.

**Fewer level kernels (`fix_subtract_fused`, `apply_struct_fused`, `gap_copy_fused`).**
- Under feature sampling one kernel (a thread per sampled feature) fixes, subtracts and copies the changed-bit histograms. The old kernels launched mostly empty blocks for the unsampled features: 88 → 35 µs per round.
- The batched apply's tree-structure update and gap copy run as extra flat ids of the partition kernel: two launches fewer per level, −55 µs per round. (Both keys were removed in 1.2: always on.)
- `fix_subtract_masked` (2026-10-14): where `fix_subtract_fused` does not run (no feature sampling, or sampled columns wider than 8 bins) and some feature needs its most-frequent bin fixed, the quantized fix and subtract are one launch. Its subtract blocks skip the need-fix features' most-frequent bins (the `fix_mfb_mask` the non-quantized small-leaf kernel already uses), and the fix block of each such feature subtracts the fixed value at that bin, so both kernels' reads of the same histograms happen in one launch. It serves the host-launched level path, the captured graph level loop (removed in 1.2 with `graph_quant`; the complete device tree runs the same fused kernel) and the classic per-leaf loop (sparse columns, no depth limit). Same integer expressions per bin in the same bit-width cases: bit-identical (`tests/python_package_test/test_fix_subtract_masked.py`). Same-binary A/B, key off vs on, 3 pairs: covtype deep 1.024 (4.28 → 4.18 ms per round, 70 levels per round), higgs deep 1.005; against master: covtype 1.031, higgs 1.009, the numerai cells unchanged (they take `fix_subtract_fused`). With bagging (`bagging_fraction` 0.7, `bagging_freq` 1, tuner off, 2 pairs): covtype 4.85/4.96 → 4.81/4.86 ms per round, higgs 2.454/2.462 → 2.421/2.416, same models. A synthetic sparse, leaf-wise binary training (500k rows, 255 leaves) was 0.5–1% faster per run. Its block size is the widest need-fix feature's power-of-two bin count within [128, 512] threads (the fix loop strides over wider features): against fixed 512-thread blocks, higgs 1.006 (3 of 3 pairs), covtype 1.001. A variant that also did the bit-change copy in the last-arriving block of each pair (per-pair arrival counter) measured neutral (covtype 0.9996) and was dropped; so were a variant whose fix block subtracts all of its feature's bins (the smaller histogram read once instead of twice: higgs 0.997, the second read hits cache) and a warp per need-fix feature instead of a block (higgs 1.003, covtype 1.002: within noise, and slower in principle on very wide columns).

**Host round trips (`readback_kernel`, `level_apply_first`, `invalidate_async`, `gradients_no_sync`, `tree_meta_batch`, `tree_end_prealloc`).**
- Each level's two synchronous readbacks are copied by a small default-stream kernel into mapped pinned memory, so the copy starts as the producing kernel ends.
- The partition's apply chain is issued before the tree's short split record.
- No host waits remain on the final level's invalidation or on the CUDA objective's gradients.
- The tree start's ~14 metadata uploads become one copy and one scatter.
- A pooled tree's retained leaf values are preallocated while the GPU applies the final level.
- In the search's profiles, steady GPU idle went 476 → 336 µs per round from the level round trips and 362 → 298 µs from the tree boundary.

**Construct launch and the final level (`pair_block_map`, `final_map_only`, `final_readback_first`, `shape_memo`).**
- A multi-pair level's pair-joint construct launches only the blocks that hold rows (85% of the deep levels' blocks had none): construct −3.8%.
- A tree-completing final level writes only the row → leaf map, with no partition, gap copy or buffer swap.
- The tree end issues its readbacks ahead of the residual map pass.
- The capped construct's block height is memoised per launch shape.
- Tree end 67 → 41 µs.

| | master (f00d9b1a) | this branch | |
|---|---|---|---|
| ms per round (numerai53 benchmark split, tuner on, 500 rounds timed from 200, 12 interleaved pairs) | 5.82 | 5.09 | 1.143x [1.130, 1.156] |
| trees/s at 30k trees (`bench.py` numerai-deep cell, 2 × ABBA) | 163.3 | 185.6 | 1.137x |
| peak device memory (per process) | 11,348 MiB | 11,348 MiB | |

- **Same model, every run:** tree md5 `1c68bf82…` at 30k trees, holdout corr 0.0239, sharpe 1.40; switching any one key off, or all twenty, trains the same model.
- **The 30k number is noisier than the per-round one.** The runtime tuner's saturation floor varied between 80 and 2560 across runs, moving a 30k run by ±5%.
- **Guard workloads:** the evaluator's five guard workloads gain 1.08-1.28x per round (covtype deep 1.28x, missing deep 1.23x, year deep 1.12x, higgs deep 1.10x, numerai53-example 1.08x), all with identical models.
- **The search's lineage:** c053 (fill) 1.141x against the previous master 4befcfb2, c056 + c058 (finder, sync) 1.163x, c060 + c062 (fused level kernels) 1.196x, c059 + c061 (round trips) 1.207x, and c066 (merged, with `pair_block_map` and the final-level keys) 1.281x. #56's own keys are 1.105x of that.

## 10d. The Numerai round after #58: a 5-bit pair-code view of the compact rows

After §10c a numerai53 benchmark-split round was about 4.7 ms on the GPU timeline, of which the whole-row pair-joint
construct took 2.0 ms (43%) and the fused root fill 1.3 ms (28%).
- The construct gathers each leaf's rows of the per-tree compact view, 178 bytes per row on Numerai (two 4-bit columns per byte, ~6.6 32-byte sectors), and adds each row's packed gradient to the joint-table cell lo × span(hi) + hi of every byte.
- It looked DRAM-bound (70% of DRAM in ncu), but reading 36% fewer bytes made it only 2-3% faster: it was bound by load/store issue (77% of the LSU pipe), six warps per row each issuing an index, a gradient and a data load.

A fourth overnight agentic search took about 18% off that round with four `cuda_plan` keys, all default on and bit-identical (identity keys in `ablation.py`, flip cells in the lattice), and one keyless change to the fill. None adds device memory beyond a few KB.

**The code view (`pair_code5`).**
- Where every byte's joint table has at most 32 cells (Numerai's 5-value columns: 25), the fused fill writes each byte's cell index as a 5-bit code, six to a 32-bit word, rows padded to whole 32-byte sectors: 128 bytes per row instead of 178, written into the same buffer instead of the nibble view (28% fewer bytes written).
- The whole-row construct reads the word holding a byte and shifts its code out: the same cell gets the same gradient.
- Any other reader of the nibble view (the other construct kernels, the row → column gathers) first rewrites the nibble view over it, from the fill's own copy of its tables. The view is off where the split path reads the nibble view anyway, and with `compact_prefill` or `graph_quant`.

**One thread per code word (`pair_code5_words`).** A thread takes one code word (six bytes) of a row instead of one byte, so one warp covers a row of up to 32 words and issues one index, one gradient and one coalesced 128-byte load per row, where six warps issued one of each: 63% fewer load/store instructions. Same rows, same cells, same flush; 4 rows in flight at 48 registers, block rows by the occupancy API. Construct 2.05 → 1.27 ms per round.

**The fill (`pair_code5_pack2`, `pair_code5_l2_store`, the slot loop).** With the view the fill had become issue-limited. A thread now packs two code words with four aligned shared loads and one 8-byte store; the code words are written with plain stores, so the last rows stay in L2 for the first construct; and the slot-major root histogram's loop is unrolled whole over hoisted cell pointers (−15% fill instructions). Fill 1.33 → 1.12 ms per round, about 82% of the RTX 5090's DRAM peak.

| | master (0e1a0277) | this branch | |
|---|---|---|---|
| ms per round (numerai53 benchmark split, tuner on, 500 rounds timed from 200, 12 interleaved pairs) | 4.67 | 3.84 | 1.217x [1.211, 1.223] |
| trees/s at 30k trees (`bench.py` numerai-deep cell, ABBA) | 202.1 | 246.4 | 1.219x |
| peak device memory (per process) | 11,348 MiB | 11,348 MiB | |

- **Same model, every run:** tree md5 `1c68bf82…` at 30k trees, holdout corr 0.0239, sharpe 1.40; switching any one key off, or all four, trains the same model.
- **On 1.1** (leave-one-out battery, 21 Oct 2026 on `a82336d8`): `pair_code5` off costs +65% on numerai-deep and +31% on numerai-example, `pair_code5_words` +19% / +9% (numerai-deep corrected for that cell's slow baseline run, see [How this was measured](#how-this-was-measured)); `pair_code5_pack2` is within noise on both cells, and `pair_code5_l2_store`, which has no numerai-deep run, is within noise on numerai-example (−0.5%).
- **Only Numerai-shaped data takes the view:** a 4-bit compact view under feature sampling with at most 32 cells per byte pair. Of the evaluator's five guard workloads, covtype, year, higgs and missing build no compact view and numerai53-example's trees decline the view; all five run at master's speed (0.994-1.003x per round, 3 pairs each; covtype's 0.996x came from the two arms' different tuner picks: 0.999x with the tuner off in both).
- **The search's lineage:** c079 (the view and the code-word construct) 1.194x against master cf10b79a, c077 (an independent implementation of the view on master) 1.058x, c088 (c077's fill pack, stores and gate ported into c079, the fill's slot loop) 1.224x; at 30k trees c079 238.8 and c088 251.4 trees/s against master's 202.2 in the search's single runs.

## 10e. The Numerai round after #61: the code-word construct's grid, adds and flush, the level readbacks, the tree start and the level apply's row builds

After §10d a numerai53 benchmark-split round was about 3.8 ms on the GPU timeline (the sixth search's nsys profile of master):
- the code-word construct (`pair_code5_words`) 1.27 ms (33%) and the code-view fill 1.11 ms (29%);
- the batched apply's gen-bit kernel 0.35 ms and its fused partition kernel 0.18 ms;
- the small level kernels, the level readbacks and the tree start.

A sixth overnight agentic search took about 8% off that round with nine `cuda_plan` keys, all default on and bit-identical, and a tenth that is off by default (identity keys in `ablation.py`, flip cells in the lattice). None adds device memory.

**The code-word construct (`pair_code5_flat`, `pair_code5_slots`, `pair_code5_tall`, `pair_code5_epilogue`).**
- Branch-free adds: a slot without columns adds into 32 dummy cells past the joint tables, which are never zeroed or flushed (128 bytes of shared memory, taken where the block still fits the device's default), and cells are byte offsets. The kernel needs 40 registers instead of 48; 5 rows are in flight per thread, a thread's last rows added as one batch with zero gradients at the unused positions.
- The level grid sized to the kernel's resident block slots: one rows-per-thread for all of a level's pairs, the smallest whose blocks fit the occupancy API's blocks per SM times the SM count; each block the tallest the kernel can launch (32 × 32 threads, one per SM).
- The flush (`pair_code5_epilogue`, **off by default**): every (slot, marginal) item of a thread's six byte slots on one flat `threadIdx.y`-strided index, instead of six serial passes in which most of the block's 32 y-warps had no marginal to add. The search measured it only together with the slot grid and tall blocks; switched on alone against off in this build it made a round 0.5% slower (0.995x [0.994, 0.996], 8 of 8 pairs), so it stays a key for other block shapes and GPUs.
- Construct 1.25 → 1.12 ms per round with the slot grid and tall blocks on the branch-free kernel (nsys, same binary).

**The level readbacks (`readback_fused`).** In the host-launched level loop (single GPU, scalar leaves), the level sync kernel copies each leaf entry it writes into the best-split readback's mapped pinned staging, and the split tree-structure body copies its split's 18 ints into the split-info staging. The default-stream copy kernels after them and their waits go; the host waits with one device synchronize and reads the staging as before.

**The tree start (`const_hess_reads`, `dirty_final_slots`, `hist_zero_quant_half`).**
- With a constant hessian (the objective's `IsConstantHessian`, no GOSS, no weights) the discretizer's min/max and discretize kernels take row 0's hessian instead of reading the hessian array (5.5M floats, twice per tree on Numerai).
- After a tree whose level prefix ended on a complete final level, the next tree zeroes only the histogram slots of the leaves that existed before that level.
- Quantized single-plane training zeroes only the half of each slot that quantized kernels write.

**The level apply's row builds (`apply_inner_rows`, `apply_genbit_rows`).** The batched apply's fused partition and gen-bit kernels (4 rows per thread in 256-thread blocks, compiled under a 1024-thread launch bound at 64 and 40 registers) get second builds at 8 rows per thread in 128-thread blocks, with the block size a compile-time constant: 56 and 34 registers, 9 and 12 blocks per SM, 2.25x and 2x the rows in flight. The host takes them only where the occupancy API gives strictly more rows in flight per SM. Split-inner 0.176 → 0.118 ms per round, gen-bit 0.347 → 0.336 ms (nsys).

| | master (3d72b5c5) | this branch | |
|---|---|---|---|
| ms per round (numerai53 benchmark split, tuner on, 30000 rounds timed from 200, 3 interleaved pairs) | 3.950 | 3.607 | 1.095x [1.053, 1.141] |
| trees/s at 30k trees (`bench.py` numerai-deep cell, ABCCBA; with `pair_code5_epilogue` on) | 246.2 | 268.2 | 1.090x |
| peak device memory (per process) | 11,348 MiB | 11,348 MiB | |

- **The same model on every run:** tree md5 `1c68bf82…` at 30k trees, holdout corr 0.0239, sharpe 1.40. Switching any one key, any group, or all ten trains the same model.
- **What each key is worth**, switched off alone in this branch's build (same binary, 3000 rounds timed from 200, 3 pairs; measured while `pair_code5_epilogue` was still on): `pair_code5_slots` (and with it `pair_code5_tall`) 1.042x, `apply_inner_rows` 1.019x, `pair_code5_flat` (and with it the epilogue) 1.017x, `readback_fused` 1.017x, the three tree-start keys together 1.011x, `pair_code5_tall` 1.008x, `apply_genbit_rows` 1.006x.
- **Reach:** the four construct keys run only on the code view (§10d: a 4-bit compact view under feature sampling with at most 32 joint cells per byte pair). The other six run on every hybrid level-batched training: the evaluator's five guard workloads, none of which takes the code view, were 1.02-1.07x faster per round (3 pairs each).

## 10f. The level apply's aggregate and split-info readback (`aggregate_load_first`, `split_counts_early`)

Two keys from the sixth search's partition candidates, ported onto the master after §10e and kept because a same-binary key-off A/B gains beyond the noise band on at least one shape without losing on any other. Both are default on and bit-identical (lattice flip cells: each key off and both off, on full trees, a binding leaf budget and the bagged multiclass categorical cell). Neither adds device memory.

**The per-split aggregate (`aggregate_load_first`).** The host-launched batched level apply's block-offset prefix (`HybridAggregateBlockOffsetBatchKernel`: one 1024-thread block per split whose local prefix and offset add are global load → add → store chains: the left and right buffers are separate allocations, but the compiler cannot batch loads past stores through the kernel's unqualified pointers) gets a load-first build: each thread loads its run of at most 3 (or 6) chunk counts into registers before any store, sums them there, one block scan of the per-thread (left, right) totals packed in 64 bits gives each run its offsets, and every entry is stored once. The block is sized to the level's largest split (32-1024 threads), so a deep level's few-chunk splits do not run a full-width scan. Splits of more than 6143 chunks and the graph-captured aggregate keep the original kernel. Same integer prefix sums and child metadata.

**The level's split-info readback (`split_counts_early`).** With `readback_fused`, on a non-final level of the classic level loop (single GPU, scalar leaves), the split's 18 ints for the host (child leaf indices, counts and starts, the four sums, smaller/larger by count) are written into the mapped staging by the aggregate kernel, which produces the counts, instead of by the tree-structure body after the partition; the host waits on an event after the aggregate instead of a device synchronize, so its bookkeeping, the next level's descriptor upload and the construct launch overlap the partition kernel. The two orderings the device synchronize gave are kept with events: the histogram stream waits for the partition's completion event before the next level's construct, and the best-split finder's stream waits for an event recorded on the tree stream after the level's tree record (the record reads the cached split infos that the next level's sync kernel overwrites). Final levels keep the full synchronize.

What each key is worth, switched off against on in the same build (500 rounds, 1000 for covtype; T = first call + steady ms × 29999; 2 interleaved pairs, 3 for the later figures; the first figures were measured on a build that also held the two dropped keys below, on in both arms):

| cell | `aggregate_load_first` | `split_counts_early` |
|---|---|---|
| numerai53 benchmark split, deep, stochastic | 1.001 | 1.013 (3 pairs) |
| numerai53 with NaNs | 0.999 | 1.013 |
| covtype, deep, fixedpoint | 1.023, 1.015, 1.020 (3 pairs) | 1.008, 1.044 (3 pairs) |
| higgs, deep, stochastic | 1.002 | 1.015 |
| few-bin 2M × 450 regression | 1.000 | 0.994 |
| NaN-bin 3.5M × 210 binary | 1.008, 1.006 (3 pairs) | 1.009 |
| epsilon-like 388k × 2321 binary | 1.000 | 1.010 |
| year-like 3.4M × 93 regression | 1.002 | 1.017, 1.017 (3 pairs) |

Together against master (a65d34e8; the same 8 cells, 2 pairs + 1 re-timed pair each): 1.013x over the cells, covtype 1.044x, higgs 1.016x, Numerai 1.014x, no cell below its band; the models are md5-identical on every run.

Dropped in the same port (neutral or worse in the same-binary A/B): `root_apply_direct` (the root level's apply computes rows instead of loading the identity index array: 0.993-1.009 on every cell) and `apply_evict_first` (the level apply's split-column loads at evict-first L2 priority: up to 1.025 on deep trees over large data, but 0.98 and 0.91 on covtype, whose data fits in L2 and is reused across levels).

## 10g. The pair-code view at 6 bits (`pair_code_wide`, `pair_code_radix`, `pair_code_wide_regs`)

The code view of §10d (and the code-word construct of §10e over it) is taken only where every byte's joint table has at most 32 cells. A 6-bin column (5 values and a missing-value bin, as in Numerai's data with NaNs) paired with another gives 36 cells, and such a tree used to fall back to the nibble view and the per-byte construct.

**The 6-bit view (`pair_code_wide`, default on, bit-identical).** Where the largest joint table of the tree's sampled columns has at most 64 cells and the 5-bit view does not apply, the fused fill writes each byte's cell index as a 6-bit code, five to a word, through its generic scalar pack (the dp4a packs stay 5-bit). It is taken only where the padded 6-bit row is still smaller than the nibble row: 32 * ceil(B / 40) < B for a row of B byte slots (five codes per word, rows padded to 32-byte units), i.e. every row of 129 bytes or more, and below that only rows of 33-40, 65-80 and 97-120 bytes (at 121-128 bytes, e.g. sampledwide at feature fraction 0.2, the padding makes it larger). The code-word construct, its branch-free adds (the dummy cells past the joint tables are sized to the width) and its flat flush are compiled for both widths; the per-byte code gather stays 5-bit only (a 6-bit tree reads the nibble view there). Same cell per byte, same gradient, same marginal rule. Lattice: sampledwide and sampledwide-mixbins at feature fraction 0.3 (every tree takes the 6-bit view), fingerprints recorded with master's nibble-view build, with the key off, the branchy adds and the per-slot flush.

Switched off against on in the same build (T = first call + steady ms × 29999; 2 interleaved pairs, 3 for the second figures):

| cell | `pair_code_wide` |
|---|---|
| numerai53 with NaNs, deep, stochastic | 1.106, 1.157 (3 pairs; 4.99 → 4.49 ms per round) |
| numerai53 example, stochastic (shallow, with NaNs; 300 rounds timed from 100) | 1.065 (3 pairs) |
| numerai53 benchmark split, covtype, higgs, few-bin, NaN-bin, epsilon-like | 0.998-1.002 (not engaged) |

Against master (a65d34e8; 8 cells, 2 pairs + 1 re-timed pair each): 1.010x over the cells, numerai53 with NaNs 1.103x, no cell below its band; the models are md5-identical on every run.

**Six cells per word in mixed radix (`pair_code_radix`, default on, bit-identical).** A 6-bit row is not only 25% more
bytes than a 5-bit row of the same slots: at 160 bytes (178 byte slots, 40 words: the NaN-Numerai cell at feature
fraction 0.1) every row reaches into a second 128-byte line, and the code-word construct ran at twice the 5-bit
cell's time per round (1.80 vs 0.94 ms; the same NaN data at feature fraction 0.08, 32-word 6-bit rows: 1.14 ms). A
6 x 7 = 42-cell table (int8nan columns with 6 values plus the missing bin) rules out a fixed radix (40^6 is the most
six codes can span in 32 bits), so the word holds three digits per 16-bit half in the slots' own radices:
c0 + n0 (c1 + n1 c2) | (c3 + n3 (c4 + n4 c5)) << 16, with n the slot's joint cell count (lo span x hi span; 1 past
the row). The fill packs it from 16-bit code table entries (the slot's code byte and its cell count); the construct takes the
same counts from the column spans it already reads and decodes a half with two exact quotients
`__umulhi(h << 10, ceil(2^22 / n))` (exact for h < 2^16, n <= 64). It is taken where the 6-bit view is (the padded
6-bit row smaller than the nibble row), every half's three cell counts multiply to at most 2^16 (e.g. 6 x 6 and
6 x 7 tables, not three 42-cell slots in a half), and the radix row is shorter: ceil(B / 6) against ceil(B / 5)
words, padded to 8 (B = 178: 32 against 40 words). The branch-free construct needs 48 registers (40 at 6 bits),
still one 32-warp block per SM. Same cell per slot, same gradients, same flush: bit-identical. Not extended (yet) to
trees whose 6-bit row is larger than the nibble row but whose radix row is not (sampledwide at 121 slots: the lattice
cell asserting which trees decline the view would change).

| cell | `pair_code_radix` off → on |
|---|---|
| NaN-Numerai, deep, stochastic (same binary, 3 pairs) | 1.137 (4.38 → 3.85 ms per round; same-arm spread 0.5%) |
| NaN-Numerai, nsys, 60 rounds, per round | construct 1.73 → 1.22 ms (55 of 60 trees radix, 32 x 32 blocks; 5 keep 6 bits) |
| NaN-Numerai, nsys, fill per tree (median) | 6 bits 1.48-1.50 ms; radix with the cell counts as a second byte table 1.53 ms, as 16-bit (code, count) entries 1.46 ms |
| numerai53 benchmark split, covtype, higgs | not engaged (5-bit view, or no code view) |

Cells harness against master 06bb754b (2 pairs; with the search parent's `level_regions_presort`, not kept):
numerai53bench 1.001, NaN-Numerai 1.116 (4.386 → 3.928 ms per round), covtype 1.008, higgs 1.004; md5-identical on every
run; lattice 443/443 (sampledwide and sampledwide-mixbins at feature fraction 0.3 now take the radix view on every
180/181-slot tree and match master's fingerprints, with the branchy adds and the per-slot flush);
`tests/python_package_test/test_cuda_pair_code_radix.py` trains five shapes (6 x 6, 6 x 7 and mixed 3-8 value tables,
bagged, both quantization modes) with the key on and off.

**The wide codes packed by register coefficients (`pair_code_wide_regs`, default on, bit-identical).** With the radix
row as short as the 5-bit row (32 words), NaN-Numerai's code-word construct costs what numerai53's does (~1.15 ms per
tree), but its fused fill did not: 1.46 ms per tree against the 5-bit fill's 1.18 ms. The 6-bit and radix views were
packed by the generic scalar loop (per word: six shared byte loads, six code-table loads and a division by the row
words), the 5-bit view by a word-per-thread pack with its multipliers in registers. Both wide words are linear in their
slots' nibbles: w = sum_j lo_j LM_j + hi_j HM_j, LM_j = span(hi) x place_j, HM_j = has_hi x place_j, with place 2^6j (6
bits) or 1, n0, n0 n1, 2^16, 2^16 n3, 2^16 n3 n4 (mixed radix). Every cell is below its slot's count and every radix
half below 2^16, so no term carries into another and the sum is the generic pack's word. The fill now keeps each thread
on fixed words of its rows, takes their coefficients from the code table once, reads the bytes as funnel-shifted aligned
shared words (the 5-bit pack's 16 bytes of shared slack; where they do not fit, the generic pack runs) and sums two
slots per `__dp2a` (16-bit coefficient pairs against the nibble words' byte lanes, grouped so a group never crosses a
radix half or a 12-bit 6-bit group: 6-bit (0, 1) (2, 3) 4 at bits 0, 12, 24; radix (0, 1) 2 | 3 (4, 5) at bits 0 and
16). A radix low-nibble coefficient is at most 2^16, equal only where span(lo) is 1 (its low nibble always 0), so it is
kept mod 2^16 exactly. A thread packs two words (twelve or ten slots, four shared loads, one 8-byte store) like the
5-bit pack under `pair_code5_pack2` (off: the generic pack); a 6-bit word starting on an odd byte groups its slots 0 |
(1, 2) | (3, 4) at bits 0, 6, 18. Rows of any even word count up to twice the block's threads are served (40-word rows:
25 rows per pass). The one-word-per-thread variants below were measured on the way and removed. The slot-major radix and
6-bit fills' stack frames went from 24 bytes to 0.

| NaN-Numerai radix fill per tree (nsys, 40 rounds, mean) | ms |
|---|---|
| generic scalar pack (parent) | 1.462 |
| one word per thread, scalar multiply-adds | 1.313 |
| one word per thread, dp2a | 1.271 |
| two words per thread, dp2a (default) | 1.224 (5-bit fill on numerai53: 1.178) |

| NaN-Numerai with `pair_code_radix` off: 6-bit fill per tree, 40-word rows (nsys, 30 rounds) | ms |
|---|---|
| generic scalar pack (key off) | 1.479 |
| two words per thread, dp2a (key on) | 1.280 |

Cells harness against master 06bb754b (2 pairs, with the parents' keys, `level_regions_presort` included), final build:
numerai53bench 0.999, NaN-Numerai 1.218 (4.399 → 3.608 ms per round; the parent measured 1.116-1.134), covtype 1.004,
higgs 1.011, md5-identical on every run; lattice 443/443. Same binary, key off → on, NaN-Numerai (2 pairs each): first
variant 1.043; final 1.060 (3.848, 3.841 → 3.631, 3.619 ms per round); with `pair_code_radix` off in both arms (every
tree on the 6-bit view) 1.041 (4.394, 4.371 → 4.227, 4.195 ms); bagged (`bagging_fraction` 0.5, 200 rounds, final build)
3.586, 3.583 → 3.362, 3.364 ms per round (1.066). Not engaged on numerai53bench (5-bit), covtype and higgs (no code
view). `tests/python_package_test/test_cuda_pair_code_wide_regs.py` trains the radix test's five shapes with the key on
and off under the default plan, with `pair_code5_pack2` off (the generic pack in both arms), with `pair_code_radix` off
(6-bit trees of 32 and 40 words per row), and with both off.

---

## 10h. Bagged training (`bagged_code_view`, `oob_node_table`, `bagging_fused_scan`)

The first profile of a bagged CUDA training (`bagging_fraction` < 1, `bagging_freq: 1`; the visible cells' data with
the two bagging parameters added) found two costs that only bagging pays.

**The code view under bagging (`bagged_code_view`).** The pair-joint code view (§10d, `pair_code5`, `pair_code_wide`)
is written by the fused root-histogram fill only, and that fill was requested only when the root leaf is every row,
i.e. never under bagging. A bagged tree's fill therefore wrote the nibble view, and every level ran the capped
nibble pair-joint kernel (`CUDAConstructDiscretizedHistogramPairJointCappedKernel`): on the 5-value Numerai data at
`bagging_fraction` 0.5, 2.98 ms per round of construct against 0.78 ms with the code-word kernel. With the key the
bagged tree still runs the fused fill for the code view it writes; the histogram of every row it accumulates is
discarded (the root is the bag, built by the root level's gathering construct like any later level). The fused fill
runs only where the code view is taken (the `pair_code5` predicate, decided at the fill before the launch); a bagged
tree whose columns decline the view (joint tables over 64 cells, a code row no smaller than the nibble row, ...) takes
the plain tiled fill, as without the key, and pays no discarded histogram (`FALCATA_DEBUG=diag`: "bagged tree without
the code view: plain tiled fill"). Same rows, same integer sums per histogram: md5-identical (the lattice's bagged
cells, and key on/off on every shape below).

**The validation and out-of-bag pass (`oob_node_table`).** `GBDT::UpdateScore` scores validation sets and out-of-bag
rows by walking the tree after `ToHost` has freed the tree's device structure arrays; the legacy path re-uploaded
5-7 structure and categorical arrays (allocations, synchronous copies, stream sync, and frees per tree per dataset)
and chased split feature -> column -> per-feature tables per level. The key pre-resolves each internal node's device
column pointer, bit width/stride/shift, bin range and offset, most-frequent bin, missing bin or categorical bitset
(inlined inside the 48-byte record for <=64 inner bins, packed contiguously after the node table for >64 inner bins),
threshold, and children directly into a persistent 4-slot pinned host staging ring owned by `CUDAColumnData`, uploads
them with one async H2D copy into reusable device scratch, and traverses in 256-thread blocks without per-level column
pointer chasing or `EnsurePackedViewOnDevice()` uploads. Covers numerical, categorical, scalar-leaf, and vector-leaf
trees on both the per-column view and the packed per-tree OOB view.

**The bagging sample (`bagging_fused_scan`).** The device bag (`cuda_bagging.cu`) was a flag pass, a three-kernel
global prefix sum over the flags and a scatter (~60 us per round at 4M rows, five launches and ~32 bytes of traffic
per row). With the key it is three kernels and no 4-byte/row flag array: each 512-thread block (2 rows/thread =
1024-row tile) draws Philox4x32-10 once, packs its 32 warp ballots into an L2-resident 1-bit/row `uint32_t` bitmask
(125 KB/M rows) and writes its tile kept count; one block scans the tile counts in 4096-block vectorized `int4` passes
(also writing the total bag count directly to mapped pinned host memory when available); and each block reads its 32
masks from L2 in one coalesced 128-byte load, scans warp counts in warp 0 via `__shfl_up_sync`, and scatters every row
without a second Philox pass. The same draws and the same [in-bag ascending | out-of-bag from the tail] layout. CUDA
builds only (32-lane ballots); ROCm keeps the global scan. higgs, bagging 0.5, 63 leaves depth 6 (3 pairs): 1.148 ->
1.125 ms per round (1.020, spread 0.002); at 1023 leaves (2 pairs): 2.061 -> 2.045 (1.008).

Same-binary A/B, key off vs on (steady ms per round, median of rounds 150..300 (400 for higgs), tuner on, one
`$HOME` per run, 2 interleaved pairs; md5-identical in every pair):

| data (bagging_fraction) | `bagged_code_view` off -> on | `oob_node_table` off -> on |
|---|---|---|
| numerai53 benchmark split, deep, stochastic (0.5) | 5.576 -> 3.182 (1.75x) | 5.619 -> 5.573 (1.008) |
| numerai53 with NaNs (0.7, 1 pair) | 5.069 -> 4.558 (1.11x) | |
| covtype, deep, fixedpoint (0.7) | (not 4-bit) | 4.891 -> 4.751 (1.029) |
| higgs, deep, stochastic (0.5) | (not 4-bit) | 2.073 -> 2.035 (1.019) |
| higgs, deep, stochastic (0.3) | (not 4-bit) | 1.815 -> 1.759 (1.032) |

Measured neutral and dropped (no code left): skipping the discarded all-rows histogram in the code-only fill (fill
1158 -> 1164 us: the fill is bound by its gather and stores); two rows per thread in the node-table walk (215 -> 214
us on the packed view, 124.5 -> 123.7 on the per-column view: the walk is bound by its scattered bin reads, not by
the dependent chain); `final_map_only` under bagging (the in-bag score's restore copy dropping the pending partition:
3.134 vs 3.143 and 1.2436 vs 1.2418 ms per round).

Unbagged training takes none of these paths (cells quick check: 0.998-1.001 on the four visible cells, md5-identical).

## 10i. Objective gradients (`gradient_fp64_lean`, `softmax_registers`)

The objective's gradient kernel runs once per round over every row (once per class for multiclass), in double
precision, and stores only the float casts of the gradient and hessian. On consumer GPUs the FP64 pipe runs at 1/64 of
the FP32 rate, so these kernels are FP64-bound, not memory-bound: higgs (4M rows, binary) spent 173 us per round in
`GetGradientsKernel_BinaryLogloss` (~50 FP64 instructions per row: libdevice exp, a correctly rounded division),
covtype (581k rows x 7 classes) 223 us in `GetGradientsKernel_MulticlassSoftmax` (178 DFMA + 48 DADD + 36 DMUL per row).

**`gradient_fp64_lean` (binary logloss, with or without sample and label weights).** The response -s/(1 + e^x) (x = label *
sigmoid * score) and the hessian |r| (s - |r|) are evaluated with ~16 FP64 operations per row: e^x = 2^m 2^(j/64) e^r
(a 64-entry table, Cody-Waite reduction with ln2/64 split in two doubles, |r| <= 0.0054), e^r's head in double Horner
and its r^3 tail in fp32, the quotient from an fp32 reciprocal (`__frcp_rn`, correctly rounded whatever the
build's division flags: the bound assumes it) refined by one double Newton step. The derivation in
`cuda_binary_objective.cu` bounds the response's error by 2^-44.2 (the original's double is within 2^-50 of the true
value); the hessian's bound is that times s / (s - |r|) (the cancellation in s - |r|). Only the floats are stored, and
round-to-nearest is monotone: if the approximation's distance to the nearest float rounding midpoint (its low 29
mantissa bits against 2^28) exceeds the bound (margin 2^-42: 2^11 double ulps), every double within the bound, the
original's included, rounds to the same float, which is then produced by integer rounding. Otherwise (|x| > 80, float
subnormal or overflow results, s - |r| below about 2^-16 s, a near-midpoint value) the row runs the original double expression.
Sample and label weights multiply both arms' values in the original's order (each rounded product adds 2^-52 to
the bound; intermediate products must stay in double's normal range). Fallback share: ~0.002% of rows for |x| <= 5; the hessian check sends rows with x < -10 (confidently wrong) to the
original path. Random (score, label, sigmoid) triples rarely land near a rounding midpoint, so they understate the
error; inputs aimed at midpoints (the response, the hessian or the weighted product 2^-36 to 2^-56 from one, with label
and sample weights), run against copies of the kernel with a smaller margin, mismatch at 128 ulps (2^-46) and not at
256 (2^-45): the worst disagreement is about 2^-45, inside the 2^-44.2 bound and 8-16x below the 2^-42 margin. Under
`SCORE_T_USE_DOUBLE` (meta.h) the original stores the unrounded double, so the key is compiled out there.

**`softmax_registers` (multiclass softmax, at most 32 classes).** The kernel staged each row's class scores in a
row-major global double scratch (num_class doubles per thread, uncoalesced, six passes) for `SoftmaxCUDA`; with the key
they stay in registers (capacity 8, 16 or 32, the runtime class count guarding every unrolled step: 44 / 60 / 64
registers, `__launch_bounds__(1024)`; at 32 part of the array spills to thread-interleaved local memory, 120 bytes,
which stays coalesced), with the same operations in the same order. More classes keep the scratch kernel. 24 classes,
1M rows (nsys, 30 rounds): the kernel 1645 -> 1063 us per round, md5-identical.
A lean softmax was examined and not built: the hessian factor p (1 - p) and the label's p - 1 cancel when p -> 1, and
on covtype 59% of warps hold such a row (1 - p_max < 3e-5) by round 300, 100% by round 600, so the fallback would run
in nearly every warp.

Same-binary A/B (key off vs on, the cells protocol, 3 interleaved pairs, tuner on, md5-identical in every run):

| cell | key | kernel us/round off -> on (nsys) | steady ms/round off -> on | 30000-round ratio |
|---|---|---|---|---|
| higgs-deep-stoch (binary) | `gradient_fp64_lean` | 173 -> 92 | 2.483 -> 2.380 | 1.059 |
| covtype-deep-fixed (7 classes) | `softmax_registers` | 223 -> 191 | 4.285 -> 4.167 | 1.025 |
| higgs-deep-stoch, `bagging_fraction` 0.5 (2 pairs in one process, rounds 150..400) | `gradient_fp64_lean` | | 2.027 -> 1.951 | 1.039 |

covtype's gain exceeds the kernel's own 32 us: the 32 MB scratch no longer passes through L2 every round. Regression
objectives (the Numerai cells) take neither path.

---

## 10j. The per-column quantized construct on deep levels (`dense_level_row_blocks`, `dense_block_map`)

Where the pair-joint construct does not run (8-bit columns, i.e. more than 16 bins, and 4-bit data outside `pair_hist`), a quantized level's histograms come from the per-column dense batched kernel. Its grid is sized for the level's largest smaller leaf, and every leaf used to spread its rows over all of that grid's block rows (ceil(rows / grid rows) per thread). On a deep level with hundreds of pairs each block then zeroed and flushed a whole partition table for a few dozen rows, and most launched blocks of the small leaves had nothing to do: on higgs (4M x 28, 255 bins, 1023 leaves, depth 10) the construct cost grew with depth, from 160 us at the root to 324 us at level 9 (2 x 98 x 246 blocks) for at most half the rows.

**`dense_level_row_blocks` (default on, bit-identical).** As `level_row_blocks` for the pair-joint kernel: on a level with several pairs a thin leaf takes the largest leaf's rows per thread of the launched grid, capped at the grid formula's own target (`batch_construct_min_rows_per_thread`, 64), so a small leaf fills a few whole blocks and its other block rows exit before zeroing their table. The cap keeps the spread of the large leaves of a shallow level: uncapped, the second leaf of a two-pair level lost half its blocks (higgs level 2: 78 -> 87 us; 4M x 28, 31 leaves, depth 5: 0.989x). No block holds more rows than the largest leaf's blocks, which the grid's packed 16+16-bit overflow guard already bounds (`DenseLevelRowsPerThreadFloor`). The host passes the value; the graph flow (`graph_quant`) derives it on the device from the level's sizes.

**`dense_block_map` (default on, bit-identical).** As `pair_block_map`: a host-launched level with several pairs launches only the block rows with rows, counted on the host per pair by the kernel's own row grouping from the host copy of the leaf counts, and each block finds its pair and block row in the pairs' first-block prefix (`BlockPrefix`, shared with the pair-joint kernel; 256 pairs here, so that the launch-bound rounds of small shapes do not carry a 2 KB parameter per launch). On higgs level 9 goes from 48k launched blocks to 1.7k.

A level with more pairs than the prefix holds (more than 256: trees deeper than 10 levels with more than 512 leaves) launches one block-mapped grid per 256 pairs, each reading its pairs' descriptors from an offset into the level's descriptor array (the kernel is unchanged). Before, such levels took the plain grid: every pair times the largest leaf's block rows. 4M x 28 continuous, binary, 4095 leaves, depth 12 (steady ms per round, 300 rounds, 2 runs each, same binary): map only up to 256 pairs 2.863 / 2.833 -> chunked 2.568 / 2.551 (1.11x; master 3.217 / 3.226, `dense_block_map` off 3.029 / 3.074). 1M x 50, 2047 leaves, depth 11, bagging 0.8: 1.393 / 1.390 -> 1.395 / 1.381 (neutral: its deep levels hold few rows). Models md5-identical; the visible cells never exceed 256 pairs (unchanged). 60k x 20, 4095 leaves (launch-bound): 0.951 / 0.940 -> 0.938 / 0.945; 400k x 40, 4095 leaves, fixedpoint, bagging 0.6: 1.188 / 1.188 -> 1.192 / 1.184 (neutral).

Measured (cells harness, T = first call + steady ms x 29999, 2 interleaved pairs). Both keys off against on in the same build: higgs 1.210, 1.203 (2.49 -> 2.06 ms per round; the construct 1.37 -> 0.96 ms per round, level 9 324 -> 104 us, 48k -> 1.7k launched blocks), covtype 1.013, 1.018 (the construct 570 -> 442 us per round); `dense_block_map` off against on: higgs 1.093, covtype 1.023. Earlier steps against master: the uncapped floor alone higgs 1.094, covtype 1.000. Against master (2330477a), quick checks: numerai53bench 0.998-1.004, numerai53bench with NaNs 0.997-1.003 (pair-joint construct: not engaged), covtype 1.005-1.014, higgs 1.192-1.199. Steady ms per round, master -> this (2 runs each, 400 rounds): 4M x 28 continuous, binary, 31 leaves, depth 5: 0.968 -> 0.962; 3M x 60 64-value columns with NaNs, regression, 63 leaves, fixedpoint, bagging 0.7: 2.455 -> 2.419; 1.5M x 100 continuous, 15 leaves: 0.537 -> 0.526; 1M x 120 16-value columns with NaNs, 255 leaves, fixedpoint, bagging 0.8: 1.564 -> 1.522; 300k x 40 continuous, 5-class, 63 leaves: 1.851 -> 1.833; 100k x 500 continuous, feature fraction 0.3, 255 leaves: 0.997 -> 0.963; 50k x 20, 127 leaves, fixedpoint: 0.399 -> 0.399; 2M x 200 32-value columns with NaNs, 3-class, 511 leaves, bagging 0.5: 11.70 -> 10.99; 2M x 300 3-value columns (pair-joint): unchanged; bagged higgs and covtype (fraction 0.6): 2.223 -> 1.957 and 4.842 -> 4.784. A floor of 2x or 4x the largest leaf's rows per thread was slower on higgs (2.19, 2.21 vs 2.15 ms). Models md5-identical everywhere; lattice green. Non-quantized training keeps its grouping (float partial sums depend on it).

Together with §10i (`gradient_fp64_lean`, `softmax_registers`; different kernels, the gains add), against master (2330477a), two quick checks of 2 pairs per cell: numerai53bench 1.000 / 1.003, numerai53bench with NaNs 1.000 / 0.997, covtype 1.040 / 1.037, higgs 1.246 / 1.250 (2.46 -> 1.97 ms per round); bagged (fraction 0.6, 400 rounds, 2 pairs): higgs 2.197 -> 1.823 ms per round, covtype 4.868 -> 4.485. md5-identical everywhere; lattice 341/341.

With `fix_subtract_masked` (§10c, quantized fix + subtract in one launch; again a different kernel) and the chunked `dense_block_map` for levels of more than 256 pairs (the visible cells never reach it), against master (2330477a), two quick checks of 2 pairs per cell: numerai53bench 1.005 / 1.000, numerai53bench with NaNs 1.000 / 0.995, covtype 1.065 / 1.071 (4.25 -> 3.99 ms per round), higgs 1.266 / 1.264 (2.47 -> 1.95); bagged (fraction 0.6, 400 rounds, 2 pairs): higgs 2.200 -> 1.781 ms per round, covtype 4.820 -> 4.392; the higgs cell at 4095 leaves, depth 12 (levels over 256 pairs, 300 rounds, 2 pairs): 5.260 / 5.114 -> 3.110 / 3.076. `fix_subtract_masked` off against on in this build (2 pairs): covtype 1.027 (4.115 -> 4.006 ms per round), higgs 1.018 (1.985 -> 1.949; 1.005 on master, whose round is longer). md5-identical everywhere, also with every key of the combination off against on at 20 rounds on small shapes (64 rows and 3 leaves; 1023 leaves on 5000 rows; 4095 leaves depth 12 bagged; 2047 leaves with feature sampling and NaNs; leaf-wise 3-class); lattice 341/341.

Measured and dropped (no code left): balancing the row data's column partitions for quantized training (`partition_balance`: the greedy division fills every partition but the last, so on 4M x 28 255-bin columns it is 24 + 4 and the 24-wide blocks of the second partition run 4 active columns through the whole row gather; re-divided to ceil(columns / partitions) = 14 + 14). Same-binary A/B, 2 pairs, md5-identical: higgs 1.010 (1.949 -> 1.929 ms per round; the construct 955 -> 951 us: the root level 157 -> 120 us, level 1-2 -6 us, but levels 4-9 +4..11 us each, their block rows now 36 x 64 rows instead of 21 x 64), numerai53bench 1.005, numerai53bench with NaNs 0.994, covtype 1.002 (one partition, unchanged). Keeping the old block rows (narrower 14 x 21 blocks): higgs 0.990. A lower rows-per-thread floor with the balanced blocks was not monotone (40: 1.018, 32: 0.94).

---

## 10k. The level sync of narrow data (`sync_used_narrow`)

`readback_fused` makes the used-task level sync kernel (`SyncBestSplitForLevelUsedTasksKernel`) mirror each leaf entry it writes into the host's mapped staging, so that the level's separate copy kernel and its cross-stream hand-off go. That kernel was chosen only for a feature-sampled tree or a task list wider than one sync block (1024 tasks): on narrow data (higgs 28 features, covtype 54) the level still ran `SyncBestSplitForLevelKernel` (no mirror) followed by `CopyToMappedHostKernel` on another stream, about 5 us of GPU idle per level (one event hand-off plus the copy), 10 levels per tree.

**`sync_used_narrow` (default on, bit-identical).** A task list that fits one sync block takes the used-task kernel as well (one block per leaf role and pair over every task; the kernel documents why any fold order returns the original's unique winner and replays the original on a non-finite gain), so the mirror engages on these shapes. Shapes with more than one sync block, or with feature sampling, already ran it and are unchanged.

Measured (cells harness, same binary, key off against on, T = first call + steady ms x 29999, interleaved pairs): higgs 1.022 (3 pairs, 2.397 -> 2.344 ms per round), covtype 1.055 (4 pairs, 4.18 -> 3.95 ms per round, every pair 5-6%). Models md5-identical; `tests/python_package_test/test_sync_used_narrow.py` (one feature to 1200 features, multiclass, bagged, feature sampled, non-quantized).

Launch-bound levels (covtype: 70 levels per round, kernels of 1-4 us, about 45 us of host API calls per level) are where this pays most: the level's chain from the sync kernel to the next gen-bit launch is the host's, and the mirror takes the copy kernel and an event hand-off out of it. Full quick check against master (with the parent's gradient keys): covtype 1.078, higgs 1.050, the numerai cells 1.003 and 1.001 (they already ran the used-task kernel), lattice 341/341, guards md5-identical.

Measured and dropped on the same profile (same-binary A/Bs, md5-identical, no key kept):
- **Aggregate folded into the gen-bit kernel** (a ticket per split, the block finishing a split's last chunk runs the aggregate body, one launch less per level): covtype 0.985 and, with the kernel capped to 40 registers, 0.961; higgs 0.997 / 0.994. The fused kernel needs 48-56 registers against 34 (occupancy of the bandwidth-bound gen-bit kernel) and the last block's scan runs at the gen-bit block size; the saved launch does not pay it back.
- **The tree-structure splits of a small level as a kernel argument** (no host-to-device copy on the tree stream): covtype 1.000 (4 pairs): that copy is not on the level's critical path.
- **Two rows per thread and occupancy-sized blocks in the out-of-bag score traversal** (bagged higgs, 95 us of a 2.3 ms round): 94 us, 0%: the pass is bound by its gathers, not by the dependent-load chain.
- **The level sync run by the warp finder** (`find_sync_fused`, measured after the merge with §10j and `fix_subtract_masked`): each (pair, leaf role) counted its finished find warps (release fence + atomic), and the warp completing the leaf reduced the leaf's task slots (read through L2) into its best-split entry and the readback mirror, so the sync launch went. md5-identical, the sync kernel gone (covtype -150 us per round), but the finder grew by 220 us per round (96 -> 118 registers inlined; with the body out of line the registers stayed at 96 and it was slower still): same-binary covtype 0.994 / 0.987, higgs 1.000 / 0.994. The sync costs one in-stream launch gap (0.7 us) plus a ~2 us kernel per level; the fusion puts a release fence, an atomic round trip and a one-warp fold of the leaf's slots on each leaf's critical path, which costs as much or more.
- **The used-task sync block sized by the task count** (whole warps for about two tasks per thread, 32-256 threads, instead of 256 at any count): the kernel did not get shorter on covtype (2.14 -> 2.26 us per launch; it waits on its dependent descriptor, leaf-struct and slot loads, not on the block reduction): covtype 0.994, higgs 1.004.
- **Device-scope atomics for the quantized per-column construct's global flush** (`ATOM.E.ADD.STRONG.GPU` instead of `.SYS`): higgs 0.992, covtype 0.999, md5-identical: the flush is not bound by the atomics' scope.
- **`graph_quant:on`** (the captured graph level loop for quantized training, opt-in) on the same build: covtype 3.76 -> 11.69 ms per round, higgs 1.90 -> 13.07 (md5-identical): the graph body has none of the host-launched level's fast kernels; not a candidate for a default. (Removed in 1.2: the complete device tree and the `device_levels` prefix serve the quantized depth-limited trees it served.)

Merged with §10j's construct keys and `fix_subtract_masked` (against master 2330477a, the cells harness, 2 pairs per cell): numerai53bench 1.000, numerai53bench with NaNs 1.001, covtype 1.138 (4.28 -> 3.76 ms per round), higgs 1.297 (2.47 -> 1.90); md5-identical, lattice 341/341, guards md5-identical. Bagged (fraction 0.6, 400 rounds, rounds 150.., 2 pairs, own `$HOME` per run): higgs 2.20 -> 1.755 ms per round, covtype 4.83 -> 4.14 (4.39 without `sync_used_narrow`), same models. Synthetic shapes, master -> this (300 rounds, median of rounds 150.., 2 runs each, md5-identical): 50k x 20 continuous, binary, 127 leaves, fixedpoint 0.389 / 0.395 -> 0.352 / 0.351 ms per round; 1M x 120 16-value columns with 10% NaNs, regression, 255 leaves, bagging 0.8 1.193 / 1.196 -> 1.037 / 1.040; 300k x 40 continuous, 5 classes, 63 leaves 1.844 / 1.838 -> 1.639 / 1.655; 100k x 500 continuous, feature fraction 0.3, 255 leaves 0.978 / 0.980 -> 0.897 / 0.891.

---

## 10l. Sparse-ish CUDA data on the dense row-wise bin (`dense_rowdata`)

The host builds the row-wise bin as a sparse multi-value bin when the features' average `sparse_rate` (the share of each feature's rows in its most frequent bin) is at least 0.25, LightGBM's CPU heuristic. That is not only zero-heavy data: a uniform 4-value integer column alone sits at 0.25. On the CUDA learner the sparse bin forces a host `MultiValSparseBin` build and routes training off the dense batched level, device-tree, and oblivious kernels (`SupportsBatchedLevel` needs the dense bin), costing both multi-second init overhead and slower per-round histograms on moderately sparse tabular matrices.

**`dense_rowdata` (default on; bit-identical for quantized training).** On the CUDA learner, `Dataset::RowWiseSparseThreshold` raises the sparse cutoff when the dense bin (rows × columns at the widest column's width: 1, 2 or 4 bytes) needs at most a quarter of the total memory of the Dataset's device (`kDenseRowDataMaxDeviceShare`; the device is the Dataset's `gpu_device_id_`, set from the config the Dataset is constructed with, not the Booster's `gpu_device_id`): `+infinity` (always dense) for quantized training (`quant_mode` stochastic or fixedpoint), and `0.65` average `sparse_rate` for non-quantized training (`quant_mode="none"`). Above those thresholds (or when the dense bin exceeds `kDenseRowDataMaxDeviceShare`), training keeps the sparse row-wise bin. `GetShareStates` computes the threshold once and hands the same value to the row-wise offsets, the host bin and the host-bin skip, so the layout and the fill always agree. It applies to the row-wise bin only: the feature groups keep their layout, and datasets below 0.25 already took the dense bin.

- Quantized and moderately sparse non-quantized training: integer histograms sum to the same values whichever kernel and row grouping builds them, so quantized training takes the dense bin at any average `sparse_rate` while it fits within `kDenseRowDataMaxDeviceShare` (byte-identical with `dense_rowdata:off`). Non-quantized CUDA training (`quant_mode="none"`) also takes the dense bin when the average `sparse_rate` is below `0.65` and the dense bin fits—eliminating the costly host `MultiValSparseBin` build and enabling batched level, device-tree, and oblivious dense kernels on moderately sparse tabular matrices (such as 2.37M × 366 datasets with ~0.39 average `sparse_rate`), while keeping CSR sparse storage for genuinely sparse matrices (`>= 0.65` average `sparse_rate`). Under `nonquant_deterministic:on`, dense non-quantized training remains run-to-run deterministic via 64-bit fixed-point accumulation (section 10v), though dense and sparse layouts can group float sums differently when not exact.
- The size rule reads the device's total memory, never the free memory: the layout is a function of the data, the config and the device, not of what else runs on the GPU. A dataset above the share keeps the sparse bin (bit-identical for quantized training); a dense bin within the share that does not fit next to another process's allocations fails its allocation like any other device buffer, it does not switch layout.
- Multi-GPU (`num_gpu` > 1): the ranks must lay out the same row-wise bin, since the histogram all-reduce exchanges `num_total_bin_` values per rank and the dense layout runs the batched level flow, the sparse one the per-leaf flow (different collectives; on master and with the key off, quantized multi-GPU on the sparse bin stops with the Fatal "multi-GPU + quantized gradients requires the hybrid level flow"). Each rank trains its own Dataset (`CopySubrowToDevice`: its row share, its card), so the rule is not evaluated per rank: `NCCLGBDT::Init` decides it once, the largest rank's row count (ceil(rows / devices), all rows for feature-parallel) against the smallest total memory over the ranks' devices (and over the machines), and hands the outcome to every rank's Dataset (`Dataset::SetDenseRowDataFits`). Dense on one rank means dense on all. The one-GPU path computes it from the Dataset itself, unchanged. Checked on this one-GPU box through a single NCCL rank (`num_gpu=2` clamps to one device; `test_dense_rowdata_multi_gpu_decided_once`); two ranks not run.
- Host memory and construct time: very sparse data is where the key gains most, and there the host still builds the row-wise bin (`CanSkipHostMultiValBinForCUDA` is false with a multi-val group or any sparse column bin), now the full dense one, rows x columns bytes and up to a quarter of the device's memory (8 GB on a 32 GB card), where the key off builds a sparse bin of a few MB; the device holds the same dense bin. Measured (same binary, key off vs on, 4 runs each, `runs/e006h/construct_sparse.sh`): `Dataset.construct` is unchanged (the layout is chosen at learner init): 300k x 1000 at 99% zeros 0.59 vs 0.59 s, 300k x 3000 at 99.8% zeros 0.98 vs 1.00 s; the first training round (learner init, host bin, device copy, one tree) is shorter with the key, 0.38 -> 0.21 s and 0.61 -> 0.38 s; the host RSS peak during it (above the RSS after construct, CUDA context included) 683 -> 649 MB and 791 -> 1135 MB, i.e. +0.34 GB host on the 900 MB dense bin of the wider shape.

Measured (same binary, key off against on, median ms per round over rounds 40..200, every model md5-identical to master's and between the arms; key off reproduces master's times): 800k x 200 with zeros and NaNs, feature fraction 0.5, 127 leaves 3.12 -> 1.92; 200k x 200, the same columns 2.32 -> 0.74; 300k x 200 binary at 30% / 60% / 90% / 97% zeros 2.86 -> 0.63, 2.36 -> 0.60, 1.61 -> 0.54, 1.28 -> 0.51; 300k x 1000 at 99% zeros 3.65 -> 1.30; 300k x 3000 at 99.8% zeros 4.91 -> 1.39; 400k x 120 10-value columns, 4-class, bagging 0.7 4.38 -> 1.66; 300k x 300 3-value columns, fixedpoint, feature fraction 0.3, 255 leaves 3.34 -> 0.47; 200k x 50 with zeros and NaNs, bagging 0.5, 31 leaves 0.65 -> 0.30. Five dense shapes (rates below 0.25, bagged or not): unchanged (0.99-1.01). Of the cells only `hidden#1` (2M x 450 4-value columns, a fifth of them 63% zero: average rate 0.35) is sparse without the key; the others, bagged higgs and covtype and the Numerai cells are dense either way. Cells harness against master (d919b841, strict timing, 3 pairs, T = first call + steady ms x 29999): `hidden#1` 7.21 (13.28 -> 1.84 ms per round, first call 1.20 -> 0.16 s), the other seven 0.998-1.001; score 1.2803 [1.2783, 1.2822], md5-identical everywhere. Same binary, key off against on: `hidden#1` 7.21, higgs 1.000, `hidden#2` 0.998.

---

## 10m. Random forest on the device (`rf_device_objective`, `rf_lazy_train_score`)

`boosting=rf` on the CUDA device took the host objective (`ObjectiveFunction::CreateObjectiveFunction` excluded rf
from the CUDA objectives), so `boosting_on_gpu_` was false and the forest paid for it on every tree: the constant
gradients and hessians went host-to-device synchronously (`CUDASingleGPUTreeLearner::BeforeTrain`, 2 x 16 MB on
4M rows), and the score updater kept a host mirror, copying the whole score column back after each of the four score
operations a forest runs per tree (rescale to the sum, in-bag add, out-of-bag add, rescale to the average: 4 x 32 MB
of pageable copies on 4M rows). On higgs (4M x 28, 1023 leaves, depth 10, bagging 0.632, stochastic) that was 8.4 of
10.8 ms per round; the kernels themselves took as long as gbdt's.

**`rf_device_objective` (default on).** rf takes the CUDA objective like gbdt. `RF::Boosting` (once, at `Init`) hands
the objective's kernel a device column of the init score, and the gradients and hessians it writes stay in the device
buffers for every tree; the train and validation score updaters keep no host mirror; the metrics take the CUDA metric
path (`Metric::CreateMetric` now gives rf the CUDA metrics too; metrics without a CUDA kernel read one host copy of
the score per evaluation, as for gbdt). Leaf renewal (L1, quantile) renews against the init score, not the train
score: the device path hands `RenewTreeOutputCUDA` a device column holding the init score (kept only for the
objectives that renew). Objectives without a CUDA kernel, and RF with GOSS, keep the host objective and the host metrics as
before: the objective and metric factories decide by one predicate, `ObjectiveFunction::RFBoostsOnDevice` (a CUDA
metric converts the score only through a CUDA objective, so a CUDA metric beside a host objective would evaluate raw
scores). gbdt and dart follow `ObjectiveFunction::BoostsOnDevice` (any built-in CUDA objective, including GOSS via
`CUDAGOSSSample`), so only custom objectives or RF+GOSS evaluate on the host. A `reset_parameter` that changes the objective (or `update(fobj=...)`,
which resets it to `none`) rebuilds the objective and the train and valid metrics together, and switches the score
updaters and gradient buffers when boosting moves between the device and the host. The key is read where the
objective and the metrics are created, before the learner's `Init` resolves the plan (`FalcataPlan::FromConfig`
parses a plan without installing it). The init score and the gradients come out the same
as the host objective's on the shapes below (binary: an exact label count; multiclass: exact class counts;
regression: labels whose sum is exact, e.g. Numerai's multiples of 0.25). With continuous regression labels the host
objective's init score is an OpenMP reduction, so the host path itself changes from run to run in the last bits
(regression and huber, 200k rows: two to four model md5s in four runs); the CUDA objective adds its block sums in
block order and gives one.

**`rf_lazy_train_score` (default on).** A forest's gradients never read the train score; only training metrics,
predictions on the training data (`GetPredictAt(0)`, e.g. a custom `feval` on the training set), rollback, refit and a
reset of the training data do. So the train score is not updated per tree: the tree is queued, the validation scores
are updated as before, and on the first read the queued trees are replayed in order (rescale to the sum, every row
walked through the tree, rescale to the average). The in-bag rows reach the same leaf by the walk as by the learner's
partition (both route on the same bins), so the same values are added in the same order. From the first read on the
trees are added per tree again. The in-bag update also put the bag's rows back in bag order, and the next tree of
the same bag (the other classes of a round, `bagging_freq` > 1) starts its partition from that order: that copy still
runs per tree (`TreeLearner::RestoreBagOrder`; without it a root's floating-point sums moved in the last bit).
Not deferred: stumps, multi-GPU, linear trees, and data whose per-column view was not kept (the replay of an older
tree needs it).

Same-binary A/B (`runs/rfdev/rf_ab.py`, ABBA, 2 runs per arm, steady ms per round, `feature_fraction_bynode` 1,
bagging 0.632, std = 1023 leaves depth 10 `min_data_in_leaf` 5, deep = 4095 leaves; model and prediction md5
identical in every run):

| shape | off (host objective) | `rf_lazy_train_score` off | on | gbdt (lr 0.1) |
|---|---|---|---|---|
| higgs (4M x 28, binary) std, stochastic | 10.70 | 2.21 | 2.02 | 1.92 |
| covtype (581k x 54, 7 classes) std, fixedpoint | 13.92 | 4.45 | 4.16 | 4.35 |
| higgs deep, stochastic (30 rounds) | 19.21 | 10.66 | 10.81 (10.24, 11.37) | 18.17 |
| Numerai 500k x 3555, regression, std with `min_data_in_leaf` 10000, stochastic | 6.57 | 5.37 | 5.32 | 5.19 |

nsys, higgs std stochastic, steady rounds 11-100 (`runs/rfdev/nsys/`): off 10.90 ms per round with 4 x 32 MB
device-to-host (7.46 ms) and 2 x 16 MB host-to-device (0.86 ms) per round; on 2.06 ms per round, no copy of the score
or the gradients (device-to-host 0 MB, host-to-device 0.2 MB of tree metadata, device-to-device 2 x 10.1 MB: the bag
indices set and restored), kernels 1.77 ms against 1.92.

The device objective removes the copies; the deferred train score removes the score kernels (the in-bag add, the
out-of-bag walk and the two rescales: 0.19 ms per round on higgs, 0.29 on covtype's 7 trees). Under `quant_mode`
none the same models train (with `graph_loop:off`, the deterministic level loop) and the round drops by the copies
(higgs std 74.4 -> 65.6 ms, covtype std 39.8 -> 30.3, Numerai 478 -> 477; under the default plan the graph level loop
is not run-to-run deterministic, with the host objective as with the device one). Covered by `tests/python_package_test/test_cuda_rf_device.py` (binary, multiclass, L2, L1, quantile, with
and without `boost_from_average`, a metric with a validation set, training metrics, train scores read in a callback
and after a rollback, one bag for several trees) and the lattice's rf cells with both keys flipped.

Not done: the per-tree gradient discretization re-derives the same scale from the constant gradients (ReduceMinMax,
~20-45 us per round), but its range is taken over the tree's bag; the constant hessian of the binary and softmax
forests (every row the same p) still takes the per-row hessian path.

---

## 10n. Per-node feature sampling (`feature_fraction_bynode`, `interaction_constraints`; `level_bynode_masks`)

**History.** Per-node feature masks (`feature_fraction_bynode < 1`, `interaction_constraints`) used to be drawn on the
host by the column sampler (`ColSampler::GetByNode`, the CPU learner's shared RNG stream, one draw per searched leaf,
smaller leaf first) and uploaded per leaf pair (`CUDASingleGPUTreeLearner::SelectFeatureByNode`). Only the per-split
loop drew them, so `select_features_by_node_` gated off every level-batched flow (hybrid prefix, selective
grow-then-prune, one-sync, graph loop) and such configurations cost 5-40x per round on deep trees
(`runs/forest/REPORT_rf_smoke.md`): every random-forest benchmark row with the default sqrt(F) per node ran that loop.
Before PR #107 the quantized (discretized) leaf finder also read the per-tree mask for both leaves, so under
`quant_mode=stochastic` or `fixedpoint` a `feature_fraction_bynode < 1` model was bit-identical to the `= 1` model, and
interaction constraints were refused with a `Log::Fatal` under quantized gradients; #107 made the discretized launcher
select each leaf's own mask and lifted the Fatal.

**Now (cuda_plan key `level_bynode_masks`, default on).** With `feature_fraction_bynode < 1` and no interaction
constraints the level flows run with per-node masks:
- *Draw.* A node's mask is `ColSampler::GetByNodeKeyed(key)`: the same sample as `GetByNode` (round(fraction x the
  candidates), out of the tree's `feature_fraction` sample or every valid feature) from a `Random` of its own, seeded by
  splitmix64 of (`feature_fraction_seed`, key). The key is the node's: the root's names the tree (the learner's tree
  count), a child's is the parent's mixed with its side (left keeps the parent's leaf index, right takes the new one).
  So a mask is a function of (seed, tree, path from the root) only: not of the flow, of the order of the draws, of how
  many leaves a level holds, or of the speculative leaves selective growth searches and prunes (they draw from their
  own keys and consume nothing shared). The shared stream is untouched (the per-tree draws keep their sequence).
- *Upload.* Each level draws one row per searched leaf (the host-valid roles of the level's pairs; both children of
  every applied split in the one-sync flows, whose roles are decided on the device) into a pinned staging buffer and
  uploads, on the level's histogram stream ahead of its construct, the rows with a per-leaf row-pointer table and
  per-leaf task lists (the finder tasks of the node's sampled features, ascending), two copies per level.
- *Find and sync.* The non-quantized and the quantized block level finders launch, per leaf, its own task list (grid
  x = the level's longest list) instead of the tree's task grid; the quantized warp finder keeps its launch order and
  writes a masked task not-found. The level syncs fold over the leaf's list (its exact-replay fallback masks with the
  leaf's row). Without the lists numerai (3555 features, 60 per node) spent 58 ms of a ~140 ms tree in finder blocks
  that only read the mask and exited (`runs/forest/stage1/nsys`); with them the level find is 3.8 ms per tree.
- *Per-split loop.* Where it still runs (the leaf-wise tail after a prefix, configurations the batched kernels do not
  support), it draws the same keyed masks (`SelectFeatureByNode` takes the pair's leaf indices). Under quantized
  gradients the per-split loop (`hybrid:off`) and the level flows grow the same trees with them
  (`test_masks_do_not_depend_on_the_flow`).
- *What stays on the per-split loop:* interaction constraints (their masks depend on the branch's features; shared
  stream as before), vector leaves, multi-GPU and feature-parallel (single-GPU level flows only), and the graph loop
  is not used with per-node masks (its device controller assigns the leaves; the host-driven loops run instead). The
  complete device tree draws the same keyed masks on the device (`device_bynode_masks`, see "Complete bounded device
  trees by default"); the `device_levels` prefix does not run with them.
- *Models.* bynode < 1 models differ from the shared-stream draws (key off) and from the CPU learner: same sample size
  per node, other masks; holdout metrics agree within noise (`test_key_on_and_off_same_metric_other_model`, the forest
  benchmark rows in `runs/forest/REPORT_stage1.md`). They are run-to-run md5-stable under quantized gradients. bynode = 1
  draws and uploads nothing and the finders get null tables: md5-identical (lattice, guards).
- `level_bynode_masks:off` restores the per-split loop with the shared stream exactly.

Measured (relaxed gpuq jobs, one RTX 5090, 2 pairs per cell, `runs/forest/REPORT_stage1.md`): the forest cells,
master c8019697 -> this key, ms per round (T ratio): covtype-rf-deep 2252 -> 119 (18.7x), higgs-rf-deep 543 -> 67
(7.9x), numerai-rf-deep 461 -> 100 (4.5x), covtype-rf-std 78 -> 21 (3.6x); the same binary with the key off gives the
master md5 on all four and the same ratios (18.9x, 8.0x, 4.8x, 3.3x). The forest benchmark rows (100 trees, medians of
3) drop 7-17x on covtype (sqrt(F) forest 185.6 -> 15.2 s), 1.8-26x on higgs (depth 12: 53.3 -> 6.8 s) and 1.4-4.5x
on numerai (depth 12: 46.1 -> 10.3 s), the 511-leaf rows least; holdout metrics move by at most 0.004 (other masks). The gbdt cells (bynode = 1)
are md5-identical with ratios 0.999-1.001.

`FALCATA_DEBUG=bynode` prints, per split (the per-split loop's, and every split the level flows apply, selective
splits pruned later included), the split leaf, its inner feature and the mask the leaf was searched with;
`FALCATA_DEBUG=diag` prints once `[bynode-diag] masks=keyed|shared-stream flow=...` (`test_cuda_bynode_level.py`,
`test_cuda_bynode_quant.py` read both).

## 10o. A 2x shared table for the quantized dense construct (`dense_wide_hist`)

The quantized dense construct kernels (`CUDAConstructDiscretizedHistogramDense*`: 8/16-bit row data and the compact
view of it) accumulate a packed int32 (grad << 16 | hess) table in shared memory of SHARED_HIST_SIZE / 2 = 6144 bins
(24 KB). `DivideCUDAFeatureGroups` splits the columns into feature partitions against that cap, and every partition is a
block column of the launch: each partition's blocks gather every row's index, gradient (a random 4-byte load, one
sector) and the row's bytes of their own columns. On higgs-deep-stoch (28 columns x 256 bins = 7168 bins) that gave a
24-column partition (6144 bins exactly) and a 4-column one: the second partition's blocks are as many as the first's,
run 4 of 24 lanes, and re-read every index and gradient. The kernel was 48% of the cell's kernel time (95.7 us per
launch, 10 per round).

**`dense_wide_hist`** (default on): under quantized training, on dense row data whose widest column has more than 16
bins (not 4-bit packable), when the standard division gives more than one partition, the columns are divided again
against a 2x table (12288 bins; 48 KB dynamic shared, the portable default limit requiring no opt-in attribute) with at
most 504 columns per partition (see below for the row-lane rule) (one column per construct thread); if that gives fewer
partitions it is kept and `CUDARowData::quant_hist_slots()` reports 2 x `shared_hist_size()`; otherwise the standard
division and table. Every quantized dense launch (the per-leaf and the batched kernels, row data and compact view, raw
8-bit and the 4-bit codecs; the small-leaf kernels are table-free) passes `(quant_hist_slots() / 2) * sizeof(int32_t)`
dynamic shared memory bytes at launch (one instantiation per codec/bin-type: 56 registers, no spills; 504-thread blocks
stay at 2 per SM on a 128 KB SM). The non-quantized branches CHECK the table is not wide (the gate requires quantized
training).
(The search build also made the since-removed construct JIT decline a wide table; that code went with #110.) The
histogram's global layout (`column_hist_offsets_full`), the bins and the wrapping integer sums are unchanged:
bit-identical.

Engages on 8/16-bit data with 6144 < total bins and a partition count the 2x table lowers: 25..48 columns at 255 bins in
one partition instead of two, 49..96 in two instead of three, 97..192 columns at 63 bins (quantized training on CUDA
rejects columns of more than 256 bins, so a large-bin partition never exists under the gate). Declines on covtype (10 x
256 + 44 x 2..3 bins: one partition), on numerai (4-bit pair-joint path) and on any data with <= 6144 bins, which keep
the 24 KB table. It also declines where the wide division's construct block (504 / columns row lanes of the widest
partition's columns) has fewer than two row lanes or fewer threads than the standard division's: the removed partition's
per-row chain does not pay for the lost lanes. Same binary off vs on, 2 pairs: 500k x 300 columns at 31 bins, 255 leaves
(198 x 2 -> 300 x 1 threads) 0.8917, declined 0.9997; 1M x 150 columns at 63 bins, bagged 0.6 (97 x 5 -> 150 x 3)
0.9766, declined 1.0006; engaging: higgs (24 x 21 -> 28 x 18, 504 threads both), 2M x 100 at 63 bins (97 x 5 -> 100 x 5)
1.0293, 240 columns at 31 bins (198 x 2 -> 240 x 2) 1.0292 (bagged 0.5 1.0283). The thread rule also declines 40..60
columns at 255 bins (24 x 21 -> 40 x 12 or 48 x 10 = 480 threads), which gained 1.5..2.2% in the measurements above (the
1.0225, 1.0156 and 1.0178 shapes), and the 500-column feature_fraction 0.1 shape (1.0398): kept out, because 0.93 of the
threads already lost. Final build (both rules) vs master, cells harness, 2 pairs, md5 identical, no JIT: numerai53bench
1.0056, NaN-Numerai 0.9976, covtype 1.0213, higgs 1.0965 (1.914 -> 1.745 ms), score 1.0295.

| | master | dense_wide_hist |
|---|---|---|
| higgs construct kernel, avg per launch (nsys, 60 rounds) | 95.7 us (`<uchar, 12288, PackRaw8>`, grid 2 x Y, block 24 x 21) | 75.6 us (`<uchar, 24576, PackRaw8>`, grid 1 x Y, block 28 x 18) |
| higgs round under nsys | 2.158 ms | 1.943 ms |
| higgs steady ms/round, cells harness (2 pairs) | 1.874 | 1.728 |

Cells harness vs master 06bb754b, 2 pairs, md5 identical everywhere: numerai53bench 1.0033, NaN-Numerai 1.0022,
covtype 1.0069, **higgs 1.0840**; score 1.0235. Same binary, key off vs on, higgs: 1.869 / 1.869 -> 1.724 / 1.722 ms
(1.084). `tests/python_package_test/test_cuda_dense_wide_hist.py` trains seven shapes (engaging and declining, feature
sampling, bagging, multiclass, both quantized modes) with the key on and off.

On the search branch, on top of `partition_row_lanes` (which re-spread the thin partition's threads but kept its per-row
chain; not kept, see below) and the search's finder, gen-bit and boundary keys (of those only `find_split_small`, 10p,
is kept) (nsys, higgs, 60 rounds, construct per level L0..L9 in us): with the
4-column partition's blocks skipped (a measurement-only build, wrong model) the construct went 897 -> 668 us per round
(L0 120 -> 107, L9 112 -> 75): the second partition's re-gather of every row's index and gradient was a quarter of the
kernel at every level but the root. Cells harness vs master 06bb754b, 2 pairs, md5 identical: numerai53bench 0.9992,
NaN-Numerai 0.9969, covtype 1.0215, higgs 1.0927 (1.9065 -> 1.7446 ms), score 1.0269 (the parent without the key:
1.0106; numerai, NaN-Numerai and covtype keep one partition or the pair-joint path, so the key does not engage there).
Same binary, key off vs on, higgs, 3 pairs, tuner on: 1.0438 (steady 1.838 / 1.818 / 1.818 -> 1.755 / 1.745 / 1.745 ms;
less than the 1.084 measured on master because `partition_row_lanes` already recovered part of the thin partition).
Same binary, key off vs on, 400 or 300 rounds, median ms per round over rounds 100.., 2 pairs, synthetic standard-normal
columns, binary 1023 leaves depth 10 unless said: 200k x 28 (255 bins) 0.9957 (launch-bound, 0.567 vs 0.570 ms);
1M x 40 bagged 0.5 1.0225; 100k x 100 at 63 bins 1.0075; 2M x 100 at 63 bins 1.0306; 1M x 60 feature_fraction 0.5
1.0156; 500k x 30 multiclass (4 classes, 255 leaves, depth 8) 1.0099; 1M x 32 with 10% missing, bagged 0.7, 63 leaves
depth 6 1.0250; leaf-wise 1M x 40 255 leaves 1.0077, 2M x 28 511 leaves depth 14 1.0211, 300k x 28 regression 63
leaves leaf-wise 1.0011. md5 identical in every pair; the guards year-deep-fixed, missing-deep-stoch and
numerai53-example-stoch md5-identical with master; lattice 443/443. Bagged 4M x 28 (higgs-like, bagging_fraction 0.5,
binary 1023 leaves): 1.0356. With the row-lane gate, final build vs master (2 pairs): numerai53bench 1.0022, NaN-Numerai
0.9886 then 1.0019 (replicate; same binary off vs on 1.0019: the key does not engage there), covtype 1.0229, higgs
1.0937; nsys higgs construct per round 897 -> 774 us (L9 112 -> 84 us; the root 120 -> 125 us, where the thin
partition's rows were contiguous and cheap).

On master 43a2e35c with `find_split_small` and `find_group_direction` (this build), same binary, key off vs on, tuner
off, 4 pairs, median steady ms per round: higgs 1.049 (1.795 / 1.809 / 1.799 / 1.804 -> 1.716 / 1.721 / 1.710 / 1.722),
covtype 0.997 (one partition: not engaged); tuner on, 4 pairs: covtype 1.000, hidden fewbin and nanbin shapes 1.002 /
1.002 (not engaged); md5 identical. `partition_row_lanes` (the search's trailing-partition row lanes) measured on the
same build: higgs 0.999, the fewbin shape 1.000, numerai53bench 0.998 (4 pairs): the 2x table leaves higgs one
partition, so it no longer engaged where it gained, and it was not kept.

## 10p. The quantized warp finder on small levels (`find_split_small`)

The quantized level finder (`FindBestSplitsDiscretizedForLevelWarpKernel<true>`, §7c) runs a wide task (a column of
more than 8 scan positions, e.g. 255 bins) on one warp at up to 8 positions per lane. At a shallow level the launch has a
few blocks and the kernel's time is the latency of one warp's chain: the histogram loads and prefix scan, the 8-slot fp32
prune loop, the fp64 survivor rounds, the output stage. nsys per-level medians (60 rounds): covtype-deep-fixed levels 0-5
at 7.7, 8.2, 9.3, 10.2, 11.5, 11.5 us (8 to 120 blocks on 170 SMs; level 9 at 816 blocks 17.5 us), higgs-deep-stoch
levels 1-4 at 8.3, 8.1, 8.0, 11.0 us, while the 1-2-block kernels of the same level take ~2 us. covtype runs 70 levels per
round, so its finder was 24% of the 3.75 ms round; higgs 10%; the numerai cells 3% (the 4-lane few-position tier: not
affected).

**`find_split_small`** (default on): when the launch's blocks times four fit the device's resident block capacity (the
SM count times the occupancy API's blocks per SM for the kernel, computed once at the first wide launch; the gate's
wave factor is the numeric key `find_split_waves`, default 1), a wide task runs on all four warps of one block. Each warp
scans a 64-position range at 2 positions per lane; its carry-in is the sum of the earlier positions (and, for the forward
scan that rebuilds an unstored bin 0 from the leaf total, the sum of every stored position), an order-free wrapping
integer sum. The fp32 prune bound is shared: each warp's largest valid lower bound goes through shared memory behind a
block barrier and every warp prunes against the maximum of the four, the bound one warp over all the positions would
have had, so the task's survivors are the same (a warp pruning against its own 64 positions alone kept every position
near its local best: on year-deep-fixed, 90 columns with flat gain curves, that cost 3% per round; with the shared bound
year is 1.000). After the warp's own reduction the four partial winners (gain bits, position) are merged through shared
memory behind a second block barrier in warp order with the reduction's own predicate, a strict total order on (gain, then
lowest position) for finite gains, so the merged winner is the same unique maximum whatever the grouping; the warp
holding it writes the record as before. The layout pads the few-position units to whole blocks so a wide task's four
warps share a block; the narrow units and the launches past the gate are unchanged. Same prefixes, same exact gains, the
same first maximum: bit-identical (`tests/python_package_test/test_cuda_find_split_small.py` trains five shapes with the
key on and off: 255-bin columns, mixed binary and numeric columns, missing values, both quantization modes, bagging,
multiclass; the lattice gate 443/443; the three md5 guard workloads identical).

| finder median per level (us), covtype-deep-fixed | L0 | L1 | L2 | L3 | L4 | L5 | L6 | L9 |
|---|---|---|---|---|---|---|---|---|
| one warp per task | 7.7 | 8.2 | 9.3 | 10.2 | 11.5 | 11.5 | 12.4 | 17.5 |
| `find_split_small` (levels 0-5 split, 24 .. 360 blocks) | 7.1 | 7.4 | 7.4 | 7.2 | 7.9 | 9.0 | 11.6 | 17.5 |

higgs levels 0-4 (split): 14.3 / 8.3 / 8.1 / 8.0 / 11.0 -> 12.5 / 7.2 / 6.9 / 7.6 / 10.0 us. About 12 us per tree on
covtype (7 trees per round), 5 us per tree on higgs.

Measured (cells harness, median ms per round over rounds 100.., tuner on, each arm its own wisdom file):
- Same binary, key off vs on: covtype 1.0088 (3 pairs: +2.2, +1.2, -0.7%; the tuner's construct knob differed between
  runs), 1.0172 (2 pairs); higgs 1.0091; numerai53bench 0.9998 and NaN-Numerai 1.006 (no wide task: noise); all four
  cells together 1.008. Shallow trees (63 leaves, depth 6, 300 rounds, 2 pairs): covtype 2.391/2.388 -> 2.318/2.316 ms
  (+3.1%), higgs 1.052/1.051 -> 1.043/1.043 (+0.85%). Bagged (`bagging_fraction` 0.5, `bagging_freq` 1, 300 rounds):
  covtype 4.114/4.101 -> 4.029/4.067 (+2.1, +0.8%), higgs 1.684/1.696 -> 1.692/1.676 (-0.5, +1.2%); md5 identical.
- With the shared prune bound (final build), same binary, key off vs on, 2 pairs: covtype 1.0174, higgs 1.0119,
  year-deep-fixed (300 rounds) 1.000 (1.2414/1.2495 -> 1.2435/1.2468 ms; the per-warp bound build read 0.968 there),
  missing-deep-stoch 1.0009; replicate before the shared bound, 3 pairs: covtype 1.0159 (3 of 3 pairs), higgs 1.0019.
- Build with the per-warp bound vs its search parent 9fba3ea6 (`level_regions_presort`, not ported; 2 pairs): score
  1.0081: covtype 1.018, higgs 1.011, NaN-Numerai 1.004, numerai53bench 0.9996 (md5 identical, no JIT). An earlier batch
  of the same build read covtype 0.952 with its stock runs at 3.84-3.91 ms against 3.77 ms elsewhere: a disturbed box,
  not the key (the same-binary A/Bs above bracket it).
- Not kept: the gate at two waves (`find_split_waves:2`, levels 6-7 on covtype also split 4-way) 0.996 covtype, 0.994
  higgs: a launch past one wave is throughput-bound and the split's carry loads and four-warp setup are extra work there;
  a 2-warp tier for the launches just past the 4-warp gate (128 positions per warp) measured neutral (covtype 1.0012,
  higgs 0.9999) and was removed. The remaining ~7 us floor is the launch (~2 us), the survivor rounds and the output
  stage (fp64), which no further split of the positions shortens.
- On master 43a2e35c with `dense_wide_hist` and `find_group_direction` (this build), same binary, key off vs on, tuner
  off, 4 pairs, median steady ms per round: covtype 1.025 (3.834 / 3.823 / 3.835 / 3.820 -> 3.725 / 3.746 / 3.736 /
  3.733), higgs 1.008, numerai53bench 1.001, NaN-Numerai 0.996; tuner on: numerai53bench 1.002, NaN-Numerai 1.000; md5
  identical.

## 10q. The level warp finder's few-position warps, one scan direction each (`find_group_direction`)

A numerical column with missing values has two split-find tasks, a reverse and a forward scan, next to each other in
the task list. `warp_find`'s 4-lane tier packs eight (task, leaf) items per warp in task order, so on such data nearly
every warp held both directions, branched on `task->reverse` and ran both `WarpFindBest` bodies one after the other.
On numerai53bench-nan-deep-stoch (1942 of 3555 columns with a missing bin) the finder cost 234 us per round against 96
on the 5-value cell with the same rows (37 vs 14 us at the deepest levels).

**`find_group_direction`** (default on): when the narrow (<= 8 scan positions) tasks include both directions, the
tree's launch order (`BeforeTrain`, the same order mixed narrow/wide data already uses) lists the narrow reverse tasks,
then the narrow forward ones, then the wide ones, each in task order; it is also built on data of narrow tasks only.
The reverse group is padded to whole warps (up to seven slots of -1, which the kernel skips), so no warp mixes: at a
level of few leaves the launch lasts as long as its slowest warp, and a single mixed warp doubled it. Every item still
writes at its own task index and the sync reads by task index: bit-identical. Data without missing values (one
direction) and wide tasks (a warp each) are unchanged.

| numerai53bench-nan-deep-stoch (nsys, 60 rounds) | before | after |
|---|---|---|
| finder us per round | 234 | 170 |
| finder us, levels 0 / 5 / 9 | 14.3 / 24.2 / 37.4 | 11.7 / 16.3 / 26.4 |

Same binary, key off vs on, 2 pairs, 500 rounds: NaN-Numerai 1.0268 with the padding (median ms/round 4.402 -> 4.287;
1.0160 without it: 4.395 -> 4.326), md5-identical. Synthetic 7-value columns, regression, 255 leaves, depth 8, 300
rounds, median ms/round off -> on, 3 runs each: 200k rows x 200 columns, missing values in half of them,
feature_fraction 0.5: 0.510 -> 0.468 (+9.0%; +2.1% without the padding); the same with missing values in 2 columns, all
features: 0.527 -> 0.502 (+5.1%); 1M x 100, bagging 0.5: 0.603 -> 0.598; NaN-Numerai bagged (bagging_fraction 0.5,
bagging_freq 1, 200 rounds, 3 pairs): 3.915 -> 3.814, 3.913 -> 3.831, 3.910 -> 3.792; 500k rows x 60 7-value columns
(10% missing in half) + 20 standard-normal columns (5% missing; wide tasks), all features: 0.583 -> 0.544 (+7.1%); 2M x
60 with 2 such columns: 0.921 -> 0.921. Cells harness vs master 06bb754b (with level_regions_presort): numerai53bench
1.0007, NaN-Numerai 1.0118 / 1.019 / 1.015, covtype 1.0045 / 0.996 / 1.005, higgs 1.0069 / 1.009 (the last three cells
take no forward tasks: unchanged code path). `tests/python_package_test/test_cuda_find_group_direction.py` trains four
shapes with the key on and off. On master 43a2e35c with `dense_wide_hist` and `find_split_small` (this build), same
binary, key off vs on, tuner off, 4 pairs, median steady ms per round: NaN-Numerai 1.036 (3.674 / 3.681 / 3.681 -> 3.547
/ 3.551 / 3.558, a fourth off run at 3.891 disturbed), a 3.6M x 238 nanbin shape (6 bins, 61% of the columns 7% missing,
binary, 1023 leaves, depth 10, bagging 0.8) 1.048 (5.100 / 5.089 / 5.099 / 5.113 -> 4.887 / 4.870 / 4.849 / 4.868), the
fewbin and epsilon-like shapes (no missing values) 1.001 / 1.001; md5 identical.

## 10r. A random forest's trees grown together (`forest_batched`, `forest_group`, `zero_slots_kernel`)

**Before.** `RF::TrainOneIter` trained a round's `num_class` trees one after the other on the booster's learner, and
the next round after the last. After 10n (stage 1) the deep covtype forest (7 trees per round, 4095 leaves, unlimited
depth, quant stochastic, sqrt(F) per node) cost ~112 ms per round with the GPU busy 12% of it: per tree ~46 selective
levels of host work (the greedy simulation in `RunSelectiveLevel`, 30% of the training thread's CPU samples), ~1900
`cudaMemsetAsync` (one per recycled histogram slot, `ZeroHistSlots`), ~440 launches and ~90 stream syncs. The depth-12
quant-none forests (higgs, numerai) are GPU-bound in the deterministic fp64 construct instead (90% of their kernel time).
Design and analysis: `docs/design/batched-forest.md`.

**`zero_slots_kernel` (default on).** A selective level's recycled slots are zeroed by one copy of the slot list and
one kernel on the legacy default stream (where the memsets ran) instead of one memset per slot: the same zeros,
bit-identical; gbdt's selective growth takes it too. covtype-rf-deep sequentially 115 -> 96 ms per round.

**`forest_batched` (default on).** For `boosting=rf` on one CUDA device with the device objective, the booster grows
the class trees of one or more rounds together and hands out one round per `TrainOneIter`. Each tree in flight has its
own learner ("slot": `CUDAForestTrainer`; slot 0 is the booster's learner; the others have their own partition,
histograms, split finder, discretizer and tree record, a private view of the dataset's columns and the booster
learner's bin matrix), and the group's trees run on one host thread each, through the unchanged `Train`: every level
flow. Each tree gets what sequential training gives it, in tree order: its round's bag (the strategy's sampler, keyed
by the round, called for the group's rounds in order), its class's gradients, the next per-tree `feature_fraction`
sample of the booster learner's sampler, and the tree counters of the bynode node keys and of the stochastic rounding.
So the forest is the sequential forest, md5 for md5, whatever the group size; dropped trees (rollback, a parameter
reset, early stopping) rewind the counters and the sampler. Group size (`cuda_plan=auto,forest_group:N`, 0 = auto):
auto starts with one round (its class trees in parallel) and doubles while a size's time per tree (the mean of two
steady-state groups) drops below 0.85 of the previous size's, up to 32 trees; a doubling that gains less is kept if it
gained at all, else the size goes back. It is capped by `num_iterations` and by device memory (a slot's measured
footprint, its Init plus its first tree, beside a reserve of max(1 GiB, an eighth of the device, twice a slot's
first-tree bytes)); a group that leaves less than the reserve free halves the next group and frees the slots beyond it,
and a group that runs out of device memory is grown again once on one round's slots, with a warning (the trees do not
depend on the group size; `FALCATA_TEST_FOREST_OOM_GROUP` injects that failure for a test). Fixedpoint error feedback (a
residual per class carried from tree to tree) groups one round. Sequential as before: multi-GPU, the host objective,
GOSS, `bagging_freq` > 1, balanced or by-query bagging, linear trees, forced splits, vector leaves, CEGB, per-node draws
from the shared stream, `compact_prefill`. The slots never take the graph loop (another thread's legacy-stream work
would join its stream capture); sequential training may, so a depth-limited quant-none forest with bynode = 1 matches
the key off only with `graph_loop:off` (the graph loop is not run-to-run deterministic there either). The extra slots
are freed once `num_iterations` rounds are trained, with the per-round bag copies. Slot threads log with the caller's
level and callback. Not tested: a class absent from the labels (rf on CUDA segfaults there on master too).
`FALCATA_DEBUG=diag` prints `[forest-diag]` lines (slot Init time
and memory, each group's rounds, trees, time and free memory, the auto size).

**No device synchronize in a slot's steady state.** A slot's level buffers (the batched apply's block-offset and
packed-bit buffers, the level finder's per-task output, the quantized bit-change scratch, the slot list of
`ZeroHistSlots`) grew to the exact need of the widest level seen, and a deep tree's widest level sets a new record
every few trees: each growth is an allocation, a copy, a free and a device synchronize, which stalls every slot (nsys
with API backtraces, covtype-rf-deep at 7 slots, 10 rounds: 164 partition and 125 finder growths). The trainer sizes
them for any level when it makes a slot (`PresizeLevelBuffers`: the graph loop's worst case for the partition, levels
of num_leaves / 2 + 2 pairs for the rest (2^(max_depth - 1) + 2 under max_depth), each up to an eighth of the device:
it was 256 MiB, which left numerai's ~2 GiB level output growing during training, each growth holding the old block
beside the new; with the faster trees of 10u, six numerai slots growing together peaked at 31.9 GiB of 32 and one
bench run ran out of memory, presized the peak is 25.6 GiB); sequential training presizes nothing. And the
construct streams' persisting-L2 window is set only when the gradient buffer changes (it was set at every tree with
the same value; under 28 threads each of those attribute calls took 0.5 ms of driver time).

Measured (relaxed gpuq jobs, one RTX 5090, 100 rounds, total `flc.train` seconds and steady ms per round, kernel-evo
`runs/forest/stage2/time_t8.jsonl`; key off includes `zero_slots_kernel`; an agent search night shared the CPU):

| shape | key off | key on (auto) | ms per round off -> on |
|---|---:|---:|---|
| covtype-rf-deep (7 trees per round, quant stochastic) | 10.04 s | 3.63 s | 94.1 -> 25.0 |
| covtype d-1, quant none | 14.21 s | 8.42 s | 137.1 -> 77.6 |
| covtype-rf-std (255 leaves, depth 8) | 2.05 s | 1.97 s | 20.2 -> 18.2 |
| numerai d-1, quant stochastic | 9.63 s | 5.63 s | 93.0 -> 42.6 |
| numerai-rf-deep (depth 12, quant none) | 9.82 s | 9.56 s | 94.3 -> 88.6 |
| higgs d-1, quant stochastic | 1.03 s | 1.08 s | 8.8 -> 6.2 (the slots' ramp-up costs what 100 rounds gain) |
| higgs-rf-deep (depth 12, quant none) | 6.47 s | 6.63 s | 63.4 -> 63.5 (GPU-bound; the probe of a second slot) |

With the slots the covtype round is bounded by the GPU running the slots' small kernels one after another (the per-level
readbacks run on the legacy default stream, which the learners' blocking streams synchronize with) and by the CUDA
driver serializing the threads' API calls (a launch costs 13-37 us under 7-28 threads instead of 2.5 us); merging the
slots' level launches, or the slots' readbacks moving off the legacy stream, is what would lower it further. The
GPU-bound shapes need less histogram work (forest stage 3), not more trees in flight.
`tests/python_package_test/test_cuda_forest_batched.py`: md5, predictions, train score and evaluation records equal the
key off across objectives, quantization modes, shapes, samplings, group sizes, metrics every round, early stopping, a
parameter reset with rollbacks; where the key engages.

**A group of one tree trains off slot mode (`forest_single_job_device`, default on).** A group often holds one tree: a
binary or regression forest under `forest_group:1`, the auto size when it settles back at one round (the usual case:
the doubling's second slot rarely gains 15%), the last group of a `forest_group:N` training, every round of a binary or
regression forest under fixedpoint error feedback (one round per group), a group shrunk by device memory. The slot exclusions above exist because other slot threads launch while a slot captures; with one job no
other thread runs (the trainer grows it on the calling thread, the previous group's threads were joined), so the
trainer marks that tree solo and it takes what the sequential learner takes: the complete device tree where its depth
bound holds, the `device_levels` prefix, the selective device levels (unbounded depth or a binding leaf budget, up
to the first binding level) and the quantized graph prefix elsewhere (the non-quantized graph loop stays
off: it is not run-to-run deterministic, so a forest would change with its group sizes). Groups of two or more trees
(every multiclass round) keep slot mode, and a learner switches between the modes from group to group (graph caches
are captured and replayed only in solo trees, on the calling thread). The tree gets the same bag, gradients, feature
sample and tree counters either way: bit-identical models. The solo tree's device-tree scratch belongs to slot 0;
under auto it is allocated by the first group (always one round) before any extra slot is made, so `EnsureSlots`'
free-memory measurement includes it; a solo group after the slots (the last group of `forest_group:N`) is bounded by
the device tree's pair-chunk plan (its search scratch within half of the free memory) and by the reserve check after
every group. A solo tree with per-node masks (`feature_fraction_bynode` < 1) draws them on the device
(`device_bynode_masks`) like a sequential tree; slots keep the host draws (same keys, same masks). `FALCATA_DEBUG=diag` ends each `[forest-diag] rounds` line with `mode single job (non-slot)` or `mode slots`.
Measured (RTX 5090, strict gpuq, 6 alternating pairs, fresh process per run, default plan, master vs this change,
md5-identical in every run; master c3c59d2d, higgs-rf-deep against bd0e1355): rf-control (binary, 128 leaves / depth 7, bagging 0.7, `feature_fraction_bynode` 0.5,
quant stochastic, 1000 rounds; auto settles at one round, 64 of 67 diag groups solo) 0.486 -> 0.391 s, **1.243x**;
the same without per-node sampling 0.425 -> 0.399 s, 1.064x; covtype-rf-std (seven class trees per round: slots) 0.988x
and higgs-rf-deep (quant none: no device flow) 0.998x, both unchanged routes within noise; gbdt covtype-deep 1.002x.
`tests/python_package_test/test_cuda_forest_single_job.py`: md5 equal to the key off and to `forest_batched:off` across
objectives, quantization modes, per-node and per-tree sampling, bounded and unbounded shapes and group sizes 1, 3 and
auto; the device tree engages exactly on the solo trees.

## 10s. The level chain's consumer kernels as programmatic dependents (`pdl_level_chain`)

Every level runs short kernels that consume what the kernel just before them on the same stream wrote: the level
sync after the find, the apply's offset aggregate after the gen-bit pass, the split-inner partition after the
aggregate (an event record between them), and the quantized fix + subtract (masked, or the used-feature one under
feature sampling) after the construct. With ordinary launches each consumer's grid was set up only after its producer
had drained: nsys on covtype (70 levels per round, 7 classes x 10) showed a 0.48 us gap before each, and the consumers
are 1.8-2.2 us long, so a quarter of every consumer was launch ramp.

**`pdl_level_chain`** (default on; off below compute capability 9.0, read with `cudaDevAttrComputeCapabilityMajor`, for
a library image compiled for a virtual architecture below compute 9.0 (`PdlLevelChainEnabled`: `cudaFuncGetAttributes`
`ptxVersion` of an empty probe kernel built with the same targets, once per device; there `griddepcontrol.wait` is
compiled out, so the launches stay ordinary), and in HIP builds): those consumers are launched with
`cudaLaunchAttributeProgrammaticStreamSerialization`
(`LaunchLevelChainKernel`, `src/treelearner/cuda/cuda_pdl_launch.hpp`) and their first instruction is
`griddepcontrol.wait` (`PdlWaitForProducer`), which returns once every prerequisite grid has completed and its memory
is visible, so they read and write exactly what an ordinary launch gives them: bit-identical. The producers (the
quantized and the non-quantized level finders, the gen-bit kernels, the dense batched, small-leaf and every
pair-joint construct, and the aggregate for the split-inner) execute `griddepcontrol.launch_dependents` at their
start (`PdlLaunchDependents`), so the consumer's blocks become resident once the producer's last blocks are running
and are released at its completion.
The same holds for the bit-change copy after the masked fix + subtract on the levels that need it, and for the
tree-start discretizer chain on the legacy default stream (block min/max after the per-chunk min/max, the
discretization, the scale snapshot), where no device sync separates them (`async_tree_start`), the root sums'
block-ordered reduction after the per-chunk sums, the bagging subset's block base and scatter after the block
count (`bagging_fused_scan`), the leaf window init after the tree start's index fill, and the score update after the
leaf value shrinkage.
Both instructions are no-ops without a programmatic dependent; graph-captured launches keep ordinary nodes. A consumer
whose stream predecessor is a copy or event wait, not a kernel, is ordered as before.

| covtype, nsys 60 rounds: producer end -> consumer end (us, median) | master | consumers PDL | + producer trigger | + split-inner |
|---|---|---|---|---|
| fix + subtract after the construct | 2.34 | 2.14 | 1.76 | 1.76 |
| level sync after the find | 2.69 | 2.43 | 2.21 | 2.24 |
| offset aggregate after the gen-bit pass | 2.30 | 2.05 | 1.73 | 1.79 |
| split-inner after the aggregate | 4.32 | - | 4.35 | 4.00 |

With the bit-change copy and the discretizer chain (same nsys run): block min/max 2.37 -> 1.95 us, discretize
8.77 -> 8.22, scale snapshot 1.15 -> 0.61, bit-change copy 1.54 -> 0.99; with the leaf window init and the score update:
leaf window init 1.09 -> 0.54, the root sums' reduction 5.38 -> 4.80.

Measured first on master 06bb754b (open2 e032; not merged then). Cells harness (2 pairs, 30000-round T), per step vs
master: consumers only: numerai53bench 0.980 (one disturbed run,
first call 0.82 s; same binary key off vs on, 3 pairs: 1.0025), NaN-Numerai 1.009, covtype 1.017, higgs 1.011;
+ producer triggers: 1.0076, 1.0044, 1.0156, 1.0209 (score 1.0121); + split-inner: 1.0089, 1.0041, 1.0216, 1.0183
(score 1.0132; same binary key off vs on: 1.0097, 1.0061, 1.0227, 1.0144); + bit-change copy and discretizer chain:
1.0126, 1.0041, 1.0267, 1.0439 (one master run at 1.979 ms per round against 1.86-1.91: inflated); + root sums and
bagging chain: 1.0107, 1.0083, 1.0287, 1.0285. **Complete key** vs master: numerai53bench 1.0131, NaN-Numerai 1.0060,
covtype 1.0318, higgs 1.0282, score 1.0197; same binary key off vs on, 2 pairs (every on-run faster than every
off-run, same-arm spread <= 0.4%): 1.0134, 1.0102, 1.0364, 1.0220, score 1.0205.

Other shapes, median ms per round, key off -> on: bagged higgs (`bagging_fraction` 0.5, `bagging_freq` 1, 400 rounds)
1.684 -> 1.654, 1.682 -> 1.649; bagged covtype (0.7, 300 rounds) 4.179 -> 4.071; 1.5M x 120 four-value integer
columns (regression, 255 leaves, stochastic, 300 rounds) 1.193 -> 1.172, 1.179 -> 1.169; 400k x 600 floats with 10%
missing, `feature_fraction` 0.3, 63 leaves, fixed point: 1.798 -> 1.788, 1.791 -> 1.787; 1M x 40 non-quantized
binary: 2.704 -> 2.698, 2.699 -> 2.697 (its models differ run to run with the key off as well: the non-quantized
hybrid flow is not deterministic, see the determinism map). md5-identical everywhere else: the visible cells, the
year / missing / numerai53-example guards, the bagged runs; lattice 443/443;
`tests/python_package_test/test_cuda_pdl_level_chain.py` trains five shapes with the key on and off. The gain is
largest where levels are many and short (covtype's multiclass trees) and smallest where the round is bound by
DRAM-heavy kernels (the Numerai cells, 94% GPU-busy under nsys). Needs the CUDA 11.8 runtime (`cudaLaunchKernelEx`);
older toolkits and HIP build the ordinary launches.

Ported to master 36709f05 (open3 e060), with the wait guard by `ptxVersion` and three more tree-start boundaries:
the index fill after the previous tree's score update, the gradients' min/max reduction after the leaf window init,
and the larger leaf's empty init after the smaller one's value init (each a waiting consumer; the score update, the
leaf window init and the value init trigger). Cells harness, 2 pairs, md5-identical, no JIT. The port alone vs master:
numerai53bench 1.0100, NaN-Numerai 1.0046, covtype 1.0307, higgs 1.0238 (score 1.017). Final build, same binary key
off vs on (ms per round): numerai53bench 3.363 / 3.323 -> 3.323 / 3.325 (1.0058; the second pair even), NaN-Numerai
3.556 / 3.527 -> 3.528 / 3.533 (1.0031), covtype 3.726 / 3.730 -> 3.601 / 3.601 (**1.0352**), higgs 1.749 / 1.752 ->
1.708 / 1.709 (**1.0245**), score 1.0171; final build vs master: 1.0065, 1.0082, 1.0299, 1.0144 (score 1.0147).
Three more same-binary pairs on the Numerai cells, every on-run faster than every off-run: numerai53bench 3.354 /
3.359 / 3.361 -> 3.320 / 3.326 / 3.322 ms (1.0106), NaN-Numerai 3.559 / 3.547 / 3.559 -> 3.536 / 3.532 / 3.534 (1.0060).
nsys, covtype, same binary off -> on, producer end -> consumer end (median us): find -> sync 2.69 -> 2.11, gen-bit ->
aggregate 2.30 -> 1.76, construct -> fix + subtract 2.37 -> 1.82, fix + subtract -> bit-change copy 1.57 -> 0.99, value
init -> empty init 0.90 -> 0.32; the tree start's leaf init -> scale snapshot chain 20.86 -> 20.06 us. The host's
`cudaLaunchKernelEx` costs no more than `cudaLaunchKernel` (median 1.86 vs 2.00 us). Other shapes, same binary off -> on,
md5-identical: 1M x 200 floats with 10% NaN, 63 bins, `feature_fraction` 0.5, bagging 0.8, binary 1.008; 2M x 50
six-value integer columns, 5-class multiclass, fixed point 1.025; bagged lambdarank (1M rows in queries of 50, 0.7)
2.894 -> 2.874 ms (1.007; that path's models already differ run to run on master).
The bagged subset's kernels read no memory for their per-row draw, so under the key they draw before the wait: the
block count (now a programmatic dependent of the gradients, whose kernels trigger their dependents) and the scatter
(its draw and the block's own counts before it waits on the block bases) overlap the kernel before them; nsys, bagged
higgs (0.5): gradients end -> scatter end 36.3 -> 34.3 us, gradients end -> count end 12.9 -> 11.5 us per tree; the
same stores after the wait, md5-identical. Final build (with the bagged draws and the gradient triggers) vs master,
2 pairs, md5-identical, no JIT: numerai53bench 1.0115, NaN-Numerai 0.9979 (master's runs in that batch at 3.513 / 3.520
ms against 3.547-3.561 in the others), covtype 1.0308, higgs 1.0212, score 1.0153; same binary key off vs on on
NaN-Numerai, 3 pairs, every on-run faster: 3.534 / 3.553 / 3.552 -> 3.513 / 3.512 / 3.512 ms (1.0097). With the bagged
index fill a dependent too (index fill end -> leaf init end 1.57 -> 1.34 us, bagged higgs), the final build vs master
(2 pairs, every candidate run faster than every master run, md5-identical, no JIT): numerai53bench 1.0098 (3.355 /
3.349 -> 3.320 / 3.319 ms), NaN-Numerai 1.0083 (3.542 / 3.552 -> 3.513 / 3.523), covtype 1.0314 (3.691 / 3.711 ->
3.591 / 3.586), higgs 1.0271 (1.752 / 1.755 -> 1.710 / 1.704), score 1.0191.
Bagged, same process alternated off / on / off / on: higgs (`bagging_fraction` 0.5) 1.601 / 1.613 -> 1.567 / 1.572 ms
(1.024), covtype (0.7) 4.127 / 4.169 -> 4.057 / 4.058 ms (1.022), md5-identical. Lattice 440/440; the
year / missing / numerai53-example guards md5-identical. The Numerai cells (94% GPU-busy) gain least: their idle is
the per-level host round trip (sync -> descriptor copy -> gen-bit), which programmatic launches cannot cover.

On master 065ac1eb (with the forest slots of 10r), the final build with `leaf_map_no_zero`, same binary, key off vs
on, 2 pairs, md5-identical (ms per round): numerai53bench 3.356 / 3.344 -> 3.313 / 3.314 (1.0111), NaN-Numerai 3.526 /
3.536 -> 3.512 / 3.521 (1.0042), covtype 3.731 / 3.717 -> 3.612 / 3.595 (**1.0334**), higgs 1.734 / 1.733 -> 1.699 /
1.698 (**1.0204**), the fewbin regression shape (2.96M x 131, four values, 1023 leaves, bagged 0.5) 1.495 / 1.490 ->
1.456 / 1.459 (**1.0241**), the year-like bagged shape (2.49M x 104 floats, 1023 leaves, bagged 0.5) 1.969 / 1.963 ->
1.930 / 1.926 (**1.0194**). `test_cuda_forest_batched.py` (the slot threads interleave their launches on the legacy
default stream; every dependent still waits for the kernel before it) passes with the key on. The tree-boundary
dependents the open3 search added on top (root init as one kernel, the root sums' one-kernel readback, waiting
`CopyToMappedHostKernel` readbacks, the tree structure after the split-inner, the construct bodies' late trigger;
e067) were measured on this base and are not used: vs this build (2 binaries, 4 pairs, every run faster) covtype
1.0079, NaN-Numerai 1.0073; 2 pairs: numerai53bench 1.0010, higgs 1.0008, fewbin 1.0022, year-like 1.0027: inside
the cells' noise bands (1.5%).

## 10t. The tree start's dead row -> leaf map zero store (`leaf_map_no_zero`)

Every tree start wrote `data_index_to_leaf_index[i] = 0` for every row next to the index fill's `data_indices[i] = i`
(`FillDataIndicesBeforeTrainKernel`, 8 bytes per row), and under bagging the subset's own scatter launch wrote 0 for
every bag row (`FillDataIndexToLeafIndexKernel`). With the batched level apply the map is not read during the tree:
the tree end materializes it from the final leaf windows (the final level's map-only split-inner for the split
leaves, `MaterializeHybridLeafMapSubset` for the residual ones, a leaf-wise tail's classic splits inline) before any
reader (score update, refit statistics, linear trees). The zero store was dead.

**`leaf_map_no_zero`** (default on): where the tree's flow is Train's two-sync level prefix with the batched apply
(`CUDASingleGPUTreeLearner::LeafMapZeroDead`: quantized training, no linear trees, no forced splits, not the
selective flow, single GPU), the index fill stores only the indices and the bagged subset skips the scatter launch;
a tree whose prefix splits nothing (a stump) writes leaf 0's window with the existing `MaterializeHybridLeafMap` pass
instead. The gate
is config-constant, re-derived every tree and reset by `ResetConfig`, so a bagged subset set before the next tree
sees the same verdict. Full-precision training and linear trees keep the store: their models differ run to run with or
without the key, so no md5 check can confirm it there. Key on vs off, 25 rounds, md5-identical: quantized L1 with leaf
renewal, bagged quantile, DART, a quantized random forest, a categorical column, init scores, bagging every third
round (multiclass), GOSS (both quantized modes). Every map entry a reader touches holds the value it held before:
bit-identical.

The saving is more than the 4 bytes per row: the index fill runs between the gradients and the min/max and discretize
passes that read them back, and the map's stores (22 MB on Numerai, 16 MB on higgs) no longer push those arrays out
of L2. Same binary, key off vs on (`--plan-stock leaf_map_no_zero:off`), 2 pairs, md5-identical, every on-run faster
on Numerai and higgs: numerai53bench 3.322 / 3.319 -> 3.299 / 3.310 ms per round (1.0049), higgs 1.704 / 1.709 ->
1.690 / 1.692 (1.0090), covtype 3.581 / 3.591 -> 3.582 / 3.576 (1.0018). Vs master (quick check, 2 pairs, no JIT):
numerai53bench 1.0121, NaN-Numerai 1.0056, covtype 1.0333, higgs 1.0347, score 1.0214 (the parent build, section 10s:
1.0098, 1.0083, 1.0314, 1.0271, score 1.0191). `tests/python_package_test/test_cuda_leaf_map_no_zero.py` trains eight
shapes key on vs off (both quantized modes, bagging 0.5-0.7, multiclass, a selective-growth leaf budget, all-stump
trees, trees alternating between stumps and splits): md5-identical (a stump's score update does not read the map, so
the stump pass only keeps Train's own tree-end readers exact; disabling it left the sweep identical).

Final build, same binary, key off vs on, 2 pairs, md5-identical: numerai53bench 3.317 / 3.328 -> 3.303 / 3.306
(1.0054), NaN-Numerai 3.527 / 3.526 -> 3.514 / 3.513 (1.0037), higgs 1.707 / 1.710 -> 1.691 / 1.698 (1.0081), covtype
3.601 / 3.599 -> 3.603 / 3.611 (0.9980: its map is 2.3 MB per tree; within the same-arm spread), score 1.0038. Bagged,
same process alternated off / on / off / on, md5-identical: higgs (`bagging_fraction` 0.5) 1.577 / 1.577 -> 1.558 /
1.561 ms (1.0115), numerai53bench (0.5, 200 rounds) 3.081 / 3.090 -> 3.069 / 3.071 (1.0050), covtype (0.7) 4.047 /
4.079 -> 4.084 / 4.045 (0.9995). nsys, higgs 40 rounds, same binary off -> on:
gradients end -> index fill end 9.50 -> 6.40 us, gradients end -> scale snapshot end 49.9 -> 46.1 us, the dense
construct -5 us per round (the bin rows stay in L2), round 1956 -> 1934 us. Lattice 440/440; the year / missing /
numerai53-example guards md5-identical. Vs master (quick check, 2 pairs, no JIT, first call unchanged): numerai53bench
1.0164, NaN-Numerai 1.0086, covtype 1.0368, higgs 1.0213, score 1.0207; with linear trees excluded (the committed gate):
numerai53bench 1.0150, NaN-Numerai 1.0090, higgs 1.0370, covtype 1.0367 (re-run alone after a disturbed batch, both arms
inflated). Other shapes, key off / on /
off / on in one process, md5-identical: poisson bagged 0.7 1.0136, 100k x 600 NaN floats `feature_fraction` 0.3
1.0067, 400k x 120 four-value integers 1.0038, weighted binary 1.0008, bagged 5-class multiclass 1.0000, huber depth
10 0.9987 (4 pairs x 300 rounds). A second same-binary A/B of the final build (one stock run of NaN-Numerai and of
covtype disturbed: 3.909 and 4.478 ms; clean runs only): numerai53bench 3.319 / 3.320 -> 3.309 / 3.303 (1.0041), higgs
1.708 / 1.706 -> 1.708 / 1.698 (1.0023), NaN-Numerai 3.505 -> 3.513 / 3.516, covtype 3.668 -> 3.688 / 3.687: the gain is
the Numerai and higgs shapes' (0.2-0.9%), the others are within their noise; covtype, 3 more pairs: 3.586 / 3.574 /
3.584 -> 3.578 / 3.569 / 3.596 (1.0001).

On master 065ac1eb with `pdl_level_chain`, same binary, key off vs on, 2 pairs, md5-identical (ms per round): the
fewbin regression shape (2.96M x 131, four values, 1023 leaves, bagged 0.5) 1.492 / 1.498 -> 1.458 / 1.460
(**1.0246**), the year-like bagged shape (2.49M x 104 floats, 1023 leaves, bagged 0.5) 1.959 / 1.959 -> 1.927 / 1.927
(**1.0165**), higgs 1.709 / 1.710 -> 1.691 / 1.700 (1.0080), covtype 1.0032, numerai53bench 1.0035, NaN-Numerai
1.0027: the gain is largest where the round is short and the rows many (the map's stores were a larger share).

## 10u. A random forest's histograms from counts (`forest_count_hist`)

**Before.** A non-quantized forest (`boosting=rf`, `quant_mode=none`) builds its histograms with the deterministic fp64
construct whenever the learner engages it (dense data; for a level batch
`CUDAConstructHistogramDenseGMDeterministicBatchedKernel`): every (pair, partition, row tile) block owns `dy` slot rows
of doubles in global memory, zeroes them,
and every (row, column) does a read-modify-write of two doubles there; a second kernel sums the slot rows in a fixed
order into the leaf histogram. On the depth-12 forests this kernel was 92.5% (higgs, 3.2M x 28) and 79% (numerai,
400k x 3555) of the kernel time (nsys over 12 trees on master 065ac1eb: 77 and 72 ms per tree). Design note:
`docs/design/forest-count-histograms.md`.

**`forest_count_hist` (default on).** A forest's gradients are computed once from the init score and, per class
tree, take few values with one hessian value (binary and per-class trees: two; regression: one per label value). On
the first tree of a gradient array the learner reads it back once and builds one-byte row codes into a table of at
most 256 values, written as `base + unit * t` with integer `t` (all values as integer multiples of one power of two
`2^L`, `unit` = their gcd step). Where the deterministic construct would run (per leaf, compact view included, and
the level batch, also beyond its slot slab's pair cap and on the compact view, where the key-off batch takes the
float atomic kernel), the count construct runs instead: each (pair, partition, row tile) block counts in shared
memory, with integer atomics, per bin the rows `n` and their code sum `S` (one 64-bit word `S << 32 | n` for two
values; for 3-6 values one row count per value in 64/m-bit fields of one word, a tile then has fewer rows than a
field holds; otherwise a 64-bit sum and a 32-bit count), adds its nonzero bins to the pair's integer scratch row (the
deterministic construct's slot slab, unused meanwhile), and a convert kernel stores each bin as `(base * n + unit *
S, hessian * n)` and zeroes the scratch it read. At most 128 column lanes per block (a lane takes several columns of
a wide partition, more rows in flight); tiles of at least 8 (row, column) adds per partition bin, up to about 32
blocks per SM. The codes are kept for the training (a cache per gradient array shared with the forest slots, cleared
by a reset of the training data or the config).

**Exact, so the same model.** The codes are built only when every hessian is the same finite positive float, at most
256 gradient values, `num_data < 2^29`, and `2 * max|M| * num_data < 2^53` for the values' integers `M` in units of
`2^L`. Then every partial sum of the deterministic construct is an exact double (its histogram is the true sum), and
`base * n`, `unit * S` and their sum are exact too: the stored pairs are the same bits, and the fix, subtraction,
finder, leaf sums and outputs downstream run unchanged on them. The model is md5-identical to the key-off model
wherever the key-off learner runs the deterministic construct (every depth-12 forest and every forest cell). Where it
does not, it runs the float atomic construct, whose shared-memory float sums round: the compact view's level batch, and
levels with more pairs than the deterministic slot slab holds (1024 on numerai and higgs, so depth 16 and unlimited
forests' levels from depth 12 on). There the count construct gives the exact sums and the model is deterministic but
not the key-off model: numerai d16, 4 trees, key off vs on, first differing node at depth 13-16, Pearson 0.1352 ->
0.1349 (d16), 0.1357 -> 0.1356 (d-1 m5), 0.1377 -> 0.1376 (d-1); higgs and covtype metrics unchanged to 4 digits.
(These comparisons predate #122. From #122 to 1.2, the key-off learner used
the fixed-point construct by default. Since 1.2, `nonquant_hist_cost` selects
the construct when `nonquant_deterministic` is off. See section 10v.)
The three forest datasets
pass with room: higgs `2B` about 2^48, covtype's rarest class about 2^51, numerai's five values about 2^52 (`L` = -34,
from `s0 - 0.5` = -2.5e-4). A tree that does not qualify keeps the deterministic construct: other objectives (the gate
names binary, multiclass, multiclassova and regression), the host objective, GOSS, weights, quantized gradients (their
own integer pipeline), multi-GPU, vector leaves, the graph loop, sparse or large-bin data, fp32 histograms, and data
that fail the check (`FALCATA_DEBUG=diag` prints `[count-hist-diag]` with the reason). gbdt never takes it.

Also: `RF::Boosting` fills the init score columns (the gradients' input, and the residual base the renewing
objectives keep) on the device instead of filling a host column and uploading it. Same doubles.

Measured (relaxed gpuq jobs, one RTX 5090, desktop on; stock = master 4641c9f0, candidate on 307b16e1 whose src and
include equal 4641c9f0's). The forest cells (`cells_e2e`, 2 pairs, warmup 10, T = first call + mean ms per round x 99;
kernel-evo `runs/forest/stage3/cells_*`):

| cell | stock mean ms/round | candidate | T ratio vs stock | T ratio key off -> on | md5 stock = candidate |
|---|---:|---:|---:|---:|---|
| higgs-rf-deep (binary, depth 12, quant none) | 63.1 | 4.8 | 10.35 | 10.24 | 9a0569a9 = 9a0569a9 |
| numerai-rf-deep (regression, 5 label values, depth 12, quant none) | 87.8 | 31.7 | 2.59 | 2.59 | 3c1507e5 = 3c1507e5 |
| covtype-rf-std (7 classes, 255 leaves, depth 8, quant none) | 17.7 | 4.1 | 3.52 | 3.38 | dfa4ae7b = dfa4ae7b |
| covtype-rf-deep (quant stochastic: not engaged) | 28.1 | 27.2 | 1.03 | 1.00 | 160a5c43 = 160a5c43 |

The gbdt cells (numerai53bench-deep-stoch, higgs-deep-stoch, covtype-deep-fixed: T ratio 0.999, 0.999, 0.999,
md5-identical) do not take the key. The forest benchmark (kernel-evo `falcata/prof/forest_bench.py`, 100 trees,
medians of 3, `runs/forest/stage3/bench_compare.md`), fit seconds stock -> candidate for the quant-none rows:

| config | covtype | higgs | numerai |
|---|---|---|---|
| d12, min_data 1 | 2.66 -> 1.02 (2.6x) | 6.56 -> 0.66 (9.9x) | 9.48 -> 4.22 (2.2x) |
| d16 | 4.00 -> 1.53 (2.6x) | 7.22 -> 1.21 (6.0x) | 14.35 -> 7.11 (2.0x) |
| depth -1 (4095 leaves) | 8.25 -> 3.39 (2.4x) | 7.26 -> 1.24 (5.9x) | 15.66 -> 7.92 (2.0x) |
| depth -1, max_bin 127 | 6.20 -> 2.78 (2.2x) | 6.85 -> 0.95 (7.2x) | 15.68 -> 8.06 (1.9x) |
| depth -1, min_data 5 | 6.50 -> 3.00 (2.2x) | 7.28 -> 1.23 (5.9x) | 15.05 -> 7.34 (2.1x) |
| 511 leaves | 4.10 -> 1.75 (2.3x) | 5.66 -> 0.37 (15.3x) | 8.01 -> 2.64 (3.0x) |

The quantized rows and gbdt_ref are unchanged (0.99-1.01x). After the change numerai's count construct is 12 ms of ~21 ms of kernel time per
tree (wide partitions of 504 4-bit columns with five bins each: the shared atomics contend), higgs' 2 ms of 5.
`tests/python_package_test/test_cuda_forest_count_hist.py`: key off vs on md5 and predictions for every qualifying
objective (binary balanced and imbalanced, multiclass, multiclassova, regression with five label values and with 0/1
labels) on selective, depth-limited and standard shapes with bagging and bynode < 1; bynode = 1, sequential
(`forest_batched:off`), a group size, max_bin 255; run-to-run determinism; the compact view (deterministic, close to
the key off); engagement and the reasons it does not engage (huber, weights, continuous labels; key off, quantized,
gbdt), with the model unchanged where it does not; the three code layouts and their models, the 256/257-value
boundary, the exactness bound, a non-constant hessian, the default plan, a parameter reset rebuilding the codes,
levels wider than the slot slab (the per-leaf deterministic trees), and a forest group out of device memory grown again
(same md5).

## 10v. Deterministic non-quantized histograms (`nonquant_deterministic`, opt-in since 1.2)

Since 1.2, `nonquant_hist_cost` chooses the histogram construct for
`quant_mode=none` on CUDA. The fixed-point construct saves row accumulation
work on some shapes and pays to convert each level's histograms. When the atomic
path supports fp32, it also halves the bytes that pass through histogram
construction and split finding. The rule uses two estimates.

- For fp64 histograms, choose fixed point when `rho <= 0.08`, with
  `rho = num_leaves * (total_bins / num_features) / (num_rows * levels)` and
  `levels = ceil(log2(num_leaves))`, capped at a positive `max_depth`.
- For fp32 histograms, choose fixed point when
  `rho * max(1, leaf_histogram_bytes / 48 KiB) <= 0.025`. A fixed-point leaf
  stores two 64-bit values per bin. The 48 KiB reference is the size of a
  shared-memory table. Wider leaf histograms span partitions and still increase
  conversion and split-finding traffic. Scalar multiclass training reuses the
  same histogram slab for each class. The fixed-point cost choice also
  requires the widest partition's table to fit in the device's shared memory.

The thresholds 0.08 and 0.025 and the 48 KiB reference were measured on one
RTX 5090 (SM 120, 96 MB L2), and the crossover depends on the GPU: on its
shared-memory size, its integer against float shared-atomic throughput and its
memory bandwidth. On another GPU the rule can pick the slower construct for a
shape. That costs speed, never correctness: both constructs train valid models,
and the fixed-point choice gives the model `nonquant_deterministic:on` gives.
On the 5090 itself the wrong choice costs up to about 1.17x (covtype shallow
fp32: 3.39 ms per round with forced float atomics against 2.90 ms with fixed
point). Where it matters, time both: `cuda_plan=auto,nonquant_hist_cost:off`
forces float atomics, and `cuda_plan=auto,nonquant_deterministic:on` forces
the fixed-point construct (and run-to-run identity).

`cuda_plan=auto,nonquant_hist_cost:off` forces float atomics when determinism
is off. `deterministic=true` turns on `nonquant_deterministic` if training
stays non-quantized. An explicit `nonquant_deterministic:on` or `:off` takes
precedence over `deterministic`. Quantized training uses integer histograms
regardless of either setting.

### RTX 5090 measurements for #636

The table was measured with a wheel of commit `3ba2dfb5`, the cost rule
without the later layout refactor. That refactor adds a single-plane condition
to the fp32 layout and assigns `hist_fp32_` in `DecideNonquantHistograms`. It
leaves every scalar training here on the same construct and layout. The
benchmark interleaved the default plan, both forced constructs, the
1.2 master baseline (`e7cfff48`, whose default is the fixed-point construct),
and `v1.1.0` (`4e532f2f`) in rotating order, one process per binary. The
candidate and master wheels were built with CUDA 13.4 for SM 120. All shapes
use `max_bin=255` and learning rate 0.1. Shallow trees allowed 63 leaves at
depth 6 and deep trees allowed 1,023 leaves at depth 10. Numerai used 32
leaves at depth 5, learning rate 0.01 and `feature_fraction=0.1`. The timing
metric is the median steady-state milliseconds per boosting round after five
warm-up intervals. The ratio is the geometric mean of the paired
default/master ratios with a t-based 95% interval. Cells with more than three
pairs include balanced repeats (GPU Queue 9951, 9952, 9953, 9956); Numerai fp64
also pools the one complete pair of an earlier, stopped run (job 9920).

| Shape | Precision | Construct | Pairs | Default ms | Master ms | Default / master (95% CI) | v1.1.0 ms |
|---|---|---|---:|---:|---:|---:|---:|
| fraud-shallow | fp64 | fixed point | 3 | 0.468 | 0.469 | 1.000 (0.985-1.016) | 0.661 |
| fraud-shallow | fp32 | float atomics | 3 | 0.384 | 0.421 | 0.930 (0.893-0.970) | 0.623 |
| fraud-deep | fp64 | float atomics | 3 | 0.734 | 0.774 | 0.951 (0.919-0.984) | 0.952 |
| fraud-deep | fp32 | float atomics | 3 | 0.598 | 0.683 | 0.875 (0.860-0.890) | 0.883 |
| covtype-shallow | fp64 | fixed point | 3 | 3.211 | 3.279 | 1.011 (0.912-1.120) | 4.914 |
| covtype-shallow | fp32 | fixed point | 3 | 2.936 | 2.961 | 0.982 (0.962-1.003) | 5.053 |
| covtype-deep | fp64 | fixed point | 3 | 7.636 | 8.026 | 0.939 (0.818-1.079) | 14.366 |
| covtype-deep | fp32 | fixed point | 11 | 6.317 | 6.274 | 1.011 (1.001-1.021) | 13.407 |
| year-shallow | fp64 | fixed point | 3 | 0.966 | 0.940 | 1.022 (0.996-1.049) | 1.324 |
| year-shallow | fp32 | float atomics | 3 | 0.753 | 0.833 | 0.902 (0.801-1.016) | 1.212 |
| year-deep | fp64 | fixed point | 3 | 3.125 | 3.081 | 1.011 (0.932-1.097) | 6.479 |
| year-deep | fp32 | float atomics | 3 | 2.078 | 2.303 | 0.880 (0.761-1.017) | 5.207 |
| higgs-shallow | fp64 | fixed point | 3 | 5.626 | 5.691 | 0.998 (0.926-1.075) | 8.229 |
| higgs-shallow | fp32 | fixed point | 3 | 5.395 | 5.496 | 0.992 (0.969-1.016) | 8.392 |
| higgs-deep | fp64 | fixed point | 3 | 10.067 | 9.715 | 1.023 (0.920-1.137) | 32.929 |
| higgs-deep | fp32 | fixed point | 3 | 9.784 | 9.662 | 1.020 (0.876-1.189) | 33.499 |
| epsilon-shallow | fp64 | fixed point | 3 | 16.513 | 16.488 | 1.012 (0.847-1.209) | 17.318 |
| epsilon-shallow | fp32 | float atomics | 3 | 12.478 | 13.799 | 0.923 (0.800-1.066) | 14.784 |
| epsilon-deep | fp64 | fixed point | 9 | 118.561 | 114.411 | 1.024 (0.976-1.075) | 147.527 |
| epsilon-deep | fp32 | float atomics | 4 | 57.564 | 73.219 | 0.803 (0.750-0.860) | 103.872 |
| airline-shallow | fp64 | fixed point | 3 | 39.559 | 39.131 | 1.006 (0.913-1.108) | 54.061 |
| airline-shallow | fp32 | fixed point | 3 | 38.752 | 38.008 | 1.017 (0.982-1.054) | 52.492 |
| airline-deep | fp64 | fixed point | 3 | 64.325 | 60.679 | 1.006 (0.892-1.135) | 147.462 |
| airline-deep | fp32 | fixed point | 5 | 63.319 | 63.886 | 1.006 (0.994-1.018) | 156.431 |
| numerai | fp64 | fixed point | 4 | 23.959 | 24.203 | 0.993 (0.959-1.028) | 27.855 |
| numerai | fp32 | fixed point | 3 | 23.843 | 23.448 | 1.010 (0.963-1.059) | 28.072 |

The rule takes float atomics on 8 of the 26 cells, and each is faster than
master: 0.80 to 0.95 of master's round time. On the 18 fixed-point cells the
default trains the same model as master, bit for bit, so the ratios there
measure noise between two binaries running the same construct. Covtype deep
fp32 pools 3 rotating pairs (1.030) with 8 balanced AB/BA pairs (1.004,
0.996-1.012). The batched dense construct and fixed-point conversion kernels
it runs disassemble to the same SASS in both binaries. Three float-atomic
cells had wide 3-pair intervals. They were rerun on a wheel of the final commit
(`59bfb4b1`) with 8 balanced pairs each: year shallow fp32 0.914 (0.910-0.917),
year deep fp32 0.896 (0.892-0.900), epsilon shallow fp32 0.904 (0.901-0.907).
Every cell is faster than v1.1.0. Quantized controls (higgs shallow and Numerai,
`quant_mode=fixedpoint`) train one model across the default, master and
both forced plans, at 0.99 to 1.00 of master's time.

Where the default takes float atomics, its runs give different models. Their
holdout metrics stay close to master's deterministic model. Year fp32 RMSE is 8.9801 at shallow depth for both, and 8.9599 to 8.9644
deep against 8.9644. Epsilon fp32 AUC is 0.91862 shallow for both and 0.91430
deep against 0.91435. Fraud, with few positives in its test split, moves most:
shallow fp32 AUC 0.9753 to 0.9796 against master's 0.9799, inside the forced
float-atomic range of 0.9714 to 0.9817, and deep fp32 AUC 0.9741 to 0.9774
against master's 0.9712.

### Fixed-point implementation

PR #122 introduced the deterministic construct in October 2026.

Quantized training sums integer histograms, so its models are the same on every run. Non-quantized training
(`quant_mode=none`) was not: 4 runs of every depth-limited article shape gave 4 different models on master 307b16e1
(the first difference in tree 0's leaf values, the same split structure; epsilon in tree 1, whose first tree's
gradients all have one magnitude). Flipping one plan key at a time located it in the histogram construct alone:
`graph_det:on` (the graph loop's deterministic construct+merge nodes, nothing else changed) or `graph_loop:off` made
every shape but three deterministic; those three were the batched level construct on a compact column view
(`feature_fraction` < 1), levels wider than the deterministic slot slab (epsilon: 8 MB slot rows) and
`cuda_precision=fp32` (its float histograms bypass every deterministic kernel, even with `hybrid:off`). Everything
else on the path is already fixed-order: root sums (block partials, one-block reduce), the per-leaf dense, sparse and
compact constructs (the double-slot deterministic kernels), the fix and subtract kernels, the finder, gradients,
bagging, leaf outputs and the score update. The existing deterministic batched construct is no answer as a default:
3.2x on year deep, 7x on higgs deep, 2.8x on covtype shallow (its merge reads every slot row over the full histogram
width per pair).

**`nonquant_deterministic`** (on by default from #122 to 1.2, off since; non-quantized training only, quantized never
reads it): the levels the float atomics built (the default graph loop, compact views, levels wider than the slab; since 1.2 the complete
device tree's non-quantized levels, which replaced the graph loop with its models) take the same batched
kernel with a 64-bit integer accumulator. Per tree, the gradient interleave pass also takes max |g| and max |h|
(order-free `atomicMax` on the floats' bits); one thread sets S = 62 - e - lg_n (max < 2^e, 2^lg_n >= num_data),
so no sum of num_data scaled values can overflow 63 bits. The construct multiplies each value by 2^S (exact) and
rounds once to an integer; the shared table holds 64-bit words, each add two native 32-bit shared atomics (the low
word's returned old value gives that add's exact carry into the high word; a 64-bit shared `atomicAdd` compiles to
a compare-and-swap loop), the flush is a 64-bit integer global atomic, and one kernel per level (guarded by the live
pairs on a device level) rewrites the words in place as `hist_t` times 2^-S. Integer adds commute, so the histogram is the
same however the atomics land. A value within about 2^(38 - lg_n) of the largest is a multiple of 2^-S and is summed
exactly; any other is off by at most 2^-(S+1), about max * num_data * 2^-63 (2^-39 of the largest at 2^24 rows):
below its own float32 rounding within about 2^(40 - lg_n) of the largest, fewer bits further down, nothing below
max * num_data * 2^-64 (the float shared partial sums of the atomic path rounded at every add). Where every row is
exact and the double-slot deterministic kernels' fp64 sums are exact too, the two histograms are equal: on the
lattice and article shapes the default models equal the `graph_det:on` / `graph_loop:off` deterministic models
(`dense/nonquant` and `graph/nonquant` md5s equal `dense/nonquant-det` and `graph/nonquant-det`); that is an
observation, not a guarantee (a review's poisson, tweedie and binary shapes at 200k rows gave other md5s than
`graph_det:on`, with metrics equal to six digits). The 64-bit table is twice the float
one (up to 96 KB of dynamic shared memory, one block per SM where the float table fits two), so the fixed-point
construct runs 1008-thread blocks under a launch bound of 1008 (the compiler keeps its instantiations within 64
registers; 45-64 on sm_120; the float instantiations' code is unchanged). A device whose opt-in shared memory per
block cannot hold the widest partition's table plus its static shared memory (queried from a compiled fixed-point
instantiation with `cudaFuncGetAttributes`; 1 KB on sm_120; sm_75's 64 KB cannot hold partitions over ~4000 bins)
does not run it: scalar nonquantized training uses the existing deterministic classic CUDA loop, including
compact views and levels wider than the batched double-slot slab. Batch, one-sync and graph entry gates all
decline it. A warning fires once per process (across datasets and resets). The per-leaf and host batched
deterministic constructs otherwise run where they ran (their models are unchanged). `cuda_precision=fp32` keeps its fp32 gain math on `hist_t` histograms.
The fp32 histogram layout runs when the plan picks float atomics. Models can
still vary from run to run: ranking objectives' gradients (shared float atomics), multi-plane vector-leaf trees (unchanged
routing), multi-GPU. Linear trees are covered since 1.2: their per-leaf least-squares sums are a fixed-order reduction
over each leaf's rows, so their coefficients repeat bit for bit on CUDA (they still differ from the CPU learner's in
the last bits, which sums in another order).

The scale is stored as an integer exponent and applied with `scalbnf`, so finite normal and subnormal float32
inputs are covered without requiring `2^S` to fit in a float. For each gradient/hessian channel, with
`max|v| < 2^e`, `lg_n = ceil(log2(n))` and `S = 62 - e - lg_n`, the exact quantum is `2^-S` and integer rounding
changes one addend by at most half a quantum. The final int64-to-double conversion can also round when the sum
exceeds double's exact integer range. Wide relative ranges can lose small addends; this is a deterministic
fixed-point approximation, with empirical reference-model equality on the measured shapes, not blanket FP64
exactness. Nonfinite gradients or hessians (including custom-objective output) are unsupported; the finite-input
overflow/precision bounds do not apply to them.

Cost, same binary, key off vs on, 2 interleaved pairs, the article's non-quantized shapes (benchmarks/bench.py's
speed-cell params, 32 threads, max_bin 255; train s = `lgb.train`, ms/round = median over rounds 100..):

| shape | rounds | off train s | on train s | off ms/round | on ms/round | off trees/s | on trees/s | cost (train s on/off) | cost (ms/round) | md5 on (2 runs) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| fraud/shallow | 500 | 0.454/0.449 | 0.443/0.449 | 0.628 | 0.618 | 1106.5 | 1121.1 | **0.987** | 0.984 | 1 md5 e9a8f4fc (off: 2 md5s) |
| fraud/deep | 500 | 0.547/0.54 | 0.542/0.543 | 0.513 | 0.513 | 919.7 | 921.7 | **0.998** | 1.000 | 1 md5 ae208136 (off: 2 md5s) |
| covtype/shallow | 500 | 2.971/3.15 | 3.04/3.08 | 5.603 | 5.412 | 163.4 | 163.4 | **1.000** | 0.966 | 1 md5 b5b028d4 (off: 2 md5s) |
| covtype/deep | 500 | 7.973/7.924 | 7.617/7.599 | 14.583 | 13.938 | 62.9 | 65.7 | **0.957** | 0.956 | 1 md5 60f22b08 (off: 2 md5s) |
| year/shallow | 500 | 0.822/0.825 | 0.808/0.808 | 1.368 | 1.348 | 607.2 | 618.7 | **0.981** | 0.986 | 1 md5 2287e5e6 (off: 2 md5s) |
| year/deep | 500 | 3.626/3.612 | 3.747/3.733 | 6.673 | 6.867 | 138.2 | 133.7 | **1.033** | 1.029 | 1 md5 bf172d37 (off: 2 md5s) |
| higgs/shallow | 500 | 4.031/3.969 | 4.205/3.958 | 7.438 | 7.344 | 125.0 | 122.5 | **1.020** | 0.987 | 1 md5 183ef7e4 (off: 2 md5s) |
| higgs/deep | 500 | 15.578/15.827 | 16.94/17.09 | 27.259 | 31.572 | 31.8 | 29.4 | **1.084** | 1.158 | 1 md5 20c6f27a (off: 2 md5s) |
| epsilon/shallow | 500 | 9.682/9.633 | 9.45/9.437 | 17.985 | 17.684 | 51.8 | 52.9 | **0.978** | 0.983 | 1 md5 b63333ca (off: 2 md5s) |
| epsilon/deep | 500 | 70.236/70.208 | 72.753/72.732 | 137.131 | 142.193 | 7.1 | 6.9 | **1.036** | 1.037 | 1 md5 8be9edb6 (off: 2 md5s) |
| airline/shallow | 500 | 26.358/26.359 | 26.881/26.874 | 50.496 | 51.550 | 19.0 | 18.6 | **1.020** | 1.021 | 1 md5 0eadd54d (off: 2 md5s) |
| airline/deep | 500 | 128.035/132.283 | 133.787/133.786 | 216.796 | 217.759 | 3.8 | 3.7 | **1.028** | 1.004 | 1 md5 c0312132 (off: 2 md5s) |
| numerai/numerai | 2000 | 54.517/54.578 | 55.337/55.225 | 27.376 | 27.187 | 36.7 | 36.2 | **1.013** | 0.993 | 1 md5 d0aa2a89 (off: 2 md5s) |

Geometric mean 1.010. The cost is under 4% everywhere but higgs deep (1.084 in train s, 1.158 per steady round;
the same warps per SM as the float path, but as one 1008-thread block, so a block's zero and flush phases no longer
overlap another block's accumulation, plus the 64-bit flush atomics and the per-level convert; the levers left are
splitting a partition's columns so the table fits 48 KB, which restores two blocks per SM, and folding the convert
into fix/subtract), and the native 32-bit adds make covtype deep 4.3% faster than the float atomics. With `cuda_precision=fp32`, covtype deep (same binary,
2 pairs): key off (fp32 histogram atomics) 7.053 s, 12.95 ms per round; key on (fp32 gain math, fixed-point fp64
histograms) 6.742 s, 12.31 ms (0.956): the fixed-point construct is faster than the fp32 atomics it replaces on this
shape, so nothing of section 6's fp32 win is lost there (fp64 with the key on: 7.518 s). Before the native
adds and the wider blocks (one 504-thread block per SM, compare-and-swap adds) the same construct cost up to 1.38x
(higgs and epsilon shallow). Quantized cells, key off vs on, same binary, 2 pairs: numerai53bench 3.314 -> 3.315 ms
per round, higgs 1.702 -> 1.700, md5-identical (the key is read only under non-quantized training). Lattice: 437 of
440 cells md5-identical to master, `dense/nonquant`, `dense/fp32`, `graph/nonquant` fingerprinted, a metric-only
`dense/nonquant-atomic` cell keeps the off path covered. `tests/python_package_test/test_cuda_nonquant_deterministic.py`
trains thirteen shapes three times each (graph regression, binary and multiclass, compact view, bagging, sparse input,
a leaf-wise tree, fp32, a wide shape on the host loop whose deep levels outgrow the slab, two random forests,
monotone and interaction constraints): one model per shape; and three quantized shapes key on vs off: md5-identical.

## Multi-GPU: level-batched NCCL all-reduce

The classic data-parallel path all-reduces one leaf histogram per split
(~254 collectives for a 255-leaf tree at ~190us each on 2x3090). Multi-GPU
now rides the hybrid two-sync flow, whose per-level structure allows ONE
grouped collective per level: gather every pair's smaller-leaf histogram
into a contiguous staging buffer (through the colsample-aware used-bin
index when active), reduce once, scatter back, then run the deferred
fix/subtract on the globally reduced histograms.

Measured on a rented 2x RTX 3090 box (PCIe, host-staged transport), 4 August
2026 on a pre-launch build, 4M x 400 int8 `max_bin=5`, 200 trees,
`min_data_in_leaf=20k`, depth 11. On this box and shape two GPUs were slower
than one (10.09 s against 6.86 s); the table measures the reduce schedule, not
a multi-GPU speedup:

| arm | time | trees/s | rmse |
|---|---|---|---|
| 1 GPU (hybrid) | 6.86 s | 29.2 | 0.149124 |
| 2 GPU level-batched | 10.09 s | 19.8 | 0.149141 |
| 2 GPU per-split (classic) | 15.54 s | 12.9 | 0.149138 |

Level batching is **1.54x faster than the per-split reduce** and produces
structurally identical trees to single-GPU (81 leaves, same features and
gains for the first 3 trees; rmse delta is fp32 reduce-order noise). It is
the multi-GPU default wherever the two-sync flow is usable; one-sync,
graph and selective flows remain single-GPU.

Correctness notes for future multi-GPU work: `NCCLTopology` silently
clamps `num_gpu` to the visible device count, so a 2-rank test on a
1-GPU box is a single-rank no-op — multi-rank semantics can only be
tested on real multi-GPU hardware. The canonical count-leak failure
class: struct `num_data_in_leaf` is rank-LOCAL under NCCL, while desc
counts and histogram sums are GLOBAL.
`FALCATA_DEBUG=dump` now prints per-level reduce totals, leaf-cache
entries and bookkeeping counts on NCCL runs — the instrumentation that
located both bugs.

---

## 11. Vector-leaf multi-target trees on the hybrid level prefix

Measured late August 2026 on a pre-launch build (the level prefix landed in
`1d2914c1`, 28 August); not re-run for 1.1.

`tree_mode=vector_leaf` trains ONE shared-structure tree per iteration whose
leaves hold a vector of T outputs (`docs/design/vector-leaf-plan.md`). It shipped
on the classic one-split-at-a-time loop; the level-batched prefix now covers it
in the depth-limited regime (`2^max_depth <= num_leaves + 1`), the same regime
plain level batching is leaf-wise-exact in for scalar training.

Three pieces carry T through the level machinery:

- **Per-plane pair descriptors.** A level's descriptor is copied once per
  gradient plane with only the two leaf-splits struct pointers changed, so every
  histogram kernel that takes a descriptor runs per plane unchanged.
- **A batched vector find.** `FindBestSplitsForLevelKernelVector` shares its
  whole body with the per-pair vector finder (one `__device__` inner) and adds
  the scalar level kernel's grid: blockIdx.y = pair, blockIdx.z = smaller/larger.
  The existing level sync reduces it, carrying the per-target payload through
  `CUDASplitInfo::operator=`'s deep copy.
- **A level plane fan-out.** After the batched apply writes each child's primary
  leaf-splits struct, one kernel refreshes all `2 * pairs * T` plane structs from
  it, taking each target's child sums and outputs from the parent split's vector
  payload and offsetting the histogram pointer to plane t.

**The level flow batches the search, not the histograms.** The batched level
construct is what makes plain level batching pay for scalar training, and it is
the one piece vector mode does not take. Per-phase timings (200k x 200,
T=5, 63 leaves, depth 6, ms/tree):

| phase | batched-level construct | per-pair construct |
|---|---|---|
| construct | 110.8 | **68.1** |
| find | 3.1 | 3.1 |
| readback + apply + finish + fan-out | 0.6 | 0.6 |

The batched construct's whole win for scalar is doing one launch with a
saturation floor shared across the level's pairs; with T planes that trades away
the per-leaf sizing and the row working set a pair's T launches share, and costs
more than the launches it saves. So each pair's T planes construct through the
per-pair path back to back, and the level contributes one find, one sync, one
apply and no per-split device syncs.

### What the level prefix and gradient-only planes are worth, together

The prefix and gradient-only histogram planes (§0 of the plan doc) are
independent — one batches the split search over a level's pairs, the other
halves each construct's slot traffic — and they compose almost exactly
multiplicatively. ms/tree, RTX 5090, `num_leaves=63`, `max_depth=6`,
non-quantized fp64, 10 timed rounds after 3 warmup, against the pre-V3 base:

| shape | rows | T | ff | base | +grad-only | +prefix | both | both/base |
|---|---|---|---|---|---|---|---|---|
| 200 cont. features | 200k | 5 | 1.0 | 78.0 | 80.7 | 58.3 | **57.9** | 1.35x |
| 200 cont. features | 200k | 5 | 0.3 | 65.9 | 64.1 | 44.5 | **42.0** | 1.57x |
| 200 cont. features | 700k | 5 | 1.0 | 200.0 | 205.3 | 163.3 | **168.0** | 1.19x |
| 200 cont. features | 700k | 5 | 0.3 | 125.5 | 120.1 | 92.6 | **92.0** | 1.36x |
| 2400 five-valued | 200k | 5 | 1.0 | 189.5 | 130.4 | 163.2 | **111.7** | 1.70x |
| 2400 five-valued | 200k | 5 | 0.3 | 93.9 | 75.7 | 78.9 | **64.7** | 1.45x |
| 2400 five-valued | 700k | 5 | 1.0 | 584.6 | 377.5 | 511.8 | **328.5** | 1.78x |
| 2400 five-valued | 700k | 5 | 0.3 | 261.5 | 204.8 | 223.5 | **171.2** | 1.53x |

T=4 tracks T=5 within a few percent (base/both 1.24–1.70x over the same cells).
The two levers cover disjoint shapes: gradient-only planes are worth 1.23–1.55x
on many low-cardinality features and nothing (0.97–1.04x) on wide continuous
ones, where a bin's gradient and hessian cells share a cache sector and the
second accumulate is free; the level prefix is worth 1.19–1.56x with the larger
share on the wide shape, where the per-split device syncs are a bigger fraction
of a cheap level.

### Against T independent scalar trainings

The decision-relevant ratio is one vector tree against T single-target trees on
the same shape, all on the level prefix. `vector / (T x scalar)`, below 1.0 means
vector wins:

| shape | rows | T=5, ff=1.0 | T=5, ff=0.3 |
|---|---|---|---|
| 200 continuous features | 200k | 2.46 | 1.87 |
| 200 continuous features | 700k | 3.82 | 2.49 |
| 2400 five-valued features | 200k | 0.94 | **0.67** |
| 2400 five-valued features | 700k | 1.34 | **0.83** |

Vector-leaf pays off exactly where the split SEARCH is the expensive phase and
the construct is not: many cheap low-cardinality features, and more so under
feature subsampling, because the shared tree searches the sampled feature set
once for all T targets. On few wide continuous features the construct dominates,
it is paid T times, and T independent scalar trainings win by 1.9–3.8x. This is
a shape decision, not a tuning one.

The T-times-construct term itself is closed: a construct that accumulates all T
planes from one pass over the rows was built and measured, and it LOSES 1.35–3.2x
(plan doc §8a, `docs/perf-dead-ends.md`).

The prefix produces the tree the classic loop produces: on T=2 and T=4 the two
paths' predictions are bit-identical and their leaf labelings are a bijection of
the same row partition (level-batched growth numbers right children in level
order, the per-split loop in best-gain order). Locked by
`test_vector_leaf_cuda_hybrid_level_matches_classic`.

### The selective prefix in the budget-limited regime

Level batching is only leaf-wise-exact while `2^max_depth <= num_leaves + 1`.
The production numerai shape (250 leaves, `max_depth=12`) is not in that regime,
so it took the classic loop; the SELECTIVE (grow-then-prune) prefix now covers
it for vector mode as it does for scalar. Three pieces carry T through it:

- the level's batched search runs on the plane slab, and the plane fan-out runs
  after the level's partition-only apply — the same two calls the exact-fit
  prefix makes;
- selective growth rebuilds the final (pruned) tree host-side, so each applied
  record snapshots its winning split's `kNumVecPayloadFields * T` payload from
  the per-leaf slab under the same reuse discipline as the categorical
  thresholds (one D2H per level, not per split), and `RebuildFromHostSplits`
  replays `SetVectorLeafValuesFromSplitKernel` over it;
- eager collapse recycles leaf indices and their histogram slots; `ZeroHistSlots`
  already zeroes a full T-plane slot, so nothing else changes.

ms/tree, RTX 5090, non-quantized fp64, synthetic 2400 five-valued features,
`num_leaves=250`, `max_depth=12`, 8 timed rounds after 1 warmup (10 at ff=0.1):

| rows | T | ff | vector classic | vector selective | sel/classic | T x scalar | sel/(T scalars) |
|---|---|---|---|---|---|---|---|
| 200k | 4 | 1.0 | 214.6 | 212.2 | 1.01x | 380.0 | **0.56** |
| 200k | 4 | 0.3 | 130.3 | **119.1** | 1.09x | 147.6 | **0.81** |
| 200k | 4 | 0.1 | 89.9 | **81.2** | 1.11x | 90.4 | **0.90** |
| 200k | 5 | 1.0 | 246.8 | 250.9 | 0.98x | 475.0 | **0.53** |
| 200k | 5 | 0.3 | 150.8 | **138.3** | 1.09x | 184.5 | **0.75** |
| 200k | 5 | 0.1 | 98.4 | **94.8** | 1.04x | 113.1 | **0.84** |
| 700k | 4 | 1.0 | 478.0 | 484.1 | 0.99x | 823.7 | **0.59** |
| 700k | 4 | 0.3 | 257.3 | **248.6** | 1.03x | 247.2 | 1.01 |
| 700k | 4 | 0.1 | 157.3 | **144.1** | 1.09x | 165.2 | **0.87** |
| 700k | 5 | 1.0 | 561.8 | 573.6 | 0.98x | 1029.6 | **0.56** |
| 700k | 5 | 0.3 | 300.0 | **289.7** | 1.04x | 309.0 | **0.94** |
| 700k | 5 | 0.1 | 178.7 | **164.2** | 1.09x | 206.5 | **0.80** |

The scalar reference is one single-target training on the same shape, itself on
the selective prefix: 95.0 / 36.9 / 22.6 ms/tree at 200k and 205.9 / 61.8 / 41.3
at 700k for ff 1.0 / 0.3 / 0.1.

**The prefix is worth 1.0x at `feature_fraction=1.0` and 1.03-1.11x under
subsampling — not the ~2x it is worth for scalar training, and that gap is
structural.** The scalar selective prefix's subsampling win comes from the
batched level CONSTRUCT: the per-tree compact-view repack pays off through one
launch per level far better than through the per-split loop. Vector mode does
not take the batched construct (it measured a 0.7x regression with T planes, see
above), so what the prefix buys it is only the batched search, one sync per level
instead of per split, and the level apply. That is a real but small win, and it
is largest exactly where the search is the biggest share: subsampled features.

The equivalence is the same one the exact-fit prefix has: on T=2 and T=4 the
selective and classic vector paths' predictions agree to 1e-9 and their leaf
labelings are a bijection of the same row partition, with a non-vacuity guard
that fails if vector training stops reaching selective growth
(`test_vector_leaf_cuda_selective_matches_classic`). Ground truth against
scalar training comes from
`test_vector_leaf_cuda_selective_duplicated_target_matches_scalar`.

### Quantized vector-leaf training

`quant_mode=fixedpoint` runs one discretized gradient plane per target, each at
its own gradient scale, over plane 0's shared quantized hessians
(`docs/design/vector-leaf-plan.md` §3a). It attacks the term that actually
dominates a vector tree: histogram construct is ~85% of GPU time and is paid T
times, and quantization replaces each plane's 16-byte fp64 (grad, hess) bin with
a 4-byte packed int32 one.

ms/tree, RTX 5090, T=4, 600 five-valued features, `max_bin=15`,
`num_grad_quant_bins=16`, 10 timed rounds after 3 warmup:

| rows | leaves | depth | ff | fp64 | quantized | speedup |
|---|---|---|---|---|---|---|
| 200k | 63 | 6 | 1.0 | 86.3 | **68.2** | 1.26x |
| 200k | 63 | 6 | 0.3 | 72.0 | **66.4** | 1.08x |
| 200k | 255 | 8 | 1.0 | 103.3 | **78.9** | 1.31x |
| 700k | 63 | 6 | 1.0 | 146.9 | **96.6** | 1.52x |
| 700k | 63 | 6 | 0.3 | 108.6 | **102.3** | 1.06x |
| 700k | 255 | 8 | 1.0 | 177.5 | **114.4** | 1.55x |

The win tracks the construct's share exactly: largest (1.5x) at 700k rows and
255 leaves, where construct dominates, and smallest (1.06-1.08x) under
`feature_fraction=0.3`, where the construct is already cheap and the per-plane
launch and find overheads are a bigger fraction of the tree.

Quality is unmoved. Per-target normalized MSE, T=2 and T=4, targets spread over
27x in magnitude:

| targets | fp64 | quantized (16 bins) | quantized (64 bins) |
|---|---|---|---|
| T=2 | 0.0386, 0.0228 | 0.0385, 0.0224 | 0.0391, 0.0226 |
| T=4 | 0.0398, 0.0398, 0.0179, 0.0217 | 0.0402, 0.0406, 0.0183, 0.0220 | 0.0400, 0.0402, 0.0178, 0.0217 |

Every target fits equally well despite the 27x magnitude spread, which is the
per-target gradient scale doing its job — one shared scale would round the
smallest target's gradients to zero. Under bagging (60 rounds, T=4) quantized
lands at 1.02-1.07x of unbagged quantized and 0.98-1.04x of bagged fp64: no sign
of the winner's-curse collapse the discretized find kernels' one-hessian-quantum
l2 ridge guards against.

A separate property, not a performance one: quantized vector models are
**bit-reproducible across execution strategies**. Integer histogram accumulation
is order-invariant, so the batched level prefix and the per-split loop produce
identical predictions to the last bit — where the fp64 vector paths agree only
to ~1e-6 because their batched construct reduces with fp64 atomics.

Quantization is orthogonal to the growth prefix. Both two-sync level flows —
the exact-fit one and the selective grow-then-prune one — reach the planes
through the same `EnqueueLevelHistogramsAndFindVector`, so a quantized
budget-limited config runs quantized selective growth by default, and the model
it produces is the quantized classic loop's to the bit
(`test_vector_leaf_cuda_quantized_selective_matches_classic`, with scalar
quantized training as ground truth in
`test_vector_leaf_cuda_quantized_selective_duplicated_target_matches_scalar`).

## Complete bounded device trees by default (`device_tree`)

`device_tree` (default ON, with `device_levels`) runs the complete quantized device controller for scalar
single-GPU trees, with numerical and categorical features (categorical since 1.2, see "Categorical device trees"
below), wherever its depth bound holds: positive `max_depth` (any depth) and
`2^max_depth <= num_leaves + 1`, i.e. every level but the depth-capped last one may split every valid leaf.
Per-node feature masks (`feature_fraction_bynode < 1` without interaction constraints) are eligible too: the device
draws them (`device_bynode_masks`, below); forest slots (`boosting=rf` under `forest_batched`) are not, except a
forest group's only tree (`forest_single_job_device`, section 10r).
The controller presizes its per-level scratch at the first tree. The widest search has 2^(max_depth-2) pairs; its
per-pair scratch is the split-finder output, the quantized bit-change histograms (both grow with the total bin count)
and, with per-node masks, the mask rows and task lists. Where that scratch with the tree's fixed buffers exceeds half
of the free device memory, each wider level runs its fix/subtract and its split search in pair chunks: ceil(pairs / P)
chunks of the most pairs P that fit, reusing one chunk of scratch (the level's construct and select still run once
over all its pairs). A pair's fix/subtract and search read and write only its own histograms, scratch region and leaf
entries, and the select runs after the last chunk, so the chunk boundary changes no float result: the model is the
same with any chunk. `FALCATA_DEBUG=diag` prints the estimate and the plan (`... searched pairs, C chunks of P
pairs`). Where not even one pair per chunk fits that budget (or, with per-node masks, the task-list offsets would leave int
range at one pair), the host level loop grows the trees (reason `scratch_too_large`; diag names the bytes). Levels wider than 2048 splits (`max_depth > 12`: the final level has 2^(max_depth-1)) select
over global scratch with the same bitonic network as the shared-memory select (its sub-tile stages in shared-memory
tiles), so ties keep the host's gain-descending, lower-leaf order; the journal tags each split with its level, so any
level count fits. Before 1.2 the controller stopped at `max_depth` 12 and fell back to the prefix flow over the
memory budget (reasons `depth_gt_12` and `memory_gate`, both gone).
Every level's select, apply and search plus the final apply run on the GPU, with one growth readback and no host
growth tail. Against the `device_levels` prefix (section 10w) it removes, once per tree, the prefix readback, the
host replay and the host-driven final level (its uploads, launches and readbacks). Elsewhere (unlimited depth,
smaller leaf budgets) the prefix flows and the host flow run exactly as before; unsupported kernels,
constraints and data keep the host flow. `FALCATA_DEBUG=diag` reports why on the reason line (next section). Random-forest slots (10r) keep the host flow while other
slots train beside them; a forest group of one tree takes the device tree like sequential training
(`forest_single_job_device`). There is no automatic
selector: `cuda_plan=auto,device_tree:off` restores the prefix flow everywhere, `cuda_plan=auto,device_levels:off`
the host flow (in 1.1 the opt-in spelling was `auto,device_levels:off,device_tree:on`; that string now selects the
host flow). No training parameters or split rules change: the same selector, kernels and order, bit-identical
models.

Measured (RTX 5090, one binary, `device_tree:off` vs the default, 2 alternating pairs, T = first call + steady ms
per round x 29999, every run md5-identical and equal to the previous default's model): numerai53bench-deep-stoch
1.007 (3.310 -> 3.286 ms per round), numerai53bench-nan-deep-stoch 1.002 (3.552 -> 3.547), covtype-deep-fixed
1.068 (3.481 -> 3.260), higgs-deep-stoch 1.025 (1.658 -> 1.618); four generated shapes: few-value regression
(2.47M x 270, 1023 leaves) 1.024, binary with missing values (3.09M x 185, 255 leaves / depth 8,
feature_fraction 0.5, bagging 0.8) 1.042, epsilon-like (338k x 2425, bagged 0.5) 1.008, year-like (3.10M x 73
floats, fixed point, bagged 0.5) 1.029; geometric mean 1.025. Shapes outside the bound are unchanged: covtype at
depth 11 / 2048 leaves 1.000, at unlimited depth / 1023 leaves 1.002. The open5 search measured the same change
(as `device_tree_auto`) at 1.0257 [1.0247, 1.0268] against master `1408ee79`. Before it became the default, the
search's same-binary checks also covered bagged, feature-sampled, shallower (255 / 8, 63 / 6) and `max_bin 15`
shapes (1.024-1.091) and feature-sampled Numerai with missing values, which pays a graph capture per tree (its
whole-tree keys change every tree): 0.994 over 4 pairs there, inside the 1.5% band (this run: 1.002).

`device_bynode_masks` (default ON) admits per-node feature masks (`feature_fraction_bynode < 1`, no interaction
constraints, the keyed masks of `level_bynode_masks`, section 10n) to the complete device tree. Until now such trees
ran the host two-sync level loop: per level a host draw of every searched leaf's mask from its keyed generator and two
uploads (rows and task lists), then the level's readbacks; no graph level. A node's sample depends only on (seed,
tree count, the node's path) and the tree's candidates, so a device kernel draws the same one: the same generator
(the integer LCG of `Random`), `Random::Sample`'s branch chosen on the host (`K > N / log2(K)`: the selection scan or
Floyd's draw, or every candidate), the selection scan's `NextFloat() < (K - taken) / (N - i)` evaluated as the exactly
equivalent integer compare `r (N - i) < (K - taken) 2^15` (r / 2^15 is exact and the quotient's rounding cannot cross
it), Floyd's set as a shared bitmap, and the task list as the tasks of the sampled features in ascending task index.
Each non-final level forks one block per child onto a side stream right after the apply (keys from the parent's,
as `BynodeKeySplit`), beside the children's histogram construct, and the find waits for it; the root's mask is drawn
the same way before the root search. Rows, task lists and two key generations sit at fixed per-leaf offsets, so the
level finders read them through a static row table and the whole sequence is captured in the tree's graph. The lean
tree end applies to these trees as well. `device_bynode_masks:off` restores the host loop. Same samples, task lists
and kernels: md5-identical models (`test_cuda_device_bynode.py`: the selection scan (bynode 0.3 / 0.5 / 0.8) with and
without bagging for regression, binary and multiclass against the key off, `device_tree:off` and `device_levels:off`;
Floyd's draw (0.1, 0.02), every candidate (0.99), `feature_fraction` samples, a binding final level, depth 1 and 10
and a shape outside the complete tree's bound for binary against the key off). Measured: see the 1.2 release notes.

`device_tree_lean_end` (default ON) gives the complete device tree's lean tree end, until now only for unweighted,
unbagged, constant-hessian L2, to every objective boosted on the device (binary, multiclass(ova),
poisson/gamma/tweedie, huber/fair, lambdarank/rank_xendcg, and L1 / quantile / MAPE, whose device renewal reads only
the device leaf windows), with weights and under row bagging (not by query): no split-batch readback and no host leaf
bookkeeping per split (the host leaf cache is marked stale; only host searches/tails and the host RenewTreeOutput read
it, and they CHECK it), the final level writes the row-to-leaf map inline (`final_map_only` where every row is in the
tree) and the tree's slab comes back through the one-kernel active readback. Per tree this removes the 72 B x splits
D2H copy, the host replay of every split's statistics and the post-tree `MaterializeLeafMapKernel` pass (covtype:
13-15 us of GPU and a ~19 us host gap per tree, 7 trees a round). A bagged tree writes its bag's map inline (the
tree-end full pass wrote the same in-bag windows); `final_map_only`, whose deferred count check assumes every row,
stays off there. Objectives boosted on the host (custom ones; cross-entropy in this build), categorical, NCCL and
forest slots keep the full host cache. Models are identical (md5): key on/off sweep in
`test_cuda_device_tree_lean_end.py`, lattice 441/441.

Search-night lineage numbers (open5, against the older master 1408ee79, before the device tree became the default; not
comparable with the 1.019 measured against 0cd01529 below). Quick check vs that master (2 pairs, 30000-round scale,
five builds): covtype-deep-fixed 1.083-1.092, higgs-deep-stoch 1.039-1.045, numerai53bench-deep-stoch 1.009-1.011,
numerai53bench-nan-deep-stoch 0.994-0.997 (L2: path unchanged, the parent's level), score 1.031-1.034 (parent e076
1.024-1.026); against the parent's build directly (3 pairs): covtype-deep-fixed 1.018, higgs-deep-stoch 1.013. Same
binary, key off vs on, two 2-pair runs: covtype-deep-fixed 1.0385 / 1.0184, higgs-deep-stoch 1.0404 / 1.0139 (the
first with two disturbed off-runs; pooled medians of 4 runs per arm: covtype 3.266 -> 3.200 ms/round, +2.0%, higgs
1.620 -> 1.598, +1.4%, every on-run faster than every off-run), both Numerai cells 0.9995-1.0005; bagging_fraction 0.5
/ freq 1, 300 rounds x 3 pairs: higgs 1.0097, covtype 1.0230 (every on-run faster); higgs 63 leaves / depth 6 bagged
0.8: 1.004; covtype 255 / 8: 1.010; Numerai (L2) bagged 0.5: 1.006; weighted higgs: 1.011; L1 bagged covtype 1.003 and
quantile higgs 1.002 (their renewal dominates the round).

`device_level_graph_update` (default ON): complete device trees whose graph keys keep changing (more than 8 misses and
more misses than hits; feature-sampled wide data such as feature_fraction 0.1 Numerai, where the sampled bin totals
enter the key) update the least recently used cached exec in place with `cudaGraphExecUpdate` instead of a new
instantiation (measured per tree: instantiate 184-274 us + upload 36 us + exec destroy 91 us -> update 21 us); a
refused update instantiates as before (after more than 8 refusals, and more refusals than updates, it stops trying).
Same-binary A/B, 4 pairs: numerai53bench-nan-deep-stoch 1.0064 (every pair, 3.533 -> 3.511 ms/round; 1.0072 over 2
pairs on the final build), numerai53bench-deep-stoch 1.001 (2 pairs), bagged (0.5) NaN-Numerai with the bagged
host-cache skip (e080's `whole_host_cache_bagged`, now part of `device_tree_lean_end`) 1.010, feature_fraction 0.05 /
0.3 Numerai 1.001 / ~1.00. Unbagged covtype/higgs graphs hit: unchanged. The prefix (`device_levels` without
device_tree) keeps its nine-miss policy: per-tree capture plus update measured slower than its host loop there
(covtype 255 leaves / unlimited depth / ff 0.5: 0.87).

`index_parity_canonical` (default ON): every level swaps the data partition's two index buffers, so a tree of odd
depth handed the next tree the buffers in the other role, and the graph key (which holds both pointers, fields 64/65)
alternated from tree to tree: every layout was captured twice. Each tree now starts with the lower-address buffer as
the main array: unbagged trees swap before the identity fill rewrites it, bagged trees before the bag is copied into
it (a new bag, or `RestoreBagOrder`'s copy at every score update, which also covers a bag kept for several trees;
`FALCATA_DEBUG=diag`, depth 5, bagging_freq 1 and 2: 2 -> 1 captures). No row is read from the swapped-out buffer:
bit-identical. `FALCATA_DEBUG=diag`, 30 rounds of the final22 cells: stump-d1 2 -> 1 graph misses, covtype-small (d7,
multiclass) 2 -> 1, epsilon-sampled-short30 (d7, ff 0.2) 27 -> 24 misses with graph updates (24 -> 19 without);
epsilon-fixedpoint (d9, ff 0.5), 70 trees: 65 -> 58 (46 -> 33 without updates). Same-binary A/B: within noise
everywhere (one capture per layout is 0.2-0.3 ms; at 30 rounds the clock's run-to-run spread in rounds 2-30 is 3-9
ms).

On the device-tree default (Falcata 1.2): `device_tree_lean_end` applies to trees of two or more levels only. A
one-level tree (max_depth 1) measured slower on the lean end (final22 stump-d1, fraud binary, 1000 rounds, same
binary: 0.090 -> 0.094 ms per tree) and keeps the full tree end (constant-hessian L2 keeps its existing skip); at
depth 2 the lean end gains 3.9% (stump-d2, 0.127 -> 0.122 ms). Same binary, each key off vs on, 2 pairs (final build):
`device_tree_lean_end` covtype-deep-fixed 1.016, higgs-deep-stoch 1.013, a generated year-like shape 1.007, the
Numerai cells, three other generated shapes and epsilon-fixedpoint / epsilon-sampled 0.999-1.002;
`device_level_graph_update` numerai53bench-nan-deep-stoch 1.007, epsilon-sampled total train time 1.023 (the steady
median hides per-tree misses), epsilon-sampled-short30 0.905 -> 0.862 ms per steady round, 1.000-1.002 elsewhere.
Updates raise the miss count (each one replaces the least recently used exec, which a later tree could have hit:
epsilon-fixedpoint 33 -> 58 misses in 70 trees) and are still faster or equal, since an update costs ~21 us instead of
~300 us. Against the 1.2 default before this change (master build): covtype-deep-fixed 1.019, higgs-deep-stoch 1.013,
NaN-Numerai 1.009, epsilon-sampled 1.004 (total 1.013); models identical. The epsilon-fixedpoint gap of the device
tree to the prefix flow (whose nine-miss policy runs the host loop there) is unchanged by these keys: 8.29 -> 8.42 ms
per tree on the master build, 8.30 -> 8.44 on this one (3 pairs), so its cause is not graph churn or the tree end.

After the root search, the existing device reset copies the initialized fixed root struct's output into tree
leaf 0 before the record stream can save it as the root internal value. Device selectors and apply kernels then
handle every level, including early exhaustion and the final depth. The final apply skips its child
histogram/search. One end-of-growth fence reads the journal
and split bookkeeping; the host then restores its tree mirrors without a host growth tail.
Root initialization/search, stump root-output recovery, host bookkeeping, final leaf-map/score updates and tree
transfer remain outside this interval. This key does not claim an entirely synchronization-free training call.

`device_level_graph:on` caches this complete sequence. For whole-row code-word constructs, cache identity uses
the resolved launch and row-grouping shape instead of preliminary per-partition maxima that are not kernel
arguments. True kernel arguments, codec, sampled metadata buffers, task layouts and index-buffer parity remain
keyed; other constructs retain the conservative maxima. The complete controller retains its bounded 256-entry
cache across layout misses, without the prefix's nine-miss disable policy. The ordinary prefix retains its
32-entry limit. Noncapturable layouts use direct device enqueues with the same single growth readback.
Diagnostics report completed levels/splits and cache
hits/misses on every tree. The default's end-to-end measurements above include this caching.

A level's fix/subtract and bit-change copy are launched for the level's worst case (one block row per pair of
2^level) because the graph fixes the grid. Rows past the device's live pairs exit at once, but on wide histograms
(epsilon: 128k-512k total bins) that is millions of blocks per level. Where that worst-case launch exceeds
`device_tree_live_grid` blocks per SM (default 32; 0 restores the worst-case launch), the complete controller runs
these kernels with a bounded grid whose rows stride over the live pairs, read on the device. The copy keeps the
per-pair bit-width gate. Every (pair, bin) element is computed as before. Measured on an RTX 5090 against master
`ee84ba28`, same plan, 6 alternating pairs of 1000 rounds, md5-identical models on every arm: epsilon-sampled
1.074, epsilon-fixedpoint 1.040, fraud-deep 1.016, covtype-deep 1.002, year 1.002 (12 pairs), higgs (1024 leaves /
depth 10) 1.000.

For the complete controller's slotted whole-row code-word construct, the physical worker grid is bounded by
the resolved resident block slots. Workers still cover every virtual block row; row grouping, shared-memory
flushes, occupancy selection and exact graph keys are unchanged. Other device-prefix and host constructs
retain their existing physical grids. This does not establish a performance gain on other configurations.
Device pair-joint kernels whose virtual map fits the physical grid process one virtual row per worker directly;
larger maps retain the claim loop. Both routes use the same per-row body and device geometry.
The complete controller runs each level's selector in its own kernel after the leaf-best sync; the ordinary
prefix retains its fused selector. Both call the same device selection routine before apply, without an
intermediate host readback. The extra launches and removed sync coordination are not timed in isolation; the
default's end-to-end measurements above include them.
With `final_readback_first`, mapped readback staging and asynchronous tree start enabled, the complete controller
can queue the final pooled slab and maximum exact-count prefix on the find stream before its growth fence.
Capacity is reserved before growth, and the existing tree-end copy consumes only the synchronized actual prefix.
Stumps recover the root and use the original copy path; leaf renewal, linear and distributed flows retain their
existing paths. This changes transfer placement, with no graph-key, growth, map or split-rule change. It is not
timed in isolation (the default's end-to-end measurements above include it). Separate
`device_tree_end_readback` diagnostics report readiness and consumption.

For plain, unweighted canonical L2 (`objective=regression`, `boosting=gbdt`), the complete controller can
omit the split-info transfer and host child-statistic/bit-width bookkeeping. It retains the full journal,
per-split tree-mirror replay, exact leaf count, final-depth dirty-slot accounting and the growth fence.
Bagging/GOSS, renewal, weights, constraints, linear/vector/distributed trees and debug consumers retain
the existing bookkeeping. GPU split-info production, final count/slab transfers, mapping and score updates
are unchanged. A separate `device_tree_host_cache` diagnostic reports the selected route and transfer size.
After an eligible positive tree, learner host count/start/gradient/hessian and discretizer child/node-bit
caches are stale and must not feed host growth or CPU renewal. Checked consumers enforce that contract.
The next `BeforeTrain` refreshes the sole active root (including its bit width); subsequent ordinary splits
write every newly active child's statistics before use. Root-sum deferral and stump recovery keep their
existing rules. Refit uses device partition/stat buffers. It is not timed in isolation (the default's end-to-end
measurements above include it).

The conservative whole L2 subset maps split children and terminal gaps at the static final depth.
When the host-cache exclusions hold, the root spans all rows, the map exists, pooled tree-end count staging
is ready, and `final_map_only` and `skip_empty_tail` are enabled, the final apply can omit output-index stores.
After the journal and exact counts validate positive completion at that depth, it owns the pending split/gap
counts, flat-block extent and creation-time gap-copy width. A later window consumer or refit materializes
the partition with that saved width before reading or replacing its windows. An explicit DL role-undo flag,
independent of gap width, lets an unbagged next root discard this receipt and restore the completed pointer
roles before its identity fill; materialization and assignment reset clear ownership without a second swap.
Journal/tree replay, count/slab staging, bookkeeping and fences are unchanged. Earlier exhaustion, stumps
and gate-off whole trees keep their existing partition and mapper routes.
Whole-only graph keys bind the resolved modes, map pointer, real row extent and saved gap-copy width;
ordinary prefix keys stay unchanged. The same apply/find stream clears exactly the real row-map bytes
immediately before the final scatter, in graph and plain enqueue. This documents the deferred route,
without an allocator change or speed claim. Separate `device_tree_final_all_map`,
`device_tree_final_all_map_branch` and `device_tree_final_map_only` diagnostics identify the route.

### Non-quantized trees on the complete device tree (FULL_DEVICE_PLAN P3)

Depth-limited `quant_mode=none` trees at any depth (`max_depth >= 1` with `2^max_depth <= num_leaves + 1`; single GPU,
scalar leaves, including categorical features, L1/path smoothing, and device per-node masks, not a forest slot) take
the complete device tree too, using global bitonic select past depth 12 and pair chunking under tight VRAM. Each level constructs the smaller children's
histograms over the device's block map (`DeviceLevelPairsKernel`: the dense formula's block rows of each live pair; a
fixed launch claims them), with the float-atomic kernels by default (since 1.2) or in 64-bit fixed point with
`nonquant_deterministic` (section 10v), converted in place, and runs the non-quantized fix / subtract and level find
over the level's live pairs. With the key these are the graph loop's kernels and sums, so the models are the graph
loop's: bit-identical, and run-to-run deterministic (#122). The root output is not seeded on the device for these trees:
like the one-sync flow, the first split records `internal_value[0] = 0`. The lattice's non-quantized cells and
`route/r04a-nq-l15` / `route/r04b-nq-onesync`, which ask for the key, pin the md5s; `dense/nonquant-atomic`
(`nonquant_deterministic:off`, the default plan's float atomics) stays nondeterministic and metric-only.

Budget-limited non-quantized shapes keep the selective one-sync flow (`nonquant_selective`), and `device_tree:off` (or
`device_levels:off`) restores the one-sync flow for every non-quantized tree (`graph_loop:off`'s flow). The levels of
these host flows construct in fixed point
too wherever the training's histograms are the fixed-point ones (`nonquant_deterministic`, or `nonquant_hist_cost`'s
choice): `nonquant_host_fixed` (default on). Before it they took the double-slot deterministic construct at every
level: one private global-memory histogram row of doubles per thread lane, merged after the level, which is
deterministic and slow whatever its scratch size (few lanes when the slab is small, memory-bound when it is large).
Both constructs are run-to-run deterministic, but they are not the same arithmetic (doubles summed in a fixed lane
order against scaled 64-bit integers), so a model can differ between them in its last bits: every pinned
non-quantized cell of the lattice keeps its md5 and the `dense/flip-nonquant_host_fixed-*` cells hold the key's off
arm to the same model, while the year-shaped regression below trains a different md5 with the same error (test RMSE
4.2871214 against 4.2871211 after 100 rounds). The key's off arm keeps the double-slot construct. A training whose
histograms are the float-atomic ones still takes the double-slot construct on these levels, and so does a compact-view
tree (per-tree feature sampling), which never took it.

Measured (RTX 5090, master `463b12a7`, `quant_mode=none`, 40 rounds, steady ms/round, `nonquant_host_fixed:off` -> on,
5 interleaved pairs, fresh process per arm; `deterministic=true` unless noted):

| shape | route | off -> on | ratio (pair range) | model |
|---|---|---|---|---|
| Higgs-shaped 6M x 28, 255 leaves / depth 10 | `nonquant_selective` | 112.4 -> 7.68 | 0.068 (0.067-0.068) | same md5 |
| same, default plan (`deterministic=false`, the cost rule's fixed point) | `nonquant_selective` | 116.3 -> 7.65 | 0.067 (0.060-0.068) | same md5 |
| same, 255 leaves / unbounded | `nonquant_selective` | 121.5 -> 8.86 | 0.073 (0.072-0.085) | same md5 |
| same, 1023 leaves / depth 10, `device_tree:off` | `plan_off` | 119.2 -> 7.99 | 0.067 (0.066-0.068) | same md5 |
| same, 1023 leaves / depth 10 (complete device tree, control) | device tree | 7.64 -> 7.59 | 0.988 (0.859-1.027) | same md5 |
| year-shaped 515K x 90, regression, 255 leaves / depth 10 | `nonquant_selective` | 38.2 -> 4.09 | 0.107 (0.107-0.108) | md5 differs |
| covtype 7-class, 63 leaves / unbounded | `nonquant_selective` | 36.6 -> 10.5 | 0.287 (0.285-0.290) | same md5 |
| Numerai v6 2M x 1017, `feature_fraction=0.2`, 255 leaves / depth 10 (compact view) | `nonquant_selective` | 11.6 -> 12.0 | 1.013 (0.910-1.353) | same md5 |

In the off arm `CUDAConstructHistogramDenseGMDeterministicBatchedKernel` is 95.5% of the GPU kernel time on the first
row (nsys, 30 rounds; 30 ms for the 6M-row root against 1.3 ms for the fixed-point kernel).

Measured (RTX 5090, strict A/B, 6 alternating pairs, 1000 rounds, master `4a5f88ef` (the graph loop) vs this change,
md5 equal in every arm): nonquantized-control (128 leaves / depth 7, regression) 0.995 -> 0.708 s, **1.406x**; fraud
deep with `quant_mode=none` (1024 / 10, binary) 1.350 -> 0.919 s, **1.470x**; higgs at 1023 / 10 with
`quant_mode=none` (bagged 0.8, 7 bins) 3.111 -> 1.686 s, **1.845x**. The graph loop spent its time in kernels the
device tree does not run: on higgs 1023 / 10 (nsys, 60 rounds) GPU kernel time drops from 152.6 to 100.3 ms; the
fixed-point construct from 57.7 to 27.6 ms (the graph's construct ran a pow2-frozen grid whose every block re-read the
level's leaf sizes; the device tree claims its block map's rows), the partition from the graph's unfused per-split
gen-bit / split-inner kernels (29.3 ms) to the fused row-batched apply (about 15 ms), and the device controller
(5.9 ms) is gone. Quantized controls unchanged: covtype deep 0.999x, epsilon fixedpoint 0.999x, walls overlapping
(a master-vs-master A/A of epsilon fixedpoint read 0.997x); GPU kernel time of epsilon fixedpoint over 200 rounds
1747.4 ms (master) vs 1745.3 ms.

### Categorical device trees

Since 1.2 (FULL_DEVICE_PLAN P5) quantized trees with categorical features take the complete device tree wherever its
depth bound holds; before, any categorical feature sent them to the host two-sync level loop (two readbacks per level),
which #174 had already reduced to one categorical record launch per level. On the device each level runs what the host
loop's `ApplyLevelBatched` did for its categorical splits:

- the select lists the level's categorical splits in apply order and writes the tree record's descriptors in
  `CUDATree::SplitLevel`'s launch order (numerical splits first, then categorical);
- one bitset kernel (the host loop's `BatchConstructCatBitsetsKernel` body, at the level's worst-case grid) builds
  every listed split's real-value and inner-bin bitsets into a per-level slab and sets the apply descriptor's default
  directions from the inner bitset (`HybridBuildCatBitsetArenaKernel`'s test); the apply reads the inner bitset there;
- the tree record appends both bitsets of every categorical split with `SplitCategoricalLevelKernel` at offsets
  summed on the device, reading its counts (numerical splits, earlier categorical splits, the level's) from the
  device state, inside the tree's captured graph.

The record buffers are presized before the tree for its worst case (every split categorical, at the bitset strides)
and never grow inside it; with the slab they count as fixed scratch in the device tree's memory plan (pair chunks), so
a record too large to leave room for one pair's search keeps the host level loop (`scratch_too_large`). The host
replays the record's bookkeeping after the growth readback and reads it back at the tree end as before (one copy; four
past 64Ki words). Categorical trees also take the lean tree end and its inline final-level leaf map: without it every
tree ended with a full leaf-map pass (16 ms per tree on airline at 92M rows). Models are unchanged: the same
records in the same order (lattice and route goldens; the categorical record tests compare every shape with
`device_tree:off`, the host level loop). `quant_mode=none` with categorical features keeps the one-sync host flow
(reason `categorical`).

Master (7882e953) vs this change, default plan, RTX 5090, 6 interleaved pairs of 1000 rounds each, model md5 equal per
arm:

| cell | master ms/tree | device tree ms/tree | ratio |
|---|---|---|---|
| categorical-control (3 classes, 32 leaves / depth 5) | 0.607 | 0.533 | 1.138x |
| same at 255 leaves / depth 8 | 1.066 | 0.926 | 1.152x |
| airline-cat deep (92M rows, 3 categorical columns, 1023 / 10; 88% kernel-bound) | 41.95 | 42.06 | 0.998x |
| categorical unbounded (63 leaves, `max_depth=-1`: selective, host loop in both arms) | 1.534 | 1.534 | 1.000x |
| covtype deep (no categorical features, control) | 0.559 | 0.559 | 0.999x |
| epsilon fixedpoint (no categorical features, control) | 8.532 | 8.539 | 0.999x |

### Why a tree is not a complete device tree: the reason line

Under `FALCATA_DEBUG=diag` every CUDA tree the complete device tree did not grow is reported as

    [hybrid-diag] device_tree: fallback (<reason>) route=<route>[ prefix=<reason>]

once for the learner's first such tree and again whenever the line changes (a route change: a prefix that turns
its graphs off, a forest group switching mode), not once per tree; trees the device tree grew keep
their `device_tree: complete ...` line, and a selective tree the device levels grew up to its first binding level
reports `device_tree: selective hand-off at level <k> (binding|complete) ...` instead, once per tree (section 10w,
"Selective growth on the device levels"). `<reason>` is the first refusal that holds in a fixed order, `<route>` the
controller that grew the tree, and `prefix=` (on the `host_two_sync` and `selective_two_sync` routes) why a
`device_levels` prefix did not run where that flow would take one. Each token belongs to one row of the refusal
inventory of the full device controller program; the vocabulary is `FALCATA_DEVICE_TREE_REASONS` and
`FALCATA_GROWTH_ROUTES` in `include/Falcata/cuda/cuda_device_tree_reason.hpp`, the one list
`tests/python_package_test/test_cuda_route_pins.py` reads. That test pins the reason and route of 34 configurations
(the program's golden route cells), so a later change that moves a configuration to another controller changes one
row of its table.

Reasons, in their order (several can hold; the first is reported):

| token | refusal | route today |
|---|---|---|
| `debug_hook` | `FALCATA_DEBUG=debug`, `dump`, or `bynode` with per-node masks | host flows |
| `plan_off` | a `cuda_plan` key turned a device flow off (`device_tree`, `device_levels`, `hybrid`, `level_bynode_masks`, `device_bynode_masks`) | prefix / host |
| `multi_gpu` | `num_gpu > 1` (data-parallel) | host two-sync (NCCL level reduce) or classic |
| `feature_parallel` | `tree_learner=feature` | host two-sync |
| `vector_leaves` | `tree_mode=vector_leaf` | host two-sync / selective |
| `forest_slots` | a forest group of two or more trees (slot threads) | forest_slots |
| `no_shared_memory` | non-quantized fixed-point table larger than the device's shared memory | classic |
| `nonquant_gt_256_bins` | quantized and non-quantized training alike: a categorical feature with more than 256 stored histogram bins (global-memory finder), or a column too wide for a shared-memory histogram partition | classic |
| `sparse_layout` | sparse row data | host two-sync, per-pair kernels |
| `cat_random_search` | the level finder has no batched variant (`extra_trees` uses stateless Philox level finders since #834) | host two-sync, per-pair search |
| `interaction_constraints` | interaction constraints (shared-stream per-node draws) | classic |
| `monotone`, `cegb`, `forced_splits` | per-split constraints (monotone constraints need `quant_mode=none` on CUDA) | classic |
| `linear_budget` | linear trees with a binding budget | classic |
| `num_leaves_le_2` | non-quantized stumps (the level flows' fixed-point histograms would change their models) | classic |
| `nonquant_selective` | `quant_mode=none`: budget-limited (depth-limited shapes at any depth take the complete device tree) | selective one-sync |
| `lambda_l1`, `path_smooth` | non-quantized (fixed-point level histograms), or with per-node feature sampling (the per-split loop's leaf numbering) | host two-sync, per-pair search / classic |
| `categorical` | a categorical feature with `quant_mode=none` (quantized categorical trees take the device tree, their presized record counting as fixed scratch; a record past the memory budget or int word offsets is `scratch_too_large`); quantized, a categorical feature whose bin-range cap passes the inner bitset stride (a feature sharing a column, `num_bin` a multiple of 32, most frequent bin 0); as `prefix=`, the `device_levels` and selective prefixes, which take no categorical feature | one-sync / host two-sync |
| `bynode_outside_bound`, `bynode_host_masks` | per-node masks outside the depth bound; inside it with device masks unusable | host two-sync / selective |
| `selective_unbounded`, `selective_budget` | `max_depth <= 0`; `2^max_depth > num_leaves + 1` | selective two-sync (only where the selective device levels did not run, e.g. `prefix=prefix_graph_churn`; where they ran, the tree reports its hand-off line instead) |
| `scratch_too_large` | the complete tree's scratch at one searched pair per chunk exceeds half of the free memory, or the per-node task offsets overflow at one pair | host two-sync / one-sync |
| `setup_failed` | the device levels could not be set up | host two-sync |
| `prefix_graph_churn` | (as `prefix=` only) sampled layouts kept missing the graph cache: the prefix turned itself off | host two-sync / selective two-sync |
| `empty_task_list` | no searchable feature in a tree the device tree does not take for another reason | host two-sync |
| `unclassified` | none of the above (a bug; the route pins fail on it) | |

Routes: `device_tree`, `prefix` (device_levels prefix, then the host two-sync loop), `host_two_sync`,
`selective_device` (never printed: those trees report their hand-off line), `selective_two_sync`,
`selective_one_sync`, `one_sync`, `classic` (the per-split loop),
`forest_slots` (`l15_graph`, the non-quantized graph loop, went in P3: its shapes report `device_tree: complete`).

`device_levels: host fallback (<reason>)` keeps reporting, once per learner, why the prefix itself declined in flows
outside the complete device tree (with the same tokens).

Since P6 the complete device tree also grows quantized trees with `lambda_l1` and `path_smooth` (the level finder's
L1 / smoothing instantiations, the per-pair search's inner search) and quantized two-leaf trees (`num_leaves` 2: the
device tree at depth 1 whatever `max_depth` says); its root tail, a classic root search after a split-less level
root, is gone. Non-quantized L1 / smoothing trees and stumps, and L1 / smoothing with per-node feature sampling, keep
their routes: the level flows would change their models (64-bit fixed-point histograms where the per-pair construct
sums in double; level-order leaf numbers where the per-split loop numbers leaves as it splits). The 16-bit compact
view and large-bin partitions needed no port: the compact view exists for 8-bit rows only, and a large-bin column is a
feature of more than 256 bins, which the global-memory finder (non-quantized) or the quantized Init refusal serves
first. A tree without a searchable feature never reaches the learner: the booster grows the one-leaf tree of a
Dataset without features itself, and every tree's feature sample keeps a feature with a split task.

**Removed in 1.2** (opt-in or off values only; old plan strings naming these keys are accepted with a warning and now
train the default model):

- `cuda_plan` keys `batch_kernels`, `batch_apply`, `selective`, `batch_wide`, `cat_hybrid`, `apply_struct_fused`,
  `gap_copy_fused`, `graph_quant` and `cat_level_record`, with the flows only their non-default value reached: the per-split apply
  inside the level loop (`batch_apply:off`), the quantized captured graph prefix (`graph_quant:on`, which still ran
  where the device tree was refused, e.g. with `device_tree:off`; the same plan now takes the `device_levels`
  prefix), the
  classic-loop fence for categorical data (`cat_hybrid:off`), the unfused level apply kernels (kept only for the
  map-only final level), the per-split categorical record of the host level loop (`cat_level_record:off`: a length
  readback per level, then a launch and two blocking copies per categorical split; bit-identical to the level record
  #174 made the default, FULL_DEVICE_PLAN P5);
- the `FALCATA_DEBUG` tokens `syncpairs`, `maxsplits=N` and `aggressive` (the approximate breadth-biased level
  batching of budget-limited trees) and the `FALCATA_SINGLE_STREAM` switch (the tokens now warn as unknown; the
  environment variable is silently ignored);
- `cuda_plan` keys `graph_loop` and `graph_det` (FULL_DEVICE_PLAN P3), with the non-quantized graph loop (L1.5) and its
  device controller: its shapes take the complete device tree, which trains `graph_loop:on`'s models. `graph_loop:off`
  selected the one-sync host flow with the double-slot deterministic construct, now `device_tree:off`; `graph_det:on`
  captured that construct inside the graph. Both models equal the default only empirically (on every lattice and
  article shape measured), so an old string naming either key may train a slightly different model;
- `cuda_plan` key `selective_device_prefix` (FULL_DEVICE_PLAN P7): selective trees run on the device levels up to
  their first binding level whenever `device_tree` and `device_levels` are on (the same model); `device_tree:off` is
  their host reference (the host's selective loop for every level), `selective_device_prefix:off`'s flow.

Kept, because each still selects a live behaviour: `hybrid` (`hybrid:off`, the classic per-split loop everywhere: the
gates' reference arm), `level_bynode_masks` (`:off` restores the 1.0 per-node samples and models), `device_tree`,
`device_levels`, `device_bynode_masks` (their off values select the prefix and host flows that still serve every
fallback above; the tests' reference arms) and `one_sync`.

## 10w. A bounded device-driven quantized prefix (`device_levels`, `device_level_graph`)

Eligible quantized, numerical, scalar, single-GPU two-sync depth-limited trees enqueue
`K = min(floor(log2(num_leaves)), max_depth - 1, 10)` levels without a host readback between those levels
(`K < 2` keeps the host path). A device selector reproduces the host's ascending-leaf split order and strict
smaller-child rule; worst-case launches guard on device counts. One prefix-boundary readback replays the journal
and resumes host growth. Root work, the remaining host levels/tail, score updates, metrics and final tree transfer
remain. This is a prefix optimization; it does not build an arbitrary whole tree without host synchronization.
Where the complete device tree's depth bound holds (positive `max_depth`, `2^max_depth <= num_leaves + 1`),
the default runs `device_tree` instead of this prefix; the prefix is the default flow for the other eligible shapes,
and `device_tree:off` makes it the flow for all of them.

`device_level_graph` caches the prefix launches. Cache identity includes resizable buffers, task/layout values,
packing codec and GOSS's changing ridge. Repeated cache misses switch subsequent trees to the host path. Both
modes exclude forest slots (except a forest group's only tree, `forest_single_job_device`, section 10r) and
legacy single-stream diagnostics. Unsupported kernels, nonquantized training,
node masks, categorical/vector leaves, constraints and forced splits keep their host flows; selective growth runs
on the device levels up to its first binding level (below).
Configuration/data resets invalidate captures and static tables; quantizer row and leaf-budget storage is also
refreshed, retaining its stochastic tree counter. Empty histogram work returns before claiming rows, and stopped
levels initialize their claim counters.

Implementation `d3f6812b5c35ddd195c53d6d652774ad02dc7f9f`, CUDA library SHA256
`afed591fbb25ddf96fb7f28ae37a29ede76e6ac06cb27066c850cec0a0573953`. Two interleaved **relaxed** pairs on
RTX 5090; these ratios include the first training call in the 30,000-round estimate and compare the same library
with the prefix disabled versus enabled with graph caching. The pair range is descriptive, not a confidence interval.

| GBDT cell | Prefix off/on | Graph plain/cached | Current master/on | Key pair range | 30k s, training diagnostic |
|---|---:|---:|---:|---:|---:|
| numerai53bench-deep-stoch | 0.9957x | 1.0498x | 0.9970x | 0.9900–1.0014x | 99.75 |
| numerai53bench-nan-deep-stoch | 1.0023x | 1.0197x | 1.0016x | 0.9946–1.0101x | 106.03 |
| covtype-deep-fixed | 1.0476x | 1.0562x | 1.0447x | 1.0466–1.0487x | 104.01 |
| higgs-deep-stoch | 1.0210x | 1.0224x | 1.0194x | 1.0206–1.0214x | 50.22 |
| hidden1 | 1.0445x | 1.0143x | 1.0436x | 1.0437–1.0454x | 42.35 |
| hidden2 | 0.9863x | 1.0128x | 0.9861x | 0.9858–0.9869x | 89.17 |
| hidden3 | 1.0029x | 1.0058x | 1.0029x | 1.0027–1.0031x | 148.11 |
| hidden4 | 0.9836x | 1.0134x | 0.9845x | 0.9818–0.9854x | 59.30 |

| Forest cell (100-round estimate) | Prefix off/on | Current master/on | Key pair range |
|---|---:|---:|---:|
| covtype-rf-deep | 1.0004x | 0.9940x | 0.9897–1.0112x |
| higgs-rf-deep | 1.0168x | 0.9930x | 1.0142–1.0194x |
| numerai-rf-deep | 0.9966x | 0.9962x | 0.9895–1.0038x |
| covtype-rf-std | 1.0048x | 0.9822x | 1.0012–1.0085x |


Ratios above use the first training call plus scaled steady training. The 30k-second diagnostic column uses the
whole measured training call plus extrapolated remaining rounds. Both exclude data loading, Dataset construction,
Python import and model serialization. These are extrapolations
from the measured 500-round cells (1,000 for covtype), not 30,000-round runs. The 100-round forest estimates use
steady means because slot-group callbacks bunch up. All 128 measured runs have matching models across comparisons
and the expected full tree counts. "Current master" in these tables was clean `bdb7297d` (16 October 2026), frozen library SHA256
`9cc43aecd7be8861b0fbf3c85eb0bdbfbe1be03fcd98e74eae6a7829c61d5f2b`.

GBDT geometric means are 1.0102x versus key off, 1.0242x versus plain enqueue, and 1.0097x versus then-current master.
The 30k-second column is an extrapolation of that build; the measured 1.1 Numerai deep time is 105.8 s
([benchmarks](blog/falcata-1.1/benchmarks.md)).
Covtype, higgs and hidden #1 improve; hidden #2 and #4 regress by about 1–2%. The Numerai pair ranges straddle
parity. Forest geometric means are 1.0046x versus key off and 0.9913x versus master. Those unsupported-flow
controls establish no forest benefit; the small stock regression remains reported. This feature is not a uniform
speedup, and every result here is relaxed.

A current-source covtype trace (40 multiclass rounds) selects the same middle tree window in both arms. It has
21 synchronization calls with the key off (12 device, 9 event) and 3 with it on (2 device, 1 stream), plus one
prefix graph launch. Across the middle half of tree windows, median time with no recorded GPU kernel/copy/memset
activity falls from 35.80% to 17.09%. This is a traced GPU-activity gap, not a pure host-idle measurement or the
paired speed ratio; profiling changes overhead. The prefix has 83 graph kernels in the selected on window, with
root/tail work still outside it. A freshly compiled empty-loop probe at K=10,L=1 measures 10.96 us/tree for an
unrolled graph and 38.16 us/tree for WHILE (3.816 us/iteration, including reset/launch/body). This toy does not
measure the training loop.

Correctness at this implementation: 60 prefix tests plus 275 other CUDA tests, 141 basic and 181 engine tests
(the six example-file cases were rerun after restoring snapshot fixtures), 327 CPU Python tests, 54 C++ tests,
two 440-cell lattice checks and three current-master guards. Both lattice comparisons have 437/440 raw MD5
matches; only `dense/nonquant`, `dense/fp32` and `graph/nonquant` differ, and their metric gates pass. No fingerprints
were updated. Regression probes distinguish the old zero-pair counters, GOSS warmup capture and sampled-codec
capture defects; full-source hidden-shape repetitions retain matching models and tree counts.

The poisoned reset/pairs probe passes initcheck with zero errors. Full-application stump initcheck is not clean:
unused bulk tree/readback bytes are reported, and an instrumented graph run did not finish within its timeout.
Historical unknown-source model mismatches and illegal accesses are not proven to have the same cause or to be
resolved by these fixes. The current results apply to the exact source/library above.

### Selective growth on the device levels up to the first binding level

A binding leaf budget (`2^max_depth > num_leaves + 1`) or unlimited depth trains with selective grow-then-prune
growth: per level the host reads every leaf's best split back, runs a greedy leaf-wise simulation over the applied
splits and the new candidates, collapses displaced subtrees, applies the selected candidates and reads the split
counts back, two blocking readbacks per level. With `device_tree` and `device_levels` on (the default), the device
levels grow the tree instead while the simulation could only select everything: on a level with A applied splits and
S valid leaves (the frontier: every leaf an earlier level did not split has no valid split), the simulation holds the
A applied records and the S candidates, all reachable from the root, and pops while fewer than `num_leaves - 1` are
selected, so if `A + S <= num_leaves - 1` it selects all of them and collapses nothing, which is the device level's
"split every valid leaf" (the same `is_valid` set; gain, data and hessian gates act only through it). The select tests
this inequality on every level (dynamic R1, FULL_DEVICE_PLAN P7); the first level where it fails, the first binding
level, and everything after stay with the host's selective loop, which continues from the levels' journal: each
applied split's best-split record (the gain in double, the child sums and outputs) rebuilds the host's selective
records (parents, windows, depths, gains), with the last level's search already read back. The device numbers a
level's right children leaf-ascending where the host numbers them in greedy order; the simulation, its tie-break and
the final renumbering read gains and classic leaf indices only, so the models are bit-identical.

- The levels below `floor(log2(num_leaves))`, on which the inequality cannot fail (`leaves + S <= 2^(k+1) <=
  num_leaves`), are the former static prefix (the first version, #172, stopped there:
  `K = min(floor(log2(num_leaves)), max_depth - 1, 10)`): captured unrolled at their own worst case, read back once.
  The host tests the next level on that readback (the same test on the same leaf entries), so a tree that binds there
  costs nothing beyond the former prefix; after a tree that went further, the device selects that level instead.
- Every later level holds at most `num_leaves / 2` splits and `num_leaves` leaves. Those levels run as a two-level body
  (two index-buffer swaps: the parity is fixed) captured once and relaunched while a flag in mapped host memory says
  the next level's select applied splits; the levels come from the device state, and a level wider than the
  register-batched select (1024 leaves) selects in the shared-memory (4096) or global-scratch block. Pair chunking and
  the live-pair fix/subtract launches serve them as they serve the complete tree. Once a select stopped, the host
  reads the growth back at its exact size.
- Same eligibility as the prefix (quantized, numerical, scalar, single GPU, no per-node masks drawn on the host);
  forced splits never reach selective growth. `FALCATA_DEBUG=diag` prints one line per tree,
  `device_tree: selective hand-off at level k (binding|complete) splits=... leaves=... frontier=... unrolled=U
  bodies=B ...` (complete: no leaf had a valid split, the host loop only finalizes), and once per learner the plan
  (`U unrolled, then a two-level body of P pairs relaunched; C pair chunks`). `device_tree:off` runs the host's
  selective loop on every level (the removed key `selective_device_prefix:off`'s flow).

The first version (#172, the static prefix), measured (RTX 5090, strict exclusive runs, 6 alternating pairs of fresh
processes, 1000 rounds, train wall clock; master `fe163428` vs that change with the default plan, and the same binary
with the prefix off; every run of every arm md5-identical):

| cell | prefix levels | master s | default s | prefix off s | master/default | master/prefix off |
|---|---:|---:|---:|---:|---:|---:|
| binding-budget (151 leaves, depth 10, binary) | 7 | 0.8257 | 0.7586 | 0.8217 | 1.089x | 1.005x |
| unbounded-fewbin (1024 leaves, unlimited, regression) | 10 | 2.2588 | 2.1231 | 2.2595 | 1.064x | 1.000x |
| higgs (255 leaves, depth 10, binary) | 7 | 1.0044 | 0.9636 | 1.0062 | 1.042x | 0.998x |
| fraud (255 leaves, unlimited, binary) | 7 | 0.9559 | 0.9113 | 0.9558 | 1.049x | 1.000x |
| covtype-deep (1024 leaves, depth 10: complete device tree, not selective) | - | 3.9687 | 3.9820 | | 0.997x | |
| epsilon-fixedpoint (512 leaves, depth 9: complete device tree) | - | 8.4983 | 8.5079 | | 0.999x | |

Both bagged cells (binding-budget 0.65, unbounded-fewbin 0.75) keep the prefix on every tree: against master
`c3c59d2d` with a 1000-round diagnostic run, 1000 of 1000 trees took it, with 994 and 999 graph hits (the first trees
capture a few keys), at 1.073x and 1.064x. The gain is below the idle share the prefix levels held (the prefix's launches are sized for each level's worst
case, as in section 10w); the deep levels after the prefix keep their two readbacks per level.

#### Prefix trim

A per-level nsys profile of the selective prefix showed that it added 8-10 µs of GPU time per level against the host
levels it replaced. Most of that came from two parts: the select that runs in the last block of each level's
best-split sync kernel (a serial tail after every pair block; 14-17 µs per sync kernel instead of 7, 43 µs at 512
splits) and a device tree record that selective growth never reads. The selective prefix is now trimmed in four ways
(no keys). The faster select also serves the plain `device_levels` prefix; the complete device tree keeps every
launch and its own select:

- **No device tree record.** Selective growth rebuilds its tree on the host from its own records
  (`RebuildFromHostSplits` uploads every leaf value), so it never reads the device tree record:
  - no `SplitBatchKernel` per level, no select / record events, and the tree stream stays out of the captured graph;
  - no host mirror replay that the hand-off would undo.
- **A faster fused select:**
  - it stages the config in shared memory (it was read through a global pointer and reloaded after every store);
  - each thread loads its leaves and splits into registers before any store;
  - the slot offsets come from the flat scan (one block scan fewer per select);
  - the journaled split records are copied by the whole block, eight independent word loads per thread.

  It makes the same leaf-ascending valid scan and writes the same descriptors and bytes; the per-leaf winner is decided
  by the unchanged sync body.
- **A lean hand-off:** the host's selective records are built in place, one copy of each journaled record instead of
  three, and the level bookkeeping runs on the split-batch readback without per-level slices.
- **A joint partition bound:** each prefix level's fused partition launch takes the complete device tree's worker
  bound, `ceil(rows / 1024) + 2 * 2^level - 1` (plus the descriptor block), instead of three worst-case extents. The
  kernel's grid-stride loop visits every chunk at any grid.

Per prefix level (nsys, unbounded 1024 leaves): the sync kernel takes 10-11 µs instead of 14-17 µs (L9: 32 instead
of 43 µs), and the 3 µs `SplitBatchKernel` is gone. Strict A/B against master `5bec2574`: exclusive runs, 6
alternating pairs of fresh processes, 1000 rounds. During development each part had a temporary switch, so each part
was measured alone. That measurement predates the plain prefix and the standalone prefix select taking the fast body.
Every run of every arm was md5-identical.

| cell | record | select | hand-off | grid | all four |
|---|---:|---:|---:|---:|---:|
| binding-budget (151 leaves, depth 10, binary) | 1.009x | 1.020x | 0.997x | 0.999x | 1.034x |
| unbounded-fewbin (1024 leaves, unlimited, regression) | 1.010x | 1.027x | 1.010x | 1.007x | 1.035x |
| higgs (255 leaves, depth 10, binary) | 1.003x | 1.013x | 1.000x | 1.002x | 1.027x |
| fraud (255 leaves, unlimited, binary) | 1.005x | 1.024x | 1.004x | 1.005x | 1.025x |
| covtype-deep (complete device tree) | | | | | 1.002x |
| epsilon-fixedpoint (complete device tree) | | | | | 1.001x |

The fused select still costs about 3.5 µs per level on small levels and about 18 µs at 512 splits. What remains
there is the last block's fence, count and scans, and the copy of every split's record.

#### To the first binding level (dynamic R1)

The static prefix above stopped at `K` levels; the device levels now continue while the inequality holds (see the
start of this section). Strict A/B against master `f40a1690` (before #182) (exclusive runs, 6 alternating pairs of fresh
processes, 1000 rounds, train wall clock; every run of both arms md5-identical). Hand-off levels from a 70-round
`FALCATA_DEBUG=diag` run of each arm: master's static prefix levels, and the level each tree handed over at.

| cell | master s | P7 s | master/P7 | master's static levels | P7 hand-off level (trees of 70) |
|---|---:|---:|---:|---|---|
| binding budget (151 leaves, depth 10, binary, bagging 0.65) | 0.7347 | 0.7325 | 1.003x | 7 | 7 binding (70) |
| unbounded-fewbin (1024 leaves, unlimited, regression, bagging 0.75) | 2.0590 | 2.0656 | 0.997x | 10 | 10 binding (70) |
| fraud (255 leaves, unlimited, binary) | 0.8828 | 0.8342 | 1.058x | 7 | 12-36 (50 binding, 20 complete; 466 bodies) |
| higgs (4095 leaves, unlimited, binary, bagging 0.8) | 7.7200 | 7.3477 | 1.051x | 10 | 13 (69), 14 (1) |
| covtype small, `feature_fraction_bynode` 0.5, unlimited (host masks: unchanged route) | 8.8229 | 8.8141 | 1.001x | - | - |
| covtype deep (complete device tree) | 3.8621 | 3.8583 | 1.001x | - | - |
| epsilon fixedpoint (complete device tree) | 8.4882 | 8.5063 | 0.998x | - | - |

Trees that hand over at the old `K` (binding budget, unbounded 1024 leaves: `K` is already the first binding level
there) run the former prefix's launches and readback unchanged, plus a host count of the valid leaf entries; the gain
is on shapes whose early levels leave leaves without a valid split (fraud: chain-like trees) and on budgets above
1024 leaves (higgs 4095: the old 10-level cap).

#### The device greedy selection in shadow mode (`FALCATA_DEBUG=r3shadow`)

From the first binding level on, the host's selective loop decides which candidates a level splits by simulating the
greedy leaf-wise order (`RunSelectiveLevel`). Its device port, R3 (`cuda_selective_r3`), runs only as a shadow so far.
It does not route or change any model. Under `FALCATA_DEBUG=r3shadow`, every level of the host loop also runs R3 on a
side stream, from the same state and the device's own best-split cache, and compares the result field by field: the
frontier (leaves, gains), the pop order and classic leaf numbers, the collapsed splits, the freed leaves and the free
list, the created records, every record's links, dead flag and gain (bit for bit), and every leaf's parent record. It
does not compare the collapse windows' row ranges, leaf depths, live flags or the created records' split payloads,
which the host keeps. Lines (stderr, `[hybrid-diag]` prefix):

- `r3_shadow: tree=T level=k handoff=0|1 binding=0|1 applied=A frontier=S pops=P reuse=R collapsed=C created=N
  r3_us= sim_us= ties= gap_readback_us= gap_apply_us= shadow_host_us=`: one per level, printed at the tree end.
  - `reuse` is the number of leading pops equal to the previous level's.
  - `r3_us` is the kernel time from cudaEvents.
  - `sim_us` is the host simulation time, and `ties` counts its equal-gain resolutions.
  - The two gaps are the device idle time the host loop spends between the level's search and its apply (the shadow's
    host time taken out) and between the apply and the children's search; -1 where the level has no such span.
- `r3_shadow: tree=T levels=L mismatches=M cumulative levels= mismatches=`: once per tree. The learner's destructor
  prints `r3_shadow: end of training levels= mismatches=`.
- `r3_shadow: MISMATCH tree= level= field= pos= host= device=`: the first difference of a level.

The test hook `r3fault` corrupts the device result's first pop, so every level must report a mismatch.

Measured with the shadow on (RTX 5090, 200 rounds; medians over the host loop's binding levels):

| cell | pops | R3 kernel | host simulation | host device-idle time | R3 / idle |
|---|---:|---:|---:|---:|---:|
| binding budget 151/10 | 150 | 159 µs | 11.9 µs | 25.1 µs | 6.3x |
| unbounded-fewbin 1024/-1 | 1023 | 1340 µs | 55.0 µs | 75.3 µs | 17.8x |
| fraud 255/-1 | 254 | 204 µs | 11.8 µs | 25.8 µs | 7.9x |
| higgs 4095/-1 | 4094 | 5133 µs | 234 µs | 287 µs | 17.9x |

There were no mismatches on 5,552 levels. The kernel's one-thread heap costs about 1.1 µs per pop, against about
55 ns on the host. A device route through it would be slower on every cell, so the route waits for a parallel
selection.

**The parallel selection (`FALCATA_DEBUG=r3shadow=par`, or `r3shadow=both` for both kernels).** A second kernel produces
the same results without simulating. It keeps the last level's pop order on the device and inserts the level's
frontier into it: a candidate pops just before the first entry after its parent with a lower gain. It finds that
entry with a segment tree, ranks the candidates in each slot and truncates the order at the budget. The classic leaf
numbers, the collapse order and the free list follow in closed form. Equal gains are first merged in a fixed order.
The kernel then finds, in parallel, the first pop where an equal-gain entry with a smaller tie key was waiting, and
from that pop on it runs the greedy selection exactly. The order is rebuilt from the records on a tree's first shadowed
level. The per-level line adds `par_us= par_resumes= par_resume_at= par_rounds= eqgain= tie_at=`:
- `par_us` is the parallel kernel's time (`r3_us` and `par_us` are -1 for a kernel that did not run).
- `par_resumes` and `par_resume_at` give the exact restarts from a tie and the level's restart pop.
- `par_rounds` counts the rebuild merges.
- `eqgain` counts equal gains among the live candidates.
- `tie_at` is the host's first tie-break pop.

Mismatch lines end with `path=seq|par`. The test hook `r3rebuild` rebuilds the order on every level.

| cell | binding levels with host ties | parallel kernel, median (p90) | host device-idle time, median | median / idle |
|---|---:|---:|---:|---:|
| binding budget 151/10 | 0% | 17.5 µs (19.6) | 25.5 µs | 0.69x |
| unbounded-fewbin 1024/-1 | 0% | 27.7 µs (88.0) | 78.5 µs | 0.35x |
| fraud 255/-1 | 68% (382 of 562) | 15.6 µs (18.1) | 27.5 µs | 0.57x |
| higgs 4095/-1 | 0% | 66.6 µs (156.5) | 294 µs | 0.23x |

The kernel times are median kernel times per binding level from cudaEvents around the launch. They do not include
the launch latency or the device-side apply work (collapse windows, slot zeroing, record payloads) that a device route
must add. The margins are thin where the round trip is short. Budget's p90 is 19.6 µs against 25.5 µs, and fewbin's p90
(88 µs, levels with large frontiers) is above its 78.5 µs. A strict A/B of the device route on budget and fewbin is
therefore the deciding test, not these medians.

There were no mismatches on 5,552 levels, including fraud's 549 levels with host tie-breaks. Only 42 of those levels
needed an exact restart (median 38 pops); the fixed merge order already broke the other ties the host's way. The rebuild
on a tree's first shadowed level (the hand-off from the device levels) costs 57, 215, 137 and 614 µs on these cells.
That is one merge per depth level of the prefix, more than the round trip it would replace there.



Whole-tree fused apply bounds only its physical workers by the joint split/gap row extent:
`min(8192, max(1, ceil(N / 1024) + 2 * max_splits - 1))`, plus the controller CTA.
This uses the existing equal 1024-row split/gap units; unmatched units keep the original grid.
All actual descriptor counts, flat IDs, leaf IDs, storage strides, row kernels and grid-stride loops remain unchanged.
Prefix and host calls keep the original geometry. Existing whole graph keys bind N and level count;
the new policy is derived only from those fields and whole mode. No key is removed or public tuning key added.
This is a launch-sizing experiment, without a performance claim.
