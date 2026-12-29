# CUDA Execution Plan & Environment Variables

Falcata exposes two expert-level control surfaces for benchmarking, debugging, and fine-tuning CUDA execution:

1. The **`cuda_plan`** configuration parameter (controls shape-conditional GPU kernel/pipeline choices)
2. **Environment variables** (`FALCATA_DEBUG`, `FALCATA_VERIFY`, `FALCATA_PICKLE_FORMAT`, `FALCATA_LINEAR_GRAM_OZAKI2`, etc.)

---

## 1. The `cuda_plan` Parameter

### Grammar

```text
cuda_plan="auto"                                     # default: built-in static planner
cuda_plan="auto,device_tree:off,row_batch:off"       # override individual keys
```

- Start with `auto`, followed by comma-separated `key:value` overrides.
- The separator is **`:`** (not `=`) so it does not collide with `key=value` parameter strings.
- Boolean values accept `on`/`off`, `1`/`0`, or `true`/`false`.
- Unknown keys or malformed values fail fast with a fatal error.
- **Process-global**: `cuda_plan` is resolved once at `DatasetLoader` construction and `CUDASingleGPUTreeLearner::Init`. Concurrent in-process boosters with different plans are unsupported.

### Bit-Identity Contract

Almost every `cuda_plan` key is **performance-only and bit-identical by contract** — toggling it changes kernel speed or VRAM layout, never the trained model.

The **only** keys that can change the trained model are explicitly marked below:

| Model-Affecting Key | Default | Effect When Toggled |
| --- | --- | --- |
| `robust_scale` | `on` *(auto `off` on rare binary)* | Gap-gated outlier-robust gradient scale for `quant_mode=fixedpoint`. Automatically turned off on `objective=binary` when the rarer class has at most 10% of training rows with weight > 0 unless set explicitly (`robust_scale:on` or `robust_scale:off`). Changes the model when outlier clipping triggers. |
| `quant_ef` | `on` | Deterministic error-feedback residual carry for `quant_mode=fixedpoint`. Disabling removes residual telescoping. |
| `nonquant_deterministic` | `off` (set `on` by `deterministic=True`) | Accumulates non-quantized histograms in 64-bit fixed point (run-to-run identical) instead of float atomics. |
| `nonquant_hist_cost` | `on` | When `nonquant_deterministic=off`, lets the planner choose between fixed-point and float-atomic histograms for speed; the two constructs can differ in last bits. |
| `nonquant_host_fixed` | `on` | Uses fixed-point histograms for host-launched non-quantized levels instead of the slow double-slot construct (can differ in last bits). |
| `warp_find_fp32` | `on` | Routes `cuda_precision=fp32` quantized split finding to the all-FP32 warp kernel instead of the block FP32 kernel (can differ in last bits under `fp32` only). |
| `level_bynode_masks` | `on` | Uses keyed per-node RNG for `feature_fraction_bynode < 1.0` so level-batched flows apply; `off` restores the legacy shared-stream per-split loop. |
| `dense_rowdata` | `on` | Bit-identical for quantized training; for non-quantized training (`quant_mode=none`) below `0.65` average `sparse_rate`, switches from sparse CSR to dense row-wise histograms (which can differ in last float bits). |

---

### Non-Boolean `cuda_plan` Keys

| Key | Default | Allowed Values | Purpose |
| --- | --- | --- | --- |
| `view_mode` | `auto` | `auto`, `compact`, `mask` | Choose between per-tree compact column views (`compact`), a single full row-major matrix with column masks (`mask`), or automatic selection (`auto`). |
| `view_mask_ff` | `0.85` | float `>= 0` (`> 1` = never mask) | `feature_fraction` threshold at/above which `view_mode=auto` considers switching to `mask` (modulated by `view_pair_rule`). |
| `pin_bins` | `auto` | `auto`, `always`, `never` | Page-locking policy for host `Dataset` bin buffers on CUDA (`auto` pins only when `num_groups < 4` and `num_groups * num_data <= 8 GiB`; wider datasets use pageable huge-page-aligned buffers streamed via `CUDAColumnData`'s batched staging ring). |
| `zerocopy_cols` | `auto` | `auto`, `always`, `never` | Zero-copy aliasing of huge-page-aligned dense host `Dataset` bin columns in `CUDAColumnData` on coherent UMA GPUs (takes effect on first column materialization; has no effect when `unified_memory:off`, even with `always`). `auto` disables aliasing on Jetson AGX Thor `sm_110`, trading extra device memory for `1.1x-1.6x` faster training by avoiding per-tree ATS reads of `>= 4 MiB` host columns; `always` opts back into aliasing for lower memory use; `never` disables everywhere. |
| `construct_tile_rows` | `64` | even int in `[2, 384]` | Input rows per block for the shared-memory int8/uint8 GPU binning tile kernel. |
| `construct_tile_threads` | `256` | power of 2 in `[32, 1024]` | Threads per block for the GPU binning tile kernel. |
| `root_hist_block_rounds` | `48.0` | float `>= 0` (`< 1` = off) | Resident-block round target for `root_hist_short_blocks` in fused root histogram fills. |
| `find_split_waves` | `1.0` | float `>= 0` | Resident-wave threshold for `find_split_small` (splitting wide warp-finder tasks across 4 warps/block on shallow levels). |
| `device_tree_live_grid` | `32` | int in `[0, 4096]` (`0` = worst-case grid) | Bounded blocks-per-SM budget for live-pair fix/subtract and bit-change copy kernels in `device_tree`. |
| `forest_group` | `0` | int in `[0, 1024]` (`0` = auto) | Trees trained concurrently per group in `forest_batched` (bit-identical at any value). |

---

### Boolean `cuda_plan` Keys by Subsystem

All boolean keys default to `on` (`true`) unless noted otherwise.

#### Tree Growth & Device Control Flow

| Key | Default | Description |
| --- | --- | --- |
| `hybrid` | `on` | Hybrid level-batched growth (`off` = classic one-split-at-a-time leaf-wise loop). |
| `one_sync` | `on` | Speculative single-sync host level pipeline. |
| `device_levels` | `on` | Device-driven quantized level prefix (enqueues levels without per-level host readbacks). |
| `device_tree` | `on` | Complete depth-bounded (and dynamic R1 selective prefix) trees on the device. |
| `selective_r3_device` | `on` | Keep selective leaf-wise binding levels (`num_leaves >= 16`) on the device via parallel R3 in a captured 2-level CUDA graph. |
| `device_tree_lean_end` | `on` | Lean tree finalization (inline final leaf map + single-kernel slab readback) for device-boosted objectives. |
| `device_bynode_masks` | `on` | Draw keyed `feature_fraction_bynode` masks inside a device kernel on a side stream inside captured CUDA graphs. |
| `device_level_graph` | `on` | Capture `device_levels` / `device_tree` launches into cached CUDA graphs. |
| `device_level_graph_update` | `on` | Update cached `cudaGraphExec` in place via `cudaGraphExecUpdate` when keys churn. |
| `device_graph_indirect` | `on` | Pass per-tree scalars in a device parameter block and bucket launch shapes so feature-sampled/GOSS trees hit one cached graph. |
| `index_parity_canonical` | `on` | Canonicalize ping-pong index buffer pointer order at each tree start so odd-depth trees don't double graph cache entries. |
| `multiclass_concurrent` | `on` | Grow up to `min(num_class, 16)` class trees concurrently on non-blocking CUDA streams per multiclass GBDT round (leaf-wise and whole-device zero-sync oblivious trees). |
| `skip_unsplittable` | `on` | Skip split search and histogram construction for leaves/pairs too small to satisfy `min_data_in_leaf` on both sides. |
| `skip_empty_tail` | `on` | Skip the leaf-wise tail search when the final batched level already completed all leaves at `max_depth`. |
| `level_bynode_masks` | `on` | Keyed per-node RNG enabling `feature_fraction_bynode < 1` in level-batched flows *(changes RNG draw stream)*. |

#### Histogram Construction & Compact Views

| Key | Default | Description |
| --- | --- | --- |
| `compact_quant` | `on` | Per-tree compact column view for quantized training when `feature_fraction < 1.0`. |
| `compact_dense_wide_skip` | `on` | Skip per-tree compact view on 8-bit rows when >40% of columns are sampled. |
| `compact_row_interleave` | `on` | Store all partitions' 4-bit bytes back-to-back per row in the compact view. |
| `compact_prefill` | **`off`** | Legacy side-stream compact-view prefill (superseded by `compact_prefill_dt`). |
| `compact_prefill_dt` | `on` | Modernized double-buffered async compact-view prefill compatible with `device_tree`, `pair_code5`, and `async_tree_start`. |
| `row_batch` | `on` | Batch 8 rows of index/grad/bin loads per thread in quantized histogram construct. |
| `batch_reghist` | `on` | Register-tiled batched histogram construct (on an integrated GPU, not for the pre-scaled fixed-point construct, see `nonquant_fixed_prescale`). |
| `gh_interleave` | `on` | Interleaved packed `(grad, hess)` layout. |
| `partition_pack_gh` | `on` (auto) | Maintain a partition-ordered `(grad, hess)` ping-pong buffer alongside row indices for coalesced L2-spilling gathers (`:on` forces everywhere, `:off` disables). |
| `small_leaf_construct` | `on` | Direct-kernel quantized construct for small leaves (≤ 1024 rows). |
| `wide_partitions` | `on` | Allow low-bin partitions up to `2 * 504` columns (2 columns/thread). |
| `dense_wide_hist` | `on` | Expand 8-bit dense quantized shared histograms to 48 KB (12,288 bins) to reduce partitions. |
| `dense_wide_hist_96k` | `on` | Opt into 96 KB / 192 KB dynamic shared memory on wide ≥4-partition 8-bit dense data. |
| `dense_vec_narrow` | `on` | Power-of-two padded rows + sub-warp vectorized gathers for narrow (≤32 col) L2-spilling 8-bit data. |
| `sparse_batched_level` | `on` | Batched per-level sparse CSR histogram construction unlocking `device_tree` on large sparse datasets. |
| `dense_level_row_blocks` | `on` | Uniform rows-per-thread block sizing across leaves in quantized dense batched construct. |
| `dense_block_map` | `on` | Launch only non-empty block rows via prefix mapping in dense batched construct. |
| `fused_root_hist` | `on` | Fuse root histogram accumulation into the tiled 4-bit compact fill (unbagged trees). |
| `root_hist_slot_major` | `on` | Bank-conflict-free `[nibble][slot]` layout for fused root histograms. |
| `root_hist_tile_stride` | `on` | Strided tile assignment across resident blocks for DRAM page locality in fused root fills. |
| `root_hist_run_copy` | `on` | Aligned 16-byte shared-to-global copy when one partition spans all slots. |
| `root_hist_prefetch` | `on` | Register-prefetch next tile's 32-bit words during fused root fill. |
| `root_hist_l2_prefetch` | `on` | L2 cache prefetch lead on the tile after next during fused root fill. |
| `root_hist_short_blocks` | `on` | Size fused root fill blocks from `root_hist_block_rounds` to shorten tail latency. |
| `pair_hist` | `on` | Pair-joint shared histogram for 4-bit packed nibbles (one shared atomic per byte). |
| `pair_hist_rows` | `on` | Whole-row pair-joint blocks across all partitions on the row-interleaved view. |
| `pair_block_rows` | `on` | Tune whole-row pair-joint block height to SM register file capacity. |
| `pair_capped_rows` | `on` | Register-capped (`__maxnreg__`, CUDA 12.4+) pair-joint build for higher multi-block SM occupancy. |
| `pair_block_map` | `on` | Prefix-mapped launches covering only non-empty block rows in `pair_hist`. |
| `per_pair_rows` | `on` | Per-pair y-block row grouping in `pair_hist`. |
| `pair_pad` | `on` | Odd joint-table strides to avoid shared-memory bank conflicts. |
| `level_row_blocks` | `on` | Uniform rows-per-thread across leaf pairs in `pair_hist`. |
| `all_rows_direct` | `on` | Skip index gathers when a leaf holds all rows (unbagged root). |
| `pair_code5` | `on` | 5-bit joint-cell code words (6 codes/word) written directly by fused fill for `pair_hist_rows`. |
| `pair_code5_words` | `on` | One thread per 32-bit code word (6 byte slots) in code-view construct. |
| `pair_code5_pack2` | `on` | Pack 2 code words per thread with 8-byte stores in fused fill. |
| `pair_code5_l2_store` | `on` | Use L2-caching stores (not streaming evict-first) for code-view fills. |
| `pair_code_wide` | `on` | Extend code view to 6-bit codes (5/word) for joint cell counts in `(32, 64]`. |
| `pair_code_radix` | `on` | Mixed-radix packing (6 joint cells/word as 3 per 16-bit half) for 6-bit eligible trees. |
| `pair_code_wide_regs` | `on` | Register-resident `dp2a` 2-word packing for 6-bit and mixed-radix code views. |
| `pair_code5_flat` | `on` | Branch-free dummy-cell addressing for `pair_code5_words`. |
| `pair_code5_slots` | `on` | Size code-word construct grid directly to resident SM block slots. |
| `pair_code5_tall` | `on` | Prefer tallest launchable code-word blocks to minimize zero/flush overhead. |
| `pair_code5_epilogue` | **`off`** | Flat single-pass marginal flush (off by default; superseded by `pair_code5_flat_table`). |
| `pair_code5_flat_table` | `on` | Precomputed 8-byte marginal flush descriptors (`PairJointMarginalDesc`) for coalesced flushes. |
| `bagged_code_view` | `on` | Build pair-joint code views during bagged training too (discarding full-row root histogram). |
| `pack_bit3` / `pack_radix5` / `pack_radix6` / `pack_radix7` | **`off`** | Experimental lossless compact-view packing codecs (priority `radix5 > radix6 > bit3`, bit-identical). |
| `fix_subtract_fused` | `on` | Fused 1-thread-per-(pair, feature) fix + subtract for narrow low-bin feature samples (≤8 bins, ≤512 features). |
| `fix_subtract_masked` | `on` | Single-launch masked fix + subtract when `fix_subtract_fused` does not apply. |
| `final_level_sub_in_find` | `on` | Skip final-level histogram subtract and compute `parent - smaller` on the fly inside `WarpFindBest`. |
| `hist_subtract_vec4` | `on` | 128-bit vectorized (`int4` / `double2` / `float4`) loads/stores in subtract & bit-change copy kernels. |
| `dirty_final_slots` | `on` | Zero only histogram slots written before a completing final level. |
| `hist_zero_quant_half` | `on` | Zero only the active quantized half (`num_total_bin * 8` bytes) of each dirty histogram slot. |
| `zero_slots_kernel` | `on` | Single slot-zeroing kernel replacing per-slot `cudaMemset` calls in selective growth. |
| `nonquant_deterministic` | **`off`** | 64-bit fixed-point non-quantized histograms *(auto-enabled by `deterministic=True`; model-affecting)*. |
| `nonquant_hist_cost` | `on` | Cost-based selection between fixed-point and float-atomic non-quantized histograms *(model-affecting)*. |
| `nonquant_fixed_prescale` | `on` | Pre-scale non-quantized `(grad, hess)` once per tree + branchless lo/hi 32-bit carry atomics. |
| `nonquant_host_fixed` | `on` | Use fixed-point construct on host-launched non-quantized levels *(model-affecting)*. |

#### Split Finding

| Key | Default | Description |
| --- | --- | --- |
| `warp_find` | `on` | One-warp-per-(task, leaf) quantized split finder (with 4-lane narrow tier for ≤8 bins). |
| `warp_find_fp32` | `on` | All-FP32 warp split finder under `cuda_precision=fp32` *(model-affecting under `fp32`)*. |
| `warp_find_mid_ppl` | `on` | Runtime PPL tiering (2 / 4 / 8 slots/lane) in wide `warp_find`. |
| `find_prune_fp32` | `on` | Certified FP32 gain-bound pruning before exact FP64 gain evaluation in `warp_find`. |
| `find_prune_sure` | `on` | Margin-certified pure-FP32 lower bound (zero FP64 in pruning loop). |
| `find_compact_survivors` | `on` | Warp-wide shared-memory compaction of surviving thresholds before exact FP64 gain loop. |
| `find_select_int` | `on` | Integer bit-pattern comparison for positive finite FP64 gains in cross-lane reductions. |
| `find_split_small` | `on` | Split wide tasks across all 4 warps of a block on shallow levels within `find_split_waves`. |
| `find_group_direction` | `on` | Group narrow missing-value tasks by scan direction (reverse/forward) into homogeneous warps. |
| `warp_find_mixed_cat` | `on` | Per-task warp/block dispatch on mixed numerical+categorical and `zero_as_missing` datasets. |
| `find_nonquant_thread` | `on` | One-thread-per-(task, leaf) non-quantized FP64 split finder with certified FP32 pruning. |
| `sync_used_tasks` | `on` | Best-split level sync reading only active sampled tasks in one block per leaf. |
| `sync_used_narrow` | `on` | Use `sync_used_tasks` even on narrow single-block task lists to enable `readback_fused`. |
| `sync_copy_batched` | `on` | Batched register-load winner copy and integer-key reduction in level best-split sync. |

#### Dataset Construction, Memory Layout & Partition Apply

| Key | Default | Description |
| --- | --- | --- |
| `gpu_construct` | `on` | GPU dense-matrix binning during `Dataset` construction. |
| `unified_memory` | `on` | On integrated GPUs that read ordinary host memory in place (Jetson AGX Thor): register malloc memory instead of calling `cudaHostAlloc`. No effect on discrete GPUs. |
| `construct_staging_pool` | `on` | Reuse page-locked staging blocks across `Dataset` constructions. |
| `construct_h2d_overlap` | `on` | Overlap H2D chunk uploads with GPU binning on a separate stream. |
| `construct_tile_bin` | `on` | Coalesced shared-memory tile binning for row-major int8/uint8 inputs. |
| `construct_tile_bin_f32` | `on` | Exact-FP32 / 16-bit tiled GPU binning for device-resident (`__cuda_array_interface__`) inputs. |
| `construct_tile_bin_f32_host` | **`off`** | Also enable `construct_tile_bin_f32` for host-resident inputs. |
| `efb_precheck` | `on` | Fast host precheck skipping EFB bundling on provably unbundlable data. |
| `fast_rowdata` | `on` | Build dense GPU row-data straight from column bins (skips host `MultiValBin`). |
| `dense_rowdata` | `on` | Densify sparse-ish CUDA datasets on GPU (any `sparse_rate` for quantized; up to `0.65` average `sparse_rate` for non-quantized) when the dense matrix fits ≤25% VRAM. |
| `rowdata_4bit` | `on` | 4-bit packing for features with ≤16 bins. |
| `colmajor_fill` | `on` | Maintain a column-major bin store as the coalesced gather source for compact fills. |
| `colmajor_direct` | `on` | Build the device bin matrix straight from `Dataset` column buffers in the chosen `view_mode`. |
| `colmajor_align` | `on` | Align column-major store columns to 32-byte sectors for 4-byte word staging. |
| `colmajor_split` | `on` | Read packed 4-bit split bins from the column-major store during partition apply. |
| `view_pair_rule` | `on` | Keep compact view at `feature_fraction >= view_mask_ff` when `pair_hist` can serve it. |
| `tiled_fill` | `on` | Shared-memory `[row][slot]` tiled 4-bit compact fill with 16-byte writes. |
| `split_packed_read` | `on` | Read 4-bit split columns directly from packed row data during apply/OOB. |
| `split_packed_read8` | `on` | Read 8-bit split columns directly from row data during apply/OOB. |
| `split_packed_read8_cost` | `on` | Cost-gate `split_packed_read8` to engage only when it moves fewer bytes than a gather. |
| `orig_split_view` | `on` | Reuse original contiguous per-column buffers (≤8 GiB datasets) for split apply. |
| `l2_policy` | `on` | Set CUDA L2 persistence window for scattered-reread buffers (grad/hess, row indices). |
| `apply_row_batch` | `on` | 256-thread / 4-row-per-thread batched apply kernels. |
| `apply_inner_rows` | `on` | 128-thread / 8-row-per-thread partition kernel when occupancy increases rows in flight. |
| `apply_genbit_rows` | `on` | 128-thread / 8-row-per-thread gen-bit kernel when occupancy increases rows in flight. |
| `aggregate_load_first` | `on` | Register-batched load-first offset aggregation in batched apply. |
| `gap_copy_once` | `on` | Copy terminal gap ranges between ping-pong index buffers only once instead of every level. |

#### Tree Boundary, Async Pipelining, Objectives & Random Forests

| Key | Default | Description |
| --- | --- | --- |
| `async_tree_start` | `on` | Async default-stream tree-start metadata uploads, deferred root-sum readbacks, and overlapped tree finalization. |
| `tree_meta_batch` | `on` | Coalesce ~14 small tree-start H2D copies into one staged H2D copy + scatter kernel. |
| `pdl_level_chain` | `on` | Programmatic Dependent Launch (PDL) chaining on `sm_90`+ GPUs. |
| `readback_kernel` | `on` | Copy small level/tree readbacks via a default-stream kernel into mapped pinned host memory. |
| `readback_fused` | `on` | Write level readbacks directly into mapped host staging from producer kernels. |
| `split_counts_early` | `on` | Emit split-info readback from the aggregate kernel so host bookkeeping overlaps partition execution. |
| `level_apply_first` | `on` | Issue data-partition apply before tree-structure record on host-launched batched levels. |
| `invalidate_async` | `on` | Async default-stream leaf-candidate invalidation at final batched level. |
| `gradients_no_sync` | `on` | Skip host sync at end of device `GetGradients` calls. |
| `tree_end_prealloc` | `on` | Pre-allocate retained device leaf-value buffer before waiting on final level readback. |
| `leaf_map_no_zero` | `on` | Skip tree-start zeroing of `row -> leaf` map when final materialization writes every in-bag row. |
| `leaf_map_small_blocks` | `on` | Use 256-thread blocks for leaf-map materialization and gap copies. |
| `early_leaf_map` | `on` | Launch residual-leaf map pass right after final batched level apply. |
| `final_map_only` | `on` | On completing final batched levels, write only `row -> leaf` map and skip unused index partitioning. |
| `final_readback_first` | `on` | Schedule residual-leaf map pass after tree-end readbacks so GPU work overlaps host tree unpacking. |
| `seq_eval_score` | `on` | Sequential row-major tree evaluation score update for large narrow unbagged 8-bit data spilling L2. |
| `shape_memo` | `on` | Memoize `pair_capped_rows` occupancy/carveout choices per launch shape. |
| `oob_node_table` | `on` | Single-upload 48-byte/node packed table for validation, OOB, DART, and linear-tree leaf routing. |
| `bagging_fused_scan` | `on` | 3-kernel Philox4x32-10 1-bit L2 ballot mask bagging pipeline. |
| `root_sums_warp` | `on` | Warp-per-1024-row root sum reduction (quantized; on an integrated GPU also non-quantized fp64, in the same order of additions). |
| `minmax_warp` | `on` | Warp-per-1024-row gradient discretizer min/max reduction. |
| `const_hess_reads` | `on` | Read row 0's hessian once in discretizer for unweighted constant-hessian objectives. |
| `const_hess_no_write` | `on` | Skip rewriting constant `1.0f` hessian buffer on subsequent iterations. |
| `robust_scale` | `on` *(auto `off` on rare binary)* | Gap-gated outlier-robust gradient scale for `quant_mode=fixedpoint`; auto-disabled on rare binary (`<= 10%` of weighted rows) unless set explicitly *(model-affecting)*. |
| `robust_scale_async` | `on` | Async PDL-chained histogram/scan kernels for `robust_scale`. |
| `quant_ef` | `on` | Deterministic error-feedback accumulation for `quant_mode=fixedpoint` *(model-affecting)*. |
| `discretize_root_sums` | `on` | Fuse root-leaf int64 sums into `DiscretizeGradientsKernel`. |
| `grad_minmax_fuse` | `on` | Fuse 1024-row min/max partials into CUDA `GetGradientsKernel`. |
| `softmax_registers` | `on` | Register-resident multiclass softmax gradients for `num_class <= 32`. |
| `softmax_fp64_lean` | `on` | Cancellation-free certified reduced-FP64 multiclass softmax gradients (`num_class <= 256`). |
| `gradient_fp64_lean` | `on` | Certified reduced-FP64 binary logloss and Poisson gradients. |
| `rf_device_objective` | `on` | Run Random Forest objectives, scores, and metrics natively on GPU. |
| `rf_lazy_train_score` | `on` | Defer RF training-score updates until a reader requests them. |
| `forest_batched` | `on` | Grow multiple RF trees concurrently across parallel learner slots (`CUDAForestTrainer`). |
| `forest_single_job_device` | `on` | Run 1-tree RF groups on the main booster learner to unlock device-tree CUDA graphs. |
| `forest_count_hist` | `on` | Exact integer count histograms for unweighted non-quantized RF. |

#### Removed / Ignored Legacy Keys

Old plan strings containing keys removed in 1.2 or 2026-10-15 still parse without failing (they log a warning and are ignored):
`construct_jit`, `tuner`, `view_probe_lo`, `view_probe_hi`, `batch_kernels`, `batch_apply`, `selective`, `batch_wide`, `cat_hybrid`, `apply_struct_fused`, `gap_copy_fused`, `graph_quant`, `graph_loop`, `graph_det`, `cat_level_record`, `selective_device_prefix`.

---

## 2. Environment Variables

### User-Facing Runtime & Build Variables

| Variable | Values / Default | Purpose |
| --- | --- | --- |
| `FALCATA_PICKLE_FORMAT` | `falb` *(default)* \| `text` | Initial payload format used by Python `pickle` for `Booster` objects (overridable at runtime via `falcata.set_pickle_format()`). |
| `FALCATA_LINEAR_GRAM_OZAKI2` | `auto` *(default)* \| `0`/`off`/`false` \| `force`/`all` | Controls Ozaki Scheme II INT8 Tensor Core Gram matrix computation for CUDA linear trees on `sm_80`+ GPUs. |
| `CUDA_MODULE_LOADING` | `LAZY` *(auto-defaulted by `CudaDriverShim::Load` if unset)* | Standard CUDA driver variable. Starting in Falcata 1.4.0, `CudaDriverShim::Load()` sets `CUDA_MODULE_LOADING=LAZY` (non-overwriting) before `dlopen("libcuda.so.1")` to avoid eager loading of unused fatbin kernels at startup; export `CUDA_MODULE_LOADING=EAGER` before launch to override. |
| `FALCATA_NCCL_FP32_HIST` | unset *(default FP64)* \| `1` | Opt-in flag enabling FP32 histograms under multi-GPU NCCL when `cuda_precision="fp32"` on eligible dense scalar numerical histograms (default stays on verified FP64 histograms). Ranks run an `ncclMin` consensus so mismatched per-node values cannot diverge or hang. |
| `FALCATA_NCCL_STATS` | unset *(off)* \| `1` | Prints instrumented tree-learner NCCL collective counts, payload totals, and estimated per-GPU ring wire traffic at the end of multi-GPU training (`MB`/`KB` labels denote MiB/KiB). |
| `NCCL_P2P_DISABLE` | unset *(NCCL default: P2P enabled)* | Standard NCCL variable. Falcata leaves NCCL's default P2P/NVLink transport enabled (verified 20/20 on NVLink and cross-NUMA PCIe topologies with persistent non-blocking NCCL streams and explicit cross-stream events); export `NCCL_P2P_DISABLE=1` to force host-staged transport if debugging a broken PCIe fabric (`cuda_nccl_topology.hpp`). |
| `OMP_NUM_THREADS` | system default | Controls OpenMP CPU thread count and feeds the CPU thread estimate used by `Booster.predict(device=None)` auto-routing. |
| `FALCATA_METAL_*` | see [Apple Silicon & Metal Backend](apple-silicon-metal.md#environment-variables-and-diagnostics) | Metal-specific runtime controls (`FALCATA_METAL_BINARY_ARCHIVE`, `FALCATA_METAL_CACHE_DIR`, `FALCATA_METAL_PROFILE`, `FALCATA_METAL_PREDICT_PROFILE`, `FALCATA_WIDE_GPU_COL_BUDGET_MB`, `FALCATA_MIN_DENSE_BIN_BITS`). |
| `FALCATA_WHEEL_ARCHS` | semicolon list (e.g. `80;89;90;120`) | Overrides target CUDA architectures in `tools/build-release-wheel.sh`. |
| `CUDAARCHS` | semicolon list (e.g. `89`) | Target GPU architecture(s) when building via `build-python.sh`. |

### Developer Verification & Diagnostic Variables

`FALCATA_VERIFY` and `FALCATA_DEBUG` are read **once per process** on first access (export them before starting Python/training; mutating `os.environ` mid-process after initialization has no effect).

| Variable | Values | Purpose |
| --- | --- | --- |
| `FALCATA_VERIFY` | `1` | Cross-checks enabled fast paths against reference implementations (byte/bit comparison) during training. Slow; for verification only. |
| `FALCATA_DEBUG_SPLITS` | any non-empty value | Prints detailed per-split debug diagnostics on CPU and CUDA learners. |
| `FALCATA_DEBUG` | comma-separated tokens (see below) | Enables developer timing, route diagnostics, VRAM/SM emulation, and CUDA predictor kernel overrides. |

#### `FALCATA_DEBUG` Tokens

Example: `FALCATA_DEBUG=diag,vramfree=4096`

| Token | Description |
| --- | --- |
| `diag` | Logs per-phase timing/counter summaries and `device_tree: fallback (<reason>) route=<route>` whenever a tree does not take the complete device tree path (also logs `[forest-diag]` group modes). |
| `debug` | Verbose hybrid-growth debug checks and logging (disables device-driven flows). |
| `dump` | Dumps partition snapshots to files (disables device-driven flows). |
| `bynode` | Logs per-split `BYNODE` lines to `stderr` with leaf, feature, and per-node feature mask (disables `device_bynode_masks`). |
| `vramfree=N` | Caps reported free VRAM to `N` MiB for memory-guard testing without filling the GPU. |
| `smcount=N` | Emulates an `N`-SM GPU (`[1, 65536]`) across CUDA learner launch-shape decisions. |
| `smsites=M` | Bitmask (`FalcataSMSite`, decimal/hex/octal) scoping which call sites `smcount` overrides. |
| `r3shadow` / `r3shadow=par` / `r3shadow=both` | Runs device selective R3 alongside host selective selection and checks for mismatches (`r3fault` / `r3rebuild` are test hooks for shadow verification). |
| `predict_kernel=row\|tile` | Forces row or tile kernel in deterministic CUDA predictor mode. |
| `predict_ilp=N`, `predict_tile_rows=N`, `predict_tile_trees=N` | Overrides CUDA predictor kernel ILP / tile geometry (exact, result-preserving). |
| `predict_wave_groups=N`, `predict_spans=N`, `predict_target_blocks=N`, `predict_stage=0\|1`, `predict_compact=0\|1`, `predict_threads=N`, `predict_group_lanes=1\|2\|4\|8`, `predict_task_groups=1\|2\|4\|8`, `predict_out_chunk=N` | Overrides pairwise CUDA predictor kernel launch shape (exact fixed pairwise order; result-preserving). |
| `predict_chunk_rows=N` | Forces host-to-device prediction input chunking to `N` rows per chunk (result-preserving). |

!!! note "Internal test-only variables"
    Variables prefixed with `FALCATA_TEST_*` (such as `FALCATA_TEST_FOREST_OOM_GROUP`, `FALCATA_TEST_PER_COLUMN_MAX_BYTES`, `FALCATA_TEST_FORCE_DENSE_VEC_NARROW`, `FALCATA_TEST_DET_TILE_BUDGET_MB`, `FALCATA_TEST_FORCE_NONQUANT_64K`, `FALCATA_TEST_SIMULATE_64K_SMEM`, `FALCATA_TEST_FORCE_SEQ_EVAL_SCORE`, `FALCATA_TEST_FOREST_ABORT_TREE`, `FALCATA_TEST_OBLIVIOUS_FORCE_HOST`, `FALCATA_TEST_OBLIVIOUS_MAX_CHUNK_BYTES`) exist solely for unit-test fault injection and edge-path coverage and are not intended for production use.
