# Falcata on Jetson AGX Thor: unified memory and ARM

> **Dated report, 27 December 2026.** Baseline: master at `7ea7ec1fc`. Result: the nine branches below merged onto it, as they were on that day.
> One machine: Jetson AGX Thor developer kit (14 ARM cores, integrated GPU with 20 SMs, 122 GB shared memory, 120 W
> mode), CUDA 13.2, driver 595.78. Nothing here was measured on a discrete GPU.

From a NumPy array to a trained model, GPU training is **1.4x faster on average** (geometric mean of nine workloads,
1.07x to 2.36x). The first Dataset construction is 2.0x faster, training itself 1.3x. Quality metrics are equal on every
workload, and the models are identical except on fraud deep and year on the CPU, whose models already differ from run to
run on master.

## Results

Seconds, before → after. "Total" is the first Dataset construction of the process plus training. Medians of three fresh
processes per side, alternating. Shallow: 63 leaves, depth 6; deep: 1,023 leaves, depth 10; other parameters are
defaults, with `feature_fraction=0.1` on the 2,000-column set.

| workload | total | first construction | training | peak process memory, GB |
|---|---|---|---|---|
| fraud, shallow, 200 rounds | 0.96 → 0.76 (1.27x) | 0.27 → 0.21 (1.25x) | 0.70 → 0.55 (1.29x) | 0.6 → 0.6 |
| fraud, deep, 200 rounds | 1.69 → 1.53 (1.10x) | 0.26 → 0.22 (1.18x) | 1.43 → 1.31 (1.09x) | 0.7 → 0.6 |
| covtype, shallow, 100 rounds | 2.35 → 1.99 (1.18x) | 0.34 → 0.20 (1.70x) | 2.00 → 1.79 (1.12x) | 0.8 → 0.6 |
| covtype, deep, 50 rounds | 3.83 → 3.58 (1.07x) | 0.34 → 0.20 (1.65x) | 3.51 → 3.37 (1.04x) | 1.0 → 0.9 |
| year, shallow, 100 rounds | 1.37 → 1.01 (1.36x) | 0.48 → 0.25 (1.89x) | 0.91 → 0.76 (1.20x) | 1.3 → 0.9 |
| year, deep, 100 rounds | 3.08 → 2.61 (1.18x) | 0.49 → 0.24 (2.05x) | 2.59 → 2.38 (1.09x) | 1.4 → 1.0 |
| synthetic 10M x 28, shallow, 100 rounds | 6.39 → 4.43 (1.44x) | 1.03 → 0.33 (3.09x) | 5.36 → 4.11 (1.30x) | 4.0 → 2.7 |
| synthetic 1M x 2000 int8, shallow, 50 rounds | 3.93 → 1.66 (2.36x) | 1.39 → 0.45 (3.11x) | 2.53 → 1.22 (2.07x) | 12.1 → 10.5 |
| synthetic 1M x 2000 int8, deep, 50 rounds | 5.52 → 2.61 (2.12x) | 1.41 → 0.47 (3.02x) | 4.12 → 2.14 (1.92x) | 12.1 → 10.5 |
| fraud, shallow, 100 rounds, CPU | 0.54 → 0.52 (1.04x) | 0.12 → 0.13 (0.90x) | 0.41 → 0.39 (1.08x) | 0.4 → 0.4 |
| year, shallow, 50 rounds, CPU | 1.13 → 1.05 (1.07x) | 0.29 → 0.29 (0.98x) | 0.84 → 0.76 (1.11x) | 0.7 → 0.7 |

Repeated construction in one process is 1.35x faster on average, but on covtype it went from 0.044 to 0.048 s and from
0.045 to 0.051 s. CPU training runs vary by up to 1.6x on this machine, so the two CPU rows are weak evidence; with one
thread the NEON loops gain 1.0x to 1.15x.

## What limited it

- **Copies that shared memory does not need.** Rows went through staging buffers from `cudaHostAlloc`, which here costs
  197 ms per 256 MB to allocate and free and is read by the GPU at half speed (109 against 210 GB/s).
- **Shared-memory bank conflicts.** The fixed-point histogram's 16-byte cells let a warp's atomics reach 8 of 32 banks.
- **Memory latency on few-bin data.** The register-tiled histogram keeps one row per thread in flight.
- **Thresholds from a desktop GPU.** The split finder's switch and the prediction router's costs assumed many more SMs
  and a PCIe bus.
- **x86-only vector code**, and portable ARM64 builds without code for Thor's sm_110.

## What changed

| branch | change | measured alone |
|---|---|---|
| `cuda/unified-host-register` | registered `malloc` memory instead of `cudaHostAlloc` on integrated GPUs | needed by the next one |
| `cuda/unified-zero-copy-construct` | bins the caller's matrix in place | first construction, 10M x 28: 0.95 → 0.26 s |
| `cpu/sampler-tiles` | cache-sized tiles for the bin sample | repeated construction, 1M x 2000: 0.43 → 0.37 s |
| `cuda/hist-bank-spread` | histogram atomics spread over all banks; batched body for few-bin data | 1M x 2000 deep: 1.86 → 1.06 s |
| `cuda/thread-find-gate` | thread split finder starts later on integrated GPUs | fraud shallow: 0.70 → 0.57 s |
| `cuda/root-sums-tree` | a fifth of the fp64 additions in the root sum | 10M x 28: 2.03 → 1.95 s |
| `cpu/neon-histograms` | NEON for the CPU histogram loops | one thread, fraud: 0.45 → 0.39 s |
| `cuda/predict-router-unified` | Tegra cost constants for `predict(device=None)` | fraud, 10,000 rows after training: 2.1 → 0.6 ms |
| `build/thor-arch` | sm_110 in portable ARM64 builds | such builds did not run on Thor before |

## Limits

- The CUDA changes are used on integrated GPUs only, and the sampler tiles and NEON loops on ARM64 only. The hardware is
  detected once, when the GPU is first selected. The gating was added after these measurements, which were not repeated.
- The router's Tegra constants also apply to other Jetsons, which were not measured.
- Batches of up to about 3,000 rows can still go to the CPU when the GPU would be faster, at a cost of about 1 ms or less
  per call. The first GPU prediction of a process that has not trained takes about 0.2 s.
- The release-wheel script change was syntax-checked, not run.
- The two synthetic sets are random data shaped like Higgs and Numerai.

Ideas that did not work are in [perf-dead-ends.md](perf-dead-ends.md), under "Jetson Thor".
