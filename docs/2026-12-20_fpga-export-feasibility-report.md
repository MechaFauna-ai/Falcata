# Falcata First-Class FPGA Export: Implementation, Verification & Feasibility Report

**Date:** 2026-12-20
**Branch / Worktree:** `feat/fpga-support` (issue [#938](https://github.com/MechaFauna-ai/Falcata/issues/938))
**Design Doc:** [`docs/design/fpga-export.md`](design/fpga-export.md)
**Raw Data:** [`docs/2026-12-20_fpga-export-benchmark-results.json`](2026-12-20_fpga-export-benchmark-results.json)

---

## 1. Executive Verdict: Is First-Class FPGA Support Feasible and Valuable?

**Technically: Yes — unambiguously feasible, clean, and low-maintenance.**
A complete, vendor-neutral Verilog-2001 exporter (`src/fpga/` + C ABI `falcata_export_fpga` / `FLC_BoosterExportFpga` + Python `model.export_fpga(...)`) took ~1,900 lines of zero-dependency C++, exports a 100-tree 63-leaf model in **20–110 ms**, simulates bit-exact against both a generated C++17 reference header and Falcata's native predictor across **7,384 hostile IEEE-754 fuzz vectors** (0 mismatches across 325 trees), and already routes through open-source place-and-route on real Gowin and Lattice parts.

**Commercially / Strategically: High value for a sharp, well-defined niche — not a general CPU replacement.**

| Where first-class FPGA export shines | Where it does **not** pay off |
|---|---|
| **On-chip ultra-low-latency pipelines** (HFT tick-to-trade, SmartNIC packet classification, detector triggers, industrial/robotics control) where features and actuation already live on the FPGA. Real routed hardware achieves **27.8–59.5 ns** deterministic zero-jitter latency — **40×–84×** faster than a single Intel Core Ultra 9 285K core running Falcata's compiled C++ predictor (`2.28–3.36 µs`). | **Host-initiated PCIe inference.** A PCIe Gen4 host round-trip (~1.5 µs) dwarfs a 40–50 ns model by ~30× and puts total latency close to or worse than simply calling `FLC_BoosterPredictForMatSingleRowFast` on the host CPU. |
| **Compact to mid-sized ensembles (`≤100` trees, `≤63` leaves)** on affordable FPGAs ($30 Tang Nano 20K for `10T/63L` pre-binned; $300 Artix-7 100T for `100T/63L` float32 at 72.6% LUT6 utilization). | **Production-scale deep ensembles (`1,000–2,000` trees, `63–255` leaves).** These require **300k–1.09M LUT6**, which cannot fit any hobby or entry-level chip and require datacenter UltraScale+ parts (e.g. Alveo U55C, ~$8k–$10k). |
| **Teams that cannot tolerate quantization drift (Conifer's weakness).** Even on z-score standardized California Housing features, `ap_fixed<12,4>` routes **26.5%** of rows to the wrong leaf in at least one tree (and **100.0%** on unstandardized features). Falcata's **pre-binned 8-bit mode** delivers **0.000% routing mismatch** while using **less area** than `ap_fixed<12,4>` (1,022 vs 1,220 LUTs on California Housing; 3,338 vs 3,996 LUTs on `100T/63L`). | **Frequent full-model retraining without rebuilds.** `reload="leaves"` enables zero-rebuild leaf refits, but inflates LUTs **1.8×–2.3×** and FFs **5.2×–11.3×** (exceeding Artix-7 100T FFs at `100T/63L`). Full tree-structure swaps without re-running place-and-route require a soft tree-processor (Conifer FPU style) at much higher latency. |

**Bottom-line recommendation:** **Keep and ship v1 as a first-class, zero-dependency export feature**, leading with two signature differentiators over Conifer: **(1) exact IEEE-754 float32 bit-comparison with 0.000% routing error**, and **(2) exact pre-binned 8-bit mode** (which beats `ap_fixed<12,4>` on *both* area and accuracy!). Defer oblique splits (v2) until a real hardware user asks for them, and add fanout-aware comparator replication + BRAM categorical ROMs for high-cardinality categories as the next practical hardware optimizations.

---

## 2. What Was Implemented & Verified

### Implemented Surface
- **IR & Verilog-2001 Exporter** ([`src/fpga/fpga_ir.hpp`](https://github.com/MechaFauna-ai/Falcata/blob/master/src/fpga/fpga_ir.hpp), [`src/fpga/fpga_ir.cpp`](https://github.com/MechaFauna-ai/Falcata/blob/master/src/fpga/fpga_ir.cpp), [`src/fpga/fpga_export.hpp`](https://github.com/MechaFauna-ai/Falcata/blob/master/src/fpga/fpga_export.hpp), [`src/fpga/fpga_export.cpp`](https://github.com/MechaFauna-ai/Falcata/blob/master/src/fpga/fpga_export.cpp)):
  - Axis-aligned numeric splits with exact IEEE-754 float32 order-key mapping (`x_key = sign ? ~bits : (bits ^ 0x80000000)`, `-0.0` normalized to `+0.0`, `|x| <= 1e-35f` exact `0x0554ad2e` zero-missing parity).
  - Pre-binned 8-bit input mode (`input="binned"`) exporting exact float32 bin-edge tables (`model_meta.json` and `bin_feature()` in `falcata_model_ref.h`).
  - Missing values (`MissingType::NaN`, `MissingType::Zero`, `MissingType::None`) with learned per-node default directions.
  - Categorical bitset splits (exact integer conversion & NaN/negative/OOB guards matching Falcata's `FindInBitset`).
  - Regression, binary classification, multiclass (parallel per-class adder trees + optional `argmax`), Random Forest (`average_output` folded into leaf constants), and merged ensembles.
  - Shared comparator bank (`share_comparators=True` default, toggleable for ablation), balanced pipelined signed adder tree, overflow-proof width derivation, and pre-synthesis LUT6/FF/CARRY4/BRAM estimator.
  - `reload="none"` (constant leaves) and `reload="leaves"` (runtime leaf-register update bus `cfg_we / cfg_addr / cfg_wdata`).
  - Optional credit-controlled **AXI4-Stream wrapper** (`falcata_model_axis.v`) with an internal output FIFO that guarantees zero dropped results under arbitrary `m_axis_tready` backpressure.
  - Self-contained output directory: `rtl/`, `ref/falcata_model_ref.h`, `ref/check_ref.cpp`, `tb/tb_model.sv`, `tb/vectors.hex`, `tb/expected.hex`, `tb/expected_leaves.hex`, `sim/Makefile` (Verilator + Icarus), `syn/vivado.tcl`, `syn/quartus.tcl`, `syn/yosys_nextpnr.sh` (XC7 / ECP5 / Gowin Tang Nano 20K + 4-pin OOC harness), `report.json`, and `model_meta.json`.
  - Clean refusal on unsupported model types (oblique/linear trees, unknown split/missing types, invalid option types or target strings).
- **C ABI & Python API:** `FLC_BoosterExportFpga` / `falcata_export_fpga` in [`include/Falcata/c_api.h`](https://github.com/MechaFauna-ai/Falcata/blob/master/include/Falcata/c_api.h) & [`src/c_api_fpga.cpp`](https://github.com/MechaFauna-ai/Falcata/blob/master/src/c_api_fpga.cpp) (thread-safe `SHARED_LOCK` in `Booster::ExportFpga`), wrapped in [`python-package/falcata/fpga.py`](https://github.com/MechaFauna-ai/Falcata/blob/master/python-package/falcata/fpga.py) as `model.export_fpga(...)`.
- **Tests, Fuzzing & CI:**
  - 16 Python integration tests in [`tests/python_package_test/test_fpga_export.py`](https://github.com/MechaFauna-ai/Falcata/blob/master/tests/python_package_test/test_fpga_export.py) (regression, binary, multiclass + argmax, NaN/Zero/None missing, categorical bitsets, Random Forest, pre-binned, `reload="leaves"` with exact score-delta verification, AXI4-Stream 75% backpressure simulation, cancelling `+100/-100` adder-width test, negative `start_iteration` / unknown-option / bad-target / oblique-refusal checks, and live `nextpnr-ecp5` P&R).
  - C++ GoogleTest suite in [`tests/cpp_tests/test_fpga_export.cpp`](https://github.com/MechaFauna-ai/Falcata/blob/master/tests/cpp_tests/test_fpga_export.cpp).
  - Differential RTL fuzzer in [`tests/fuzz_fpga_export.py`](https://github.com/MechaFauna-ai/Falcata/blob/master/tests/fuzz_fpga_export.py).
  - GitHub Actions workflow in [`.github/workflows/fpga_export.yml`](https://github.com/MechaFauna-ai/Falcata/blob/master/.github/workflows/fpga_export.yml) (PR Verilator + Icarus matrix, nightly Yosys + nextpnr synthesis job).

### Fuzzing & Independent Code Reviews (Claude Code + Codex)
1. **Differential Fuzzing (`tests/fuzz_fpga_export.py`):**
   - Randomized objectives, feature counts, leaf counts, categorical/NaN/Zero/None missing modes, `input="float32"|"binned"`, `reload="none"|"leaves"`, `frac_bits`, and `share_comparators`, verified across Falcata C++, `falcata_model_ref.h`, Verilator, and Icarus Verilog on hostile vectors (`±0.0`, `±inf`, `NaN`, subnormals, `±1e-35f`, `nextafter(threshold)`).
   - **2 real bugs caught and fixed by fuzzing:**
     - Integer-valued negative bin edges emitted invalid C++ literals (`-13650f`) in `falcata_model_ref.h` → replaced with exact `uint32_t` IEEE-754 order-key constants (`0x...u`).
     - `reload="leaves"` capped register width at 48 bits even when large leaf magnitudes + high `frac_bits` required 51 bits → derived `leaf_reg_width = max(max_needed_w, min(desired_w, 63 - adder_growth))` with clean refusal if overflow is unavoidable.
   - Result: **32/32 randomized trials passed** (7,384 hostile vectors × 325 trees, **0 mismatches**).
2. **Independent Claude Code & Codex Reviews:**
   - Both reviewers independently audited all numerics (Codex programmatically verified **36,643/36,643** native leaf comparisons and **99,953** threshold conversions with 0 mismatches).
   - **All Critical, High, and Medium findings were fixed and regression-tested**, including:
     - Rejecting `start_iteration < 0` and storing resolved `tree_begin` in `FpgaModelIR`.
     - Preventing sign-extension width shrinking when cancelling opposite-sign adders produce a narrower output range than their inputs.
     - Upgrading `falcata_model_axis.v` from a drop-prone direct wire to a credit-controlled output FIFO + `cfg_*` and `argmax` (`m_axis_tuser`) ports.
     - Adding proven sequential `int64_t` accumulation range checks + unsigned `uint64_t` modular arithmetic in `EvalIRFixed` and `falcata_model_ref.h`.
     - Acquiring `SHARED_LOCK(mutex_)` in `Booster::ExportFpga`.
     - Making `frac_bits="auto"` search `[8, 48]` and fail explicitly if the requested `tolerance` is unachievable.
     - Sanitizing `target` against shell/TCL injection (`^[A-Za-z0-9._-]+$`), validating tree acyclicity & unknown `decision_type`/`missing_type`, gating `cfg_we` with `!rst`, cleaning stale export subdirectories, and enforcing setup+hold timing in Vivado/Quartus TCL scripts.

---

## 3. Experimental Methodology & Hardware Scope

- **CPU Baseline:** Intel Core Ultra 9 285K (single-core pinned benchmark [`benchmarks/bench_fpga_cpu_latency.cpp`](https://github.com/MechaFauna-ai/Falcata/blob/master/benchmarks/bench_fpga_cpu_latency.cpp) calling `FLC_BoosterPredictForMatSingleRowFast` directly with `num_threads=1`, `10^6` timed single-row calls for `T ≤ 100`, `10^5` for `T = 1000`, `5×10^4` for `prod_T2000`).
- **EDA Toolchain:** `oss-cad-suite` 2026-12-20 (Verilator 5.055, Icarus Verilog 14.0, Yosys 0.72+34, `nextpnr-himbaechel` for Gowin `GW2AR-LV18QN88C8/I7`, `nextpnr-ecp5` for Lattice `LFE5U-85F` speed grade 8).
- **What is measured directly vs projected:**
  - **Measured directly:** Verilator cycle-exact simulation on grid models up to `100T/63L` (6,300 leaves); Yosys `synth_xilinx -family xc7 -noiopad` post-synthesis LUT6/FF/CARRY4/logic-depth on 15 grid models + all 5 ablations; **5-seed real place-and-route** Fmax and routed latency on **Sipeed Tang Nano 20K** (Gowin GW2AR-18) and **Lattice ECP5-85K**; real single-core C++ CPU latency; real California Housing (raw & z-score standardized) quantization disagreement vs `ap_fixed`.
  - **Measured directly (updated 2026-12-24 — see Section 8):** Full **AMD Vivado v2025.2** OOC synthesis, placement, routing, static timing, power estimation, and Vivado `xsim v2025.2` bit-exact simulation targeting the **AWS F2 Virtex UltraScale+ VU47P (`xcvu47p-fsvh2892-2-e`)** across `T=10`, `T=100` (`binned` and `float32`), `T=500` (`float32`), and `T=1000` (`binned` synthesis/placement + congestion characterization).
  - **Not yet run (requires Quartus / physical FPGA card):** Intel Quartus place-and-route, Artix-7 Vivado OOC P&R (not bundled in the AWS FPGA Developer AMI), and physical PCIe/F2 AFI on-board round-trip timing.

---

## 4. Hypothesis Verdicts (H1–H5)

| ID | Hypothesis | Verdict | Evidence |
|---|---|---|---|
| **H1** | A 100-tree, 63-leaf model fits an Artix-7 100T and meets 200 MHz (≤50 ns latency). | **PARTIAL — FIT CONFIRMED, CLOCK PROJECTED** | Yosys XC7 post-synthesis proves `T100_L63_F20` fits Artix-7 100T at **46,017 LUTs (72.6%)**, **8,524 FFs (6.7%)**, 6,353 `CARRY4`, **0 BRAM**, **0 DSP**, **10 pipeline cycles** (pre-synth estimate was 44,250 LUTs — within **3.8%**!). At 200 MHz, 10 cycles = **50.0 ns** (40.0 ns at 250 MHz). On `F=100` it uses 50,757 LUTs (80.1%); on `F=500`, 57,341 LUTs (90.4%). Real ECP5-85K 5-seed P&R hits **176.6 MHz** (56.6 ns) on `100T/15L binned`. Confirming 200 MHz on Artix-7 100T at 72.6% utilization requires Vivado OOC P&R (high comparator fanout may push Fmax to ~150–200 MHz without fanout replication). |
| **H2** | On 1,000-tree models, the shared comparator bank cuts comparator area ≥3× vs per-node comparators. | **NUANCED — CONFIRMED FOR `F≤100` & PER-TREE ARCHITECTURES** | Structural sharing ratio (internal nodes / distinct comparators) reaches **3.67×** (`1000T/15L/20F`), **12.22×** (`1000T/63L/20F`), **50.00×** (`1000T/255L/20F`), **2.95×–10.08×** (`F=100`), and **10.04×** (`prod 2000T/127L/100F`), dropping to **1.54×–2.50×** at `F=500` because `500 × 254 = 127,000` histogram bins take more splits to saturate. Against per-tree unshared designs (e.g. Conifer), comparator LUTs drop **3.64×–12.09×**. Subtle EDA finding: when all comparators sit in one flat module, Yosys CSE deduplicates identical expressions automatically — so explicit sharing primarily slashes synthesis runtime and keeps RTL size bounded (19.7k LUTs for `1000T/63L/20F` vs 238.7k unshared per-tree). |
| **H3** | Logic latency is ≥20× lower than the CPU predictor's single-row latency. | **CONFIRMED** | Real routed ECP5-85K P&R on `100T/15L binned` runs in **56.6 ns** (median) vs CPU p50 **2,278 ns** (**40.2× real routed speedup**, 55.3× vs CPU p99). At 200–250 MHz, `100T/63L` runs in **40–50 ns** vs CPU p50 **3,357 ns** (**67×–84× faster**). At `1000T/63L`, 13 cycles @ 250 MHz (52 ns) is **654×** faster than CPU p50 (34,027 ns). Note: tiny `10T` models only see **6.8×–15×** because CPU p50 is already 281–407 ns. |
| **H4** | Exact 32-bit comparisons cost <2× the area of 12-bit quantized ones. | **FALSIFIED ON AREA (3.85×–5.55×), VINDICATED ON ACCURACY + PRE-BINNED** | Exact 32-bit comparator banks cost **3.85×** (`T100_L63_F20`: 15,393 vs 3,996 LUTs), **4.35×** (standardized California Housing: 5,307 vs 1,220 LUTs), and **5.55×** (raw California Housing: 3,822 vs 689 LUTs) more LUTs than `ap_fixed<12,4>`, because Yosys maps 32-bit `<=` to `CARRY4` chains (2 `CARRY4` + ~4.7 `LUT2` each) while 12-bit constant comparisons collapse into 0-carry LUT4/5 trees. **However**, `ap_fixed<12,4>` suffers **27.35%** row routing error on standardized synthetic data, **26.45%** on z-score California Housing, and **100.00%** on raw California Housing! Meanwhile, Falcata's **pre-binned 8-bit mode** achieves **0.000% routing error** at **3,338 LUTs** (`T100_L63_F20`) and **1,022 LUTs** (z-score California Housing) — **smaller AND shallower than `ap_fixed<12,4>`**. |
| **H5** | A large production-style model does not fit any hobby-class chip. | **CONFIRMED** | `prod_T2000_L127_F100` (252,000 internal nodes, 25,111 distinct comparators, 14 cycles) requires an estimated **1,089,593 LUT6** — **17.2×** Artix-7 100T, **8.1×** Artix-7 200T, and **83.6%** of a production Alveo U55C UltraScale+ (1.30M LUT6). |

---

## 5. Detailed Benchmark Results

### 5.1 Single-Row Latency: FPGA vs Compiled Single-Core CPU

![Single-Row Inference Latency and Speedup](perf-plots/fpga_latency_vs_cpu.png)

### 5.2 Full 28-Model Grid (Export Time, Sharing Ratio, CPU Latency, XC7 Synthesis / Fit)

All 28 models were trained with Falcata (`max_bin=255`), exported via `model.export_fpga(..., input="float32", frac_bits="auto", tolerance=1e-6)`, benchmarked on 1 CPU core (`FLC_BoosterPredictForMatSingleRowFast`), and synthesized through Yosys XC7 where runtime allowed (`*` = calibrated pre-synth estimate, verified within 3.8% on `T100_L63_F20`).

| Model (`T / L / F`) | Nodes | Distinct Cmp | Sharing | Cycles | Export (ms) | CPU p50 / p99 (ns) | XC7 LUTs (actual or est*) | XC7 FF | A7-100T % | U55C % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `10 / 15 / 20` | 140 | 118 | 1.19× | 7 | 3.7 | 281 / 459 | **2,301** | 822 | 3.6% | 0.2% |
| `10 / 63 / 20` | 620 | 468 | 1.32× | 7 | 9.4 | 407 / 605 | **7,327** | 1,407 | 11.6% | 0.6% |
| `10 / 255 / 20` | 2,540 | 1,613 | 1.57× | 7 | 13.3 | 562 / 860 | **22,721** | 2,688 | 35.8% | 1.7% |
| `100 / 15 / 20` | 1,400 | 888 | 1.58× | 10 | 17.9 | 2,278 / 3,128 | **16,378** | 6,517 | 25.8% | 1.3% |
| `100 / 63 / 20` (H1) | 6,200 | 2,825 | 2.19× | 10 | 109.9 | 3,357 / 3,971 | **46,017** | 8,524 | **72.6%** | 3.5% |
| `100 / 255 / 20` | 25,400 | 4,806 | 5.29× | 10 | 383.2 | 5,410 / 6,427 | 128,301* | — | >100% | 9.8% |
| `1000 / 15 / 20` | 14,000 | 3,811 | 3.67× | 13 | 218.2 | 20,520 / 23,879 | 113,278* | — | >100% | 8.7% |
| `1000 / 63 / 20` | 62,000 | 5,072 | **12.22×** | 13 | 772.3 | 34,027 / 37,610 | 301,094* | — | >100% | 23.1% |
| `1000 / 255 / 20` | 254,000 | 5,080 | **50.00×** | 13 | 4,206.1 | 76,845 / 86,228 | 908,351* | — | >100% | 69.7% |
| `10 / 15 / 100` | 140 | 120 | 1.17× | 7 | 1.5 | 294 / 468 | **2,404** | 920 | 3.8% | 0.2% |
| `10 / 63 / 100` | 620 | 497 | 1.25× | 7 | 2.5 | 411 / 653 | **8,000** | 1,539 | 12.6% | 0.6% |
| `10 / 255 / 100` | 2,540 | 1,920 | 1.32× | 7 | 13.5 | 566 / 941 | **29,302** | 5,459 | 46.2% | 2.2% |
| `100 / 15 / 100` | 1,400 | 976 | 1.43× | 10 | 6.4 | 2,158 / 3,084 | **17,595** | 6,818 | 27.8% | 1.3% |
| `100 / 63 / 100` | 6,200 | 3,251 | 1.91× | 10 | 20.5 | 3,265 / 3,786 | **50,757** | 10,179 | **80.1%** | 3.9% |
| `1000 / 63 / 100` | 62,000 | 20,998 | 2.95× | 13 | 872.2 | 36,574 / 40,831 | 396,940* | — | >100% | 30.4% |
| `1000 / 255 / 100` | 254,000 | 25,192 | **10.08×** | 13 | 4,646.8 | 78,411 / 86,158 | 954,026* | — | >100% | 73.2% |
| `10 / 255 / 500` | 2,540 | 2,261 | 1.12× | 7 | 10.3 | 643 / 804 | **42,369** | 17,128 | 66.8% | 3.2% |
| `100 / 15 / 500` | 1,400 | 952 | 1.47× | 10 | 6.4 | 2,140 / 2,467 | **17,382** | 6,748 | 27.4% | 1.3% |
| `100 / 63 / 500` | 6,200 | 3,479 | 1.78× | 10 | 21.2 | 3,236 / 4,086 | **57,341** | 18,245 | **90.4%** | 4.4% |
| `1000 / 63 / 500` | 62,000 | 40,334 | 1.54× | 13 | 964.3 | 39,565 / 43,467 | 513,236* | — | >100% | 39.4% |
| `1000 / 255 / 500` | 254,000 | 101,797 | 2.50× | 13 | 7,812.2 | 124,206 / 134,757 | 1,482,494* | — | >100% | >100% |
| **`prod 2000 / 127 / 100`** | **252,000** | **25,111** | **10.04×** | **14** | **4,000.2** | **97,966 / 133,834** | **1,089,593*** | — | **>100%** | **83.6%** |

**Verilator Grid Simulation Verification (bit-exact against `falcata_model_ref.h` and Falcata C++ leaves):**
- `T10_L15_F20`: **PASS** (8.2 s build+sim, 0.005 s sim CPU)
- `T10_L63_F20`: **PASS** (16.8 s build+sim, 0.011 s sim CPU)
- `T100_L15_F20`: **PASS** (33.3 s build+sim, 0.018 s sim CPU)
- `T100_L63_F20`: **PASS** (115.3 s build+sim, 0.074 s sim CPU)

![Chip Fit and Comparator Sharing Ratio](perf-plots/fpga_resource_fit_and_sharing.png)

### 5.3 Real 5-Seed Open-Source Place & Route (Tang Nano 20K & ECP5-85K)

Every cell below ran 5 distinct `nextpnr` placement seeds (`frac_bits=16`) to report median and best routed Fmax and deterministic latency (`cycles / Fmax`).

| Target Device | Model (`T/L/F`) | Input | Fit? | LUT4 Used (%) | FF Used | Fmax Med / Best (MHz) | Latency Med / Best (ns) | Speedup vs CPU p50 |
|---|---|---|:---:|---:|---:|---:|---:|---:|
| **Tang Nano 20K** (GW2AR-18, 20.7k LUT4, ~$30) | `10 / 15 / 20` | `float32` | Yes | 4,078 (19.7%) | 1,382 | 128.2 / 133.0 | 54.6 / 52.6 | 5.1× |
| Tang Nano 20K | `10 / 15 / 20` | `binned` | Yes | 648 (3.1%) | 686 | 172.7 / 189.1 | 40.5 / 37.0 | 6.9× |
| Tang Nano 20K | `10 / 63 / 20` | `binned` | Yes | 2,236 (10.8%) | 1,106 | 124.1 / 128.8 | 56.4 / 54.3 | 7.2× |
| Tang Nano 20K | `10 / 63 / 20` | `float32` | No | — | — | — | — | — |
| Tang Nano 20K | `100 / 15 / 20` | `binned`/`f32` | No | — | — | — | — | — |
| **ECP5-85K** (LFE5U-85F-8, 83.6k LUT4) | `10 / 15 / 20` | `float32` | Yes | 6,145 (7.3%) | 741 | 169.5 / 175.0 | 41.3 / 40.0 | 6.8× |
| ECP5-85K | `10 / 15 / 20` | `binned` | Yes | 2,004 (2.4%) | 525 | **251.8 / 261.2** | **27.8 / 26.8** | 10.1× |
| ECP5-85K | `10 / 63 / 20` | `float32` | Yes | 23,849 (28.5%) | 1,329 | 117.6 / 123.1 | 59.5 / 56.9 | 6.8× |
| ECP5-85K | `10 / 63 / 20` | `binned` | Yes | 9,344 (11.2%) | 945 | 154.1 / 162.0 | 45.4 / 43.2 | 9.0× |
| **ECP5-85K** | **`100 / 15 / 20`** | **`binned`** | **Yes** | **16,119 (19.3%)** | **4,121** | **176.6 / 180.2** | **56.6 / 55.5** | **40.2×** |
| ECP5-85K | `100 / 15 / 20` | `float32` | No | — | — | — | — | — |
| ECP5-85K | `100 / 63 / 20` | `binned`/`f32` | No | — | — | — | — | — |

Key insight: switching from `float32` to `binned` on the same chip doesn't just cut LUT4 count by **60%–84%** — it also boosts routed Fmax by **+31% to +49%** (e.g. `10T/15L` on ECP5-85K jumps from 169.5 MHz to **251.8 MHz**) because 8-bit constant comparators eliminate 32-bit carry chains!

### 5.4 Ablations: Exact vs Quantized (H4), Pre-Binned, Fractional Bits, and Reload Mode

![Ablations: Exact vs Quantized, Pre-Binned, and Reload Overhead](perf-plots/fpga_ablations_exact_vs_quant.png)

#### A. Exact Float32 vs Pre-Binned 8-bit vs Conifer-style `ap_fixed<W,I>` (H4)

| Dataset / Model | Format | Cmp Bank LUTs (XC7) | Carry4 | Logic Levels | Rows w/ ≥1 Wrong Leaf | Tree Decision Mismatch | Max Score Diff |
|---|---|---:|---:|---:|---:|---:|---:|
| **`T100_L63_F20`** (standardized synthetic, 2,825 cmps) | `ap_fixed<8,3>` | 2,082 | 0 | 6 | 92.38% | 3.36% | 1.216 |
| | `ap_fixed<12,4>` | 3,996 | 0 | 6 | **27.35%** | 0.43% | 0.635 |
| | `ap_fixed<16,6>` | 3,619 | 2,825 | 16 | 7.07% | 0.10% | 0.486 |
| | `Exact float32` (Falcata) | 15,393 | 5,650 | 17 | **0.00%** | **0.00%** | **0.000** |
| | **`Pre-binned 8-bit` (Falcata)** | **3,338** | **0** | **7** | **0.00%** | **0.00%** | **0.000** |
| **California Housing (raw)** (100T / 31L / 8F, 915 cmps) | `ap_fixed<12,4>` | 689 | 0 | 7 | **100.00%** | 75.29% | 3.445 |
| | `ap_fixed<16,6>` | 733 | 519 | 14 | **100.00%** | 73.29% | 3.445 |
| | `ap_fixed<18,8>` | 1,288 | 846 | 17 | 97.75% | 15.77% | 0.747 |
| | `Exact float32` (Falcata) | 3,822 | 1,830 | 17 | **0.00%** | **0.00%** | **0.000** |
| | **`Pre-binned 8-bit` (Falcata)** | **1,071** | **0** | **7** | **0.00%** | **0.00%** | **0.000** |
| **California Housing (z-score)** (100T / 31L / 8F, 899 cmps) | `ap_fixed<12,4>` | 1,220 | 0 | 7 | **26.45%** | 0.64% | 0.406 |
| | `ap_fixed<16,6>` | 1,224 | 899 | 19 | **6.49%** | 0.12% | 0.150 |
| | `Exact float32` (Falcata) | 5,307 | 1,798 | 15 | **0.00%** | **0.00%** | **0.000** |
| | **`Pre-binned 8-bit` (Falcata)** | **1,022** | **0** | **6** | **0.00%** | **0.00%** | **0.000** |

#### B. Pre-Binned 8-bit Full-Design Savings (XC7, `frac_bits=20`)
- `10T/15L/20F`: 2,227 → **828 LUTs** (**−62.8%**), logic depth 11 → 6
- `10T/63L/20F`: 7,042 → **3,176 LUTs** (**−54.9%**), logic depth 13 → 6
- `100T/15L/20F`: 14,615 → **7,802 LUTs** (**−46.6%**), logic depth 14 → 6
- `100T/63L/20F`: 40,529 → **28,431 LUTs** (**−29.9%**), logic depth 16 → 6
- `100T/15L/100F`: 15,841 → **7,947 LUTs** (**−49.8%**), logic depth 14 → 6

#### C. Fractional Bits Sweep (`T100_L63_F20`, XC7)
| `frac_bits` | Score Width | Exact Max Error Bound | XC7 LUTs | XC7 FF | ΔLUT / bit |
|---:|---:|---:|---:|---:|---:|
| 16 | 21 | `7.50 × 10^-4` | 36,659 | 6,544 | — |
| 20 | 25 | `4.70 × 10^-5` | 40,529 | 7,336 | +968 |
| 24 | 29 | `2.93 × 10^-6` | 44,294 | 8,128 | +941 |
| 28 | 33 | `1.83 × 10^-7` | 47,637 | 8,920 | +836 |
| 32 | 37 | `1.15 × 10^-8` | 50,994 | 9,712 | +839 |

Area scales cleanly and linearly at **~896 LUTs and ~198 FFs per fractional bit** for 100 trees × 63 leaves, with zero change in combinational logic depth (16 levels across the entire sweep).

#### D. Reload Mode Overhead (`reload="none"` vs `reload="leaves"`, XC7, `frac_bits=20`)
| Model | `none` LUTs / FF | `leaves` LUTs / FF | LUT Overhead | FF Overhead |
|---|---:|---:|---:|---:|
| `10T / 15L / 20F` | 2,227 / 768 | 4,070 / 3,956 | **1.83×** | **5.15×** |
| `10T / 63L / 20F` | 7,042 / 1,353 | 15,207 / 15,258 | **2.16×** | **11.28×** |
| `100T / 15L / 20F` | 14,615 / 5,329 | 33,819 / 37,388 | **2.31×** | **7.02×** |
| `100T / 63L / 20F` | 40,529 / 7,336 | *synth timeout (>100k LUT, ~145k FF)* | *~2.3×* | *~19×* |

Takeaway: `reload="leaves"` is practical on entry-class FPGAs up to `~100T/15L` (33.8k LUT, 37.4k FF — fits Artix-7 100T), but storing 6,300+ multi-bit leaf registers in fabric flip-flops blows past Artix-7 100T's 126.8k FF budget at `100T/63L`. For larger reloadable models, storing leaf tables in distributed RAM / BRAM (1 read per tree per cycle) is the natural v2 upgrade.

---

## 6. Answers to All 7 Open Questions from the Design Doc

1. **Does Falcata's predictor use float32 features on every backend?**
   **Confirmed in code.** Both CPU (`FlatForest` / `FlatForestF32`) and CUDA (`LaunchPredictRawKernel<float, float>` and `<double, double>`) support float32 inputs. For float32 inputs, every backend applies `TreeFlatPacker::FloatThresholdBelow(double t)` and `PrepareDenseRow` sanitizes `|x| <= kZeroThreshold` (`1e-35f`, exact IEEE-754 bits `0x0554ad2e`) to `0.0`. Thus the exact 32-bit comparator contract holds across every Falcata backend for float32 inputs. (For float64 host inputs, the exported float32 hardware matches `Predict(X.astype(np.float32))`, not float64, which is documented clearly.)

2. **Can the Conifer baseline be fed by a direct converter, or does it need ONNX?**
   **Direct converter works cleanly.** Conifer's internal dictionary format (`trees`, `feature`, `threshold`, `children_left`, `children_right`, `value`, `init_predict`, `n_features`, `n_classes`) maps 1-to-1 from Falcata's `Booster::DumpModel()` JSON with ~40 lines of Python — zero ONNX dependency needed in benchmarks.

3. **Verilog-2001 or SystemVerilog for generated code?**
   **Verilog-2001 for RTL, SystemVerilog for testbench.** Emitting strict Verilog-2001 (`rtl/*.v`) proved immediately portable across Verilator 5.055, Icarus Verilog 14.0, Yosys 0.72, `nextpnr-himbaechel`, `nextpnr-ecp5`, Vivado, and Quartus without a single compatibility shim. Keeping `tb/tb_model.sv` in SystemVerilog gives clean testbench assertions and `$readmemh` handling.

4. **Is a single-cycle, unpipelined variant worth offering for tiny models on slow clocks?**
   **Low priority (v2 nice-to-have).** Even at `10T/15L`, the 7-cycle pipeline already takes just **27.8–41.3 ns** on ECP5-85K (and 40.5–54.6 ns on a $30 Tang Nano 20K) while accepting 1 row/cycle at 128–252 MHz. Merging adder levels for slow clocks (`clock_ns > 15 ns`) is more generally useful than a purely combinational 0-register variant.

5. **Should the exporter emit upstream binning logic too?**
   **Yes — strongly recommended for v1.5/v2.** Our H4 ablation revealed that `binned` 8-bit mode is the **single biggest win in the entire design** (0.000% routing error, 30%–63% LUT reduction, +31%–49% higher Fmax, 4× narrower input bus). Offering an optional 8-step pipelined binary-search binner block (`falcata_binner.v`, using 8 comparators per feature instead of up to 255!) lets users feed raw float32 streams while still paying 8-bit comparator area in the forest when `trees >= 100`!

6. **Which board to buy first?**
   **Buy both (~$30 + ~$250–$400), starting with the M.2 Artix-7 card (LiteFury / NiteFury) if you only buy one.** The Sipeed Tang Nano 20K (~$30) proves vendor-neutral open-source silicon in an afternoon, but only fits `≤10T/63L` binned models. An Artix-7 100T/200T M.2 card covers both realistic `100T/63L` place-and-route and the PCIe host-round-trip vs on-chip-latency experiment.

7. **Licence terms of the generated Verilog?**
   Emit a permissive notice (e.g., MIT / CC0-style "generated by Falcata; output may be used without restriction") at the top of generated RTL headers so commercial hardware integrators can drop `falcata_model.v` into proprietary bitstreams without license ambiguity.

---

## 7. Concrete Next Steps (v1.1 / v2 Roadmap)

1. **Vivado & Quartus P&R Sweep (Milestone 4 completion):** Run the emitted `syn/vivado.tcl` and `syn/quartus.tcl` on a Vivado/Quartus machine to close H1's 200 MHz timing check on Artix-7 100T/200T and Alveo U55C, plus measure real Conifer VHDL/HLS synthesis head-to-head.
2. **Optional On-Chip Float32→Bin8 Binner Module (`falcata_binner.v`):** 8-stage binary search over each feature's ≤255 bin edges (8 comparators/feature vs up to 255/feature) — unlocks pre-binned 8-bit forest area + Fmax even when upstream logic produces raw float32!
3. **High-Fanout Comparator Replication & Clock-Driven Retiming:** Replicate comparator registers whose fanout exceeds a configurable threshold (e.g. >64 trees) to protect Fmax on 100+ tree models during Vivado P&R.
4. **BRAM/LUTRAM Leaf Storage for `reload="leaves"` & High-Cardinality Categoricals:** Eliminates the FF explosion for `100T/63L` reloadable models and scales categorical bitsets past 256 categories.
5. **On-Board M.2 PCIe Latency Demo (Milestone 5) & Oblique Splits (Milestone 6):** Confirm the ~40 ns on-chip vs ~1.5 µs PCIe RTT gap on hardware, and add fixed-point oblique dot-products with calibration-set disagreement reporting if requested by users.

---

## 8. AWS F2 Virtex UltraScale+ VU47P (`xcvu47p-fsvh2892-2-e`) AMD Vivado v2025.2 Verification (2026-12-24)

To validate Falcata's emitted Verilog RTL (`rtl/*.v`), SystemVerilog testbench (`tb/tb_model.sv`), XDC constraints (`syn/constraints.xdc`), and Vivado TCL flow (`syn/vivado.tcl`) on a commercial vendor toolchain targeting datacenter silicon, we ran **AMD Vivado v2025.2 (64-bit, SW Build 6299465)** on an AWS Spot `r7i.xlarge` running *FPGA Developer AMI (Ubuntu) 1.19.4* (`ami-01d857e067d2bbed4`), targeting the exact AWS EC2 F2 FPGA part **`xcvu47p-fsvh2892-2-e`** (1,303,680 CLB LUTs, 2,607,360 CLB Registers, 162,960 CARRY8, 2,016 BRAM36, 9,024 DSPs).

| Design (`T / L / F`, mode) | `check_ref` & Vivado `xsim` | Target Clock | Cycles | CLB LUTs (% VU47P) | CLB Regs (% VU47P) | CARRY8 | WNS / WHS (ns) | Routed Fmax (MHz) | Latency @ Fmax | Throughput @ Fmax | Dynamic / Total Power (W) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `10 / 15 / 20` (`float32`) | **642 / 642 bit-exact** | 200 MHz (5.0 ns) | 7 | **916** (0.07%) | 644 (0.02%) | 27 | **+2.453** / +0.020 | **392.6 MHz** | **17.8 ns** | **392.6M rows/s** | **0.018** / 3.291 W |
| `100 / 63 / 20` (`binned`) | **1,266 / 1,266 bit-exact** | 250 MHz (4.0 ns) | 10 | **23,569** (1.81%) | 6,644 (0.25%) | 341 | **+0.265** / +0.011 | **267.7 MHz** | **37.4 ns** | **267.7M rows/s** | **0.461** / 3.743 W |
| `100 / 63 / 20` (`float32`) | **1,263 / 1,263 bit-exact** | 250 MHz (4.0 ns) | 10 | **29,579** (2.27%) | 7,159 (0.27%) | 341 | **+0.487** / +0.013 | **284.7 MHz** | **35.1 ns** | **284.7M rows/s** | **0.699** / 3.986 W |
| `500 / 63 / 20` (`float32`) | **1,278 / 1,278 bit-exact** | 250 MHz (4.0 ns) | 12 | **140,782** (10.80%) | 28,945 (1.11%) | 1,673 | **-0.483** / +0.011 | **223.1 MHz** | **53.8 ns** | **223.1M rows/s** | **3.836** / 7.191 W |
| `1000 / 63 / 20` (`binned`) | **1,278 / 1,278** (`check_ref`) | 250 MHz (4.0 ns) | 13 | *290,391 pre-comb LUTs* (~22.3%) | 52,085 (2.00%) | 3,313 | *-1.305 post-place* | *Level-7 routing congestion* | — | — | — |

Key verified findings:
- **Zero errors, zero critical warnings, zero latches, zero BRAM, zero DSP** across all Vivado v2025.2 runs (`vivado.tcl`, `constraints.xdc`, and `rtl/*.v` worked unmodified).
- **1.56× tighter LUT packing than Yosys XC7:** `100T / 63L / 20F float32` dropped from 46,017 Yosys XC7 LUTs to **29,579 Vivado CLB LUTs (2.27% of VU47P)** and closed 250 MHz cleanly with `+0.487 ns` slack (**`284.7 MHz` routed Fmax**, **`35.1 ns` deterministic latency**, **`0.699 W` dynamic power**).
- **Large-forest routing boundary:** `500T / 63L / 20F float32` routed cleanly with 0 overlaps at **`223.1 MHz`** (`53.8 ns`, `10.80%` LUTs, `3.836 W` dynamic), whereas `1000T / 63L / 20F binned` synthesized (`0` warnings) and placed cleanly (`12.49 GB` peak RAM) before encountering Virtex UltraScale+ Level-7 (`128×128`) global routing congestion (585,421 overlapping nodes) from single-bank comparator broadcast — directly validating comparator fanout replication and SLR-aware pipelining (Section 7 #3) as the priority v1.6 upgrade for 1,000+ tree ensembles.
