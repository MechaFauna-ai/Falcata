# Falcata FPGA export: design doc

*Dec 20, 2026 · @Max Buckley*

## Summary

FPGA export adds one function to Falcata: it walks a trained model and writes synthesisable Verilog for it, together with a testbench and a software reference that the hardware must match bit for bit.

Nothing runs downstream of the C++ at inference time. The exporter is a code generator. Every distinct split becomes a comparator, every tree becomes a small block of logic that selects one leaf, and an adder tree sums the leaves. A vendor tool then turns the Verilog into a bitstream for one specific chip.

The result is a fully pipelined predictor that accepts one row per clock cycle and answers a fixed number of cycles later, with no jitter. The expected latency is tens of nanoseconds, against roughly a microsecond for a compiled predictor on a CPU core. Both figures are hypotheses the evaluation measures.

Two design decisions carry the document:

- **Comparisons are exact.** IEEE-754 floats order like integers after a sign fix-up, so a split can be evaluated on the raw feature bits with no quantisation of features or thresholds.
- **Comparators are shared.** A histogram-trained model has at most 255 distinct thresholds per feature, however many trees it has. The hardware builds one comparator per distinct `(feature, threshold)` pair and every tree reads from that shared bank.

The speed-up only matters when the whole path from input to decision stays on the chip. If a row has to cross PCIe from a host and back, that hop costs more than the model.

## Goals and non-goals

### Goals

- Export any supported Falcata model to plain, vendor-neutral Verilog with one call from Python or the C ABI.
- Make the hardware bit-exact against a software reference that ships in the same export, and state precisely how that reference relates to Falcata’s normal predictor.
- Emit everything needed to check the design without owning a board: testbench, test vectors, and run scripts for an open-source simulator.
- Emit build scripts for both major vendor flows and one open-source flow, so resource use and timing can be read from place and route.
- Report, before any vendor tool runs, the comparator count, adder count, pipeline depth and an estimated resource footprint.
- Offer a reload path, so that a retrained model of the same shape can be loaded without rebuilding the bitstream.

### Non-goals

- Training on an FPGA.
- Network ingress, feed handlers, order entry or any other logic around the model. The export is a block that others wire into a larger design.
- A host driver or PCIe runtime in the first version. A minimal one is built only for the on-board measurement in the evaluation.
- High-level synthesis. The exporter writes register-transfer-level Verilog directly, with no C-to-hardware tool in the flow.
- ASIC targets.

## How it fits together

The exporter is a new back end on Falcata’s existing model representation. It reads the same in-memory trees the C++ predictor reads and writes a directory of text files. Falcata gains no runtime dependency on any FPGA tool.

```
Trained Falcata model (in-memory trees)
   │
   ▼  falcata_export_fpga() / model.export_fpga()
Export directory
   ├── rtl/   ──► Verilator / Icarus Verilog (simulation vs ref/)
   ├── ref/   ──► Bit-exact C++ reference header
   ├── tb/    ──► SystemVerilog testbench + edge-case vectors
   └── syn/   ──► Vivado / Quartus / Yosys+nextpnr (place & route -> bitstream)
```

The flow has two checks that need no hardware. Simulation proves the logic matches the software reference. Place and route, run in the vendor’s free tool, reports how much of a given chip the model uses and the clock it can meet. Only the on-board measurement needs a physical card.

**Prior art.** Conifer is the established open-source tool for this job. It converts models from scikit-learn, XGBoost, ONNX, TMVA and Yggdrasil Decision Forests, and emits Xilinx HLS projects, hand-pipelined VHDL, or a reloadable core it calls the Forest Processing Unit. Its architecture, evaluating all trees in parallel and summing with a balanced adder tree, is described in Summers et al. and is the starting point here. Falcata dropped its ONNX dependency, so a Falcata model has no ready route into Conifer.

A native exporter is justified by four things that route does not give:

- **Exact comparisons.** Conifer quantises features and thresholds to a fixed-point type the user picks, such as `ap_fixed<12,4>`, so decisions can differ from the trained model. This design compares raw float bits and cannot differ.
- **A shared comparator bank.** Exploits the bounded number of distinct thresholds in a histogram-trained model.
- **Falcata-specific splits.** Oblique splits, categorical bitset splits and learned missing-value directions have no clean path through a generic interchange format.
- **No vendor lock-in in the generated code.** Plain Verilog, with scripts for AMD, Altera and an open-source flow.

## Hardware architecture

The generated design is a feed-forward pipeline of four stages with a register after each, so its latency is a fixed number of clock cycles and it accepts a new row every cycle.

1. **Input register.** `F` features, each as 32 raw float bits, or as 8-bit bin indices in pre-binned mode.
2. **Comparator bank.** One comparator per distinct `(feature, threshold)` pair in the whole model. Each outputs one bit: is the feature at or below this threshold. Every comparator works against a constant, which synthesis reduces to a few lookup tables.
3. **Leaf select, one block per tree.** A leaf is reached when every decision on its path went the right way, so each leaf’s indicator is an AND of comparator bits or their complements. Exactly one indicator per tree is high. Leaf values are constants, so each bit of the tree’s output is an OR over the indicators of the leaves that have that bit set.
4. **Adder tree.** A balanced tree of adders sums the `T` tree outputs, with a register after every level.

**Latency.** The cycle count is `3 + ceil(log2(T))`. A 100-tree model is 10 cycles. At a 250 MHz clock that is 40 ns. This is arithmetic on an assumed clock; the clock each chip can actually meet comes from place and route.

**Why share comparators.** Histogram training picks thresholds from at most 255 bin boundaries per feature. A model with 1,000 trees and 60,000 internal nodes on 50 features therefore has at most 12,750 distinct comparisons, and usually far fewer. Building one comparator per node would repeat the same comparison many times over.

**Only real nodes are built.** Leaf-wise growth gives unbalanced trees. The generator emits logic for the nodes that exist, not for a complete tree of the maximum depth, so cost grows with the number of leaves and not exponentially with depth.

**Pre-binned mode.** If the upstream logic can supply bin indices, comparators shrink from 32 bits to 8. The bin edges are the model’s own, exported alongside the design, so binning upstream is exact.

**Output.** The raw score in fixed point. The link function is left to the consumer: a sigmoid is monotonic, so thresholding the raw score gives the same decision without building a sigmoid in logic.

**Clock target.** The export takes a target clock period. For a slow target the generator can merge adder levels into one cycle to cut latency; for a fast one it can split wide comparators and deep path ANDs across two cycles.

## Numerics and the bit-exact contract

Tree routing is exact and only the final sum is approximated, with a bound computed at export time.

**Exact comparisons on float bits.** For non-negative IEEE-754 floats, a larger value has a larger bit pattern read as an integer. Negative floats run the other way. So one fix-up — flip the sign bit of non-negatives and invert every bit of negatives — turns float ordering into unsigned integer ordering. The fix-up is applied to thresholds at export time, since they are constants, and to each feature once in logic, shared by all of that feature’s comparators. Two details:

- A threshold of negative zero is exported as positive zero, so that the two zeros compare as equal, as they do in floating point.
- NaN never reaches a comparator. It is detected from the exponent and mantissa bits and handled by the missing-value logic.

**Thresholds stored as doubles.** With float32 features, the test `x <= t` for a double `t` gives the same answer as `x <= t'`, where `t'` is the largest float32 not above `t`. The exporter rounds each threshold down to float32 once. This assumes the predictor’s inputs are float32, which Falcata uses because double precision is slow on much GPU hardware.

**Leaf sums in fixed point.** Leaf values are rounded to a signed fixed-point format with `f` fractional bits. The integer width is set from the exact worst-case sum over trees, so overflow is impossible by construction. The software predictor sums doubles, so the two can differ in the last bits.

**The contract, in three parts:**

1. The hardware output equals the exported fixed-point reference on every input, bit for bit.
2. Every tree reaches the same leaf in hardware as in Falcata’s predictor, on every input.
3. The fixed-point score differs from Falcata’s double score by at most `T * 2^-(f+1)`, plus double rounding. For 1,000 trees and `f = 24` that is about `3 x 10^-5`. The exporter prints the bound, and an auto setting picks `f` to meet a requested tolerance.

**The reference.** A single C++ header generated with the design. It evaluates the model with the same integer arithmetic as the hardware and is what the testbench vectors are produced from. Anyone can link it to see exactly what the chip will output for their inputs.

## Model feature coverage

Everything except oblique splits maps to hardware with exact routing and ships in the first version.

| Model feature | Hardware mapping | Cost | Version |
| :--- | :--- | :--- | :---: |
| Axis-aligned numeric split | One shared comparator per distinct threshold | A few lookup tables each | 1 |
| Missing value with learned default direction | NaN detector per feature; each node’s decision bit is overridden by its default direction when the flag is set | One detector per feature, one gate per node | 1 |
| Categorical bitset split | The category id indexes a constant bit table | Lookup tables for small cardinality, block RAM for large | 1 |
| Regression and binary classification | One adder tree | Linear in trees | 1 |
| Multiclass | One adder tree per class, optional argmax | Multiplies adders by the class count | 1 |
| Random forest | Same logic; the averaging factor is folded into the leaf constants at export | None extra | 1 |
| Merged ensemble of several models | More trees over one comparator bank | Sub-linear, since thresholds repeat across members | 1 |
| Oblique split | Fixed-point dot product of `k` features with constant weights, then one comparison | `k` constant multipliers and an adder per node | 2 |

Oblique splits are the hard case. A floating-point dot product cannot be reproduced exactly in fixed point, so part 2 of the contract weakens: hardware routing matches the fixed-point reference, and a row lying very close to a split’s hyperplane can go the other way from Falcata’s float predictor. The exporter will measure that disagreement rate on a calibration set and report it. Constant multipliers can be built from shifts and adds, so sparse oblique splits with small `k` need no dedicated multiplier blocks. Whether oblique models are worth their area on a chip is a question for the evaluation.

**Refused, with a clear error.** Any model feature the exporter does not recognise. It never silently drops a feature and emits a design that computes something else.

## Interfaces

One call writes a self-contained directory; the generated block has six ports.

### Exporter call

The C ABI entry point is `falcata_export_fpga(model, options, out_dir)`. Python wraps it:

```python
model.export_fpga(
    "out/model_v3",
    target="generic",        # or a part name, e.g. "xc7a200t"
    clock_ns=4.0,            # target clock period
    input="float32",         # or "binned"
    frac_bits="auto",        # or an integer
    tolerance=1e-6,          # used when frac_bits is "auto"
    reload="none",           # "none" | "leaves" | "processor"
)
```

### Generated files

```text
out/model_v3/
  rtl/    falcata_model.v, comparators.v, tree_0000.v ..., adder_tree.v
  ref/    falcata_model_ref.h        bit-exact C++ reference
  tb/     tb_model.sv, vectors.hex, expected.hex
  sim/    Makefile                   Verilator and Icarus targets
  syn/    vivado.tcl, quartus.tcl, yosys_nextpnr.sh, clock constraints
  report.json                        counts, error bound, pipeline depth, estimates
  model_meta.json                    feature order, bin edges, fixed-point format
```

### Module ports

```verilog
module falcata_model #(
  parameter F = 50,   // features
  parameter W = 32,   // bits per feature
  parameter S = 40    // score width
) (
  input  wire                clk,
  input  wire                rst,
  input  wire                in_valid,
  input  wire [F*W-1:0]      features,
  output wire                out_valid,
  output wire signed [S-1:0] score
);
```

A valid bit travels down the pipeline beside the data. There is no back-pressure, because the pipeline never stalls. An optional AXI4-Stream wrapper is generated for designs that want a standard bus.

### Reload modes

| Mode | What can change without a rebuild | Cost |
| :--- | :--- | :--- |
| `none` | Nothing. Thresholds and leaf values are constants in the logic | Smallest and fastest. A retrain means a new place and route run, minutes to hours |
| `leaves` | Leaf values, held in registers and written over a small register bus | Leaf logic becomes multiplexers. Fits a refit workflow, where the trees are kept and leaf values are re-estimated on new data |
| `processor` | The whole model, up to a size fixed at build time | Generic tree engines walk node memory one level per cycle. Slower and larger. This is the approach of Conifer’s Forest Processing Unit |

The first version implements `none`. `leaves` follows. `processor` is listed for completeness and may never be built, since Conifer’s core already exists.

## Verification

Every export is checked three ways against itself before anyone trusts it: Falcata’s predictor, the fixed-point reference, and the Verilog under simulation.

### Test vectors

Generated at export time and written beside the design:

- Rows sampled from a calibration set the user supplies, or synthetic rows if none is given.
- For every distinct threshold: the threshold itself, the next float below and the next float above. These are the only inputs where an off-by-one in a comparator shows.
- Special values in every feature: NaN, both zeros, both infinities, the smallest denormal and the largest finite value.
- Category ids the model never saw in training.

### Checks run by the testbench

1. The score equals the reference for every vector, bit for bit.
2. The leaf reached in every tree equals the leaf Falcata’s predictor reaches. A simulation-only debug port exposes the leaf indices; it is stripped from the synthesised design.
3. The result appears exactly the reported number of cycles after the input.
4. Rows fed on consecutive cycles, and with random gaps, give the same results as rows fed alone.
5. Reset in mid-stream leaves no stale valid bits.

**Simulators.** Verilator is the default and Icarus Verilog the fallback. Both are open source and simulate the Verilog itself, so they need no vendor licence and no chip. Vendor simulators are needed only for vendor blocks, which the generated model does not contain.

**Continuous integration.** Falcata’s test suite exports a matrix of small models and runs the Verilator testbench on each. This takes seconds and adds one build dependency to CI, none to users. A nightly job pushes one small model through the open-source Yosys and nextpnr flow to catch Verilog that simulates but does not synthesise.

**Timing.** The generated build scripts fail if place and route does not meet the requested clock, so a design that cannot run at speed is never reported as done.

## Evaluation plan

The evaluation answers three questions: how big a model fits on which chip, how fast it runs there, and what exactness and sharing cost or save. All but one measurement needs no hardware.

**Model grid.** Trees in `{10, 100, 1,000}`, leaves per tree in `{15, 63, 255}`, features in `{20, 100, 500}`, trained on a public tabular dataset. Plus one large production-style model with thousands of trees as a does-it-fit test, and one oblique model once version 2 exists.

### Targets

| Tier | Board | Chip family | Tool flow | Used for |
| :--- | :--- | :--- | :--- | :--- |
| Simulation | None | None | Verilator | Correctness of every model in the grid |
| Open flow | Sipeed Tang Nano 20K | Gowin GW2AR-18, about 20,000 LUT4 | Yosys and nextpnr | The smallest real device; proves the Verilog is vendor-neutral |
| AMD, entry | Digilent Arty A7-100T | Artix-7 | Vivado | Main place and route numbers |
| AMD, PCIe | NiteFury or LiteFury, M.2 form factor | Artix-7 | Vivado | The one on-board measurement |
| Altera | None, place and route only | One Cyclone or Agilex part | Quartus | Second vendor |
| Production class | None, place and route only | Alveo U55C’s UltraScale+ part | Vivado, if the free edition covers the part | The ceiling for large models |

### Measured per model and chip

- Lookup tables, flip-flops, block RAM and multiplier blocks used, and the share of the device.
- Maximum clock after place and route, and latency in nanoseconds as cycles times period.
- Power estimate from the vendor tool.
- Export time, and synthesis plus place and route time.
- Sharing ratio: internal nodes divided by distinct comparators.

**Ablations.** Shared comparator bank against one comparator per node. Float32 input against pre-binned input. Fractional bits from 16 to 32. Constant leaves against the `leaves` reload mode.

**Baselines.**

- Falcata’s CPU predictor on one core, single-row latency over at least `10^6` rows, median and 99th percentile.
- Conifer’s VHDL and HLS back ends on the same models, converted by a benchmark-only script that writes Conifer’s model format directly, so Falcata gains no dependency: resources, latency, and how often its quantised routing disagrees with the trained model at several precisions.

**On-board measurement.** A minimal PCIe harness around one model on the M.2 card. It measures two things: a cycle counter inside the chip confirming the model’s own latency, and the host round trip. The round trip is expected to be microseconds and to dwarf the model. Showing that gap is the point.

**Statistics.** Place and route is seed-dependent, so each cell runs 5 seeds and reports the median and best clock. No claim rests on one run.

### Hypotheses

To be confirmed or killed:

- **H1:** a 100-tree, 63-leaf model fits an Artix-7 100T and meets 200 MHz, giving a logic latency of 50 ns or less.
- **H2:** on 1,000-tree models the shared bank cuts comparator area at least 3 times against per-node comparators.
- **H3:** logic latency is at least 20 times lower than the CPU predictor’s single-row latency.
- **H4:** exact 32-bit comparisons cost less than twice the area of 12-bit quantised ones.
- **H5:** the large production-style model does not fit any hobby-class chip.

**Deliverable.** A table of fit, clock and latency per model and chip, the ablation results, and a verdict on each hypothesis.

## Milestones

Six steps in order. The first three need no hardware and no vendor tool.

1. **Reference and vectors.** The fixed-point reference header, the float-bit comparison rule with its edge cases, and the test vector generator. Checked against Falcata’s predictor in pure C++.
2. **Exporter, version 1.** Verilog generation for axis-aligned, missing-value and categorical splits, with the shared comparator bank and adder tree. Testbench passing under Verilator for the small models in the grid.
3. **Continuous integration.** The Verilator matrix in Falcata’s test suite and the nightly open-source synthesis job.
4. **Place and route sweep.** Vivado, Quartus and the open flow scripts. The fit, clock and latency table, the ablations and the Conifer comparison.
5. **On board.** The PCIe harness on the M.2 card and the round-trip measurement.
6. **Version 2.** The `leaves` reload mode, then oblique splits with the measured disagreement rate.

## Risks and open questions

The main risk is that the models people actually train are too large for the chips they can afford, in which case the feature is correct and unused.

### Risks

- **Model size.** Area grows linearly with leaves. A model with thousands of deep trees may need a production-class part. The export report’s pre-synthesis estimate exists so users learn this in seconds, not after an hour of place and route.
- **Routing congestion.** A shared comparator bit can fan out to hundreds of trees. High fan-out nets slow the clock. The generator may need to duplicate hot comparators, trading back some of the sharing.
- **Wide inputs.** 500 features at 32 bits is a 16,000-bit input bus. That is fine inside a larger design and awkward at a chip boundary. Pre-binned mode cuts it by four.
- **The value sits outside the block.** Nanosecond inference only pays when feature computation and the action taken on the score are also in hardware. The export gives the model block and nothing else.
- **Oblique accuracy.** If the disagreement rate near hyperplanes is material, oblique models need wider fixed-point formats, and area grows.

### Open questions

- [ ] Does Falcata’s predictor use float32 features on every backend? Confirm in code; the 32-bit comparators assume it.
- [ ] Can the Conifer baseline be fed by a direct converter to its model format, or does it need a LightGBM-format file run through ONNX tools in the benchmark environment only?
- [ ] Verilog-2001 or SystemVerilog for the generated code. Verilog-2001 is accepted by every tool, including the open-source ones.
- [ ] Is a single-cycle, unpipelined variant worth offering for tiny models on slow clocks?
- [ ] Should the exporter emit the upstream binning logic too, for users who want pre-binned comparators but have raw floats?
- [ ] Which board to buy first. The M.2 card covers place and route and the on-board test; the Tang Nano covers the open flow.
- [ ] Licence terms of the generated Verilog. The usual choice is that generated output carries no restrictions.

## Sources

- Conifer on PyPI: converters, back ends, the Forest Processing Unit and its precision setting.
- Summers et al., *Fast inference of Boosted Decision Trees in FPGAs for particle physics*: the parallel-tree and balanced-adder architecture.
