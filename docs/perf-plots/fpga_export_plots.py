#!/usr/bin/env python3
# coding: utf-8
"""Generate MechaFauna warm-editorial benchmark figures for Falcata FPGA export."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

matplotlib.use("Agg")

# MechaFauna / Falcata warm editorial palette
BG = "#fbfaf6"
INK = "#2a2420"
MUTED = "#6b6259"
GRID = "#e6e1d8"
TERRACOTTA = "#8a5a3c"
COCOA = "#5c3a26"
LIGHT_TERRA = "#c0885a"
TAN = "#ddb994"
TEAL = "#4e8c7d"
LIGHT_TEAL = "#8fbcae"
SLATE = "#2c4a5c"
ROSE = "#c98b9b"
PLUM = "#8f6a93"
OCHRE = "#b08a2e"
WARM_GRAY = "#8c8478"
LIGHT_GRAY = "#b8b1a4"

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = REPO_ROOT / "docs/2026-12-20_fpga-export-benchmark-results.json"
OUT_DIR = REPO_ROOT / "docs/perf-plots"


def style_ax(ax: plt.Axes) -> None:
    ax.set_facecolor(BG)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(GRID)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=8.5)
    ax.xaxis.label.set_color(INK)
    ax.yaxis.label.set_color(INK)
    ax.title.set_color(INK)
    ax.grid(True, color=GRID, linewidth=0.7, alpha=0.9)
    ax.set_axisbelow(True)


def plot_latency_comparison(data: dict) -> None:
    """Stacked 2-panel portrait chart: (1) Single-row latency FPGA vs CPU + PCIe hop;
    (2) Speedup factor across model sizes."""
    grid_by_tag = {r["tag"]: r for r in data["grid"]}
    pnr_ecp5 = {(r["trees"], r["leaves"], r["features"], r["input"]): r for r in data["pnr_ecp5"] if r.get("ok")}

    labels = ["10T / 15L", "10T / 63L", "100T / 15L", "100T / 63L", "1000T / 15L", "1000T / 63L"]
    keys = [(10, 15, 20), (10, 63, 20), (100, 15, 20), (100, 63, 20), (1000, 15, 20), (1000, 63, 20)]

    cpu_p50 = [grid_by_tag[f"T{t}_L{lv}_F{f}"]["cpu_single_row"]["p50_ns"] for t, lv, f in keys]
    cpu_p99 = [grid_by_tag[f"T{t}_L{lv}_F{f}"]["cpu_single_row"]["p99_ns"] for t, lv, f in keys]
    fpga_250 = [grid_by_tag[f"T{t}_L{lv}_F{f}"]["pipeline_depth"] * 4.0 for t, lv, f in keys]
    ecp5_med = []
    for t, lv, f in keys:
        if (t, lv, f, "float32") in pnr_ecp5:
            ecp5_med.append(pnr_ecp5[(t, lv, f, "float32")]["latency_median_ns"])
        elif (t, lv, f, "binned") in pnr_ecp5:
            ecp5_med.append(pnr_ecp5[(t, lv, f, "binned")]["latency_median_ns"])
        else:
            ecp5_med.append(np.nan)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7.2, 7.8), facecolor=BG, gridspec_kw={"height_ratios": [1.25, 1.0]})
    x = np.arange(len(labels))
    w = 0.20

    style_ax(ax1)
    ax1.bar(x - 1.5 * w, fpga_250, width=w, color=TERRACOTTA, label="FPGA @ 250 MHz (target clock)")
    ax1.bar(x - 0.5 * w, ecp5_med, width=w, color=TEAL, label="ECP5-85K (real 5-seed P&R med; 100T/15L binned)")
    ax1.bar(x + 0.5 * w, cpu_p50, width=w, color=SLATE, label="CPU 1-core p50 (Ultra 9 285K, C++)")
    ax1.bar(x + 1.5 * w, cpu_p99, width=w, color=WARM_GRAY, label="CPU 1-core p99")
    ax1.axhline(1500.0, color=ROSE, linestyle="--", linewidth=1.2, label="Typical PCIe Gen4 host RTT (~1.5 µs)")
    ax1.set_yscale("log")
    ax1.set_ylim(15, max(cpu_p99) * 3.5)
    ax1.set_ylabel("Single-row latency (ns, log scale)", fontsize=9.5, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.5)
    ax1.set_title(
        "Single-Row Inference Latency: Pipelined FPGA RTL vs Compiled CPU Core",
        fontsize=10.8,
        fontweight="bold",
        pad=10,
    )
    ax1.legend(frameon=True, facecolor=BG, edgecolor=GRID, fontsize=7.6, loc="upper left")

    style_ax(ax2)
    speedup_250 = [c / f for c, f in zip(cpu_p50, fpga_250)]
    speedup_ecp5 = [c / e if not np.isnan(e) else np.nan for c, e in zip(cpu_p50, ecp5_med)]
    ax2.bar(x - 0.18, speedup_250, width=0.34, color=TERRACOTTA, label="Speedup vs CPU p50 (FPGA @ 250 MHz)")
    ax2.bar(x + 0.18, speedup_ecp5, width=0.34, color=TEAL, label="Speedup vs CPU p50 (ECP5-85K routed)")
    ax2.axhline(20.0, color=OCHRE, linestyle="--", linewidth=1.2, label="H3 threshold (20×)")
    ax2.set_yscale("log")
    ax2.set_ylim(2, max(speedup_250) * 3.2)
    ax2.set_ylabel("Latency speedup (×, log scale)", fontsize=9.5, fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=8.5)
    for xi, s in zip(x, speedup_250):
        ax2.text(
            xi - 0.18, s * 1.15, f"{s:.0f}×", ha="center", va="bottom", fontsize=7.6, color=COCOA, fontweight="bold"
        )
    for xi, s in zip(x, speedup_ecp5):
        if not np.isnan(s):
            ax2.text(
                xi + 0.18, s * 1.15, f"{s:.1f}×", ha="center", va="bottom", fontsize=7.4, color=TEAL, fontweight="bold"
            )
    ax2.set_title(
        "Latency Advantage Over Single-Core C++ Predictor (H3 Check)", fontsize=10.5, fontweight="bold", pad=8
    )
    ax2.legend(frameon=True, facecolor=BG, edgecolor=GRID, fontsize=7.8, loc="upper left")

    fig.tight_layout(pad=1.6)
    fig.savefig(OUT_DIR / "fpga_latency_vs_cpu.png", dpi=180, facecolor=BG)
    plt.close(fig)


def plot_resource_fit_and_sharing(data: dict) -> None:
    """Stacked 2-panel chart: (1) XC7 LUT6 footprint vs Artix-7 100T / 200T / Alveo U55C;
    (2) Comparator sharing ratio across model grid (H2)."""
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7.2, 7.6), facecolor=BG)

    # Panel 1: Exact Yosys XC7 LUTs (or calibrated estimate for giant models)
    models = [
        ("10T/15L", "T10_L15_F20"),
        ("10T/63L", "T10_L63_F20"),
        ("100T/15L", "T100_L15_F20"),
        ("100T/63L", "T100_L63_F20"),
        ("100T/255L*", "T100_L255_F20"),
        ("1000T/15L*", "T1000_L15_F20"),
        ("1000T/63L*", "T1000_L63_F20"),
        ("2000T/127L*", "prod_T2000_L127_F100"),
    ]
    gmap = {r["tag"]: r for r in data["grid"]}
    luts = []
    colors = []
    for _, tag in models:
        r = gmap[tag]
        if r.get("yosys_xc7") and r["yosys_xc7"].get("ok"):
            luts.append(r["yosys_xc7"]["lut_total"])
            colors.append(TERRACOTTA)
        else:
            luts.append(int(r["resource_estimate"]["lut6"]))
            colors.append(LIGHT_TERRA)

    style_ax(ax1)
    x = np.arange(len(models))
    bars = ax1.bar(x, luts, width=0.58, color=colors)
    ax1.axhline(63400, color=TEAL, linestyle="--", linewidth=1.3, label="Artix-7 100T (63.4k LUT6)")
    ax1.axhline(134600, color=SLATE, linestyle="-.", linewidth=1.3, label="Artix-7 200T (134.6k LUT6)")
    ax1.axhline(1304000, color=PLUM, linestyle=":", linewidth=1.5, label="Alveo U55C UltraScale+ (1.30M LUT6)")
    ax1.set_yscale("log")
    ax1.set_ylim(1000, 4_500_000)
    ax1.set_ylabel("Xilinx 7-series LUTs (log scale)", fontsize=9.5, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels([m[0] for m in models], fontsize=8.2)
    for b, val in zip(bars, luts):
        txt = f"{val / 1000:.1f}k" if val < 1_000_000 else f"{val / 1e6:.2f}M"
        if 40_000 <= val <= 55_000:
            ax1.text(
                b.get_x() + b.get_width() / 2,
                val * 0.72,
                txt,
                ha="center",
                va="top",
                fontsize=7.5,
                color=BG,
                fontweight="bold",
            )
        else:
            ax1.text(b.get_x() + b.get_width() / 2, val * 1.15, txt, ha="center", va="bottom", fontsize=7.5, color=INK)
    ax1.set_title(
        "Chip Fit Across Model Scale (solid = Yosys XC7 synth; * = pre-synth estimate)",
        fontsize=10.2,
        fontweight="bold",
        pad=10,
    )
    ax1.legend(frameon=True, facecolor=BG, edgecolor=GRID, fontsize=8.0, loc="upper left")

    # Panel 2: Sharing ratio (internal nodes / distinct comparators) vs Trees for F in {20, 100, 500} at L=63
    style_ax(ax2)
    trees_x = [10, 100, 1000]
    for F, col, mk in [(20, TERRACOTTA, "o"), (100, TEAL, "s"), (500, SLATE, "^")]:
        ys = [gmap[f"T{t}_L63_F{F}"]["sharing_ratio"] for t in trees_x]
        ax2.plot(
            trees_x, ys, marker=mk, linewidth=2.2, markersize=6.5, color=col, label=f"F = {F} features (63 leaves/tree)"
        )
    ax2.axhline(3.0, color=OCHRE, linestyle="--", linewidth=1.2, label="H2 threshold (3× comparator reduction)")
    ax2.set_xscale("log")
    ax2.set_xticks(trees_x)
    ax2.set_xticklabels(["10", "100", "1,000"])
    ax2.set_xlabel("Number of trees", fontsize=9.5, fontweight="bold")
    ax2.set_ylabel("Sharing ratio (nodes / comparators)", fontsize=9.5, fontweight="bold")
    ax2.set_title(
        "Shared Comparator Bank Efficiency Across Tree Count & Feature Width (H2)",
        fontsize=10.5,
        fontweight="bold",
        pad=8,
    )
    ax2.legend(frameon=True, facecolor=BG, edgecolor=GRID, fontsize=8.2, loc="upper left")

    fig.tight_layout(pad=1.6)
    fig.savefig(OUT_DIR / "fpga_resource_fit_and_sharing.png", dpi=180, facecolor=BG)
    plt.close(fig)


def plot_ablations_exact_vs_quant(data: dict) -> None:
    """Stacked 2-panel chart: (1) Exact 32-bit vs Quantized comparator LUT6 & routing disagreement (H4);
    (2) Input mode (float32 vs binned) and Reload mode (none vs leaves) LUT6 overhead."""
    h4 = data["ablations"]["h4_exact32_vs_quantized"]
    cmp_area = h4["comparator_area_xc7"]
    dis = h4["routing_disagreement"]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7.2, 7.6), facecolor=BG)

    # Panel 1: Comparator bank LUT6 area vs row routing disagreement rate
    style_ax(ax1)
    modes = [
        ("ap_fixed<8,3>", "ap_fixed_8_4", "ap_fixed_8_3"),
        ("ap_fixed<12,4>", "ap_fixed_12_4", "ap_fixed_12_4"),
        ("ap_fixed<16,6>", "ap_fixed_16_6", "ap_fixed_16_6"),
        ("ap_fixed<18,8>", "ap_fixed_18_8", "ap_fixed_18_8"),
        ("Exact float32\n(Falcata)", "exact_float32", "exact_float32"),
        ("Pre-binned 8b\n(Falcata)", "binned_8bit", "exact_float32"),
    ]
    x = np.arange(len(modes))
    luts = [cmp_area[m[1]]["lut_total"] for m in modes]
    mism = [dis[m[2]]["row_any_tree_mismatch_pct"] for m in modes]
    bar_cols = [WARM_GRAY, LIGHT_GRAY, SLATE, PLUM, TERRACOTTA, TEAL]
    bars = ax1.bar(x - 0.16, luts, width=0.34, color=bar_cols, label="Comparator bank LUTs (XC7)")
    ax1.set_ylim(0, max(luts) * 1.25)
    ax1.set_ylabel("Comparator bank LUTs (Yosys XC7)", fontsize=9.0, fontweight="bold", color=INK)
    ax1.set_xticks(x)
    ax1.set_xticklabels([m[0] for m in modes], fontsize=7.8)
    for b, val in zip(bars, luts):
        ax1.text(
            b.get_x() + b.get_width() / 2,
            val + max(luts) * 0.02,
            f"{val:,}",
            ha="center",
            va="bottom",
            fontsize=7.2,
            color=INK,
        )

    ax1r = ax1.twinx()
    ax1r.spines["top"].set_visible(False)
    ax1r.spines["right"].set_color(ROSE)
    ax1r.tick_params(colors=ROSE, labelsize=8.5)
    ax1r.plot(
        x + 0.16, mism, color=ROSE, marker="D", linewidth=2.0, markersize=5.8, label="Rows with >=1 wrong tree leaf (%)"
    )
    ax1r.set_ylabel("Rows with >=1 wrong tree leaf (%)", fontsize=9.0, fontweight="bold", color=ROSE)
    ax1r.set_ylim(-5, max(mism) * 1.25 + 5)
    for xi, mv in zip(x, mism):
        y_off = max(mism) * 0.055 if xi != 1 else max(mism) * 0.065
        ax1r.text(
            xi + 0.22 if xi == 1 else xi + 0.16,
            mv + y_off,
            f"{mv:.1f}%",
            ha="center",
            va="bottom",
            fontsize=7.2,
            color=ROSE,
            fontweight="bold",
        )
    ax1.set_title(
        "Exact 32-bit Float Comparators vs Fixed-Point Quantization (100T / 63L, H4)",
        fontsize=10.2,
        fontweight="bold",
        pad=10,
    )
    h1, lb1 = ax1.get_legend_handles_labels()
    h2, lb2 = ax1r.get_legend_handles_labels()
    ax1.legend(h1 + h2, lb1 + lb2, frameon=True, facecolor=BG, edgecolor=GRID, fontsize=7.8, loc="upper right")

    # Panel 2: Reload & Input-mode LUT6 comparison across models
    style_ax(ax2)
    inp_map = {(r["trees"], r["leaves"], r["features"]): r for r in data["ablations"]["float32_vs_binned"]}
    rel_map = {(r["trees"], r["leaves"], r["features"]): r for r in data["ablations"]["reload_none_vs_leaves"]}
    ab_keys = [(10, 15, 20), (10, 63, 20), (100, 15, 20), (100, 63, 20)]
    ab_lbls = [f"{t}T / {lv}L" for t, lv, _ in ab_keys]
    x2 = np.arange(len(ab_keys))
    w2 = 0.24
    v_bin = [inp_map[k]["binned_xc7"]["lut_total"] for k in ab_keys]
    v_f32 = [inp_map[k]["float32_xc7"]["lut_total"] for k in ab_keys]
    v_rel = [rel_map[k]["leaves_xc7"]["lut_total"] if rel_map[k]["leaves_xc7"].get("ok") else np.nan for k in ab_keys]
    ax2.bar(x2 - w2, v_bin, width=w2, color=TEAL, label="Pre-binned 8-bit (reload=none)")
    ax2.bar(x2, v_f32, width=w2, color=TERRACOTTA, label="Exact float32 (reload=none)")
    ax2.bar(x2 + w2, v_rel, width=w2, color=PLUM, label="Exact float32 (reload=leaves)")
    for idx, _k in enumerate(ab_keys):
        if np.isnan(v_rel[idx]):
            ax2.text(
                x2[idx] + w2 + 0.04,
                v_f32[idx] * 1.18,
                "synth\n>100k*",
                ha="center",
                va="bottom",
                fontsize=7.0,
                color=PLUM,
                fontweight="bold",
            )
        else:
            ax2.text(
                x2[idx] + w2,
                v_rel[idx] * 1.14,
                f"{v_rel[idx] / 1000:.1f}k",
                ha="center",
                va="bottom",
                fontsize=7.1,
                color=PLUM,
            )
        ax2.text(
            x2[idx] - w2,
            v_bin[idx] * 1.14,
            f"{v_bin[idx] / 1000:.1f}k",
            ha="center",
            va="bottom",
            fontsize=7.1,
            color=TEAL,
        )
        ax2.text(
            x2[idx], v_f32[idx] * 1.14, f"{v_f32[idx] / 1000:.1f}k", ha="center", va="bottom", fontsize=7.1, color=COCOA
        )
    ax2.set_yscale("log")
    ax2.set_ylim(500, 180_000)
    ax2.set_ylabel("Total design LUTs (XC7, log scale)", fontsize=9.0, fontweight="bold")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(ab_lbls, fontsize=8.5)
    ax2.set_title(
        "Area Trade-offs: Pre-Binned Input & Reloadable Leaves (Yosys XC7)", fontsize=10.5, fontweight="bold", pad=8
    )
    ax2.legend(frameon=True, facecolor=BG, edgecolor=GRID, fontsize=8.0, loc="upper left")

    fig.tight_layout(pad=1.6)
    fig.savefig(OUT_DIR / "fpga_ablations_exact_vs_quant.png", dpi=180, facecolor=BG)
    plt.close(fig)


def main() -> None:
    data = json.loads(DATA_PATH.read_text())
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    plot_latency_comparison(data)
    plot_resource_fit_and_sharing(data)
    plot_ablations_exact_vs_quant(data)
    print("Generated charts in", OUT_DIR)


if __name__ == "__main__":
    main()
