"""Aggregate ``<workspace>/results/runs.jsonl`` into REPORT.md + charts."""

import json
import os
import subprocess

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from common import (  # noqa: E402
    ALL_LIBRARIES,
    REPORT_DIR,
    RESULTS_DIR,
    RUNS_JSONL,
    library_runs_cell,
)

COLORS = {
    # falcata-stoch64 is a settings variant of falcata-stoch, not a new entity,
    # so it reuses that hue and is distinguished by a hatch texture instead
    # (same for xgboost-lossguide vs xgboost)
    "falcata-stoch": "#2a78d6",
    "falcata-stoch64": "#2a78d6",
    "falcata-fixed": "#eb6834",
    "falcata-noquant": "#1baf7a",
    "lightgbm": "#eda100",
    "lightgbm-quant": "#e87ba4",
    "lightgbm-ocl": "#e34948",
    "xgboost": "#008300",
    "xgboost-lossguide": "#008300",
    "catboost": "#4a3aa7",
}
HATCH = {"falcata-stoch64": "//", "xgboost-lossguide": "//"}

#: relative-speed reference in the tables
BASELINE_LIB = "falcata-stoch"

#: when a library has no valid result for a cell, render its slot with the
#: fallback backend's measurement (dotted hatch + tag) instead of an empty bar
FALLBACK_LIBS = {
    "lightgbm": "lightgbm-ocl",
}
METRIC_KEY = {
    "higgs": "auc",
    "epsilon": "auc",
    "airline": "auc",
    "fraud": "auc",
    "covtype": "accuracy",
    "year": "rmse",
    "numerai": "corr_mean",
}
NOTES = """
## Measurement notes

- `construct` covers each library's training-data structure: LightGBM `Dataset`
  (binning), XGBoost `QuantileDMatrix` (quantile sketch), CatBoost `Pool` (thin
  wrapper — CatBoost quantizes inside `fit`, i.e. inside `train`).
- CatBoost pre-reserves most of the GPU memory by default, so its "GPU peak"
  reflects the reservation, not the working set.
- Time-to-quality curves for CatBoost use a linearly approximated time axis
  (dashed) because it exposes no per-iteration wall clock.
- `xx-quant` = `use_quantized_grad=true`. Runs flagged `sane=false` produced
  degenerate models and their timings should be ignored.
- `lightgbm-ocl` = upstream LightGBM's OpenCL backend (`device_type=gpu`),
  benchmarked only on the numerai cells where the upstream CUDA build crashes;
  that backend has no quantized-gradient support, so there is no `-ocl-quant`.
"""


def fmt(x, digits=1):
    return "—" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{digits}f}"


def _fallback_unified_total_memory_mib():
    """Return total unified memory (MiB) only when CUDA confirms a single integrated GPU."""
    import ctypes

    cuda_dev_attr_integrated = 18
    for libname in ("libcudart.so", "libcudart.so.13", "libcudart.so.12", "libcudart.so.11.0", "libcudart.so.11"):
        try:
            lib = ctypes.CDLL(libname)
            lib.cudaGetDeviceCount.argtypes = [ctypes.POINTER(ctypes.c_int)]
            lib.cudaGetDeviceCount.restype = ctypes.c_int
            lib.cudaDeviceGetAttribute.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_int]
            lib.cudaDeviceGetAttribute.restype = ctypes.c_int
            lib.cudaSetDevice.argtypes = [ctypes.c_int]
            lib.cudaSetDevice.restype = ctypes.c_int
            lib.cudaMemGetInfo.argtypes = [ctypes.POINTER(ctypes.c_size_t), ctypes.POINTER(ctypes.c_size_t)]
            lib.cudaMemGetInfo.restype = ctypes.c_int
        except (OSError, AttributeError):
            continue
        count = ctypes.c_int(0)
        if lib.cudaGetDeviceCount(ctypes.byref(count)) != 0 or count.value != 1:
            continue
        integrated = ctypes.c_int(0)
        if (
            lib.cudaDeviceGetAttribute(ctypes.byref(integrated), cuda_dev_attr_integrated, 0) != 0
            or integrated.value != 1
        ):
            continue
        if lib.cudaSetDevice(0) != 0:
            continue
        free_b = ctypes.c_size_t(0)
        total_b = ctypes.c_size_t(0)
        if (
            lib.cudaMemGetInfo(ctypes.byref(free_b), ctypes.byref(total_b)) == 0
            and total_b.value > 0
            and free_b.value <= total_b.value
        ):
            return int(total_b.value // (1024 * 1024))
    return None


def format_gpu_summary(raw_nvidia_smi=None):
    if raw_nvidia_smi is None:
        raw_nvidia_smi = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,driver_version",
                "--format=csv,noheader",
            ],
            check=False,
            capture_output=True,
            text=True,
        ).stdout.strip()
    if not raw_nvidia_smi:
        return raw_nvidia_smi
    raw_lines = [ln.strip() for ln in raw_nvidia_smi.splitlines() if ln.strip()]
    # Only substitute unified memory when nvidia-smi reports a single GPU; multi-GPU hosts must not
    # stamp device 0's total across unrelated rows.
    if len(raw_lines) != 1:
        return "\n".join(raw_lines)
    parts = [p.strip() for p in raw_lines[0].split(",")]
    if len(parts) == 3 and parts[1].upper() in ("[N/A]", "N/A", "NOT SUPPORTED", "[NOT SUPPORTED]"):
        fallback_mib = _fallback_unified_total_memory_mib()
        if fallback_mib is not None:
            parts[1] = f"{fallback_mib} MiB (unified)"
        return ", ".join(parts)
    return raw_lines[0]


def main():
    os.makedirs(REPORT_DIR, exist_ok=True)
    df = pd.DataFrame([json.loads(line) for line in open(RUNS_JSONL)])
    timed = df[df["kind"].str.startswith("timed") & (df["status"] == "ok")].copy()
    for c in ("construct_s", "train_s", "total_s", "gpu_mem_peak_mb", "rss_peak_mb"):
        timed[c] = pd.to_numeric(timed[c], errors="coerce")

    lines = ["# GPU GBDT benchmark: Falcata vs LightGBM vs XGBoost vs CatBoost\n"]

    sha_file = os.path.join(RESULTS_DIR, "falcata_sha.txt")
    sha = open(sha_file).read().strip()[:12] if os.path.exists(sha_file) else "unknown"
    gpu = format_gpu_summary()
    mem_sources = (
        sorted(timed["gpu_mem_source"].dropna().unique().tolist()) if "gpu_mem_source" in timed.columns else []
    )
    vers = (
        df[df["status"] == "ok"]
        .groupby("library")["version"]
        .agg(lambda s: s.dropna().iloc[0] if s.notna().any() else "?")
    )
    env_lines = [
        "## Environment\n",
        f"- GPU: {gpu}",
        f"- Falcata: `{sha}`",
    ]
    if mem_sources:
        note = (
            " (system-wide unified memory total-minus-free, not per-process; not directly comparable to discrete VRAM)"
            if "cudaMemGetInfo" in mem_sources
            else ""
        )
        env_lines.append(f"- GPU memory telemetry source: `{', '.join(mem_sources)}`{note}")
    lines += [*env_lines, *[f"- {lib}: {v}" for lib, v in vers.items()], NOTES]

    # ---- per dataset x regime tables ------------------------------------
    for (ds, reg), g in timed.groupby(["dataset", "regime"], sort=False):
        mkey = METRIC_KEY.get(ds, "auc")
        lines.append(f"## {ds} — regime `{reg}`\n")
        lines.append(f"| library | construct (s) | train (s) | total (s) | {mkey} | GPU peak (MB) | RSS peak (MB) |")
        lines.append("|---|---|---|---|---|---|---|")
        base = g[g["library"] == BASELINE_LIB]["train_s"].median()
        for lib in ALL_LIBRARIES:
            if not library_runs_cell(lib, ds, reg):
                continue  # cell excluded by design, not missing
            gl = g[g["library"] == lib]
            if gl.empty:
                fails = df[(df.dataset == ds) & (df.regime == reg) & (df.library == lib) & (df.status != "ok")]
                note = fails["status"].iloc[0] if not fails.empty else "missing"
                lines.append(f"| {lib} | {note} | | | | | |")
                continue
            met = gl["metrics"].iloc[0] or {}
            spread = gl["train_s"].max() - gl["train_s"].min()
            rel = (
                f" ({base / gl['train_s'].median():.2f}×)"
                if lib != BASELINE_LIB and base and gl["train_s"].median()
                else ""
            )
            flag = "" if met.get("sane", True) else " ⚠️insane"
            lines.append(
                f"| {lib} | {fmt(gl['construct_s'].median())} "
                f"| {fmt(gl['train_s'].median())} ±{fmt(spread / 2)}{rel} "
                f"| {fmt(gl['total_s'].median())} "
                f"| {fmt(met.get(mkey), 4)}{flag} "
                f"| {fmt(gl['gpu_mem_peak_mb'].median(), 0)} "
                f"| {fmt(gl['rss_peak_mb'].median(), 0)} |"
            )
        lines.append("")

    # ---- train-time bar charts ------------------------------------------
    REG_TITLES = {
        "shallow": "regime shallow (500 trees)",
        "deep": "regime deep (500 trees)",
        "numerai": "numerai example config (2000 trees)",
        "numerai-deep": "numerai v5 benchmark deep params (30k trees)",
    }
    for reg in ("shallow", "deep", "numerai-deep", "numerai"):
        sub = timed[timed["regime"] == reg]
        if sub.empty:
            continue
        datasets = [
            d
            for d in [
                "fraud",
                "covtype",
                "year",
                "higgs",
                "epsilon",
                "airline",
                "numerai",
            ]
            if d in set(sub["dataset"])
        ]
        x = np.arange(len(datasets))
        w = 0.13
        fig, ax = plt.subplots(figsize=(11, 5))
        crash_marks = []
        fallback_sources = set(FALLBACK_LIBS.values())
        libs = [
            lib
            for lib in ALL_LIBRARIES
            if lib not in fallback_sources and any(library_runs_cell(lib, d, reg) for d in datasets)
        ]
        for i, lib in enumerate(libs):
            offs = x + (i - (len(libs) - 1) / 2) * w
            vals, hatches = [], []
            for j, d in enumerate(datasets):
                gl = sub[(sub.dataset == d) & (sub.library == lib)]
                fallback = False
                fb_lib = FALLBACK_LIBS.get(lib)
                if gl.empty and fb_lib is not None:
                    fbl = sub[(sub.dataset == d) & (sub.library == fb_lib)]
                    if not fbl.empty:
                        gl = fbl
                        fallback = True
                if gl.empty:
                    vals.append(np.nan)
                    hatches.append(None)
                    # crashed/failed configs get an explicit marker instead of
                    # silently-absent bars (e.g. upstream quantized on higgs)
                    crashed = df[(df.dataset == d) & (df.regime == reg) & (df.library == lib) & (df.status != "ok")]
                    if not crashed.empty:
                        crash_marks.append((offs[j], COLORS[lib]))
                    continue
                vals.append(gl["train_s"].median())
                met = gl["metrics"].iloc[0] or {}
                # degenerate models: sane=false, or a regression fit no better
                # than 99% of the target's std (the year quant case squeaks past
                # the sane threshold while still being useless)
                degenerate = not all((m or {}).get("sane", True) for m in gl["metrics"])
                if not degenerate and "rmse" in met and d != "numerai":
                    ok_rmses = [
                        (m or {}).get("rmse") for m in sub[(sub.dataset == d) & (sub.library == "xgboost")]["metrics"]
                    ]
                    if ok_rmses and ok_rmses[0] and met["rmse"] > 1.15 * ok_rmses[0]:
                        degenerate = True
                hatches.append("///" if degenerate else ("..." if fallback else None))
                if fallback:
                    ax.text(
                        offs[j],
                        vals[-1] * 0.93,
                        "OCL",
                        ha="center",
                        va="top",
                        fontsize=7,
                        color="#08306b",
                        fontweight="bold",
                        zorder=5,
                    )
            bars = ax.bar(offs, vals, w, label=lib, color=COLORS[lib], hatch=HATCH.get(lib))
            for b, h in zip(bars, hatches, strict=False):
                if h:
                    b.set_hatch(h)
                    b.set_alpha(0.35)
            # single-dataset charts (numerai) have room for quality labels
            if reg.startswith("numerai") and len(datasets) == 1 and not np.isnan(vals[0]):
                gl = sub[(sub.dataset == datasets[0]) & (sub.library == lib)]
                if gl.empty and FALLBACK_LIBS.get(lib):
                    gl = sub[(sub.dataset == datasets[0]) & (sub.library == FALLBACK_LIBS[lib])]
                if gl.empty:
                    continue
                met = gl["metrics"].iloc[0] or {}
                if met.get("corr_mean") is not None:
                    ax.text(
                        offs[0],
                        vals[0] * 1.03,
                        f"corr {met['corr_mean']:.4f}\nsharpe {met['corr_sharpe']:.2f}",
                        ha="center",
                        va="bottom",
                        fontsize=8,
                    )
        # crash markers: x in data coords, y just above the axis baseline
        for xi, color in crash_marks:
            ax.text(
                xi,
                0.02,
                "✗",
                transform=ax.get_xaxis_transform(),
                ha="center",
                va="bottom",
                fontsize=12,
                color=color,
                fontweight="bold",
            )
        ax.set_yscale("log")
        if reg.startswith("numerai"):
            ymin, ymax = ax.get_ylim()
            ax.set_ylim(ymin, ymax * 1.4)  # headroom for the quality labels
        ax.set_xticks(x, datasets)
        ax.set_ylabel("train time (s, log)")
        ax.set_title(
            f"GPU training time — {REG_TITLES[reg]}\n"
            "✗ = crashed (no fallback); dotted+OCL = OpenCL fallback; "
            "/// = degenerate model (timing not meaningful)"
        )
        ax.legend(ncol=3, fontsize=8)
        fig.tight_layout()
        fig.savefig(os.path.join(REPORT_DIR, f"train_time_{reg}.png"), dpi=120)
        lines.append(f"![train time {reg}](train_time_{reg}.png)\n")

    # ---- speed vs quality scatter ----------------------------------------
    panels = []
    for ds in ["fraud", "covtype", "year", "higgs", "epsilon", "airline", "numerai"]:
        for reg in ["numerai"] if ds == "numerai" else ["shallow", "deep"]:
            if not timed[(timed.dataset == ds) & (timed.regime == reg)].empty:
                panels.append((ds, reg))
    if panels:
        ncols = 3
        nrows = (len(panels) + ncols - 1) // ncols
        fig, axes = plt.subplots(nrows, ncols, figsize=(14, 3.4 * nrows))
        axes = np.atleast_1d(axes).ravel()
        for ax_i, (ds, reg) in zip(axes, panels, strict=False):
            mkey = METRIC_KEY.get(ds, "auc")
            lower_better = mkey == "rmse"
            for lib in ALL_LIBRARIES:
                gl = timed[(timed.dataset == ds) & (timed.regime == reg) & (timed.library == lib)]
                if gl.empty:
                    continue
                met = gl["metrics"].iloc[0] or {}
                q = met.get(mkey)
                if q is None:
                    continue
                degenerate = not all((m or {}).get("sane", True) for m in gl["metrics"])
                ax_i.scatter(
                    [gl["train_s"].median()],
                    [q],
                    s=110 if degenerate else 80,
                    color=COLORS[lib],
                    marker="X" if degenerate else "o",
                    edgecolor="black",
                    linewidth=0.6,
                    zorder=3,
                )
            present = set(timed[(timed.dataset == ds) & (timed.regime == reg)]["library"])
            crashed = sorted(
                set(df[(df.dataset == ds) & (df.regime == reg) & (df.status != "ok")]["library"]) - present
            )
            title = f"{ds} / {reg}"
            if crashed:
                title += "\n(crashed: " + ", ".join(crashed) + ")"
            ax_i.set_xscale("log")
            ax_i.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
            if lower_better:
                ax_i.invert_yaxis()
            ax_i.set_title(title, fontsize=10)
            ax_i.set_xlabel("train time (s, log)", fontsize=8)
            ax_i.set_ylabel(mkey + (" (lower = better)" if lower_better else ""), fontsize=8)
            ax_i.tick_params(labelsize=7)
            ax_i.grid(True, alpha=0.25)
        for ax_i in axes[len(panels) :]:
            ax_i.axis("off")
        handles = [
            plt.Line2D(
                [],
                [],
                marker="o",
                linestyle="",
                color=COLORS[lib],
                label=lib,
                markeredgecolor="black",
                markeredgewidth=0.6,
            )
            for lib in ALL_LIBRARIES
        ]
        handles.append(
            plt.Line2D(
                [],
                [],
                marker="X",
                linestyle="",
                color="gray",
                label="degenerate model",
                markeredgecolor="black",
            )
        )
        fig.legend(handles=handles, ncol=7, loc="lower center", fontsize=9)
        fig.suptitle("Speed vs quality — up and to the left is better", fontsize=12)
        fig.tight_layout(rect=[0, 0.05, 1, 0.96])
        fig.savefig(os.path.join(REPORT_DIR, "speed_vs_quality.png"), dpi=120)
        lines.append("![speed vs quality](speed_vs_quality.png)\n")

    # ---- time-to-quality curves -----------------------------------------
    curves = df[(df["kind"] == "curve") & (df["status"] == "ok")]
    for (ds, reg), g in curves.groupby(["dataset", "regime"], sort=False):
        fig, ax = plt.subplots(figsize=(7, 4.5))
        plotted = False
        for _, r in g.iterrows():
            pts = [p for p in (r.get("curve") or []) if p[2] is not None]
            if not pts:
                continue
            style = "--" if r.get("curve_time_approx") else "-"
            ax.plot(
                [p[1] for p in pts],
                [p[2] for p in pts],
                style,
                label=r["library"],
                color=COLORS[r["library"]],
            )
            plotted = True
        if not plotted:
            plt.close(fig)
            continue
        ax.set_xlabel("wall time (s)")
        ax.set_ylabel("held-out metric")
        ax.set_title(f"time-to-quality — {ds} / {reg}")
        ax.legend(fontsize=8)
        fig.tight_layout()
        name = f"curve_{ds}_{reg}.png"
        fig.savefig(os.path.join(REPORT_DIR, name), dpi=120)
        lines.append(f"![curve {ds} {reg}]({name})\n")

    fails = df[~df["status"].isin(["ok"])]
    if not fails.empty:
        lines.append("## Failed / skipped runs\n")
        for _, r in fails.iterrows():
            err_raw = r.get("error")
            err = err_raw.strip().splitlines() if isinstance(err_raw, str) else []
            lines.append(
                f"- {r['library']}/{r['dataset']}/{r['regime']}/{r['kind']}: {r['status']}"
                + (f" — `{err[-1][:160]}`" if err else "")
            )
        lines.append("")

    with open(os.path.join(REPORT_DIR, "REPORT.md"), "w") as f:
        f.write("\n".join(lines))
    print(f"wrote {REPORT_DIR}/REPORT.md")


if __name__ == "__main__":
    main()
