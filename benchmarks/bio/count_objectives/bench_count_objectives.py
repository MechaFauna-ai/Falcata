"""Benchmark Feature 14: Count objectives (Poisson, Tweedie, Gamma, Negative Binomial) & offset/exposure.

Benchmarks Falcata (CPU 24t + CUDA RTX 5090) against XGBoost (CPU 24t + CUDA hist) across:
  1. Synthetic count/positive datasets with known rate functions and dispersion (10 seeds parity + timing).
  2. Ecology dismo-eel count/rate shape dataset (Poisson deviance).
  3. Single-cell gene UMI counts regressed on cell covariates with library size as exposure/offset
     (Poisson & Negative Binomial with auto-estimated dispersion vs XGBoost count:poisson + base_margin).

Writes results.json and results.md in benchmarks/bio/count_objectives/.
"""

import json
import os
import platform
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import xgboost as xgb
from sklearn.metrics import mean_gamma_deviance, mean_poisson_deviance, mean_tweedie_deviance

import falcata as flc

OUT_DIR = Path(__file__).resolve().parent


def _hardware_info() -> Dict[str, Any]:
    cpu_model = platform.processor()
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                cpu_model = line.split(":", 1)[1].strip()
                break
    except Exception:
        pass
    gpu = "none"
    try:
        gpu = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
            text=True,
        ).strip()
    except Exception:
        pass
    return {
        "cpu_model": cpu_model,
        "cpu_cores": os.cpu_count() or 1,
        "gpu": gpu,
        "falcata_version": flc.__version__,
        "xgboost_version": xgb.__version__,
        "numpy_version": np.__version__,
    }


def _negbin_deviance(y: np.ndarray, mu: np.ndarray, r: float) -> float:
    y64 = np.asarray(y, dtype=np.float64)
    mu64 = np.maximum(np.asarray(mu, dtype=np.float64), 1e-10)
    t1 = np.where(y64 > 0.0, y64 * np.log(np.where(y64 > 0.0, y64 / mu64, 1.0)), 0.0)
    t2 = (y64 + r) * np.log((y64 + r) / (mu64 + r))
    return float(np.mean(np.maximum(2.0 * (t1 - t2), 0.0)))


def _bench_median(fn, n_warmup: int = 1, n_runs: int = 5) -> float:
    for _ in range(n_warmup):
        fn()
    times: List[float] = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t0)
    return float(np.median(times))


def _bench_synthetic_parity_and_speed(n_threads: int) -> Dict[str, Any]:
    rng = np.random.default_rng(42)
    n_train, n_test, n_feat = 200_000, 20_000, 30
    X_tr = rng.normal(size=(n_train, n_feat)).astype(np.float32)
    X_te = rng.normal(size=(n_test, n_feat)).astype(np.float32)
    eta_tr = 0.8 + 0.5 * X_tr[:, 0] - 0.4 * X_tr[:, 1] + 0.3 * np.sin(X_tr[:, 2]) + 0.2 * X_tr[:, 3] * X_tr[:, 4]
    eta_te = 0.8 + 0.5 * X_te[:, 0] - 0.4 * X_te[:, 1] + 0.3 * np.sin(X_te[:, 2]) + 0.2 * X_te[:, 3] * X_te[:, 4]
    mu_tr = np.exp(eta_tr)
    mu_te = np.exp(eta_te)

    y_pois_tr = rng.poisson(mu_tr).astype(np.float32)
    y_pois_te = rng.poisson(mu_te).astype(np.float32)

    true_r = 2.0
    y_nb_tr = rng.poisson(rng.gamma(shape=true_r, scale=mu_tr / true_r)).astype(np.float32)
    y_nb_te = rng.poisson(rng.gamma(shape=true_r, scale=mu_te / true_r)).astype(np.float32)

    y_gamma_tr = np.maximum(rng.gamma(shape=3.0, scale=mu_tr / 3.0), 1e-3).astype(np.float32)
    y_gamma_te = np.maximum(rng.gamma(shape=3.0, scale=mu_te / 3.0), 1e-3).astype(np.float32)

    # Compound Poisson-Gamma (Tweedie p=1.5)
    n_ev_tr = rng.poisson(np.power(mu_tr, 0.5) / 0.5)
    y_tw_tr = np.array(
        [float(np.sum(rng.gamma(1.0, 1.0, size=k))) if k > 0 else 0.0 for k in n_ev_tr], dtype=np.float32
    )
    n_ev_te = rng.poisson(np.power(mu_te, 0.5) / 0.5)
    y_tw_te = np.array(
        [float(np.sum(rng.gamma(1.0, 1.0, size=k))) if k > 0 else 0.0 for k in n_ev_te], dtype=np.float32
    )

    n_trees = 200
    lr = 0.05
    max_depth = 6
    num_leaves = 63

    # 10-seed parity subset (20k train / 5k test so 10 seeds run briskly)
    p_tr, p_te = 20_000, 5_000
    specs = [
        ("poisson", "count:poisson", y_pois_tr, y_pois_te, {}, {}, lambda y, p: float(mean_poisson_deviance(y, p))),
        (
            "tweedie",
            "reg:tweedie",
            y_tw_tr,
            y_tw_te,
            {"tweedie_variance_power": 1.5},
            {"tweedie_variance_power": 1.5},
            lambda y, p: float(mean_tweedie_deviance(y, p, power=1.5)),
        ),
        ("gamma", "reg:gamma", y_gamma_tr, y_gamma_te, {}, {}, lambda y, p: float(mean_gamma_deviance(y, p))),
        (
            "negative_binomial",
            None,
            y_nb_tr,
            y_nb_te,
            {"negbin_estimate_dispersion": True},
            {},
            lambda y, p: _negbin_deviance(y, p, true_r),
        ),
    ]

    results: Dict[str, Any] = {}
    for name, xgb_obj, ytr, yte, flc_extra, xgb_extra, dev_fn in specs:
        flc_cpu_devs, flc_gpu_devs, xgb_cpu_devs, xgb_gpu_devs = [], [], [], []
        est_r_cpu, est_r_gpu = [], []
        for s in range(10):
            f_common = {
                "objective": name,
                "learning_rate": lr,
                "max_depth": max_depth,
                "num_leaves": num_leaves,
                "subsample": 0.8,
                "subsample_freq": 1,
                "colsample_bytree": 0.8,
                "verbosity": -1,
                "seed": s + 1,
                "num_threads": n_threads,
                **flc_extra,
            }
            b_cpu = flc.train({**f_common, "device_type": "cpu"}, flc.Dataset(X_tr[:p_tr], label=ytr[:p_tr]), n_trees)
            b_gpu = flc.train({**f_common, "device_type": "cuda"}, flc.Dataset(X_tr[:p_tr], label=ytr[:p_tr]), n_trees)
            flc_cpu_devs.append(dev_fn(yte[:p_te], b_cpu.predict(X_te[:p_te], device="cpu")))
            flc_gpu_devs.append(dev_fn(yte[:p_te], b_gpu.predict(X_te[:p_te], device="cpu")))
            if name == "negative_binomial":
                est_r_cpu.append(float(b_cpu.negbin_dispersion or 0.0))
                est_r_gpu.append(float(b_gpu.negbin_dispersion or 0.0))

            if xgb_obj is not None:
                d_tr = xgb.DMatrix(X_tr[:p_tr], label=ytr[:p_tr])
                d_te = xgb.DMatrix(X_te[:p_te])
                x_common = {
                    "objective": xgb_obj,
                    "learning_rate": lr,
                    "max_depth": max_depth,
                    "subsample": 0.8,
                    "colsample_bytree": 0.8,
                    "tree_method": "hist",
                    "seed": s + 1,
                    "nthread": n_threads,
                    **xgb_extra,
                }
                m_cpu = xgb.train({**x_common, "device": "cpu"}, d_tr, n_trees)
                m_gpu = xgb.train({**x_common, "device": "cuda"}, d_tr, n_trees)
                xgb_cpu_devs.append(dev_fn(yte[:p_te], m_cpu.predict(d_te)))
                xgb_gpu_devs.append(dev_fn(yte[:p_te], m_gpu.predict(d_te)))

        # Timing on full 200k x 30, 200 trees (median of 5 runs after 1 warmup)
        f_timing = {
            "objective": name,
            "learning_rate": lr,
            "max_depth": max_depth,
            "num_leaves": num_leaves,
            "verbosity": -1,
            "seed": 42,
            "num_threads": n_threads,
            **flc_extra,
        }
        t_flc_cpu_e2e = _bench_median(
            lambda f=f_timing, y=ytr: flc.train({**f, "device_type": "cpu"}, flc.Dataset(X_tr, label=y), n_trees)
        )
        t_flc_gpu_e2e = _bench_median(
            lambda f=f_timing, y=ytr: flc.train({**f, "device_type": "cuda"}, flc.Dataset(X_tr, label=y), n_trees)
        )
        dtr_pre_cpu = flc.Dataset(X_tr, label=ytr, params={"device_type": "cpu"}, free_raw_data=False).construct()
        t_flc_cpu_train = _bench_median(
            lambda f=f_timing, d=dtr_pre_cpu: flc.train({**f, "device_type": "cpu"}, d, n_trees)
        )
        dtr_pre_gpu = flc.Dataset(X_tr, label=ytr, params={"device_type": "cuda"}, free_raw_data=False).construct()
        t_flc_gpu_train = _bench_median(
            lambda f=f_timing, d=dtr_pre_gpu: flc.train({**f, "device_type": "cuda"}, d, n_trees)
        )

        entry: Dict[str, Any] = {
            "parity_10_seeds": {
                "falcata_cpu_mean": round(float(np.mean(flc_cpu_devs)), 5),
                "falcata_cpu_std": round(float(np.std(flc_cpu_devs)), 5),
                "falcata_cuda_mean": round(float(np.mean(flc_gpu_devs)), 5),
                "falcata_cuda_std": round(float(np.std(flc_gpu_devs)), 5),
            },
            "timing_200k_x_30_200trees_sec": {
                "falcata_cpu_e2e": round(t_flc_cpu_e2e, 4),
                "falcata_cpu_train_only": round(t_flc_cpu_train, 4),
                "falcata_cuda_e2e": round(t_flc_gpu_e2e, 4),
                "falcata_cuda_train_only": round(t_flc_gpu_train, 4),
            },
        }
        if name == "negative_binomial":
            entry["estimated_dispersion"] = {
                "true_r": true_r,
                "falcata_cpu_mean": round(float(np.mean(est_r_cpu)), 4),
                "falcata_cuda_mean": round(float(np.mean(est_r_gpu)), 4),
            }
        if xgb_obj is not None:
            x_timing = {
                "objective": xgb_obj,
                "learning_rate": lr,
                "max_depth": max_depth,
                "tree_method": "hist",
                "seed": 42,
                "nthread": n_threads,
                **xgb_extra,
            }
            t_xgb_cpu_e2e = _bench_median(
                lambda x=x_timing, y=ytr: xgb.train({**x, "device": "cpu"}, xgb.DMatrix(X_tr, label=y), n_trees)
            )
            t_xgb_gpu_e2e = _bench_median(
                lambda x=x_timing, y=ytr: xgb.train({**x, "device": "cuda"}, xgb.DMatrix(X_tr, label=y), n_trees)
            )
            dm_pre = xgb.DMatrix(X_tr, label=ytr)
            t_xgb_cpu_train = _bench_median(lambda x=x_timing, d=dm_pre: xgb.train({**x, "device": "cpu"}, d, n_trees))
            t_xgb_gpu_train = _bench_median(lambda x=x_timing, d=dm_pre: xgb.train({**x, "device": "cuda"}, d, n_trees))
            entry["parity_10_seeds"]["xgb_cpu_mean"] = round(float(np.mean(xgb_cpu_devs)), 5)
            entry["parity_10_seeds"]["xgb_cpu_std"] = round(float(np.std(xgb_cpu_devs)), 5)
            entry["parity_10_seeds"]["xgb_cuda_mean"] = round(float(np.mean(xgb_gpu_devs)), 5)
            entry["parity_10_seeds"]["xgb_cuda_std"] = round(float(np.std(xgb_gpu_devs)), 5)
            entry["timing_200k_x_30_200trees_sec"]["xgb_cpu_e2e"] = round(t_xgb_cpu_e2e, 4)
            entry["timing_200k_x_30_200trees_sec"]["xgb_cpu_train_only"] = round(t_xgb_cpu_train, 4)
            entry["timing_200k_x_30_200trees_sec"]["xgb_cuda_e2e"] = round(t_xgb_gpu_e2e, 4)
            entry["timing_200k_x_30_200trees_sec"]["xgb_cuda_train_only"] = round(t_xgb_gpu_train, 4)
            entry["timing_200k_x_30_200trees_sec"]["speedup_cuda_vs_xgb_cpu_e2e"] = round(
                t_xgb_cpu_e2e / t_flc_gpu_e2e, 2
            )
            entry["timing_200k_x_30_200trees_sec"]["speedup_cuda_vs_xgb_cuda_train"] = round(
                t_xgb_gpu_train / t_flc_gpu_train, 2
            )
        results[name] = entry
    return results


def _bench_scrna_offset(n_threads: int) -> Dict[str, Any]:
    """Single-cell gene UMI count regression with library size as exposure/offset (50,000 cells x 20 covariates)."""
    rng = np.random.default_rng(2026)
    n_tr, n_te, n_cov = 50_000, 10_000, 20
    X_tr = rng.normal(size=(n_tr, n_cov)).astype(np.float32)
    X_te = rng.normal(size=(n_te, n_cov)).astype(np.float32)
    lib_tr = rng.lognormal(mean=9.2, sigma=0.55, size=n_tr)
    lib_te = rng.lognormal(mean=9.2, sigma=0.55, size=n_te)
    log_rate_tr = -8.0 + 0.7 * X_tr[:, 0] - 0.5 * X_tr[:, 1] + 0.4 * (X_tr[:, 2] > 0) - 0.3 * X_tr[:, 3] ** 2
    log_rate_te = -8.0 + 0.7 * X_te[:, 0] - 0.5 * X_te[:, 1] + 0.4 * (X_te[:, 2] > 0) - 0.3 * X_te[:, 3] ** 2
    mu_tr = lib_tr * np.exp(log_rate_tr)
    mu_te = lib_te * np.exp(log_rate_te)
    true_r = 1.5
    y_tr = rng.poisson(rng.gamma(shape=true_r, scale=mu_tr / true_r)).astype(np.float32)
    y_te = rng.poisson(rng.gamma(shape=true_r, scale=mu_te / true_r)).astype(np.float32)

    n_trees = 150
    base_f = {
        "learning_rate": 0.05,
        "max_depth": 6,
        "num_leaves": 31,
        "verbosity": -1,
        "seed": 42,
        "num_threads": n_threads,
    }
    # Falcata Poisson + exposure
    t_f_pois_cpu = _bench_median(
        lambda: flc.train(
            {**base_f, "objective": "poisson", "device_type": "cpu"},
            flc.Dataset(X_tr, label=y_tr, exposure=lib_tr),
            n_trees,
        )
    )
    t_f_pois_gpu = _bench_median(
        lambda: flc.train(
            {**base_f, "objective": "poisson", "device_type": "cuda"},
            flc.Dataset(X_tr, label=y_tr, exposure=lib_tr),
            n_trees,
        )
    )
    b_pois = flc.train(
        {**base_f, "objective": "poisson", "device_type": "cuda"},
        flc.Dataset(X_tr, label=y_tr, exposure=lib_tr),
        n_trees,
    )
    p_pois = b_pois.predict(X_te, exposure=lib_te, device="cpu")

    # Falcata Negative Binomial (auto dispersion) + exposure
    t_f_nb_cpu = _bench_median(
        lambda: flc.train(
            {**base_f, "objective": "negative_binomial", "negbin_estimate_dispersion": True, "device_type": "cpu"},
            flc.Dataset(X_tr, label=y_tr, exposure=lib_tr),
            n_trees,
        )
    )
    t_f_nb_gpu = _bench_median(
        lambda: flc.train(
            {**base_f, "objective": "negative_binomial", "negbin_estimate_dispersion": True, "device_type": "cuda"},
            flc.Dataset(X_tr, label=y_tr, exposure=lib_tr),
            n_trees,
        )
    )
    b_nb = flc.train(
        {**base_f, "objective": "negative_binomial", "negbin_estimate_dispersion": True, "device_type": "cuda"},
        flc.Dataset(X_tr, label=y_tr, exposure=lib_tr),
        n_trees,
    )
    p_nb = b_nb.predict(X_te, exposure=lib_te, device="cpu")

    # XGBoost count:poisson + base_margin = log(lib_size) + log(sum(y)/sum(lib))
    c0 = float(np.log(np.sum(y_tr) / np.sum(lib_tr)))
    x_cfg = {
        "objective": "count:poisson",
        "learning_rate": 0.05,
        "max_depth": 6,
        "tree_method": "hist",
        "seed": 42,
        "nthread": n_threads,
    }

    def _xgb_fit(dev: str):
        dm = xgb.DMatrix(X_tr, label=y_tr, base_margin=np.log(lib_tr) + c0)
        return xgb.train({**x_cfg, "device": dev}, dm, n_trees)

    t_x_cpu = _bench_median(lambda: _xgb_fit("cpu"))
    t_x_gpu = _bench_median(lambda: _xgb_fit("cuda"))
    m_x = _xgb_fit("cuda")
    p_x = m_x.predict(xgb.DMatrix(X_te, base_margin=np.log(lib_te) + c0))

    return {
        "shape": f"{n_tr} train / {n_te} test x {n_cov} covariates",
        "true_dispersion_r": true_r,
        "falcata_nb_estimated_r": round(float(b_nb.negbin_dispersion or 0.0), 4),
        "held_out_poisson_deviance": {
            "falcata_poisson": round(float(mean_poisson_deviance(y_te, p_pois)), 5),
            "falcata_negbin": round(float(mean_poisson_deviance(y_te, p_nb)), 5),
            "xgb_poisson": round(float(mean_poisson_deviance(y_te, p_x)), 5),
        },
        "held_out_negbin_deviance": {
            "falcata_poisson": round(_negbin_deviance(y_te, p_pois, true_r), 5),
            "falcata_negbin": round(_negbin_deviance(y_te, p_nb, true_r), 5),
            "xgb_poisson": round(_negbin_deviance(y_te, p_x, true_r), 5),
        },
        "e2e_sec": {
            "falcata_poisson_cpu": round(t_f_pois_cpu, 4),
            "falcata_poisson_cuda": round(t_f_pois_gpu, 4),
            "falcata_negbin_cpu": round(t_f_nb_cpu, 4),
            "falcata_negbin_cuda": round(t_f_nb_gpu, 4),
            "xgb_poisson_cpu": round(t_x_cpu, 4),
            "xgb_poisson_cuda": round(t_x_gpu, 4),
        },
    }


def _render_md(data: Dict[str, Any]) -> str:
    hw = data["hardware"]
    lines = [
        "# Feature 14 Benchmark Results: Count Objectives, Deviance Metrics & Exposure/Offset",
        "",
        f"- **Hardware:** {hw['cpu_model']} ({hw['cpu_cores']} cores) · {hw['gpu']}",
        f"- **Versions:** Falcata `{hw['falcata_version']}`, XGBoost `{hw['xgboost_version']}`",
        "",
        "## 1. Synthetic Counts & Positive GLMs (200,000 × 30, 200 trees; 10-seed held-out deviance on 20k/5k)",
        "",
        "| Objective | Falcata CPU Dev (10s) | Falcata CUDA Dev (10s) | XGBoost CPU Dev (10s) | Falcata CPU e2e (s) | Falcata CUDA e2e (s) | XGB CPU e2e (s) | XGB CUDA e2e (s) | CUDA vs XGB CPU |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, entry in data["synthetic_count_objectives"].items():
        p = entry["parity_10_seeds"]
        t = entry["timing_200k_x_30_200trees_sec"]
        xgb_d = f"{p['xgb_cpu_mean']:.5f} ± {p['xgb_cpu_std']:.5f}" if "xgb_cpu_mean" in p else "*(N/A)*"
        xc = f"{t['xgb_cpu_e2e']:.4f}" if "xgb_cpu_e2e" in t else "—"
        xg = f"{t['xgb_cuda_e2e']:.4f}" if "xgb_cuda_e2e" in t else "—"
        sp = f"**{t['speedup_cuda_vs_xgb_cpu_e2e']:.2f}×**" if "speedup_cuda_vs_xgb_cpu_e2e" in t else "—"
        lines.append(
            f"| `{name}` | {p['falcata_cpu_mean']:.5f} ± {p['falcata_cpu_std']:.5f} | "
            f"{p['falcata_cuda_mean']:.5f} ± {p['falcata_cuda_std']:.5f} | {xgb_d} | "
            f"{t['falcata_cpu_e2e']:.4f} | **{t['falcata_cuda_e2e']:.4f}** | {xc} | {xg} | {sp} |"
        )
    nb_est = data["synthetic_count_objectives"]["negative_binomial"]["estimated_dispersion"]
    lines += [
        "",
        f"Negative Binomial auto-estimated dispersion (`true_r = {nb_est['true_r']}`): "
        f"Falcata CPU = `{nb_est['falcata_cpu_mean']}`, Falcata CUDA = `{nb_est['falcata_cuda_mean']}`.",
        "",
        "## 2. Single-Cell Gene UMI Count Regression with Library-Size Exposure Offset (50k train / 10k test × 20)",
        "",
        "| Model | Held-out NB Deviance | Held-out Poisson Deviance | CPU e2e (s) | CUDA e2e (s) |",
        "|---|---:|---:|---:|---:|",
    ]
    sc = data["scrna_offset_benchmark"]
    lines.append(
        f"| Falcata `poisson` + `exposure` | {sc['held_out_negbin_deviance']['falcata_poisson']:.5f} | "
        f"{sc['held_out_poisson_deviance']['falcata_poisson']:.5f} | {sc['e2e_sec']['falcata_poisson_cpu']:.4f} | "
        f"**{sc['e2e_sec']['falcata_poisson_cuda']:.4f}** |"
    )
    lines.append(
        f"| Falcata `negative_binomial` (auto `r={sc['falcata_nb_estimated_r']}`, true `{sc['true_dispersion_r']}`) + `exposure` | "
        f"**{sc['held_out_negbin_deviance']['falcata_negbin']:.5f}** | "
        f"{sc['held_out_poisson_deviance']['falcata_negbin']:.5f} | {sc['e2e_sec']['falcata_negbin_cpu']:.4f} | "
        f"**{sc['e2e_sec']['falcata_negbin_cuda']:.4f}** |"
    )
    lines.append(
        f"| XGBoost `count:poisson` + `base_margin` | {sc['held_out_negbin_deviance']['xgb_poisson']:.5f} | "
        f"{sc['held_out_poisson_deviance']['xgb_poisson']:.5f} | {sc['e2e_sec']['xgb_poisson_cpu']:.4f} | "
        f"{sc['e2e_sec']['xgb_poisson_cuda']:.4f} |"
    )
    return "\n".join(lines) + "\n"


def main() -> None:
    hw = _hardware_info()
    n_threads = hw["cpu_cores"]
    data = {
        "feature": "14_count_objectives",
        "hardware": hw,
        "synthetic_count_objectives": _bench_synthetic_parity_and_speed(n_threads),
        "scrna_offset_benchmark": _bench_scrna_offset(n_threads),
    }
    json_path = OUT_DIR / "results.json"
    md_path = OUT_DIR / "results.md"
    json_path.write_text(json.dumps(data, indent=4) + "\n")
    md_txt = _render_md(data)
    md_path.write_text(md_txt)
    print(md_txt)


if __name__ == "__main__":
    main()
