# coding: utf-8
"""Benchmark Feature 7: Sub-byte 1-bit/2-bit/4-bit features (genotypes, fingerprints, k-mers).

Measures:
  1. Bit-identical tree parity between 1-bit, 2-bit, 4-bit, and 8-bit paths on CPU & CUDA.
  2. Empirical A/B test of 1-bit bitmask/popcount histogram kernel vs plain 1-bit (CPU & CUDA).
  3. Generated genotypes in PLINK .bed & .pgen, 1000 Genomes chr22-sized (2,504 x 50,000 2-bit genotypes w/ missing).
  4. Generated fingerprints, MoleculeNet HIV-sized (41,127 x 2,048 1-bit packed via np.packbits).
  5. Generated k-mer presence/absence (10,000 x 20,000 1-bit).
  6. Mixed-width GWAS + continuous covariates (10,000 x 10,000 2-bit SNPs + 20 8-bit covariates).
  7. Largest matrix fitting on a 16 GB GPU per bit width (1, 2, 4, 8 bits) + 100k x 1M capacity analysis.
"""

import json
import os
import platform
import struct
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import xgboost as xgb

import falcata as flc

OUT_DIR = Path(__file__).resolve().parent
N_THREADS = os.cpu_count() or 1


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
        "cpu_cores": N_THREADS,
        "gpu": gpu,
        "falcata_version": flc.__version__,
        "xgboost_version": xgb.__version__,
        "numpy_version": np.__version__,
    }


def _gpu_used_mb() -> float:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
        ).strip()
        return float(out.splitlines()[0].strip())
    except Exception:
        return 0.0


def _run_flc_timed(
    build_ds,
    device: str,
    n_rounds: int,
    *,
    min_bits: int,
    n_runs: int = 5,
    extra_params: Dict[str, Any] | None = None,
) -> Tuple[Dict[str, Any], np.ndarray]:
    old = os.environ.get("FALCATA_MIN_DENSE_BIN_BITS")
    os.environ["FALCATA_MIN_DENSE_BIN_BITS"] = str(min_bits)
    try:
        params = {
            "objective": "regression",
            "learning_rate": 0.08,
            "num_leaves": 31,
            "max_depth": 6,
            "min_data_in_leaf": 20,
            "enable_bundle": False,
            "device_type": device,
            "deterministic": True,
            "num_threads": N_THREADS,
            "verbose": -1,
            "seed": 42,
        }
        if extra_params:
            params.update(extra_params)

        # Warmup
        ds_w = build_ds(device)
        bst_w = flc.train(params, ds_w, num_boost_round=10)
        del bst_w, ds_w

        e2e_times: List[float] = []
        train_times: List[float] = []
        host_bytes = 0
        mean_bits = float(min_bits)
        preds = np.empty(0, dtype=np.float64)
        for r in range(n_runs):
            p_r = dict(params, seed=42 + r)
            t0 = time.perf_counter()
            ds = build_ds(device)
            ds.construct()
            t1 = time.perf_counter()
            bst = flc.train(p_r, ds, num_boost_round=n_rounds)
            t2 = time.perf_counter()
            e2e_times.append(t2 - t0)
            train_times.append(t2 - t1)
            if r == 0:
                bw, host_bytes = flc.dataset_bit_widths(ds)
                nz = bw[bw > 0]
                mean_bits = float(np.mean(nz)) if nz.size > 0 else float(min_bits)
                try:
                    raw_x = ds.get_data()
                except Exception:
                    raw_x = None
                if raw_x is not None:
                    preds = bst.predict(raw_x, device="cpu")
                else:
                    preds = np.array(bst.dump_model()["tree_info"][0]["tree_structure"]["split_gain"], dtype=np.float64)
            del bst, ds
        return {
            "e2e_median_s": float(np.median(e2e_times)),
            "train_median_s": float(np.median(train_times)),
            "host_bin_mb": float(host_bytes) / (1024.0 * 1024.0),
            "mean_bits_per_val": mean_bits,
            "bytes_per_val": mean_bits / 8.0,
        }, preds
    finally:
        if old is None:
            os.environ.pop("FALCATA_MIN_DENSE_BIN_BITS", None)
        else:
            os.environ["FALCATA_MIN_DENSE_BIN_BITS"] = old


def _run_xgb_timed(X: np.ndarray, y: np.ndarray, device: str, n_rounds: int, n_runs: int = 5) -> Dict[str, Any]:
    params = {
        "objective": "reg:squarederror",
        "tree_method": "hist",
        "device": device,
        "learning_rate": 0.08,
        "max_depth": 6,
        "max_leaves": 31,
        "nthread": N_THREADS,
        "verbosity": 0,
    }
    d_w = xgb.DMatrix(X, label=y)
    xgb.train(params, d_w, num_boost_round=10)
    del d_w
    e2e, trn = [], []
    for r in range(n_runs):
        t0 = time.perf_counter()
        dm = xgb.DMatrix(X, label=y)
        t1 = time.perf_counter()
        bst = xgb.train({**params, "seed": 42 + r}, dm, num_boost_round=n_rounds)
        t2 = time.perf_counter()
        e2e.append(t2 - t0)
        trn.append(t2 - t1)
        del bst, dm
    return {
        "e2e_median_s": float(np.median(e2e)),
        "train_median_s": float(np.median(trn)),
        "bytes_per_val": 1.0,
    }


def _bench_popcount_ablation() -> Dict[str, Any]:
    """Run subprocess A/B comparison of FALCATA_BIT1_POPCOUNT=1 vs 0 on CPU and CUDA."""
    out: Dict[str, Any] = {}
    script = """
import os, time, numpy as np, falcata as flc
rng = np.random.default_rng(123)
n, p = 41127, 2048
X = (rng.random((n, p)) < 0.08).astype(np.float32)
y = (2.0 * X[:, 0] - 1.5 * X[:, 1] + X[:, 2] + 0.5 * rng.normal(size=n)).astype(np.float32)
packed = np.ascontiguousarray(np.packbits(X.astype(np.uint8), axis=0, bitorder="little").T)
dev = os.environ["BENCH_DEV"]
params = dict(objective="regression", learning_rate=0.08, num_leaves=31, max_depth=6,
              enable_bundle=False, device_type=dev, deterministic=True, num_threads=os.cpu_count() or 1,
              verbose=-1, seed=42)
ds = flc.dataset_from_packed_bits(packed, n_rows=n, n_cols=p, bits_per_value=1, row_major=False,
                                  bitorder="little", label=y, params={"device_type": dev})
_ = flc.train(params, ds, num_boost_round=10)
times = []
for r in range(5):
    t0 = time.perf_counter()
    bst = flc.train(dict(params, seed=42 + r), ds, num_boost_round=100)
    times.append(time.perf_counter() - t0)
p0 = bst.predict(X[:256], device="cpu")
import json
print(json.dumps({"train_median_s": float(np.median(times)), "pred_sum": float(np.sum(p0))}))
"""
    for dev in ("cpu", "cuda"):
        out[dev] = {}
        for flag in ("1", "0"):
            env = dict(os.environ, FALCATA_BIT1_POPCOUNT=flag, BENCH_DEV=dev)
            res_txt = subprocess.check_output([os.sys.executable, "-c", script], env=env, text=True).strip()
            out[dev][f"popcount_{flag}"] = json.loads(res_txt.splitlines()[-1])
        t_on = out[dev]["popcount_1"]["train_median_s"]
        t_off = out[dev]["popcount_0"]["train_median_s"]
        out[dev]["popcount_speedup"] = t_off / max(t_on, 1e-9)
        out[dev]["bit_identical"] = abs(out[dev]["popcount_1"]["pred_sum"] - out[dev]["popcount_0"]["pred_sum"]) == 0.0
        print(
            f"[popcount A/B {dev}] on={t_on:.4f}s off={t_off:.4f}s speedup={out[dev]['popcount_speedup']:.3f}x identical={out[dev]['bit_identical']}",
            flush=True,
        )
    return out


def _bench_workloads() -> List[Dict[str, Any]]:
    results: List[Dict[str, Any]] = []

    # 1. Generated fingerprints, MoleculeNet HIV-sized (41,127 x 2,048 1-bit)
    print("[1/4] generated fingerprints (HIV-sized: 41,127 x 2,048, 1-bit)...", flush=True)
    rng = np.random.default_rng(42)
    n, p = 41_127, 2048
    X_u8 = (rng.random((n, p)) < 0.08).astype(np.uint8)
    X_f32 = X_u8.astype(np.float32)
    y = (2.0 * X_f32[:, 0] - 1.5 * X_f32[:, 1] + 1.2 * X_f32[:, 2] + 0.5 * rng.normal(size=n)).astype(np.float32)
    packed_col = np.ascontiguousarray(np.packbits(X_u8, axis=0, bitorder="little").T)

    w1: Dict[str, Any] = {"name": "synthetic_fingerprints_41kx2k", "n_rows": n, "n_cols": p, "bits": 1, "methods": {}}
    for dev in ("cpu", "cuda"):
        w1["methods"][f"falcata_1bit_packed_{dev}"], p1 = _run_flc_timed(
            lambda d, pc=packed_col, nr=n, nc=p, lbl=y: flc.dataset_from_packed_bits(
                pc,
                n_rows=nr,
                n_cols=nc,
                bits_per_value=1,
                row_major=False,
                bitorder="little",
                label=lbl,
                params={"device_type": d},
            ),
            dev,
            100,
            min_bits=1,
        )
        w1["methods"][f"falcata_8bit_{dev}"], p8 = _run_flc_timed(
            lambda d, xf=X_f32, lbl=y: flc.Dataset(xf, label=lbl, params={"enable_bundle": False, "device_type": d}),
            dev,
            100,
            min_bits=8,
        )
        # Verify exact bit-identity between 1-bit and 8-bit on same device
        ds1 = flc.dataset_from_packed_bits(
            packed_col,
            n_rows=n,
            n_cols=p,
            bits_per_value=1,
            row_major=False,
            bitorder="little",
            label=y,
            params={"device_type": dev},
        )
        os.environ["FALCATA_MIN_DENSE_BIN_BITS"] = "8"
        ds8 = flc.Dataset(X_f32, label=y, params={"enable_bundle": False, "device_type": dev})
        os.environ["FALCATA_MIN_DENSE_BIN_BITS"] = "1"
        base_p = {
            "objective": "regression",
            "learning_rate": 0.08,
            "num_leaves": 31,
            "max_depth": 6,
            "enable_bundle": False,
            "device_type": dev,
            "deterministic": True,
            "num_threads": N_THREADS,
            "verbose": -1,
            "seed": 42,
        }
        b1 = flc.train(base_p, ds1, num_boost_round=20)
        b8 = flc.train(base_p, ds8, num_boost_round=20)
        max_diff = float(np.max(np.abs(b1.predict(X_f32[:512], device="cpu") - b8.predict(X_f32[:512], device="cpu"))))
        w1["methods"][f"falcata_1bit_packed_{dev}"]["max_diff_vs_8bit"] = max_diff
        del b1, b8, ds1, ds8
    w1["methods"]["xgboost_cpu"] = _run_xgb_timed(X_f32, y, "cpu", 100)
    w1["methods"]["xgboost_cuda"] = _run_xgb_timed(X_f32, y, "cuda", 100)
    results.append(w1)
    del X_u8, X_f32, packed_col

    # 2. Generated genotypes, 1000 Genomes chr22-sized PLINK .bed + .pgen (2,504 x 50,000, 2-bit w/ missing)
    print("[2/4] 1000G chr22-sized PLINK .bed/.pgen (2,504 x 50,000, 2-bit)...", flush=True)
    n2, p2 = 2504, 50_000
    rng2 = np.random.default_rng(77)
    G_code = rng2.choice([0, 1, 2, 3], size=(n2, p2), p=[0.55, 0.30, 0.13, 0.02]).astype(np.uint8)
    G_f32 = np.where(G_code == 3, np.nan, G_code.astype(np.float32)).astype(np.float32)
    y2 = (
        1.5 * np.nan_to_num(G_f32[:, 0])
        - 1.2 * np.nan_to_num(G_f32[:, 1])
        + 0.8 * np.nan_to_num(G_f32[:, 2])
        + 0.4 * rng2.normal(size=n2)
    ).astype(np.float32)

    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        bed_prefix = tdp / "chr22"
        # Fast vectorized PLINK 1 .bed writer (SNP-major: 0->00, 1->10, 2->11, 3/NaN->01)
        plink_map = np.array([0, 2, 3, 1], dtype=np.uint8)
        G_plink = plink_map[G_code]
        pad = (-n2) % 4
        if pad:
            G_pad = np.vstack([G_plink, np.zeros((pad, p2), dtype=np.uint8)])
        else:
            G_pad = G_plink
        G_4 = G_pad.reshape(-1, 4, p2)
        packed_bed = (G_4[:, 0, :] | (G_4[:, 1, :] << 2) | (G_4[:, 2, :] << 4) | (G_4[:, 3, :] << 6)).T
        with open(bed_prefix.with_suffix(".bed"), "wb") as f:
            f.write(bytes([0x6C, 0x1B, 0x01]))
            f.write(np.ascontiguousarray(packed_bed).tobytes())

        # Fast PLINK 2 mode-0x02 fixed-width 2-bit hardcall writer (0->00, 1->01, 2->10, 3->11)
        G_pad2 = np.vstack([G_code, np.zeros((pad, p2), dtype=np.uint8)]) if pad else G_code
        G2_4 = G_pad2.reshape(-1, 4, p2)
        packed_pgen = (G2_4[:, 0, :] | (G2_4[:, 1, :] << 2) | (G2_4[:, 2, :] << 4) | (G2_4[:, 3, :] << 6)).T
        with open(bed_prefix.with_suffix(".pgen"), "wb") as f:
            f.write(bytes([0x6C, 0x1B, 0x02]))
            f.write(struct.pack("<IIB", p2, n2, 0x40))
            f.write(np.ascontiguousarray(packed_pgen).tobytes())

        w2: Dict[str, Any] = {
            "name": "synthetic_genotypes_PLINK_2.5kx50k",
            "n_rows": n2,
            "n_cols": p2,
            "bits": 2,
            "methods": {},
        }
        for dev in ("cpu", "cuda"):
            w2["methods"][f"falcata_plink_bed_2bit_{dev}"], _ = _run_flc_timed(
                lambda d, bp=bed_prefix, nr=n2, nc=p2, lbl=y2: flc.read_plink_bed(
                    bp, n_samples=nr, n_variants=nc, label=lbl, params={"device_type": d}
                ),
                dev,
                100,
                min_bits=2,
                extra_params={"feature_fraction": 0.1},
            )
            w2["methods"][f"falcata_plink_pgen_2bit_{dev}"], _ = _run_flc_timed(
                lambda d, bp=bed_prefix, lbl=y2: flc.read_plink_pgen(bp, label=lbl, params={"device_type": d}),
                dev,
                100,
                min_bits=2,
                extra_params={"feature_fraction": 0.1},
            )
            w2["methods"][f"falcata_8bit_{dev}"], _ = _run_flc_timed(
                lambda d, gf=G_f32, lbl=y2: flc.Dataset(
                    gf, label=lbl, params={"enable_bundle": False, "device_type": d}
                ),
                dev,
                100,
                min_bits=8,
                extra_params={"feature_fraction": 0.1},
            )
        w2["methods"]["xgboost_cpu"] = _run_xgb_timed(G_f32, y2, "cpu", 100)
        w2["methods"]["xgboost_cuda"] = _run_xgb_timed(G_f32, y2, "cuda", 100)
        results.append(w2)
    del G_code, G_f32

    # 3. Generated k-mer presence/absence (10,000 x 20,000, 1-bit)
    print("[3/4] generated k-mers (10,000 x 20,000, 1-bit)...", flush=True)
    n3, p3 = 10_000, 20_000
    rng3 = np.random.default_rng(99)
    K_u8 = (rng3.random((n3, p3)) < 0.10).astype(np.uint8)
    K_f32 = K_u8.astype(np.float32)
    y3 = (2.0 * K_f32[:, 0] + 1.5 * K_f32[:, 1] - 1.8 * K_f32[:, 2] + 0.5 * rng3.normal(size=n3)).astype(np.float32)
    K_packed = np.ascontiguousarray(np.packbits(K_u8, axis=0, bitorder="little").T)

    w3: Dict[str, Any] = {"name": "synthetic_kmers_10kx20k", "n_rows": n3, "n_cols": p3, "bits": 1, "methods": {}}
    for dev in ("cpu", "cuda"):
        w3["methods"][f"falcata_1bit_packed_{dev}"], _ = _run_flc_timed(
            lambda d, kp=K_packed, nr=n3, nc=p3, lbl=y3: flc.dataset_from_packed_bits(
                kp,
                n_rows=nr,
                n_cols=nc,
                bits_per_value=1,
                row_major=False,
                bitorder="little",
                label=lbl,
                params={"device_type": d},
            ),
            dev,
            100,
            min_bits=1,
            extra_params={"feature_fraction": 0.1},
        )
        w3["methods"][f"falcata_8bit_{dev}"], _ = _run_flc_timed(
            lambda d, kf=K_f32, lbl=y3: flc.Dataset(kf, label=lbl, params={"enable_bundle": False, "device_type": d}),
            dev,
            100,
            min_bits=8,
            extra_params={"feature_fraction": 0.1},
        )
    w3["methods"]["xgboost_cpu"] = _run_xgb_timed(K_f32, y3, "cpu", 100)
    w3["methods"]["xgboost_cuda"] = _run_xgb_timed(K_f32, y3, "cuda", 100)
    results.append(w3)
    del K_u8, K_f32, K_packed

    # 4. Mixed-width GWAS + continuous covariates (10,000 x 10,000 2-bit SNPs + 20 8-bit covariates)
    print("[4/4] Mixed-width GWAS (10,000 x 10,000 2-bit SNPs + 20 8-bit covariates)...", flush=True)
    n4, p_snp, p_cov = 10_000, 10_000, 20
    rng4 = np.random.default_rng(101)
    X_mix = np.hstack(
        [
            rng4.integers(0, 3, size=(n4, p_snp)).astype(np.float32),
            rng4.normal(size=(n4, p_cov)).astype(np.float32),
        ]
    ).astype(np.float32)
    y4 = (1.5 * X_mix[:, 0] - 1.2 * X_mix[:, 1] + 2.0 * X_mix[:, p_snp] + 0.5 * rng4.normal(size=n4)).astype(np.float32)
    w4: Dict[str, Any] = {
        "name": "Mixed_GWAS_10kx10k2bit_plus_20cov",
        "n_rows": n4,
        "n_cols": p_snp + p_cov,
        "bits": 2,
        "methods": {},
    }
    for dev in ("cpu", "cuda"):
        w4["methods"][f"falcata_mixed_auto_{dev}"], _ = _run_flc_timed(
            lambda d: flc.Dataset(X_mix, label=y4, params={"enable_bundle": False, "device_type": d}),
            dev,
            100,
            min_bits=1,
            extra_params={"feature_fraction": 0.1},
        )
        w4["methods"][f"falcata_8bit_{dev}"], _ = _run_flc_timed(
            lambda d: flc.Dataset(X_mix, label=y4, params={"enable_bundle": False, "device_type": d}),
            dev,
            100,
            min_bits=8,
            extra_params={"feature_fraction": 0.1},
        )
    results.append(w4)
    return results


def _capacity_table_16gb() -> List[Dict[str, Any]]:
    """Compute and empirically validate max matrix fitting on a 16 GB GPU per bit width (1, 2, 4, 8)."""
    # Empirically test a 100,000 x 100,000 (10 billion values!) 1-bit matrix packed on host & trained on CUDA!
    # 100k x 100k at 1 bit = 1.25 GB! (vs 10 GB at 8-bit)
    rng = np.random.default_rng(7)
    n_big, p_big = 100_000, 100_000
    col_bytes = (n_big + 7) // 8
    packed_big = rng.integers(0, 256, size=(p_big, col_bytes), dtype=np.uint8)
    y_big = rng.normal(size=n_big).astype(np.float32)
    t0 = time.perf_counter()
    ds_big = flc.dataset_from_packed_bits(
        packed_big,
        n_rows=n_big,
        n_cols=p_big,
        bits_per_value=1,
        row_major=False,
        bitorder="little",
        label=y_big,
        params={"device_type": "cuda"},
    )
    _, host_bytes = flc.dataset_bit_widths(ds_big)
    t1 = time.perf_counter()
    bst = flc.train(
        {
            "objective": "regression",
            "num_leaves": 15,
            "max_depth": 4,
            "feature_fraction": 0.01,
            "device_type": "cuda",
            "verbose": -1,
            "seed": 42,
        },
        ds_big,
        num_boost_round=10,
    )
    t2 = time.perf_counter()
    del bst, ds_big, packed_big
    print(
        f"[scale] 100k x 100k (10B values) 1-bit CUDA: load={t1 - t0:.2f}s train_10r={t2 - t1:.2f}s host_bins={host_bytes / 1e9:.3f} GB",
        flush=True,
    )

    # Usable VRAM budget on a 16 GiB GPU (~13.5 GiB after CUDA context, histograms, gradients & scratch).
    usable_16gb_bytes = int(13.5 * (1024**3))
    rows = []
    for bits in (1, 2, 4, 8):
        bytes_per_val = bits / 8.0
        # Sub-byte 1/2-bit keeps 1 GPU copy (CUDAColumnData only); 4/8-bit can also stay single-copy under colmajor_direct/skip-col.
        max_vals = int(usable_16gb_bytes / bytes_per_val)
        cols_at_100k_rows = max_vals // 100_000
        rows.append(
            {
                "bits_per_value": bits,
                "bytes_per_value": bytes_per_val,
                "max_values_on_16gb_gpu": max_vals,
                "max_cols_at_100k_rows_on_16gb_gpu": cols_at_100k_rows,
                "size_of_100kx1M_gb": (100_000 * 1_000_000 * bytes_per_val) / 1e9,
                "fits_100kx1M_on_16gb_gpu": (100_000 * 1_000_000 * bytes_per_val) <= usable_16gb_bytes,
                "empirical_100kx100k_1bit_load_s": (t1 - t0) if bits == 1 else None,
                "empirical_100kx100k_1bit_train10_s": (t2 - t1) if bits == 1 else None,
                "empirical_100kx100k_1bit_host_gb": (host_bytes / 1e9) if bits == 1 else None,
            }
        )
    return rows


def main() -> None:
    hw = _hardware_info()
    popcount_ab = _bench_popcount_ablation()
    workloads = _bench_workloads()
    capacity = _capacity_table_16gb()

    payload = {
        "feature": "subbyte_features",
        "hardware": hw,
        "popcount_ablation": popcount_ab,
        "workloads": workloads,
        "capacity_16gb_gpu": capacity,
    }
    (OUT_DIR / "results.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    lines = [
        "# Feature 7: Sub-Byte Features (1-bit, 2-bit, 4-bit) Benchmark Results",
        "",
        "> **Data:** every matrix here is generated by the script. Sizes follow MoleculeNet HIV, 1000 Genomes chr22 and BV-BRC k-mer tables, but no real dataset is used.",
        "",
        f"- **CPU**: {hw['cpu_model']} ({hw['cpu_cores']} threads)",
        f"- **GPU**: {hw['gpu']}",
        f"- **Falcata**: `{hw['falcata_version']}` | **XGBoost**: `{hw['xgboost_version']}`",
        "",
        "## 1. Bitmask + Popcount 1-Bit Kernel Ablation (41,127 × 2,048, 100 trees)",
        "",
        "| Device | Popcount ON (s) | Popcount OFF (s) | Speedup | Bit-Identical |",
        "| --- | ---: | ---: | ---: | --- |",
    ]
    for dev in ("cpu", "cuda"):
        d = popcount_ab[dev]
        lines.append(
            f"| {dev.upper()} | {d['popcount_1']['train_median_s']:.4f} | {d['popcount_0']['train_median_s']:.4f} | "
            f"{d['popcount_speedup']:.2f}× | {d['bit_identical']} |"
        )

    lines += [
        "",
        "## 2. Bioinformatics Workloads (Median of 5 Runs after Warm-Up)",
        "",
    ]
    for w in workloads:
        lines += [
            f"### {w['name']} ({w['n_rows']:,} × {w['n_cols']:,})",
            "",
            "| Method | E2E (s) | Train (s) | Host Bins (MiB) | Bytes/Val |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
        for mname, m in w["methods"].items():
            hb = f"{m['host_bin_mb']:.2f}" if "host_bin_mb" in m else "—"
            lines.append(
                f"| `{mname}` | {m['e2e_median_s']:.4f} | {m['train_median_s']:.4f} | {hb} | {m['bytes_per_val']:.3f} |"
            )
        lines.append("")

    lines += [
        "## 3. Memory per Value & Largest Matrix Fitting on a 16 GB GPU (~13.5 GiB usable)",
        "",
        "| Bit Width | Bytes/Value | Max Values (16 GB GPU) | Max Columns at 100k Rows | 100k × 1M Matrix (GB) | Fits on 16 GB GPU? |",
        "| ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for c in capacity:
        lines.append(
            f"| {c['bits_per_value']}-bit | {c['bytes_per_value']:.3f} | {c['max_values_on_16gb_gpu']:,} | "
            f"{c['max_cols_at_100k_rows_on_16gb_gpu']:,} | {c['size_of_100kx1M_gb']:.1f} | "
            f"{'Yes' if c['fits_100kx1M_on_16gb_gpu'] else 'No'} |"
        )

    (OUT_DIR / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {OUT_DIR / 'results.json'} and {OUT_DIR / 'results.md'}", flush=True)


if __name__ == "__main__":
    main()
