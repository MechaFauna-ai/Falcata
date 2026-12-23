#!/usr/bin/env python3
# coding: utf-8
"""Differential & adversarial fuzzer for Falcata FPGA export.

Fuzzes randomized model topologies, objectives, missing-value types, categorical
cardinalities (including >256 case-ROM), extreme float32 scales, export options,
hostile IEEE-754 bit patterns, and malformed C ABI inputs, cross-checking:
  1. Falcata's native C++ predictor (leaf indices + raw score error bound)
  2. Exported standalone C++17 header ref/falcata_model_ref.h
  3. Verilator (and Icarus Verilog) RTL simulation (bit-exact score, leaves, latency, streaming, reset)
"""

from __future__ import annotations

import ctypes
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "python-package"))
import falcata as flc  # noqa: E402
from falcata.basic import _LIB, FalcataError  # noqa: E402


def eda_env():
    env = os.environ.copy()
    extra = os.environ.get("FALCATA_EDA_BIN") or os.environ.get("FALCATA_OSS_CAD_BIN")
    if extra and Path(extra).is_dir():
        env["PATH"] = f"{extra}:{env.get('PATH', '')}"
    return env


def run_cmd(cmd, cwd, env):
    res = subprocess.run(cmd, cwd=cwd, env=env, capture_output=True, text=True, check=False)
    if res.returncode != 0:
        raise RuntimeError(f"Command {cmd} failed in {cwd}:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}")
    return res.stdout


def make_hostile_float32_matrix(rng: np.random.Generator, nrow: int, ncol: int, cat_cols: list[int]) -> np.ndarray:
    """Build a matrix mixing normal floats, exact boundary edge cases, subnormals, NaNs, and raw random u32 bits."""
    X = rng.standard_normal((nrow, ncol)).astype(np.float32)
    specials = np.array(
        [
            0.0,
            -0.0,
            np.nan,
            np.inf,
            -np.inf,
            np.finfo(np.float32).smallest_subnormal,
            -np.finfo(np.float32).smallest_subnormal,
            1e-35,
            -1e-35,
            np.nextafter(np.float32(1e-35), np.float32(np.inf)),
            np.nextafter(np.float32(-1e-35), np.float32(-np.inf)),
            np.finfo(np.float32).max,
            -np.finfo(np.float32).max,
            -0.9999,
            -0.5,
            0.5,
            0.9999,
            1.0,
            1.5,
            -1.0,
            -100.0,
            1e20,
        ],
        dtype=np.float32,
    )
    # Sprinkle specials across 25% of entries
    mask = rng.random((nrow, ncol)) < 0.25
    X[mask] = rng.choice(specials, size=int(mask.sum()))
    # Inject raw random IEEE-754 uint32 bit patterns (including signaling/quiet NaN payloads & denormals) in 10%
    raw_mask = rng.random((nrow, ncol)) < 0.10
    raw_u32 = rng.integers(0, 1 << 32, size=int(raw_mask.sum()), dtype=np.uint32)
    X[raw_mask] = raw_u32.view(np.float32)
    # Also ensure categorical columns get valid + unseen + fractional + negative ids
    for c in cat_cols:
        if c < ncol:
            sub = rng.random(nrow) < 0.5
            X[sub, c] = rng.integers(-3, 320, size=int(sub.sum())).astype(np.float32)
    return X


def fuzz_malformed_inputs(tmp_root: Path):
    """Fuzz invalid options, JSON edge cases, and unsupported model types."""
    rng = np.random.default_rng(1)
    X = rng.standard_normal((120, 6)).astype(np.float32)
    y = (X[:, 0] + 0.1 * rng.standard_normal(120)).astype(np.float32)
    m = flc.train(
        {"objective": "regression", "num_leaves": 7, "verbose": -1, "num_threads": 2},
        flc.Dataset(X, label=y),
        num_boost_round=4,
    )

    bad_jsons = [
        "{bad json",
        "[]",
        "123",
        '"hello"',
        '{"clock_ns": -1.0}',
        '{"clock_ns": 0.0}',
        '{"clock_ns": "fast"}',
        '{"tolerance": 0.0}',
        '{"tolerance": -1e-6}',
        '{"frac_bits": 0}',
        '{"frac_bits": 49}',
        '{"frac_bits": "bad"}',
        '{"input": "fp16"}',
        '{"reload": "processor"}',
        '{"reload": "magic"}',
        '{"adder_levels_per_stage": 0}',
        '{"adder_levels_per_stage": -2}',
        '{"start_iteration": 99}',
        '{"share_comparators": "yes"}',
    ]
    out_dir = tmp_root / "bad_test"
    for bj in bad_jsons:
        rc = _LIB.falcata_export_fpga(
            m._handle,
            ctypes.c_char_p(bj.encode("utf-8")),
            ctypes.c_char_p(str(out_dir).encode("utf-8")),
        )
        assert rc == -1, f"Expected failure for bad options JSON: {bj}"

    # Null/empty out_dir or null booster handle must fail cleanly without crashing.
    assert _LIB.falcata_export_fpga(None, ctypes.c_char_p(b"{}"), ctypes.c_char_p(str(out_dir).encode("utf-8"))) == -1
    assert _LIB.falcata_export_fpga(m._handle, ctypes.c_char_p(b"{}"), ctypes.c_char_p(b"")) == -1
    assert _LIB.falcata_export_fpga(m._handle, ctypes.c_char_p(b"{}"), None) == -1

    # Linear tree refusal
    m_lin = flc.train(
        {"objective": "regression", "linear_tree": True, "num_leaves": 7, "verbose": -1, "num_threads": 2},
        flc.Dataset(X, label=y),
        num_boost_round=2,
    )
    try:
        m_lin.export_fpga(tmp_root / "lin_fail")
        raise AssertionError("Expected linear tree refusal")
    except FalcataError:
        pass

    # Vector leaf refusal (multi-target model loaded directly so it always runs on CPU-only builds too)
    vec_model_str = (
        "tree\n"
        "version=v4\n"
        "num_class=2\n"
        "num_tree_per_iteration=1\n"
        "label_index=0\n"
        "max_feature_idx=1\n"
        "objective=multi_regression num_class:2\n"
        "feature_names=f0 f1\n"
        "feature_infos=none none\n\n"
        "Tree=0\n"
        "num_leaves=2\n"
        "num_cat=0\n"
        "split_feature=0\n"
        "split_gain=1\n"
        "threshold=0.0\n"
        "decision_type=2\n"
        "left_child=-1\n"
        "right_child=-2\n"
        "leaf_value_dim=2\n"
        "leaf_value=0.1 -0.1 0.2 -0.2\n"
        "leaf_weight=1 1\n"
        "leaf_count=1 1\n"
        "internal_value=0\n"
        "internal_weight=2\n"
        "internal_count=2\n"
        "is_linear=0\n"
        "shrinkage=1\n\n"
        "end of trees\n"
    )
    m_vec = flc.Booster(model_str=vec_model_str)
    try:
        m_vec.export_fpga(tmp_root / "vec_fail")
        raise AssertionError("Expected vector-leaf refusal")
    except FalcataError:
        pass

    print("  [PASS] Malformed JSON, C ABI null-pointer, and unsupported-model refusal fuzzing", flush=True)


def fuzz_models(num_trials: int = 32, seed: int = 2026):
    rng = np.random.default_rng(seed)
    env = eda_env()
    has_verilator = shutil.which("verilator", path=env["PATH"]) is not None
    has_iverilog = shutil.which("iverilog", path=env["PATH"]) is not None
    assert has_verilator, "verilator must be available for RTL differential fuzzing"

    t_start = time.perf_counter()
    total_vectors_checked = 0
    total_trees_checked = 0

    with tempfile.TemporaryDirectory(prefix="falcata_fpga_fuzz_") as tmp_s:
        tmp_root = Path(tmp_s)
        fuzz_malformed_inputs(tmp_root)

        for trial in range(num_trials):
            # Pick randomized model configuration
            scenario = trial % 8
            F = int(rng.choice([1, 3, 6, 12, 24]))
            n_rows = int(rng.choice([250, 500, 900]))
            num_leaves = int(rng.choice([2, 3, 5, 11, 15, 31]))
            num_rounds = int(rng.choice([1, 2, 3, 5, 7, 11, 16]))

            cat_cols: list[int] = []
            X = rng.standard_normal((n_rows, F)).astype(np.float32)

            # Scale stress on scenario 5 (tiny/huge values around kZeroThreshold & large magnitudes)
            if scenario == 5:
                scale = float(rng.choice([1e-34, 1e-6, 1e4]))
                X = (X * scale).astype(np.float32)

            # Inject NaNs and zeros into training data
            if rng.random() < 0.7:
                X[rng.random(X.shape) < 0.08] = np.nan
            if rng.random() < 0.7:
                X[rng.random(X.shape) < 0.08] = 0.0

            # Categorical columns on scenarios 2, 6, 7
            if scenario in (2, 6, 7) and F >= 2:
                n_cat = min(F - 1, int(rng.integers(1, 3)))
                cat_cols = list(range(F - n_cat, F))
                for c in cat_cols:
                    # Scenario 7 stresses high cardinality (>256 -> case-ROM path in Verilog!)
                    hi_card = 300 if scenario == 7 else int(rng.choice([4, 15, 70]))
                    X[:, c] = rng.integers(0, hi_card, size=n_rows).astype(np.float32)

            # Objective & boosting type
            boosting = "rf" if scenario == 4 else "gbdt"
            if scenario == 1:
                obj = "binary"
                y = (np.nan_to_num(X[:, 0]) > 0.0).astype(np.float32)
                num_class = 1
            elif scenario == 3:
                obj = "multiclass"
                num_class = int(rng.choice([3, 5]))
                y = rng.integers(0, num_class, size=n_rows).astype(np.int32)
            else:
                obj = "regression"
                y = (
                    1.5 * np.nan_to_num(X[:, 0])
                    - 0.7 * np.nan_to_num(X[:, min(1, F - 1)]) ** 2
                    + 0.3 * rng.standard_normal(n_rows)
                ).astype(np.float32)
                if scenario == 5:
                    y = (y * float(rng.choice([1e-3, 1.0, 1e3]))).astype(np.float32)
                num_class = 1

            use_missing = bool(rng.choice([True, False]))
            zero_as_missing = bool(rng.choice([True, False])) if use_missing else False

            params = {
                "boosting_type": boosting,
                "objective": obj,
                "num_leaves": num_leaves,
                "learning_rate": 0.15 if boosting == "gbdt" else 1.0,
                "min_data_in_leaf": 5,
                "use_missing": use_missing,
                "zero_as_missing": zero_as_missing,
                "verbose": -1,
                "num_threads": 2,
                "seed": int(seed + trial),
            }
            if num_class > 1:
                params["num_class"] = num_class
            if boosting == "rf":
                params["bagging_freq"] = 1
                params["bagging_fraction"] = 0.8
                params["feature_fraction"] = 0.8

            dtrain = flc.Dataset(X, label=y, categorical_feature=cat_cols if cat_cols else "auto")
            model = flc.train(params, dtrain, num_boost_round=num_rounds)

            # Occasionally merge two boosters (scenario 6)
            if scenario == 6 and num_class == 1 and boosting == "gbdt":
                params2 = dict(params, seed=int(seed + trial + 1000))
                m2 = flc.train(params2, dtrain, num_boost_round=max(1, num_rounds // 2))
                model = flc.merge_boosters([model, m2])

            # Pick randomized export options (respecting 8-bit binned limit when cat > 254)
            inp_mode = "float32" if (scenario == 7 or rng.random() < 0.72) else "binned"
            reload_mode = "leaves" if rng.random() < 0.25 else "none"
            share_cmp = bool(rng.random() < 0.85)
            adder_lps = int(rng.choice([1, 1, 2, 3]))
            fb = "auto" if rng.random() < 0.6 else int(rng.choice([14, 18, 22, 26]))
            emit_argmax = bool(num_class > 1 and rng.random() < 0.5)
            axi_stream = bool(rng.random() < 0.3)

            # Generate hostile calibration vectors to inject straight into tb/vectors.hex!
            X_hostile = make_hostile_float32_matrix(rng, nrow=96, ncol=F, cat_cols=cat_cols)

            tdir = tmp_root / f"trial_{trial:02d}"
            try:
                rep = model.export_fpga(
                    tdir,
                    input=inp_mode,
                    reload=reload_mode,
                    share_comparators=share_cmp,
                    frac_bits=fb,
                    tolerance=1e-6,
                    adder_levels_per_stage=adder_lps,
                    emit_argmax=emit_argmax,
                    axi_stream=axi_stream,
                    calibration_data=X_hostile,
                    max_calib_rows=96,
                    num_synthetic_rows=64,
                    seed=int(seed + trial),
                )
            except FalcataError as exc:
                # Acceptable only if binned mode legitimately refused >254 thresholds/cat_id
                if inp_mode == "binned" and (
                    "exceeding 8-bit" in str(exc) or "both numeric and categorical" in str(exc)
                ):
                    rep = model.export_fpga(
                        tdir,
                        input="float32",
                        reload=reload_mode,
                        share_comparators=share_cmp,
                        frac_bits=fb,
                        tolerance=1e-6,
                        adder_levels_per_stage=adder_lps,
                        emit_argmax=emit_argmax,
                        axi_stream=axi_stream,
                        calibration_data=X_hostile,
                        max_calib_rows=96,
                        num_synthetic_rows=64,
                        seed=int(seed + trial),
                    )
                    inp_mode = "float32"
                else:
                    raise

            # 1. Verify standalone C++17 reference header
            out_ref = run_cmd(["make", "check_ref"], cwd=tdir / "sim", env=env)
            assert "PASS check_ref" in out_ref

            # 2. Verify Verilator RTL simulation (all 5 checks + reload check if leaves)
            out_v = run_cmd(["make", "verilator"], cwd=tdir / "sim", env=env)
            assert "PASS tb_model" in out_v

            # 3. Also verify Icarus Verilog on every 4th trial!
            if has_iverilog and (trial % 4 == 0):
                out_iv = run_cmd(["make", "iverilog"], cwd=tdir / "sim", env=env)
                assert "PASS tb_model" in out_iv

            # 4. Independent Python Falcata predict cross-check on X_hostile!
            #    Verify Python predict(pred_leaf=True) matches ref_leaves on finite/NaN rows!
            if inp_mode == "float32":
                py_leaves = model.predict(X_hostile, pred_leaf=True)
                if py_leaves.ndim == 1:
                    py_leaves = py_leaves.reshape(-1, 1)
                # Parse expected_leaves.hex first 96 rows and compare bit-for-bit!
                el_lines = (tdir / "tb/expected_leaves.hex").read_text().strip().splitlines()
                dbg_bits = max(1, (max(1, rep["max_leaves_per_tree"] - 1)).bit_length())
                T_tot = rep["num_trees"]
                for r_idx in range(min(96, len(el_lines))):
                    val_int = int(el_lines[r_idx], 16)
                    mask = (1 << dbg_bits) - 1
                    for ti in range(T_tot):
                        hw_leaf = (val_int >> (ti * dbg_bits)) & mask
                        assert hw_leaf == int(py_leaves[r_idx, ti]), (
                            f"Trial {trial} row {r_idx} tree {ti}: hw_leaf={hw_leaf} != py_leaf={py_leaves[r_idx, ti]}"
                        )

            total_vectors_checked += rep["num_test_vectors"]
            total_trees_checked += rep["num_trees"]
            print(
                f"  [PASS {trial + 1:2d}/{num_trials}] {boosting}/{obj:10s} C={num_class} T={rep['num_trees']:2d} "
                f"Lmax={rep['max_leaves_per_tree']:2d} F={F:2d} cat={len(cat_cols)} miss=({int(use_missing)},{int(zero_as_missing)}) "
                f"in={inp_mode:7s} rel={reload_mode:6s} lps={adder_lps} vecs={rep['num_test_vectors']:4d}",
                flush=True,
            )

    dt = time.perf_counter() - t_start
    print(
        f"\nALL {num_trials} DIFFERENTIAL FUZZ TRIALS PASSED in {dt:.1f}s "
        f"({total_vectors_checked:,} vectors x {total_trees_checked:,} total tree instances, 0 mismatches)!",
        flush=True,
    )


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 32
    fuzz_models(num_trials=n)
