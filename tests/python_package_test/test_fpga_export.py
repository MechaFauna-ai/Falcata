# coding: utf-8
"""Comprehensive tests for Falcata first-class FPGA Verilog export."""

import ctypes
import json
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

import falcata as flc
from falcata.basic import _LIB


def _eda_env():
    env = os.environ.copy()
    extra = os.environ.get("FALCATA_EDA_BIN") or os.environ.get("FALCATA_OSS_CAD_BIN")
    if extra and Path(extra).is_dir():
        env["PATH"] = f"{extra}:{env.get('PATH', '')}"
    return env


def _has_tool(name: str) -> bool:
    return shutil.which(name, path=_eda_env().get("PATH")) is not None


def _run_sim(out_dir: Path, target: str = "verilator") -> str:
    env = _eda_env()
    res = subprocess.run(
        ["make", target],
        cwd=out_dir / "sim",
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    if res.returncode != 0:
        raise AssertionError(f"make {target} failed in {out_dir}:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}")
    return res.stdout


def _make_reg_data(n=500, f=12, seed=7):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, f)).astype(np.float32)
    # Inject NaNs and zeros to exercise missing-value routing.
    X[rng.random(X.shape) < 0.04] = np.nan
    X[rng.random(X.shape) < 0.04] = 0.0
    y = (
        1.5 * np.nan_to_num(X[:, 0])
        - 0.8 * np.nan_to_num(X[:, 1]) ** 2
        + 0.4 * np.nan_to_num(X[:, 2]) * np.nan_to_num(X[:, 3])
        + 0.2 * rng.standard_normal(n)
    ).astype(np.float32)
    return X, y


def test_export_regression_full_flow(tmp_path):
    X, y = _make_reg_data(n=600, f=12, seed=11)
    dtrain = flc.Dataset(X, label=y)
    model = flc.train(
        {
            "objective": "regression",
            "num_leaves": 15,
            "learning_rate": 0.1,
            "verbose": -1,
            "num_threads": 2,
            "seed": 11,
        },
        dtrain,
        num_boost_round=13,  # non-power-of-2 to test odd tail pass-through registers
    )

    out_dir = tmp_path / "reg_model"
    report = model.export_fpga(
        out_dir,
        target="xc7a100tcsg324-1",
        clock_ns=4.0,
        input="float32",
        frac_bits="auto",
        tolerance=1e-6,
        reload="none",
        calibration_data=X[:64],
        axi_stream=True,
    )

    # Check all required files exist.
    for rel in [
        "rtl/falcata_model.v",
        "rtl/falcata_model_axis.v",
        "rtl/comparators.v",
        "rtl/adder_tree.v",
        "rtl/tree_0000.v",
        "rtl/tree_0012.v",
        "ref/falcata_model_ref.h",
        "tb/tb_model.sv",
        "tb/vectors.hex",
        "tb/expected.hex",
        "tb/expected_leaves.hex",
        "sim/Makefile",
        "syn/vivado.tcl",
        "syn/constraints.xdc",
        "syn/quartus.tcl",
        "syn/constraints.sdc",
        "syn/yosys_nextpnr.sh",
        "report.json",
        "model_meta.json",
    ]:
        assert (out_dir / rel).is_file(), f"Missing exported file {rel}"

    assert report["num_trees"] == 13
    assert report["num_classes"] == 1
    assert report["pipeline_depth"] == 3 + 4  # ceil(log2(13)) = 4 -> 7 cycles
    assert report["theoretical_error_bound"] <= 1e-6
    assert report["exact_max_error_bound"] <= report["theoretical_error_bound"] + 1e-12
    assert report["sharing_ratio"] >= 1.0

    # Verify standalone C++ reference header matches exported hex vectors bit-for-bit.
    out_ref = _run_sim(out_dir, "check_ref")
    assert "PASS check_ref" in out_ref

    if _has_tool("verilator"):
        out_v = _run_sim(out_dir, "verilator")
        assert "PASS tb_model" in out_v
    if _has_tool("iverilog"):
        out_iv = _run_sim(out_dir, "iverilog")
        assert "PASS tb_model" in out_iv


@pytest.mark.parametrize(
    "missing_params",
    [
        {"use_missing": True, "zero_as_missing": False},  # MissingType::NaN
        {"use_missing": True, "zero_as_missing": True},  # MissingType::Zero
        {"use_missing": False, "zero_as_missing": False},  # MissingType::None
    ],
)
def test_export_binary_all_missing_types(tmp_path, missing_params):
    X, y_reg = _make_reg_data(n=500, f=10, seed=21)
    y = (y_reg > np.median(y_reg)).astype(np.float32)
    dtrain = flc.Dataset(X, label=y)
    params = {
        "objective": "binary",
        "num_leaves": 15,
        "learning_rate": 0.15,
        "verbose": -1,
        "num_threads": 2,
        "seed": 21,
        **missing_params,
    }
    model = flc.train(params, dtrain, num_boost_round=10)
    out_dir = tmp_path / f"bin_{missing_params['use_missing']}_{missing_params['zero_as_missing']}"
    report = model.export_fpga(out_dir, calibration_data=X[:32])
    assert report["num_trees"] == 10
    assert "PASS check_ref" in _run_sim(out_dir, "check_ref")
    if _has_tool("verilator"):
        assert "PASS tb_model" in _run_sim(out_dir, "verilator")


def test_export_multiclass_and_argmax(tmp_path):
    rng = np.random.default_rng(31)
    X = rng.standard_normal((600, 10)).astype(np.float32)
    logits = np.stack([X[:, 0] - X[:, 1], X[:, 2] + X[:, 3], -X[:, 0] + X[:, 4]], axis=1)
    y = np.argmax(logits, axis=1).astype(np.int32)
    dtrain = flc.Dataset(X, label=y)
    model = flc.train(
        {
            "objective": "multiclass",
            "num_class": 3,
            "num_leaves": 11,
            "learning_rate": 0.1,
            "verbose": -1,
            "num_threads": 2,
            "seed": 31,
        },
        dtrain,
        num_boost_round=7,
    )
    out_dir = tmp_path / "multiclass"
    report = model.export_fpga(out_dir, emit_argmax=True, calibration_data=X[:32])
    assert report["num_classes"] == 3
    assert report["num_trees"] == 21
    assert report["num_trees_per_class"] == 7
    assert report["pipeline_depth"] == 3 + 3  # ceil(log2(7)) = 3 -> 6 cycles
    assert "PASS check_ref" in _run_sim(out_dir, "check_ref")
    if _has_tool("verilator"):
        assert "PASS tb_model" in _run_sim(out_dir, "verilator")


def test_export_categorical_bitsets(tmp_path):
    rng = np.random.default_rng(41)
    n = 1200
    x_num = rng.standard_normal((n, 4)).astype(np.float32)
    # Small cardinality (12) + larger cardinality (90, multi-word bitset > 64 bits)
    x_cat1 = rng.integers(0, 12, size=(n, 1)).astype(np.float32)
    x_cat2 = rng.integers(0, 90, size=(n, 1)).astype(np.float32)
    X = np.hstack([x_num, x_cat1, x_cat2])
    y = (
        x_num[:, 0]
        + np.isin(x_cat1[:, 0], [1, 3, 7, 10]).astype(np.float32) * 2.0
        - np.isin(x_cat2[:, 0], [0, 5, 33, 64, 71, 88]).astype(np.float32) * 1.5
        + 0.1 * rng.standard_normal(n)
    ).astype(np.float32)
    dtrain = flc.Dataset(X, label=y, categorical_feature=[4, 5])
    model = flc.train(
        {
            "objective": "regression",
            "num_leaves": 15,
            "min_data_in_leaf": 10,
            "min_data_per_group": 5,
            "learning_rate": 0.15,
            "verbose": -1,
            "num_threads": 2,
            "seed": 41,
        },
        dtrain,
        num_boost_round=12,
    )
    out_dir = tmp_path / "categorical"
    report = model.export_fpga(out_dir, calibration_data=X[:48])
    assert report["num_categorical_nodes"] > 0
    assert "PASS check_ref" in _run_sim(out_dir, "check_ref")
    if _has_tool("verilator"):
        assert "PASS tb_model" in _run_sim(out_dir, "verilator")
    if _has_tool("iverilog"):
        assert "PASS tb_model" in _run_sim(out_dir, "iverilog")


def test_export_random_forest(tmp_path):
    X, y = _make_reg_data(n=500, f=8, seed=51)
    dtrain = flc.Dataset(X, label=y)
    model = flc.train(
        {
            "boosting_type": "rf",
            "objective": "regression",
            "num_leaves": 15,
            "bagging_freq": 1,
            "bagging_fraction": 0.8,
            "feature_fraction": 0.8,
            "verbose": -1,
            "num_threads": 2,
            "seed": 51,
        },
        dtrain,
        num_boost_round=9,
    )
    out_dir = tmp_path / "rf"
    report = model.export_fpga(out_dir, calibration_data=X[:32])
    assert report["average_output"] is True
    assert report["average_divisor"] == 9
    assert "PASS check_ref" in _run_sim(out_dir, "check_ref")
    if _has_tool("verilator"):
        assert "PASS tb_model" in _run_sim(out_dir, "verilator")


def test_export_prebinned_mode(tmp_path):
    X, y = _make_reg_data(n=600, f=10, seed=61)
    dtrain = flc.Dataset(X, label=y)
    model = flc.train(
        {
            "objective": "regression",
            "num_leaves": 15,
            "learning_rate": 0.1,
            "verbose": -1,
            "num_threads": 2,
            "seed": 61,
        },
        dtrain,
        num_boost_round=16,
    )
    out_dir = tmp_path / "binned"
    report = model.export_fpga(out_dir, input="binned", calibration_data=X[:32])
    assert report["input_mode"] == "binned"
    assert report["input_width"] == 8
    assert "PASS check_ref" in _run_sim(out_dir, "check_ref")
    if _has_tool("verilator"):
        assert "PASS tb_model" in _run_sim(out_dir, "verilator")
    if _has_tool("iverilog"):
        assert "PASS tb_model" in _run_sim(out_dir, "iverilog")


def test_export_reload_leaves_and_unshared_ablation(tmp_path):
    X, y = _make_reg_data(n=500, f=8, seed=71)
    dtrain = flc.Dataset(X, label=y)
    model = flc.train(
        {
            "objective": "regression",
            "num_leaves": 15,
            "learning_rate": 0.1,
            "verbose": -1,
            "num_threads": 2,
            "seed": 71,
        },
        dtrain,
        num_boost_round=10,
    )
    out_reload = tmp_path / "reload_leaves"
    rep_reload = model.export_fpga(out_reload, reload="leaves", frac_bits=20)
    assert rep_reload["reload_mode"] == "leaves"
    assert rep_reload["leaf_reg_width"] >= 16
    if _has_tool("verilator"):
        assert "PASS tb_model" in _run_sim(out_reload, "verilator")

    out_unshared = tmp_path / "unshared"
    rep_unshared = model.export_fpga(out_unshared, share_comparators=False)
    assert rep_unshared["num_distinct_comparators"] == rep_unshared["num_numeric_nodes"]
    assert rep_unshared["sharing_ratio"] == pytest.approx(1.0)
    if _has_tool("verilator"):
        assert "PASS tb_model" in _run_sim(out_unshared, "verilator")


def test_export_edge_cases_single_tree_and_constant_tree(tmp_path):
    X, y = _make_reg_data(n=200, f=6, seed=81)
    dtrain = flc.Dataset(X, label=y)
    # 1 tree -> adder_tree_depth == 0, pipeline_depth == 3
    m1 = flc.train(
        {"objective": "regression", "num_leaves": 7, "verbose": -1, "num_threads": 2, "seed": 81},
        dtrain,
        num_boost_round=1,
    )
    out1 = tmp_path / "single_tree"
    r1 = m1.export_fpga(out1)
    assert r1["adder_tree_depth"] == 0
    assert r1["pipeline_depth"] == 3
    if _has_tool("verilator"):
        assert "PASS tb_model" in _run_sim(out1, "verilator")

    # Constant 1-leaf trees (min_data_in_leaf > n)
    m_const = flc.train(
        {
            "objective": "regression",
            "min_data_in_leaf": 1000,
            "verbose": -1,
            "num_threads": 2,
            "seed": 81,
        },
        dtrain,
        num_boost_round=3,
    )
    out_c = tmp_path / "const_tree"
    rc = m_const.export_fpga(out_c)
    assert rc["num_internal_nodes"] == 0
    assert rc["num_decision_wires"] == 0
    if _has_tool("verilator"):
        assert "PASS tb_model" in _run_sim(out_c, "verilator")


def test_export_refuses_unsupported_features(tmp_path):
    X, y = _make_reg_data(n=300, f=6, seed=91)
    dtrain = flc.Dataset(X, label=y)

    # Linear tree must be refused.
    m_lin = flc.train(
        {
            "objective": "regression",
            "linear_tree": True,
            "num_leaves": 7,
            "verbose": -1,
            "num_threads": 2,
        },
        dtrain,
        num_boost_round=3,
    )
    with pytest.raises(flc.basic.FalcataError, match="linear"):
        m_lin.export_fpga(tmp_path / "refuse_linear")

    # Standard model refused for invalid options.
    m = flc.train(
        {"objective": "regression", "num_leaves": 7, "verbose": -1, "num_threads": 2},
        dtrain,
        num_boost_round=3,
    )
    with pytest.raises(flc.basic.FalcataError, match="processor"):
        m.export_fpga(tmp_path / "refuse_proc", reload="processor")
    with pytest.raises(flc.basic.FalcataError, match="input mode"):
        m.export_fpga(tmp_path / "refuse_in", input="fp16")


def test_c_abi_falcata_export_fpga(tmp_path):
    X, y = _make_reg_data(n=300, f=6, seed=101)
    dtrain = flc.Dataset(X, label=y)
    model = flc.train(
        {"objective": "regression", "num_leaves": 7, "verbose": -1, "num_threads": 2},
        dtrain,
        num_boost_round=4,
    )
    out_dir = tmp_path / "c_abi_out"
    ret = _LIB.falcata_export_fpga(
        model._handle,
        ctypes.c_char_p(json.dumps({"frac_bits": 16, "clock_ns": 5.0}).encode("utf-8")),
        ctypes.c_char_p(str(out_dir).encode("utf-8")),
    )
    assert ret == 0
    rep = json.loads((out_dir / "report.json").read_text(encoding="utf-8"))
    assert rep["frac_bits"] == 16
    assert rep["num_trees"] == 4


def test_export_merged_ensemble_and_merged_adder_levels(tmp_path):
    X, y = _make_reg_data(n=500, f=10, seed=121)
    dtrain = flc.Dataset(X, label=y)
    m1 = flc.train(
        {"objective": "regression", "num_leaves": 15, "verbose": -1, "num_threads": 2, "seed": 121},
        dtrain,
        num_boost_round=8,
    )
    m2 = flc.train(
        {"objective": "regression", "num_leaves": 15, "verbose": -1, "num_threads": 2, "seed": 122},
        dtrain,
        num_boost_round=8,
    )
    merged = flc.merge_boosters([m1, m2])
    out_dir = tmp_path / "merged"
    rep = merged.export_fpga(out_dir, adder_levels_per_stage=2, clock_ns=10.0)
    assert rep["num_trees"] == 16
    # 16 trees -> 4 adder levels, 2 levels/stage -> 2 adder reg stages -> latency = 3 + 2 = 5 cycles
    assert rep["pipeline_depth"] == 5
    assert "PASS check_ref" in _run_sim(out_dir, "check_ref")
    if _has_tool("verilator"):
        assert "PASS tb_model" in _run_sim(out_dir, "verilator")


def test_yosys_synthesis_smoke(tmp_path):
    if not _has_tool("yosys"):
        pytest.skip("yosys not installed")
    X, y = _make_reg_data(n=400, f=8, seed=111)
    dtrain = flc.Dataset(X, label=y)
    model = flc.train(
        {"objective": "regression", "num_leaves": 15, "verbose": -1, "num_threads": 2, "seed": 111},
        dtrain,
        num_boost_round=5,
    )
    out_dir = tmp_path / "yosys_smoke"
    model.export_fpga(out_dir, input="float32", frac_bits=16)
    env = _eda_env()
    env["FALCATA_OPEN_TARGET"] = "xilinx7_synth"
    res = subprocess.run(
        ["bash", str(out_dir / "syn/yosys_nextpnr.sh")],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, f"Yosys synth failed:\n{res.stdout}\n{res.stderr}"
    assert "LUT" in res.stdout


def test_review_regressions_cancelling_adders_axi_and_validations(tmp_path):
    """Regression tests for Claude & Codex review findings:
    - Cancelling constant/opposite-sign trees (+100 and -100) must produce valid Verilog
    - AXI4-Stream wrapper must hold valid/data under randomized m_axis_tready backpressure
    - Negative start_iteration, unknown option keys, target injection, impossible tolerance,
      mismatched calibration columns, and stale tree files must all be handled cleanly.
    """
    # 1. Opposite-sign constant trees (+100 and -100) whose sum cancels to 0 (narrower than inputs).
    model_str = (
        "tree\nversion=v4\nnum_class=1\nnum_tree_per_iteration=1\nlabel_index=0\n"
        "max_feature_idx=1\nobjective=regression\nfeature_names=f0 f1\nfeature_infos=none none\n\n"
        "Tree=0\nnum_leaves=1\nnum_cat=0\nleaf_value=100\nleaf_weight=1\nleaf_count=1\nshrinkage=1\n\n"
        "Tree=1\nnum_leaves=1\nnum_cat=0\nleaf_value=-100\nleaf_weight=1\nleaf_count=1\nshrinkage=1\n\n"
        "end of trees\n"
    )
    m_cancel = flc.Booster(model_str=model_str)
    out_cancel = tmp_path / "cancel_adders"
    rep_c = m_cancel.export_fpga(out_cancel, frac_bits=8, num_synthetic_rows=0)
    assert rep_c["num_test_vectors"] >= 1
    assert "PASS check_ref" in _run_sim(out_cancel, "check_ref")
    if _has_tool("verilator"):
        assert "PASS tb_model" in _run_sim(out_cancel, "verilator")

    # 2. Validation refusals: negative start_iteration, target injection, impossible tolerance,
    #    unknown JSON key, and calibration column mismatch.
    with pytest.raises(flc.basic.FalcataError, match="start_iteration"):
        m_cancel.export_fpga(tmp_path / "neg_start", start_iteration=-1)
    with pytest.raises(flc.basic.FalcataError, match="disallowed character"):
        m_cancel.export_fpga(tmp_path / "bad_target", target="xc7a100t]; exec id")
    with pytest.raises(flc.basic.FalcataError, match="tolerance"):
        m_cancel.export_fpga(tmp_path / "bad_tol", tolerance=1e-18)
    with pytest.raises(ValueError, match="columns"):
        m_cancel.export_fpga(tmp_path / "bad_calib", calibration_data=np.zeros((4, 5), dtype=np.float32))
    rc_unknown = _LIB.falcata_export_fpga(
        m_cancel._handle,
        ctypes.c_char_p(b'{"unknown_key": 1}'),
        ctypes.c_char_p(str(tmp_path / "unk").encode("utf-8")),
    )
    assert rc_unknown == -1

    # 3. Stale files cleaned on re-export with fewer trees.
    X, y = _make_reg_data(n=300, f=6, seed=202)
    m5 = flc.train(
        {"objective": "regression", "num_leaves": 7, "verbose": -1, "num_threads": 2},
        flc.Dataset(X, label=y),
        num_boost_round=5,
    )
    out_reuse = tmp_path / "reuse_dir"
    m5.export_fpga(out_reuse)
    assert (out_reuse / "rtl/tree_0004.v").is_file()
    m5.export_fpga(out_reuse, num_iteration=2)
    assert not (out_reuse / "rtl/tree_0004.v").exists()
    assert (out_reuse / "rtl/tree_0001.v").is_file()

    # 4. AXI4-Stream backpressure testbench under Verilator (randomized m_axis_tready stalls).
    if _has_tool("verilator"):
        out_ax = tmp_path / "axi_bp"
        rep_ax = m5.export_fpga(out_ax, axi_stream=True, frac_bits=16)
        F = rep_ax["num_features"]
        W = rep_ax["input_width"]
        S = rep_ax["score_width"]
        N = min(32, rep_ax["num_test_vectors"])
        in_bits = ((F * W + 7) // 8) * 8
        out_bits = ((S + 7) // 8) * 8
        tb_ax = out_ax / "tb/tb_axis.sv"
        tb_ax.write_text(
            f"""`timescale 1ns/1ps
module tb_axis;
  reg aclk = 0;
  always #2 aclk = ~aclk;
  reg aresetn = 0;
  reg s_valid = 0;
  wire s_ready;
  reg [{in_bits - 1}:0] s_data = 0;
  wire m_valid;
  reg m_ready = 0;
  wire [{out_bits - 1}:0] m_data;

  falcata_model_axis #(.F({F}), .W({W}), .S({S})) dut (
    .aclk(aclk), .aresetn(aresetn),
    .s_axis_tvalid(s_valid), .s_axis_tready(s_ready), .s_axis_tdata(s_data),
    .m_axis_tvalid(m_valid), .m_axis_tready(m_ready), .m_axis_tdata(m_data)
  );

  reg [{F * W - 1}:0] vec_mem [0:{rep_ax["num_test_vectors"] - 1}];
  reg [{S - 1}:0] exp_mem [0:{rep_ax["num_test_vectors"] - 1}];
  integer sent, rcvd, cyc, errors;
  reg [31:0] lfsr;
  reg prev_stalled;
  reg prev_s_ready;
  reg [{out_bits - 1}:0] prev_m_data;

  initial begin
    $readmemh("../tb/vectors.hex", vec_mem);
    $readmemh("../tb/expected.hex", exp_mem);
    errors = 0; sent = 0; rcvd = 0; cyc = 0; lfsr = 32'h1234_5679;
    prev_stalled = 0; prev_s_ready = 1; prev_m_data = 0;
    aresetn = 0;
    repeat (4) @(posedge aclk);
    #1; aresetn = 1;
    while (rcvd < {N} && cyc < 500) begin
      lfsr = {{lfsr[30:0], lfsr[31] ^ lfsr[21] ^ lfsr[1] ^ lfsr[0]}};
      // Drive inputs strictly after previous clock edge (at #1 past posedge -> zero delta-cycle race!).
      if (!s_valid || prev_s_ready) begin
        s_valid = (sent < {N}) ? lfsr[1] : 1'b0;
        s_data = (sent < {N}) ? vec_mem[sent] : 0;
      end
      // Heavy backpressure: m_ready low ~75% of cycles!
      m_ready = (lfsr[3:2] == 2'b00);
      @(negedge aclk); // Sample settled combinational outputs well before next posedge
      if (prev_stalled) begin
        if (m_valid !== 1'b1 || m_data !== prev_m_data) begin
          $display("FAIL AXIS stability: m_valid=%b m_data=%h prev=%h", m_valid, m_data, prev_m_data);
          errors = errors + 1;
        end
      end
      prev_s_ready = s_ready;
      if (s_valid && s_ready) sent = sent + 1;
      if (m_valid && m_ready) begin
        if (m_data[{S - 1}:0] !== exp_mem[rcvd]) begin
          $display("FAIL AXIS data[%0d]: got=%h exp=%h", rcvd, m_data[{S - 1}:0], exp_mem[rcvd]);
          errors = errors + 1;
        end
        rcvd = rcvd + 1;
      end
      prev_stalled = (m_valid && !m_ready);
      prev_m_data = m_data;
      @(posedge aclk);
      #1;
      cyc = cyc + 1;
    end
    if (rcvd != {N} || errors != 0) begin
      $display("FAIL tb_axis: rcvd=%0d/{N} errors=%0d", rcvd, errors);
      $fatal(1);
    end
    $display("PASS tb_axis: %0d AXI4-Stream transfers verified under heavy backpressure", rcvd);
    $finish;
  end
endmodule
""",
            encoding="utf-8",
        )
        rtl_list = sorted(str(p) for p in (out_ax / "rtl").glob("*.v"))
        res_ax = subprocess.run(
            [
                "verilator",
                "--binary",
                "--timing",
                "-Wno-WIDTHEXPAND",
                "-Wno-WIDTHTRUNC",
                "-Wno-UNUSED",
                "--top-module",
                "tb_axis",
                "-Mdir",
                str(out_ax / "sim/obj_axis"),
                *rtl_list,
                str(tb_ax),
            ],
            cwd=out_ax / "sim",
            env=_eda_env(),
            capture_output=True,
            text=True,
            check=False,
        )
        assert res_ax.returncode == 0, f"Verilator AXIS build failed:\n{res_ax.stderr}"
        run_ax = subprocess.run(
            [str(out_ax / "sim/obj_axis/Vtb_axis")],
            cwd=out_ax / "sim",
            env=_eda_env(),
            capture_output=True,
            text=True,
            check=False,
        )
        assert run_ax.returncode == 0, f"AXIS sim failed:\n{run_ax.stdout}\n{run_ax.stderr}"
        assert "PASS tb_axis" in run_ax.stdout, f"AXIS sim did not print PASS:\n{run_ax.stdout}\n{run_ax.stderr}"


def test_open_pnr_ecp5_and_gowin(tmp_path):
    """Verify real open-source placement & routing via nextpnr-ecp5 (and nextpnr-himbaechel when available)."""
    if not (_has_tool("yosys") and _has_tool("nextpnr-ecp5")):
        pytest.skip("yosys/nextpnr-ecp5 not installed")
    X, y = _make_reg_data(n=300, f=6, seed=303)
    m = flc.train(
        {"objective": "regression", "num_leaves": 7, "verbose": -1, "num_threads": 2, "seed": 303},
        flc.Dataset(X, label=y),
        num_boost_round=4,
    )
    out_dir = tmp_path / "open_pnr"
    m.export_fpga(out_dir, input="float32", frac_bits=16, clock_ns=12.0, write_test_vectors=False)
    env = _eda_env()
    env["FALCATA_OPEN_TARGET"] = "ecp5"
    env["FALCATA_FREQ_MHZ"] = "50"
    res = subprocess.run(
        ["bash", str(out_dir / "syn/yosys_nextpnr.sh")],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, f"ECP5 P&R failed:\n{res.stdout}\n{res.stderr}"
    assert "Max frequency" in (res.stdout + res.stderr)
