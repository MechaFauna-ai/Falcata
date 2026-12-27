"""Benchmark monitoring follows an explicitly selected GPU."""

import ast
import ctypes
import os
import subprocess
import threading
from pathlib import Path
from unittest.mock import Mock

import pytest


@pytest.fixture
def monitor_class():
    path = Path(__file__).resolve().parents[2] / "benchmarks" / "bench.py"
    node = next(
        n for n in ast.parse(path.read_text()).body if isinstance(n, ast.ClassDef) and n.name == "ResourceMonitor"
    )
    ns = {"os": os, "subprocess": subprocess, "threading": threading}
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), ns)
    return ns["ResourceMonitor"]


def test_monitor_reads_selected_gpu(monkeypatch, monitor_class):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-bbbbbbbb")
    monkeypatch.delenv("FALCATA_BENCH_GPU_ID", raising=False)

    def query(command, **kwargs):
        if "--query-gpu=uuid" in command:
            text = "GPU-aaaaaaaa-1111-2222-3333-444444444444\nGPU-bbbbbbbb-1111-2222-3333-444444444444\n"
        else:
            text = "10\n" if "--id=GPU-bbbbbbbb-1111-2222-3333-444444444444" in command else "999\n10\n"
        return subprocess.CompletedProcess(command, 0, text, "")

    monkeypatch.setattr(subprocess, "run", query)
    monitor = monitor_class()
    monitor._stop = Mock()
    monitor._stop.is_set.side_effect = [False, True]
    monitor._run()
    assert monitor.gpu_peak_mb == 10


def test_ambiguous_monitor_selection_fails_before_training(monkeypatch, monitor_class):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    monkeypatch.delenv("FALCATA_BENCH_GPU_ID", raising=False)
    monkeypatch.setattr(subprocess, "run", Mock(return_value=subprocess.CompletedProcess([], 0, "999\n10\n", "")))
    monitor = monitor_class()
    with pytest.raises(ValueError, match="Multiple GPUs"):
        monitor.__enter__()
    assert not monitor._thread.is_alive()


def test_explicit_monitor_device_override(monkeypatch, monitor_class):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
    monkeypatch.setenv("FALCATA_BENCH_GPU_ID", "1")
    query = Mock(return_value=subprocess.CompletedProcess([], 0, "12\n", ""))
    monkeypatch.setattr(subprocess, "run", query)
    assert monitor_class()._gpu_memory_mb() == 12
    assert "--id=1" in query.call_args.args[0]


@pytest.mark.parametrize("visible", ["", "-1"])
def test_cpu_only_monitor_skips_gpu_query(monkeypatch, monitor_class, visible):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", visible)
    monkeypatch.delenv("FALCATA_BENCH_GPU_ID", raising=False)
    query = Mock(side_effect=AssertionError("GPU query with CUDA disabled"))
    monkeypatch.setattr(subprocess, "run", query)
    assert monitor_class()._gpu_memory_mb() == 0
    query.assert_not_called()


def test_unavailable_monitor_memory_is_optional(monkeypatch, monitor_class):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    monkeypatch.delenv("FALCATA_BENCH_GPU_ID", raising=False)
    monkeypatch.setattr(subprocess, "run", Mock(return_value=subprocess.CompletedProcess([], 0, "[N/A]\n", "")))
    monitor = monitor_class()
    monitor._thread = Mock()
    monitor.__enter__()
    monitor._thread.start.assert_called_once()
    assert monitor.gpu_peak_mb == 0


@pytest.mark.parametrize("visible", ["1", "MIG-example"])
def test_ambiguous_or_mig_monitor_selection_is_explicit(monkeypatch, monitor_class, visible):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", visible)
    monkeypatch.delenv("FALCATA_BENCH_GPU_ID", raising=False)
    with pytest.raises(ValueError, match="MIG|UUID"):
        monitor_class()


def test_ambiguous_uuid_prefix_is_rejected(monkeypatch, monitor_class):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-")
    monkeypatch.delenv("FALCATA_BENCH_GPU_ID", raising=False)
    monkeypatch.setattr(
        subprocess, "run", Mock(return_value=subprocess.CompletedProcess([], 0, "GPU-one\nGPU-two\n", ""))
    )
    with pytest.raises(ValueError, match="exactly one"):
        monitor_class()._gpu_memory_mb()


def test_na_nvidia_smi_falls_back_to_cuda_mem_get_info_and_tracks_host_avail(monkeypatch, monitor_class):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    monkeypatch.delenv("FALCATA_BENCH_GPU_ID", raising=False)
    smi_calls = Mock(return_value=subprocess.CompletedProcess([], 0, "[N/A]\n", ""))
    monkeypatch.setattr(subprocess, "run", smi_calls)
    monitor = monitor_class()
    monitor._cuda_mem_info_mb = Mock(side_effect=[4096, 5120])
    monitor._host_mem_avail_mb = Mock(side_effect=[110000, 108500])
    monitor._stop = Mock()
    monitor._stop.is_set.side_effect = [False, False, True]
    monitor._run()
    assert monitor.gpu_peak_mb == 5120
    assert monitor.gpu_mem_source == "cudaMemGetInfo"
    assert monitor.host_mem_avail_min_mb == 108500
    # After the first [N/A] response, subsequent polls skip nvidia-smi subprocesses.
    assert smi_calls.call_count == 1


def test_transient_smi_error_does_not_latch_cuda_fallback(monkeypatch, monitor_class):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    monkeypatch.delenv("FALCATA_BENCH_GPU_ID", raising=False)
    responses = iter(
        [
            subprocess.CompletedProcess([], 0, "[Unknown Error]\n", ""),
            subprocess.CompletedProcess([], 0, "1024\n", ""),
        ]
    )
    monkeypatch.setattr(subprocess, "run", lambda *a, **kw: next(responses))
    monitor = monitor_class()
    monitor._cuda_mem_info_mb = Mock(side_effect=AssertionError("must not fall back on transient error"))
    assert monitor._gpu_memory_sample(allow_cuda_fallback=True) == (None, None)
    assert monitor._nvidia_smi_mem_na is False
    assert monitor._gpu_memory_sample(allow_cuda_fallback=True) == (1024, "nvidia-smi")


def test_cuda_fallback_via_ctypes_enforces_single_integrated_gpu(monkeypatch, monitor_class):
    class FakeCudaLib:
        def __init__(self, *, count=1, integrated=1, free_mb=100000, total_mb=120000, fail_set=False, fail_mem=False):
            self._count = count
            self._integrated = integrated
            self._free_mb = free_mb
            self._total_mb = total_mb
            self._fail_set = fail_set
            self._fail_mem = fail_mem
            self.mem_calls = 0

            def _get_count(out_ptr):
                out_ptr._obj.value = self._count
                return 0

            def _get_attr(out_ptr, attr, dev):
                assert attr == 18
                assert dev == 0
                out_ptr._obj.value = self._integrated
                return 0

            def _set_dev(dev):
                assert dev == 0
                return 1 if self._fail_set else 0

            def _mem_info(free_ptr, total_ptr):
                self.mem_calls += 1
                if self._fail_mem:
                    return 1
                free_ptr._obj.value = self._free_mb * 1024 * 1024
                total_ptr._obj.value = self._total_mb * 1024 * 1024
                return 0

            self.cudaGetDeviceCount = Mock(side_effect=_get_count)
            self.cudaDeviceGetAttribute = Mock(side_effect=_get_attr)
            self.cudaSetDevice = Mock(side_effect=_set_dev)
            self.cudaMemGetInfo = Mock(side_effect=_mem_info)

    # First library loads but fails cudaSetDevice; second succeeds for single integrated GPU.
    bad_lib = FakeCudaLib(fail_set=True)
    good_lib = FakeCudaLib(count=1, integrated=1, free_mb=100000, total_mb=120000)
    libs = iter([bad_lib, good_lib])
    monkeypatch.setattr(ctypes, "CDLL", lambda name: next(libs))
    mon = monitor_class()
    assert mon._cuda_mem_info_mb() == 20000
    assert mon._cuda_mem_info_mb() == 20000
    assert good_lib.mem_calls == 2

    # Transient cudaMemGetInfo failure does not permanently disable polling.
    flaky_lib = FakeCudaLib(count=1, integrated=1, free_mb=100000, total_mb=120000, fail_mem=True)
    monkeypatch.setattr(ctypes, "CDLL", lambda name: flaky_lib)
    mon_flaky = monitor_class()
    assert mon_flaky._cuda_mem_info_mb() is None
    flaky_lib._fail_mem = False
    assert mon_flaky._cuda_mem_info_mb() == 20000

    # Discrete GPU (integrated=0), multi-GPU (count=2), or invalid free > total must be rejected.
    for kwargs in (
        {"count": 1, "integrated": 0},
        {"count": 2, "integrated": 1},
        {"free_mb": 130000, "total_mb": 120000},
    ):
        monkeypatch.setattr(ctypes, "CDLL", lambda name, kw=kwargs: FakeCudaLib(**kw))
        m = monitor_class()
        assert m._cuda_mem_info_mb() is None


def test_report_format_gpu_summary_replaces_na_memory():
    path = Path(__file__).resolve().parents[2] / "benchmarks" / "report.py"
    tree = ast.parse(path.read_text())
    funcs = [
        n
        for n in tree.body
        if isinstance(n, ast.FunctionDef) and n.name in ("_fallback_unified_total_memory_mib", "format_gpu_summary")
    ]
    ns = {"subprocess": subprocess}
    exec(compile(ast.Module(body=funcs, type_ignores=[]), str(path), "exec"), ns)
    ns["_fallback_unified_total_memory_mib"] = lambda: 125748
    assert ns["format_gpu_summary"]("NVIDIA Thor, [N/A], 595.78") == "NVIDIA Thor, 125748 MiB (unified), 595.78"
    assert (
        ns["format_gpu_summary"]("NVIDIA GeForce RTX 5090, 32607 MiB, 570.00")
        == "NVIDIA GeForce RTX 5090, 32607 MiB, 570.00"
    )
    assert ns["format_gpu_summary"]("NVIDIA Thor, Not Supported, 595.78") == "NVIDIA Thor, 125748 MiB (unified), 595.78"
    multi = "NVIDIA Thor, [N/A], 595.78\nNVIDIA RTX, 32607 MiB, 595.78"
    assert ns["format_gpu_summary"](multi) == multi
    ns["_fallback_unified_total_memory_mib"] = lambda: None
    assert ns["format_gpu_summary"]("NVIDIA Thor, [N/A], 595.78") == "NVIDIA Thor, [N/A], 595.78"


@pytest.mark.parametrize(
    ("raw", "expected_val", "expected_source"),
    [
        ("", None, None),
        ("\n", None, None),
        ("[N/A]\n", 777, "cudaMemGetInfo"),
        ("Not Supported\n", 777, "cudaMemGetInfo"),
        ("N/A\n", 777, "cudaMemGetInfo"),
        ("  1234  \n", 1234, "nvidia-smi"),
        ("0\n", 0, "nvidia-smi"),
        ("[Unknown Error]\n", None, None),
        ("abc,def\n", None, None),
    ],
)
def test_smi_output_classification(monkeypatch, monitor_class, raw, expected_val, expected_source):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    monkeypatch.delenv("FALCATA_BENCH_GPU_ID", raising=False)
    monkeypatch.setattr(subprocess, "run", Mock(return_value=subprocess.CompletedProcess([], 0, raw, "")))
    mon = monitor_class()
    mon._cuda_mem_info_mb = Mock(return_value=777)
    val, src = mon._gpu_memory_sample(allow_cuda_fallback=True)
    assert val == expected_val
    assert src == expected_source
