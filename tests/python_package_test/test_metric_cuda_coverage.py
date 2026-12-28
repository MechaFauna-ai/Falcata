"""Every built-in metric needs a CUDA version, or an entry in CPU_ONLY with a reason (#1078)."""

import re
from pathlib import Path

import pytest

METRIC_CPP = Path(__file__).resolve().parents[2] / "src" / "metric" / "metric.cpp"

# Metrics that are deliberately scored on the CPU during CUDA training: name -> issue that tracks the CUDA version.
CPU_ONLY = {}


def test_every_builtin_metric_has_a_cuda_version():
    if not METRIC_CPP.is_file():
        pytest.skip("needs the source tree")
    factory = METRIC_CPP.read_text(encoding="utf-8").split("Metric* Metric::CreateMetric(", 1)[1]
    cuda_part, cpu_part = factory.split("#endif  // USE_CUDA", 1)
    # one branch can serve several names: (type == "multi_rmse" || type == "multi_regression")
    branch = re.compile(r"if \(([^{}]*)\) \{\s*return new (\w+)\(")
    name = re.compile(r'type == std::string\("([^"]+)"\)')
    cuda = {n for cond, cls in branch.findall(cuda_part) if cls.startswith("CUDA") for n in name.findall(cond)}
    cpu = {n for cond, _ in branch.findall(cpu_part) for n in name.findall(cond)}
    # an empty or partial match would make this test pass for the wrong reason
    assert {"l2", "auc", "auc_mu", "ndcg", "cross_entropy", "r2"} <= cpu
    assert len(branch.findall(cpu_part)) == len(re.findall(r"return new \w+\(", cpu_part))
    assert cpu == set(name.findall(cpu_part)) - {"custom"}
    assert cpu - cuda == set(CPU_ONLY)
