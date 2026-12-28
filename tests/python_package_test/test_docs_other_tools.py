# coding: utf-8
"""Run every snippet of docs/guides/other-tools.md, each in its own process and directory."""

import importlib.util
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

PAGE = Path(__file__).resolve().parents[2] / "docs" / "guides" / "other-tools.md"
if not PAGE.is_file():
    pytest.skip("the documentation is not part of this checkout", allow_module_level=True)

SNIPPETS = dict(re.findall(r"<!-- snippet: ([\w-]+) -->\n```python\n(.*?)```", PAGE.read_text("utf-8"), re.DOTALL))
SETUP = SNIPPETS.pop("setup")
NEEDS = {
    "convert": ["lightgbm"],
    "shap": ["lightgbm", "shap", "matplotlib"],
    "onnx": ["onnxruntime"],
    "onnxmltools": ["lightgbm", "onnxmltools"],
    "treelite": ["lightgbm", "treelite"],
    "dtreeviz": ["lightgbm", "dtreeviz"],
    "mlflow": ["lightgbm", "mlflow"],
    "mlflow-sklearn": ["mlflow", "sklearn"],
    "mlflow-autolog": ["mlflow"],
    "optuna-pruning": ["lightgbm", "optuna", "optuna_integration"],
    "optuna-tuner": ["optuna", "optuna_integration"],
}


def test_every_snippet_is_listed():
    page = PAGE.read_text("utf-8")
    assert set(SNIPPETS) == set(NEEDS)
    assert page.count("```python") == len(SNIPPETS) + 1


@pytest.mark.parametrize("name", sorted(NEEDS))
def test_snippet_runs(name, tmp_path):
    missing = [module for module in NEEDS[name] if importlib.util.find_spec(module) is None]
    if name == "dtreeviz" and shutil.which("dot") is None:
        missing.append("the Graphviz dot program")
    if missing:
        # the CI job that installs these tools sets FALCATA_REQUIRE_TOOLS, so that nothing is skipped there
        assert os.environ.get("FALCATA_REQUIRE_TOOLS") != "1", f"missing: {missing}"
        pytest.skip(f"missing: {missing}")
    env = {**os.environ, "MPLBACKEND": "Agg", "MLFLOW_TRACKING_URI": f"sqlite:///{tmp_path}/mlflow.db"}
    env.setdefault("OMP_NUM_THREADS", "2")
    code = f"{SETUP}\n{SNIPPETS[name]}"
    result = subprocess.run(
        [sys.executable, "-c", code], cwd=tmp_path, env=env, capture_output=True, text=True, timeout=600, check=False
    )
    assert result.returncode == 0, f"{result.stdout[-2000:]}\n{result.stderr[-6000:]}"
