import sys
from pathlib import Path

# free_ports.py, shared with the Python package's tests
sys.path.append(str(Path(__file__).absolute().parents[1] / "python_package_test"))

default_exec_file = Path(__file__).absolute().parents[2] / "falcata"


def pytest_addoption(parser):
    parser.addoption("--execfile", action="store", default=str(default_exec_file))
