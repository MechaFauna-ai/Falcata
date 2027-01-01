# coding: utf-8
"""The row-order check is listed in every hand-kept build manifest.

CMake lists src/io/worker_sample_check.cpp itself. The R package (Makevars.in, Makevars.win.in) and the Visual Studio
project (windows/Falcata.vcxproj and its filters) list the sources by hand; without the entry the R package cannot be
loaded and the Windows build cannot link, because dataset_loader.cpp calls the check.
"""

import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SOURCE = "src/io/worker_sample_check.cpp"
HEADER = "src/io/worker_sample_check.hpp"


def _items(project: str, tag: str):
    """The Include paths of the `tag` items of a Visual Studio project file, with forward slashes."""
    root = ET.parse(ROOT / project).getroot()
    return {
        item.attrib["Include"].replace("\\", "/").removeprefix("../")
        for item in root.iter()
        if (item.tag.endswith("}" + tag) or item.tag == tag) and "Include" in item.attrib
    }


def test_cmake_compiles_the_check():
    assert SOURCE in (ROOT / "CMakeLists.txt").read_text()


@pytest.mark.parametrize("makevars", ["R-package/src/Makevars.in", "R-package/src/Makevars.win.in"])
def test_r_package_links_the_check(makevars):
    assert "io/worker_sample_check.o" in (ROOT / makevars).read_text()


@pytest.mark.parametrize("project", ["windows/Falcata.vcxproj", "windows/Falcata.vcxproj.filters"])
def test_visual_studio_project_lists_the_check(project):
    assert SOURCE in _items(project, "ClCompile")
    assert HEADER in _items(project, "ClInclude")
