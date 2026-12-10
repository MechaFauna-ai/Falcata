"""Parameter documentation generation must preserve malformed source files."""

import importlib.util
from pathlib import Path

import pytest


@pytest.mark.parametrize(
    "text",
    [
        "intro",
        ".. start params list\n\nbody",
        "body\n\n.. end params list",
        "\n\n.. end params list\n.. start params list\n\n",
    ],
)
def test_missing_parameter_markers_do_not_rewrite(tmp_path, text):
    path = Path(__file__).resolve().parents[2] / ".ci" / "parameter-generator.py"
    spec = importlib.util.spec_from_file_location("parameter_generator", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    target = tmp_path / "Parameters.rst"
    target.write_text(text)
    with pytest.raises(ValueError, match="marker"):
        module.gen_parameter_description([], [], target)
    assert target.read_text() == text


def test_valid_parameter_markers_preserve_surrounding_text(tmp_path):
    path = Path(__file__).resolve().parents[2] / ".ci" / "parameter-generator.py"
    spec = importlib.util.spec_from_file_location("parameter_generator", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    target = tmp_path / "Parameters.rst"
    target.write_text("intro\n.. start params list\n\nold\n\n.. end params list\ntail")
    module.gen_parameter_description([], [], target)
    assert target.read_text() == "intro\n.. start params list\n\n\n\n.. end params list\ntail"


@pytest.mark.parametrize(
    "text",
    [
        "intro",
        "<!-- start params list -->\n\nbody",
        "body\n\n<!-- end params list -->",
        "\n\n<!-- end params list -->\n<!-- start params list -->\n\n",
    ],
)
def test_missing_markdown_parameter_markers_do_not_rewrite(tmp_path, text):
    path = Path(__file__).resolve().parents[2] / ".ci" / "parameter-generator.py"
    spec = importlib.util.spec_from_file_location("parameter_generator", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    target = tmp_path / "parameters.md"
    target.write_text(text)
    with pytest.raises(ValueError, match="marker"):
        module.gen_parameter_markdown([], [], target)
    assert target.read_text() == text


def test_markdown_parameter_generation_and_rst_conversion(tmp_path):
    path = Path(__file__).resolve().parents[2] / ".ci" / "parameter-generator.py"
    spec = importlib.util.spec_from_file_location("parameter_generator", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    target = tmp_path / "parameters.md"
    target.write_text("intro\n<!-- start params list -->\n\nold\n\n<!-- end params list -->\ntail")
    param = {
        "name": ["my_param"],
        "default": ["0"],
        "inner_type": ["int"],
        "desc": [
            ("l1", "see ``foo`` and `Installation Guide <./Installation-Guide.rst>`__"),
            ("l2", "nested detail"),
        ],
    }
    module.gen_parameter_markdown([("Test Section", 1)], [[param]], target)
    rendered = target.read_text()
    assert rendered.startswith("intro\n<!-- start params list -->\n\n")
    assert rendered.endswith("\n\n<!-- end params list -->\ntail")
    assert "#### my_param" in rendered
    assert "- see `foo` and [Installation Guide](../getting-started/installation.md)" in rendered
    assert "    - nested detail" in rendered
    with pytest.raises(ValueError, match="Unmapped relative"):
        module._rst_inline_to_markdown("see `Unknown <./Does-Not-Exist.rst>`__")
