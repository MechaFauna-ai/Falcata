# coding: utf-8
"""Every C API function documents its parameters, and the reference lists all functions and public Python names."""

import ast
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
HEADER = ROOT / "include" / "Falcata" / "c_api.h"
REFERENCE = ROOT / "docs" / "reference"
DEPRECATED = re.compile(r'FALCATA_DEPRECATED\("[^"]*"\)\s*')
# an optional doc comment, then an exported function up to the end of its parameter list
FUNCTION = re.compile(
    r"(?P<doc>/\*!(?:(?!\*/).)*\*/\s*)?"
    r"^[ \t]*FALCATA_C_EXPORT\s+[\w\s*]+?\b(?P<name>\w+)\s*\((?P<args>[^;]*)\)\s*;",
    re.DOTALL | re.MULTILINE,
)


def argument_names(args):
    args = re.sub(r"/\*.*?\*/|//[^\n]*", "", args, flags=re.DOTALL).strip()
    args = re.sub(r"\(\s*\*\s*(\w+)\s*\)\s*\([^()]*\)", r"\1", args)  # a function pointer, by its name
    if args in ("", "void"):
        return []
    return [re.search(r"(\w+)\s*(?:\[\w*\])?$", arg.strip()).group(1) for arg in args.split(",")]


def undocumented(header):
    problems = {}
    for match in FUNCTION.finditer(DEPRECATED.sub("", header)):
        documented = re.findall(r"\\param(?:\s*\[[\w,]+\])?\s+(\w+)", match["doc"] or "")
        missing = [name for name in argument_names(match["args"]) if name not in documented]
        if missing or not match["doc"]:
            problems[match["name"]] = missing
    return problems


def test_every_c_api_parameter_is_documented():
    header = HEADER.read_text("utf-8")
    exported = re.findall(r"^[ \t]*FALCATA_C_EXPORT\b", header, re.MULTILINE)
    assert len(exported) > 500
    assert len(FUNCTION.findall(DEPRECATED.sub("", header))) == len(exported)
    assert undocumented(header) == {}


def names_in_code(markdown):
    return set(re.findall(r"\w+", " ".join(re.findall(r"`([^`\n]+)`", markdown))))


def test_every_c_api_function_is_in_the_reference():
    header = DEPRECATED.sub("", HEADER.read_text("utf-8"))
    names = {match["name"] for match in FUNCTION.finditer(header)}
    text = (REFERENCE / "c-api-r-cli.md").read_text("utf-8")
    c_api = re.sub(r"<!--.*?-->", "", text[: text.index("\n## 2. ")], flags=re.DOTALL)
    entries = "\n".join(re.findall(r"^\s*- .*$", c_api, re.MULTILINE))
    assert sorted(names - names_in_code(entries)) == []


def test_every_public_python_name_is_in_the_reference():
    tree = ast.parse((ROOT / "python-package" / "falcata" / "__init__.py").read_text("utf-8"))
    names = {
        item.value
        for node in ast.walk(tree)
        if isinstance(node, (ast.Assign, ast.AugAssign, ast.Expr)) and "'__all__'" in ast.dump(node)
        for item in ast.walk(node)
        if isinstance(item, ast.Constant) and isinstance(item.value, str)
    }
    assert len(names) > 100
    modules = {name for name in names if (ROOT / "python-package" / "falcata" / f"{name}.py").exists()}
    text = re.sub(r"<!--.*?-->", "", (REFERENCE / "python-api.md").read_text("utf-8"), flags=re.DOTALL)
    text = re.sub(r"^```.*?^```", "", text, flags=re.DOTALL | re.MULTILINE)
    assert sorted(names - names_in_code(text)) == []
    # a module needs its full name, since methods can have the same one ("select")
    assert sorted(name for name in modules if not re.search(rf"\bfalcata\.{name}\b", text)) == []


@pytest.mark.parametrize(
    ("doc", "expected"),
    [
        ("/*! \\brief F.\n * \\param a A\n * \\param[out] out_b B\n */\n", {}),
        ("/*! \\brief F.\n * \\param a A\n */\n", {"FLC_F": ["out_b"]}),
        ("/*! \\brief Another function. */\nint g(int a, int out_b);\n", {"FLC_F": ["a", "out_b"]}),
        ("", {"FLC_F": ["a", "out_b"]}),
    ],
)
@pytest.mark.parametrize("indent", ["", "  "])
@pytest.mark.parametrize("prefix", ["", 'FALCATA_DEPRECATED("Use FLC_G instead.")\n'])
def test_check_finds_missing_parameters(doc, expected, prefix, indent):
    declaration = f"{indent}FALCATA_C_EXPORT {prefix}int FLC_F(const char* const* a,\n    int* out_b);\n"
    assert undocumented(doc + declaration) == expected
