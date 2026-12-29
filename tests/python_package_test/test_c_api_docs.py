# coding: utf-8
"""Every exported C API function documents each of its parameters in c_api.h."""

import re
from pathlib import Path

import pytest

HEADER = Path(__file__).resolve().parents[2] / "include" / "Falcata" / "c_api.h"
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
