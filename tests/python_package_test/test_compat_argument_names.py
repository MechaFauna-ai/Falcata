"""C compatibility forwarders must use argument names, never type tokens."""

import importlib.util
import shutil
import subprocess
from pathlib import Path

import pytest


def generator():
    path = Path(__file__).resolve().parents[2] / ".ci" / "gen-c-api-compat.py"
    spec = importlib.util.spec_from_file_location("compat_generator", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_sized_array_argument_names():
    assert generator().arg_names("int n[N], const double values[8]") == ["n", "values"]


@pytest.mark.parametrize(
    "declaration",
    [
        "int",
        "const char*",
        "DatasetHandle",
        "const DatasetHandle",
        "struct ArrowArray*",
        "enum Foo",
        "union U",
        "void (*)(DatasetHandle)",
    ],
)
def test_unnamed_arguments_are_rejected(declaration):
    with pytest.raises(ValueError, match="named"):
        generator().arg_names(declaration)


def test_named_function_pointer_and_void():
    assert generator().arg_names("void (*callback)(const char*, int), void* context") == ["callback", "context"]
    assert generator().arg_names("void") == []


def test_compat_header_links_from_plain_c(tmp_path):
    # C99 "inline" alone emits no definition, so an unoptimized build could not link
    compiler = shutil.which("gcc") or shutil.which("clang")
    if compiler is None or shutil.which("nm") is None:
        pytest.skip("needs a C compiler and nm")
    include = Path(__file__).resolve().parents[2] / "include"
    source = tmp_path / "uses_old_name.c"
    source.write_text("#include <Falcata/c_api_compat.h>\nint main(void) { return LGBM_GetLastError()[0]; }\n")
    built = subprocess.run(
        [compiler, "-std=c99", "-O0", "-c", "-I", str(include), str(source), "-o", str(tmp_path / "a.o")],
        capture_output=True,
        text=True,
        check=False,
    )
    assert built.returncode == 0, built.stderr
    undefined = subprocess.run(["nm", "-u", str(tmp_path / "a.o")], capture_output=True, text=True, check=True).stdout
    assert "LGBM_" not in undefined
