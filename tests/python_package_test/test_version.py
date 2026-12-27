# coding: utf-8
"""Tests for package version discovery across packaged, source, and missing-metadata layouts."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from falcata._version import UNKNOWN_VERSION, _resolve_version_info

_COPY_IGNORE = shutil.ignore_patterns("__pycache__", "*.pyc", "VERSION.txt", "lib", "bin", "*.so", "*.dll", "*.dylib")


def _make_source_checkout(root: Path, root_version: str = "1.5.0") -> Path:
    """Create a minimal identifiable Falcata source checkout tree under ``root``."""
    pkg_dir = root / "python-package" / "falcata"
    pkg_dir.mkdir(parents=True)
    (root / "python-package" / "pyproject.toml").write_text('[project]\nname = "falcata"\n', encoding="utf-8")
    (root / "CMakeLists.txt").write_text("cmake_minimum_required(VERSION 3.22)\n", encoding="utf-8")
    c_api = root / "include" / "Falcata" / "c_api.h"
    c_api.parent.mkdir(parents=True)
    c_api.write_text("/* Falcata C API */\n", encoding="utf-8")
    (root / "VERSION.txt").write_text(f"{root_version}\n", encoding="utf-8")
    return pkg_dir


def test_packaged_version_is_authoritative(tmp_path):
    pkg_dir = tmp_path / "site-packages" / "falcata"
    pkg_dir.mkdir(parents=True)
    packaged = pkg_dir / "VERSION.txt"
    packaged.write_text("2.3.4\n", encoding="utf-8")

    version, source, path = _resolve_version_info(pkg_dir)
    assert version == "2.3.4"
    assert source == "packaged"
    assert path == packaged.resolve()


def test_packaged_version_overrides_source_checkout_root(tmp_path):
    pkg_dir = _make_source_checkout(tmp_path / "repo", root_version="1.5.0")
    packaged = pkg_dir / "VERSION.txt"
    packaged.write_text("9.9.9\n", encoding="utf-8")

    version, source, path = _resolve_version_info(pkg_dir)
    assert version == "9.9.9"
    assert source == "packaged"
    assert path == packaged.resolve()


def test_empty_packaged_version_does_not_fall_back_to_source_root(tmp_path):
    pkg_dir = _make_source_checkout(tmp_path / "repo", root_version="1.5.0")
    (pkg_dir / "VERSION.txt").write_text("   \n", encoding="utf-8")

    version, source, path = _resolve_version_info(pkg_dir)
    assert version == UNKNOWN_VERSION
    assert source == "unknown"
    assert path is None


def test_source_checkout_uses_repo_root_version(tmp_path):
    pkg_dir = _make_source_checkout(tmp_path / "repo", root_version="1.5.0")

    version, source, path = _resolve_version_info(pkg_dir)
    assert version == "1.5.0"
    assert source == "source_checkout"
    assert path == (tmp_path / "repo" / "VERSION.txt").resolve()


def test_arbitrary_ancestor_version_file_is_ignored(tmp_path):
    (tmp_path / "VERSION.txt").write_text("99.0.0\n", encoding="utf-8")
    pkg_dir = tmp_path / "some-dir" / "falcata"
    pkg_dir.mkdir(parents=True)

    version, source, path = _resolve_version_info(pkg_dir)
    assert version == UNKNOWN_VERSION
    assert source == "unknown"
    assert path is None


@pytest.mark.parametrize(
    "missing_marker",
    [
        "python-package/pyproject.toml",
        "CMakeLists.txt",
        "include/Falcata/c_api.h",
    ],
)
def test_unmarked_python_package_ancestor_is_ignored(tmp_path, missing_marker):
    """Every Falcata repository marker is required before trusting a repo-root VERSION.txt."""
    repo_root = tmp_path / "repo"
    pkg_dir = _make_source_checkout(repo_root, root_version="99.0.0")
    (repo_root / missing_marker).unlink()

    version, source, path = _resolve_version_info(pkg_dir)
    assert version == UNKNOWN_VERSION
    assert source == "unknown"
    assert path is None


def test_permission_error_on_marker_returns_unknown(tmp_path, monkeypatch):
    """Inaccessible checkout markers or metadata files must not break package import."""
    repo_root = tmp_path / "repo"
    pkg_dir = _make_source_checkout(repo_root, root_version="1.5.0")
    real_is_file = Path.is_file

    def raising_is_file(self: Path) -> bool:
        if self.name == "c_api.h":
            raise PermissionError(13, "Permission denied", str(self))
        return real_is_file(self)

    monkeypatch.setattr(Path, "is_file", raising_is_file)
    assert _resolve_version_info(pkg_dir) == (UNKNOWN_VERSION, "unknown", None)


def test_missing_and_empty_source_version_return_unknown(tmp_path):
    pkg_dir = _make_source_checkout(tmp_path / "repo", root_version="1.5.0")
    (tmp_path / "repo" / "VERSION.txt").unlink()
    assert _resolve_version_info(pkg_dir) == (UNKNOWN_VERSION, "unknown", None)

    (tmp_path / "repo" / "VERSION.txt").write_text("\n  \t \n", encoding="utf-8")
    assert _resolve_version_info(pkg_dir) == (UNKNOWN_VERSION, "unknown", None)


def test_source_checkout_subprocess_import_exposes_version(tmp_path):
    repo_root = Path(__file__).resolve().parents[2]
    python_pkg_dir = repo_root / "python-package"
    expected = (repo_root / "VERSION.txt").read_text(encoding="utf-8").strip()

    env = os.environ.copy()
    env["PYTHONPATH"] = str(python_pkg_dir)
    env["FALCATA_BUILD_DOC"] = "True"
    code = (
        "import json, falcata as flc\n"
        "assert '__version__' not in flc.__all__\n"
        "info = flc.get_version_info()\n"
        "print(json.dumps({'version': flc.__version__, 'file': flc.__file__, 'info': info}))\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout.strip())
    assert Path(payload["file"]).resolve() == (python_pkg_dir / "falcata" / "__init__.py").resolve()
    assert payload["version"] == expected
    assert payload["info"]["version"] == expected
    # If a local copy placed python-package/falcata/VERSION.txt, packaged wins; otherwise source_checkout.
    in_pkg = python_pkg_dir / "falcata" / "VERSION.txt"
    expected_source = "packaged" if in_pkg.is_file() else "source_checkout"
    assert payload["info"]["version_source"] == expected_source
    assert payload["info"]["library_path"] is None


def test_isolated_package_copy_missing_metadata_reports_unknown(tmp_path):
    """An isolated copy with no VERSION.txt reports 'unknown' even if an unrelated ancestor VERSION.txt exists."""
    repo_root = Path(__file__).resolve().parents[2]
    src_pkg = repo_root / "python-package" / "falcata"
    isolated_parent = tmp_path / "unrelated"
    dst_pkg = isolated_parent / "falcata"
    shutil.copytree(src_pkg, dst_pkg, ignore=_COPY_IGNORE)
    # Unrelated ancestor VERSION.txt two levels above dst_pkg must be ignored.
    (tmp_path / "VERSION.txt").write_text("0.0.0-decoy\n", encoding="utf-8")

    env = os.environ.copy()
    env["PYTHONPATH"] = str(isolated_parent)
    env["FALCATA_BUILD_DOC"] = "True"
    code = (
        "import json, falcata as flc\n"
        "print(json.dumps({'version': flc.__version__, 'file': flc.__file__, 'info': flc.get_version_info()}))\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=isolated_parent,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout.strip())
    assert Path(payload["file"]).resolve() == (dst_pkg / "__init__.py").resolve()
    assert payload["version"] == UNKNOWN_VERSION
    assert payload["info"] == {
        "version": UNKNOWN_VERSION,
        "version_source": "unknown",
        "version_file": None,
        "library_path": None,
    }


def test_isolated_packaged_copy_subprocess_import(tmp_path):
    """A packaged copy with an in-package VERSION.txt reports 'packaged' and ignores ancestor files."""
    repo_root = Path(__file__).resolve().parents[2]
    src_pkg = repo_root / "python-package" / "falcata"
    isolated_parent = tmp_path / "wheel-root"
    dst_pkg = isolated_parent / "falcata"
    shutil.copytree(src_pkg, dst_pkg, ignore=_COPY_IGNORE)
    packaged_version = dst_pkg / "VERSION.txt"
    packaged_version.write_text("3.1.4\n", encoding="utf-8")
    (tmp_path / "VERSION.txt").write_text("0.0.0-decoy\n", encoding="utf-8")

    env = os.environ.copy()
    env["PYTHONPATH"] = str(isolated_parent)
    env["FALCATA_BUILD_DOC"] = "True"
    code = (
        "import json, falcata as flc\n"
        "print(json.dumps({'version': flc.__version__, 'file': flc.__file__, 'info': flc.get_version_info()}))\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=isolated_parent,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout.strip())
    assert Path(payload["file"]).resolve() == (dst_pkg / "__init__.py").resolve()
    assert payload["version"] == "3.1.4"
    assert payload["info"] == {
        "version": "3.1.4",
        "version_source": "packaged",
        "version_file": str(packaged_version.resolve()),
        "library_path": None,
    }
