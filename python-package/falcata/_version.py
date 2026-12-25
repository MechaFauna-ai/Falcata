# coding: utf-8
"""Package version resolution and provenance helpers for Falcata."""

from pathlib import Path
from typing import Optional, Tuple

__all__ = ["UNKNOWN_VERSION"]

UNKNOWN_VERSION: str = "unknown"


def _safe_is_file(path: Path) -> bool:
    """Return True if ``path`` is an accessible regular file, False on missing or OS errors."""
    try:
        return path.is_file()
    except OSError:
        return False


def _read_version_file(path: Path) -> Optional[str]:
    """Read a non-empty version string from ``path``, or return ``None``."""
    try:
        version = path.read_text(encoding="utf-8").strip()
    except (OSError, UnicodeDecodeError):
        return None
    return version if version else None


def _find_source_checkout_root(package_dir: Path) -> Optional[Path]:
    """Return the repository root if ``package_dir`` is an identifiable Falcata source checkout.

    Requires the exact ``<repo>/python-package/falcata`` layout plus Falcata
    repository markers so unrelated ancestor ``VERSION.txt`` files are never read.
    """
    python_package_dir = package_dir.parent
    if python_package_dir.name != "python-package":
        return None
    repo_root = python_package_dir.parent
    if repo_root == python_package_dir:
        return None
    if not _safe_is_file(python_package_dir / "pyproject.toml"):
        return None
    if not _safe_is_file(repo_root / "CMakeLists.txt"):
        return None
    if not _safe_is_file(repo_root / "include" / "Falcata" / "c_api.h"):
        return None
    return repo_root


def _resolve_version_info(package_dir: Path) -> Tuple[str, str, Optional[Path]]:
    """Resolve ``(version, version_source, version_file)`` for ``package_dir``.

    Precedence:
    1. ``<package_dir>/VERSION.txt`` (authoritative for packaged wheels/sdists).
       If present, ancestor files are never consulted even if it is empty/unreadable.
    2. ``<repo_root>/VERSION.txt`` when ``package_dir`` is an identifiable Falcata
       source checkout (``<repo_root>/python-package/falcata``).
    3. ``(UNKNOWN_VERSION, "unknown", None)`` when no version file can be established.
       Installed distribution metadata (``importlib.metadata``) is deliberately not
       consulted so importing a source tree never reports an unrelated site-packages
       installation.
    """
    try:
        resolved_dir = Path(package_dir).resolve()
    except OSError:
        return UNKNOWN_VERSION, "unknown", None

    packaged_path = resolved_dir / "VERSION.txt"
    if _safe_is_file(packaged_path):
        version = _read_version_file(packaged_path)
        if version is not None:
            return version, "packaged", packaged_path
        return UNKNOWN_VERSION, "unknown", None

    repo_root = _find_source_checkout_root(resolved_dir)
    if repo_root is not None:
        root_version_path = repo_root / "VERSION.txt"
        if _safe_is_file(root_version_path):
            version = _read_version_file(root_version_path)
            if version is not None:
                return version, "source_checkout", root_version_path

    return UNKNOWN_VERSION, "unknown", None
