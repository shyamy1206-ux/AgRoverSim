"""Filesystem path resolution working cleanly in source, pip-installed, and PyInstaller builds."""

from __future__ import annotations

import sys
from pathlib import Path


def is_frozen() -> bool:
    """Return True when executing inside a PyInstaller/frozen bundle."""
    return bool(getattr(sys, "frozen", False))


def get_bundle_root() -> Path:
    """Return directory containing bundled packages and read-only config YAML files."""
    if is_frozen() and hasattr(sys, "_MEIPASS"):
        return Path(sys._MEIPASS)  # type: ignore[attr-defined]
    return Path(__file__).resolve().parent.parent


def get_resource_path(rel_path: str | Path) -> Path:
    """Resolve a bundled read-only resource path such as `configs/builds.yaml`."""
    rel = Path(rel_path)
    candidate = get_bundle_root() / rel
    if candidate.exists():
        return candidate
    # Fallback next to executable in --onedir deployments
    if is_frozen():
        exe_candidate = Path(sys.executable).resolve().parent / rel
        if exe_candidate.exists():
            return exe_candidate
    return candidate


def get_outputs_dir(subdir: str | Path | None = None) -> Path:
    """Return a user-writable directory for simulation plots, CSVs, and HTML reports."""
    candidates = (
        [
            Path.home() / "Documents" / "AgRoverSim" / "outputs",
            Path(sys.executable).resolve().parent / "outputs",
            Path.cwd() / "outputs",
        ]
        if is_frozen()
        else [get_bundle_root() / "outputs", Path.cwd() / "outputs"]
    )
    for base in candidates:
        try:
            target = base / subdir if subdir is not None else base
            target.mkdir(parents=True, exist_ok=True)
            probe = target / ".write_probe"
            probe.write_text("ok", encoding="utf-8")
            probe.unlink(missing_ok=True)
            return target
        except OSError:
            continue
    fallback = Path.cwd() / "outputs"
    target = fallback / subdir if subdir is not None else fallback
    target.mkdir(parents=True, exist_ok=True)
    return target
