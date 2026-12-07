# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller specification for standalone Windows desktop build (AgRoverSim.exe)."""

from pathlib import Path
from PyInstaller.utils.hooks import collect_all, collect_submodules

ROOT = Path(SPECPATH).resolve().parent

datas = [
    (str(ROOT / "configs"), "configs"),
]
binaries = []
hiddenimports = [
    "matplotlib.backends.backend_tkagg",
    "tkinter",
    "tkinter.ttk",
    "tkinter.scrolledtext",
    "yaml",
    "joblib",
    "scipy.special",
]

for pkg in ("SALib",):
    d, b, h = collect_all(pkg)
    datas += d
    binaries += b
    hiddenimports += h

for mod in (
    "actuators",
    "analysis",
    "configs",
    "controllers",
    "core",
    "environment",
    "estimators",
    "experiments",
    "faults",
    "planners",
    "plant",
    "power",
    "seeding",
    "sensors",
    "supervisor",
    "viz",
):
    hiddenimports += collect_submodules(mod)

a = Analysis(
    [str(ROOT / "ag_rover_app.py")],
    pathex=[str(ROOT)],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=["pytest", "IPython", "jupyter"],
    noarchive=False,
)

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="AgRoverSim",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="AgRoverSim",
)
