# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller specification for standalone Windows desktop build (AgRoverSim.exe)."""

from pathlib import Path
from PyInstaller.utils.hooks import collect_submodules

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
]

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
    excludes=[
        "pytest",
        "IPython",
        "jupyter",
        "scipy",
        "SALib",
        "PyQt5",
        "PyQt6",
        "PySide2",
        "PySide6",
        "wx",
        "pandas.tests",
        "numpy.testing",
        "numpy.f2py",
        "matplotlib.tests",
        "PIL.AvifImagePlugin",
        "PIL.WebPImagePlugin",
        "PIL.ImageCms",
        "pydoc_data",
        "lib2to3",
    ],
    noarchive=False,
)

# Trim oversized non-essential binaries & matplotlib/PIL/tk data assets
_KEEP_MPL_FONTS = {
    "dejavusans.ttf",
    "dejavusans-bold.ttf",
    "dejavusans-oblique.ttf",
    "dejavusans-boldoblique.ttf",
    "dejavusansmono.ttf",
    "dejavusansmono-bold.ttf",
    "lastresorthe-regular.ttf",
}
_DROP_BIN_PREFIXES = (
    "pil\\_avif",
    "pil/_avif",
    "pil\\_webp",
    "pil/_webp",
    "pil\\_imagingcms",
    "pil/_imagingcms",
    "pil\\_imagingmorph",
    "pil/_imagingmorph",
    "pil\\_imagingmath",
    "pil/_imagingmath",
    "scipy",
    "salib",
)


def _keep_binary(entry) -> bool:
    dest = entry[0].replace("/", "\\").lower()
    return not (dest.startswith(_DROP_BIN_PREFIXES) or dest.endswith(".pdb"))


def _keep_data(entry) -> bool:
    dest = entry[0].replace("/", "\\").lower()
    if dest.startswith(("scipy\\", "salib\\", "_tcl_data\\demos", "_tk_data\\demos", "_tk_data\\images")):
        return False
    if "matplotlib\\mpl-data\\sample_data" in dest:
        return False
    if "matplotlib\\mpl-data\\fonts\\" in dest:
        fname = dest.rsplit("\\", 1)[-1]
        return fname in _KEEP_MPL_FONTS
    return True


a.binaries = [b for b in a.binaries if _keep_binary(b)]
a.datas = [d for d in a.datas if _keep_data(d)]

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
