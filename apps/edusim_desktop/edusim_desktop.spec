# -*- mode: python ; coding: utf-8 -*-
# PyInstaller spec of the FMCW EduSim desktop application (SYNTHETIC - educational simulator; not a measurement).
#
# onedir, windowed, name FMCW_EduSim. Built ONLY by the coordinator after the final regression, with
#     .\.venv\Scripts\python.exe -m PyInstaller --noconfirm --clean apps\edusim_desktop\edusim_desktop.spec
# (see build_exe.ps1, which also writes _build_info.json with the source fingerprint first).
#
# * fmcwsim is bundled as a package (every submodule as a hidden import) AND its *.py sources are copied next to it
#   as data, so that fmcwsim.provenance.source_fingerprint() of the frozen app hashes the sources it was built from;
#   `FMCW_EduSim.exe --version` compares it with _build_info.json (MATCH / MISMATCH).
# * scipy submodules used by fmcwsim and the matplotlib TkAgg backend are listed explicitly.
import os
from pathlib import Path

from PyInstaller.utils.hooks import collect_submodules

HERE = Path(SPECPATH).resolve()          # apps/edusim_desktop   (SPECPATH is defined by PyInstaller)
ROOT = HERE.parent.parent                # workspace root (contains fmcwsim/)

fmcwsim_sources = [(str(p), str(Path("fmcwsim") / p.relative_to(ROOT / "fmcwsim").parent))
                   for p in sorted((ROOT / "fmcwsim").rglob("*.py")) if "__pycache__" not in p.parts]
build_info = HERE / "build" / "_build_info.json"
datas = list(fmcwsim_sources)
if build_info.is_file():
    datas.append((str(build_info), "."))

hiddenimports = (collect_submodules("fmcwsim")
                 + ["scipy.signal", "scipy.linalg", "scipy.special", "scipy.integrate", "scipy.optimize",
                    "matplotlib.backends.backend_tkagg", "matplotlib.backends._backend_tk", "tkinter",
                    "tkinter.ttk", "tkinter.messagebox"])

a = Analysis(
    [str(HERE / "edusim_desktop.py")],
    pathex=[str(ROOT), str(HERE)],
    binaries=[],
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={"matplotlib": {"backends": ["TkAgg", "Agg"]}},
    runtime_hooks=[],
    excludes=["IPython", "ipywidgets", "jupyter", "notebook", "nbformat", "nbclient", "pytest", "PyQt5", "PySide6"],
    noarchive=False,
)
pyz = PYZ(a.pure)
exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="FMCW_EduSim",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,                       # windowed; --version / --selftest / --smoke write with --out FILE
)
coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    name="FMCW_EduSim",
)
