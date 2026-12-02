# -*- mode: python ; coding: utf-8 -*-

import sys

from PyInstaller.utils.hooks import (
    collect_data_files,
    collect_submodules,
    collect_all,
    copy_metadata,
    collect_entry_point,
)

is_mac = sys.platform == "darwin"

datas, binaries, hiddenimports = [], [], []

# VeraCore
datas += collect_data_files("vera_core")
hiddenimports += collect_submodules("vera_core")
datas += copy_metadata("vera-core")

# VeraCore plugins
d, h = collect_entry_point("vera_core.views")
datas += d
hiddenimports += h

# Trame
for pkg in [
    "trame",
    "trame_client",
    "trame_server",
    "trame_vuetify",
    "trame_vtk",
]:
    datas += collect_data_files(pkg)
    hiddenimports += collect_submodules(pkg)

# VTK
for pkg in ["vtkmodules", "vtk"]:
    d, b, h = collect_all(pkg)
    datas += d
    binaries += b
    hiddenimports += h

# PyVERA
d, b, h = collect_all("pyvera")
datas += d
binaries += b
hiddenimports += h

a = Analysis(
    ["VeraCore.py"],
    pathex=[],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[],
    noarchive=False,
    optimize=0,
)

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="VeraCore",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon="VeraCoreIcon.icns" if is_mac else "VeraCoreIco.ico",
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="VeraCore",
)

if is_mac:
    app = BUNDLE(
        coll,
        name="VeraCore.app",
        icon="VeraCoreIcon.icns",
        bundle_identifier="veracore",
        info_plist={"NSHighResolutionCapable": True},
    )
