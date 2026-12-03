# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller 打包配置：只打包 ONNX 推理所需依赖，避免把 PyTorch 打进去。"""
from pathlib import Path

ROOT = Path(SPECPATH).resolve().parent
DATAS = []
for name in ("det_best.onnx", "rec_best.onnx", "province_best.onnx"):
    p = ROOT / "models" / name
    if p.exists():
        DATAS.append((str(p), "models"))
assets = ROOT / "assets"
if assets.exists():
    DATAS.append((str(assets), "assets"))

a = Analysis(
    [str(ROOT / "run_gui.py")],
    pathex=[str(ROOT / "src")],
    binaries=[],
    datas=DATAS,
    hiddenimports=[
        "onnxruntime",
        "onnxruntime.capi._pybind_state",
        "PIL._tkinter_finder",
        "plate_rec.province",
    ],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[
        "torch", "torchvision", "torchaudio", "ultralytics", "matplotlib",
        "pandas", "scipy", "seaborn", "polars", "onnx", "onnxscript", "onnx_ir",
        "sympy", "transformers",
    ],
    noarchive=False,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="PlateRecognition",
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
    icon=None,
)
coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="PlateRecognition",
)
