"""路径工具：兼容源码运行与 PyInstaller 打包后的 exe。"""
from __future__ import annotations

import sys
from pathlib import Path


def is_frozen() -> bool:
    return bool(getattr(sys, "frozen", False))


def app_dir() -> Path:
    """可写目录：源码模式为项目根目录，exe 模式为 exe 所在目录。"""
    if is_frozen():
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parents[2]


def resource_dir() -> Path:
    """只读资源目录：源码模式为项目根目录，exe 模式为解包目录。"""
    if is_frozen():
        return Path(getattr(sys, "_MEIPASS", app_dir()))
    return Path(__file__).resolve().parents[2]


def model_path(filename: str) -> Path:
    for base in (resource_dir(), app_dir()):
        p = base / "models" / filename
        if p.exists():
            return p
    return resource_dir() / "models" / filename


def choose_model(kind: str) -> Path:
    """优先 ONNX（部署快、体积小），其次 PyTorch。"""
    for ext in (".onnx", ".pt"):
        p = model_path(f"{kind}_best{ext}")
        if p.exists():
            return p
    return model_path(f"{kind}_best.onnx")
