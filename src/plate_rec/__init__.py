"""车牌识别系统核心包。"""
from .charset import CHARS, NUM_CLASSES, format_plate, is_valid_plate, normalize_plate
from .pipeline import PlatePipeline, PlateResult

__all__ = [
    "CHARS",
    "NUM_CLASSES",
    "format_plate",
    "is_valid_plate",
    "normalize_plate",
    "PlatePipeline",
    "PlateResult",
]
