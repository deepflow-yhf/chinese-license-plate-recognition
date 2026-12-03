"""数据读取、CCPD 标注解析与图像预处理工具。"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np

from .charset import decode_ccpd_indices, is_valid_plate, normalize_plate


@dataclass
class CcpdAnnotation:
    path: str
    bbox: tuple[int, int, int, int]      # x1, y1, x2, y2
    vertices: np.ndarray                 # (4, 2) float32，顺序与原文件名一致
    plate: str
    area: float
    tilt: tuple[int, int]
    brightness: int
    blur: int


def imread_unicode(path: str | os.PathLike, flags: int = cv2.IMREAD_COLOR) -> np.ndarray | None:
    """支持中文路径的 cv2.imread。"""
    try:
        data = np.fromfile(os.fspath(path), dtype=np.uint8)
        if data.size == 0:
            return None
        return cv2.imdecode(data, flags)
    except Exception:
        return None


def imwrite_unicode(path: str | os.PathLike, image: np.ndarray, quality: int = 95) -> bool:
    """支持中文路径的 cv2.imwrite。"""
    try:
        ext = Path(path).suffix.lower() or ".jpg"
        params = [int(cv2.IMWRITE_JPEG_QUALITY), quality] if ext in (".jpg", ".jpeg") else []
        ok, buf = cv2.imencode(ext, image, params)
        if not ok:
            return False
        buf.tofile(os.fspath(path))
        return True
    except Exception:
        return False


def parse_ccpd_name(path: str | os.PathLike) -> CcpdAnnotation | None:
    """解析形如

    025-95_113-154&383_386&473-...-0_0_22_27_27_33_16-37-15.jpg

    的文件名。解析失败返回 None。
    """
    path = os.fspath(path)
    stem = Path(path).stem
    parts = stem.split("-")
    if len(parts) < 6:
        return None
    try:
        area = float(parts[0])
        tilt_s = parts[1].split("_")
        tilt = (int(tilt_s[0]), int(tilt_s[1]))
        x1, y1 = (int(v) for v in parts[2].split("_")[0].split("&"))
        x2, y2 = (int(v) for v in parts[2].split("_")[1].split("&"))
        verts = []
        for token in parts[3].split("_"):
            x, y = token.split("&")
            verts.append((float(x), float(y)))
        if len(verts) != 4:
            return None
        vertices = np.asarray(verts, dtype=np.float32)
        plate = decode_ccpd_indices(parts[4].split("_"))
        brightness = int(parts[5]) if len(parts) > 5 else -1
        blur = int(parts[6]) if len(parts) > 6 else -1
    except (ValueError, IndexError):
        return None
    if not is_valid_plate(plate):
        return None
    return CcpdAnnotation(
        path=path,
        bbox=(x1, y1, x2, y2),
        vertices=vertices,
        plate=plate,
        area=area,
        tilt=tilt,
        brightness=brightness,
        blur=blur,
    )


def iter_split(root: str | os.PathLike, split_file: str | os.PathLike) -> Iterator[str]:
    """读取 CCPD splits/train.txt 一类的列表，返回绝对路径。"""
    root = Path(root)
    with open(split_file, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            rel = line.strip()
            if not rel:
                continue
            p = root / rel
            if p.exists():
                yield os.fspath(p)


def expand_box(
    box: tuple[int, int, int, int],
    width: int,
    height: int,
    pad_x: float = 0.04,
    pad_y: float = 0.10,
) -> tuple[int, int, int, int]:
    """按比例向外扩框并裁剪到图像范围内。"""
    x1, y1, x2, y2 = [float(v) for v in box]
    bw, bh = x2 - x1, y2 - y1
    x1 -= bw * pad_x
    x2 += bw * pad_x
    y1 -= bh * pad_y
    y2 += bh * pad_y
    x1 = max(0, int(round(x1)))
    y1 = max(0, int(round(y1)))
    x2 = min(width - 1, int(round(x2)))
    y2 = min(height - 1, int(round(y2)))
    return x1, y1, x2, y2


def crop_with_box(
    image: np.ndarray,
    box: tuple[int, int, int, int],
    pad_x: float = 0.04,
    pad_y: float = 0.10,
) -> np.ndarray | None:
    h, w = image.shape[:2]
    x1, y1, x2, y2 = expand_box(box, w, h, pad_x, pad_y)
    if x2 <= x1 or y2 <= y1:
        return None
    return image[y1:y2, x1:x2].copy()


def warp_with_vertices(image: np.ndarray, vertices: np.ndarray, size: tuple[int, int]) -> np.ndarray | None:
    """把任意四边形透视变换到 size=(w, h)。"""
    try:
        dst = np.asarray(
            [[0, 0], [size[0] - 1, 0], [size[0] - 1, size[1] - 1], [0, size[1] - 1]],
            dtype=np.float32,
        )
        src = np.asarray(vertices, dtype=np.float32).reshape(4, 2)
        # CCPD 顶点顺序为：右下、左下、左上、右上；调整到 左上、右上、右下、左下
        src = src[[2, 3, 0, 1]]
        matrix = cv2.getPerspectiveTransform(src, dst)
        return cv2.warpPerspective(image, matrix, size, flags=cv2.INTER_CUBIC)
    except Exception:
        return None


def crop_plate_for_recognition(
    image: np.ndarray,
    ann: CcpdAnnotation,
    out_size: tuple[int, int] = (160, 48),
    use_vertices: bool = True,
) -> np.ndarray | None:
    """从 CCPD 原图得到车牌裁剪图。"""
    if use_vertices and ann.vertices is not None:
        warped = warp_with_vertices(image, ann.vertices, out_size)
        if warped is not None and warped.size:
            return warped
    crop = crop_with_box(image, ann.bbox)
    if crop is None or crop.size == 0:
        return None
    return cv2.resize(crop, out_size, interpolation=cv2.INTER_CUBIC)


def plate_from_filename(path: str | os.PathLike) -> str | None:
    """测试图片文件名通常就是车牌号；不是则返回 None。"""
    plate = normalize_plate(Path(path).stem)
    return plate if is_valid_plate(plate) else None
