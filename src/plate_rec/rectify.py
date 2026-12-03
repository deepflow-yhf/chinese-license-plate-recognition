"""车牌定位后的矫正、裁剪与颜色识别（传统视觉 + 深度学习检测框配合）。"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

OUT_W, OUT_H = 192, 48


@dataclass
class RectifiedPlate:
    image: np.ndarray                 # 192x48 BGR
    quad: np.ndarray                  # 原图坐标 (4,2)，顺序 TL,TR,BR,BL
    color: str                        # 蓝牌/绿牌/黄牌/白牌/黑牌/未知
    color_conf: float
    method: str                       # color / edge / box


def order_quad(points: np.ndarray) -> np.ndarray:
    pts = np.asarray(points, dtype=np.float32).reshape(-1, 2)
    if len(pts) != 4:
        raise ValueError("需要 4 个点")
    s = pts.sum(axis=1)
    d = np.diff(pts, axis=1).reshape(-1)
    tl = pts[np.argmin(s)]
    br = pts[np.argmax(s)]
    tr = pts[np.argmin(d)]
    bl = pts[np.argmax(d)]
    return np.asarray([tl, tr, br, bl], dtype=np.float32)


def _mask_for_color(hsv: np.ndarray, color: str) -> np.ndarray:
    h, s, v = cv2.split(hsv)
    if color == "blue":
        return cv2.inRange(hsv, (85, 45, 25), (145, 255, 255))
    if color == "blue_high":
        return cv2.inRange(hsv, (90, 170, 25), (145, 255, 255))
    if color == "green":
        return cv2.inRange(hsv, (35, 45, 30), (92, 255, 255))
    if color == "yellow":
        return cv2.inRange(hsv, (12, 70, 60), (40, 255, 255))
    if color == "white":
        return cv2.inRange(hsv, (0, 0, 165), (180, 45, 255))
    if color == "black":
        return cv2.inRange(hsv, (0, 0, 0), (180, 80, 60))
    return np.zeros(h.shape, dtype=np.uint8)


COLOR_NAMES = {
    "blue": "蓝牌",
    "green": "绿牌",
    "yellow": "黄牌",
    "white": "白牌",
    "black": "黑牌",
    "unknown": "未知",
}


def classify_color(image_bgr: np.ndarray) -> tuple[str, float]:
    """根据车牌区域颜色像素占比判断底色。"""
    if image_bgr is None or image_bgr.size == 0:
        return "未知", 0.0
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    total = hsv.shape[0] * hsv.shape[1]
    scores: dict[str, float] = {}
    for name in ("blue", "green", "yellow", "white", "black"):
        mask = _mask_for_color(hsv, name)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        scores[name] = float(np.count_nonzero(mask)) / max(1, total)
    # 蓝/绿/黄优先于白/黑，避免深色车牌被误判为黑牌
    priority = {"blue": 1.0, "green": 1.0, "yellow": 1.0, "white": 0.85, "black": 0.7}
    best = max(scores, key=lambda k: scores[k] * priority[k])
    conf = scores[best]
    if conf < 0.12:
        return "未知", conf
    return COLOR_NAMES[best], conf


def _candidate_quads(mask: np.ndarray, min_area_ratio: float = 0.06) -> list[tuple[float, np.ndarray]]:
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    mask = cv2.dilate(mask, np.ones((3, 3), np.uint8), iterations=1)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    area_img = mask.shape[0] * mask.shape[1]
    out: list[tuple[float, np.ndarray]] = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < area_img * min_area_ratio:
            continue
        rect = cv2.minAreaRect(cnt)
        (cx, cy), (rw, rh), angle = rect
        if rw < 10 or rh < 5:
            continue
        long_side, short_side = max(rw, rh), min(rw, rh)
        ratio = long_side / max(1e-6, short_side)
        if not (1.8 <= ratio <= 7.5):
            continue
        box = cv2.boxPoints(rect)
        quad = order_quad(box)
        # 矩形度：轮廓面积 / 最小外接矩形面积
        rect_area = rw * rh
        rectangularity = area / max(1e-6, rect_area)
        if rectangularity < 0.45:
            continue
        # 长边应主要沿水平方向
        w = np.linalg.norm(quad[1] - quad[0])
        h = np.linalg.norm(quad[3] - quad[0])
        if w < h * 1.5:
            continue
        score = (area / area_img) * rectangularity
        out.append((score, quad))
        # 轮廓本身就是四边形时，approxPolyDP 往往比 minAreaRect 更贴合
        try:
            peri = cv2.arcLength(cnt, True)
            for eps in (0.02, 0.03, 0.04):
                approx = cv2.approxPolyDP(cnt, eps * peri, True)
                if len(approx) == 4 and cv2.isContourConvex(approx):
                    aq = order_quad(approx.reshape(-1, 2))
                    aw = np.linalg.norm(aq[1] - aq[0])
                    ah = np.linalg.norm(aq[3] - aq[0])
                    if aw > ah * 1.6 and aw / max(1.0, ah) < 8.0:
                        out.append((score * 1.15, aq))
                    break
        except Exception:
            pass
    out.sort(key=lambda x: x[0], reverse=True)
    return out


def _warp(image: np.ndarray, quad: np.ndarray, out_size: tuple[int, int] = (OUT_W, OUT_H)) -> np.ndarray:
    dst = np.asarray(
        [[0, 0], [out_size[0] - 1, 0], [out_size[0] - 1, out_size[1] - 1], [0, out_size[1] - 1]],
        dtype=np.float32,
    )
    matrix = cv2.getPerspectiveTransform(quad.astype(np.float32), dst)
    return cv2.warpPerspective(image, matrix, out_size, flags=cv2.INTER_CUBIC)


def _expand_quad(quad: np.ndarray, scale: float = 1.04) -> np.ndarray:
    center = quad.mean(axis=0, keepdims=True)
    return (quad - center) * scale + center


def _edge_quad(crop: np.ndarray) -> np.ndarray | None:
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    edges = cv2.Canny(gray, 60, 180)
    edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((9, 5), np.uint8))
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    area_img = crop.shape[0] * crop.shape[1]
    best = None
    best_score = 0.0
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < area_img * 0.08:
            continue
        rect = cv2.minAreaRect(cnt)
        (cx, cy), (rw, rh), angle = rect
        long_side, short_side = max(rw, rh), min(rw, rh)
        if short_side < 8:
            continue
        ratio = long_side / short_side
        if not (2.0 <= ratio <= 7.0):
            continue
        quad = order_quad(cv2.boxPoints(rect))
        w = np.linalg.norm(quad[1] - quad[0])
        h = np.linalg.norm(quad[3] - quad[0])
        if w < h * 1.8:
            continue
        score = area / area_img
        if score > best_score:
            best_score = score
            best = quad
    return best


def rectify_plate(
    image_bgr: np.ndarray,
    box: tuple[float, float, float, float],
    out_size: tuple[int, int] = (OUT_W, OUT_H),
) -> RectifiedPlate:
    """根据检测框裁剪并尝试四点矫正。

    box: (x1, y1, x2, y2) 原图坐标。
    """
    h_img, w_img = image_bgr.shape[:2]
    x1, y1, x2, y2 = box
    bw, bh = max(1.0, x2 - x1), max(1.0, y2 - y1)
    ex1 = max(0, int(round(x1 - bw * 0.12)))
    ey1 = max(0, int(round(y1 - bh * 0.28)))
    ex2 = min(w_img, int(round(x2 + bw * 0.12)))
    ey2 = min(h_img, int(round(y2 + bh * 0.28)))
    crop = image_bgr[ey1:ey2, ex1:ex2]
    if crop.size == 0:
        crop = image_bgr[max(0, int(y1)):max(1, int(y2)), max(0, int(x1)):max(1, int(x2))]
        ex1, ey1 = max(0, int(x1)), max(0, int(y1))

    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    best_quad = None
    best_score = 0.0
    for color in ("blue", "blue_high", "green", "yellow"):
        mask = _mask_for_color(hsv, color)
        for score, quad in _candidate_quads(mask):
            if score > best_score:
                best_score = score
                best_quad = quad
    method = "color"
    if best_quad is None:
        edge_quad = _edge_quad(crop)
        if edge_quad is not None:
            best_quad = edge_quad
            method = "edge"

    if best_quad is not None:
        quad_abs = best_quad + np.asarray([ex1, ey1], dtype=np.float32)
        quad_abs = _expand_quad(quad_abs, 1.03)
        quad_abs[:, 0] = np.clip(quad_abs[:, 0], 0, w_img - 1)
        quad_abs[:, 1] = np.clip(quad_abs[:, 1], 0, h_img - 1)
        warped = _warp(image_bgr, quad_abs, out_size)
    else:
        # 退化：直接用检测框，上下左右留一点边
        cx1 = max(0, int(round(x1 - bw * 0.02)))
        cy1 = max(0, int(round(y1 - bh * 0.08)))
        cx2 = min(w_img, int(round(x2 + bw * 0.02)))
        cy2 = min(h_img, int(round(y2 + bh * 0.08)))
        quad_abs = np.asarray(
            [[cx1, cy1], [cx2 - 1, cy1], [cx2 - 1, cy2 - 1], [cx1, cy2 - 1]], dtype=np.float32
        )
        warped = cv2.resize(image_bgr[cy1:cy2, cx1:cx2], out_size, interpolation=cv2.INTER_CUBIC)
        method = "box"

    color, color_conf = classify_color(warped)
    return RectifiedPlate(image=warped, quad=quad_abs, color=color, color_conf=color_conf, method=method)


def detect_color_quads(
    image_bgr: np.ndarray,
    min_area_ratio: float = 0.0004,
    max_per_color: int = 6,
) -> list[tuple[float, str, np.ndarray]]:
    """整图颜色/轮廓候选（检测器漏检时的召回兜底）。

    返回 [(score, color, quad), ...]，按 score 降序。
    """
    if image_bgr is None or image_bgr.size == 0:
        return []
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    candidates: list[tuple[float, str, np.ndarray]] = []
    for color in ("blue", "blue_high", "green", "yellow"):
        mask = _mask_for_color(hsv, color)
        found = _candidate_quads(mask, min_area_ratio=min_area_ratio)
        for score, quad in found[:max_per_color]:
            candidates.append((score, color, quad))
    candidates.sort(key=lambda x: x[0], reverse=True)
    # 简单去重
    kept: list[tuple[float, str, np.ndarray]] = []
    for item in candidates:
        c = item[2].mean(axis=0)
        if any(np.linalg.norm(c - k[2].mean(axis=0)) < 20 for k in kept):
            continue
        kept.append(item)
    return kept[:12]


def rectified_from_quad(image_bgr: np.ndarray, quad: np.ndarray, method: str = "color_fallback") -> RectifiedPlate:
    quad = _expand_quad(np.asarray(quad, dtype=np.float32), 1.02)
    h, w = image_bgr.shape[:2]
    quad[:, 0] = np.clip(quad[:, 0], 0, w - 1)
    quad[:, 1] = np.clip(quad[:, 1], 0, h - 1)
    warped = _warp(image_bgr, quad, (OUT_W, OUT_H))
    color, conf = classify_color(warped)
    return RectifiedPlate(warped, quad, color, conf, method)
