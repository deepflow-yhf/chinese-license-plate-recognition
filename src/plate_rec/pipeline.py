"""端到端车牌识别管线：检测 -> 矫正 -> 颜色/字符识别 -> 可视化与导出。"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from .charset import format_plate, is_valid_plate
from .detector import Detection, PlateDetector
from .recognizer import PlateRecognizer, text_score
from .rectify import (
    RectifiedPlate,
    classify_color,
    detect_color_quads,
    rectified_from_quad,
    rectify_plate,
)

FONT_CANDIDATES = [
    r"C:\Windows\Fonts\msyh.ttc",
    r"C:\Windows\Fonts\msyhbd.ttc",
    r"C:\Windows\Fonts\simhei.ttf",
    r"C:\Windows\Fonts\simsun.ttc",
]


def find_font() -> str | None:
    here = Path(__file__).resolve()
    for p in [here.parents[2] / "assets" / "NotoSansSC-Regular.otf"] + [Path(p) for p in FONT_CANDIDATES]:
        if p.exists():
            return str(p)
    return None


def _put_chinese_text(draw, xy, text, font, fill=(255, 255, 255), bg=(0, 0, 0)):
    x, y = xy
    bbox = draw.textbbox((x, y), text, font=font)
    draw.rectangle((bbox[0] - 3, bbox[1] - 2, bbox[2] + 3, bbox[3] + 2), fill=bg)
    draw.text((x, y), text, font=font, fill=fill)


@dataclass
class PlateResult:
    box: tuple[float, float, float, float]
    det_score: float
    rectified: RectifiedPlate
    text: str
    rec_conf: float
    color: str
    color_conf: float
    char_count: int
    char_boxes: list[tuple[int, int]] = field(default_factory=list)
    valid: bool = False
    candidates: list[RectifiedPlate] = field(default_factory=list, repr=False)

    @property
    def formatted(self) -> str:
        return format_plate(self.text)


class PlatePipeline:
    def __init__(
        self,
        det_model: str | Path,
        rec_model: str | Path,
        device: str = "cuda",
        imgsz: int = 960,
        det_conf: float = 0.25,
        tiling: bool = False,
        tta: bool = True,
        det_backend: str = "auto",
        rec_backend: str = "auto",
        province_model: str | Path | None = None,
        province_threshold: float = 0.55,
    ):
        self.detector = PlateDetector(
            det_model, backend=det_backend, device=device, imgsz=imgsz, conf=det_conf
        )
        self.recognizer = PlateRecognizer(rec_model, backend=rec_backend, device=device)
        self.tiling = tiling
        self.tta = tta
        self.province = None
        self.province_threshold = province_threshold
        try:
            from .province import ProvinceClassifier

            if province_model is None:
                bases = [Path(rec_model).parent, Path(rec_model).parent.parent]
                for base in bases:
                    for name in ("province_best.onnx", "province_best.pt"):
                        p = base / name
                        if p.exists():
                            province_model = p
                            break
                    if province_model is not None:
                        break
            if province_model is not None and Path(province_model).exists():
                self.province = ProvinceClassifier(province_model, device=device)
        except Exception:
            self.province = None

    def _fix_province_group(self, text: str, group: list[RectifiedPlate]) -> str:
        """同一检测框的多个矫正候选共同投票省份，避免单张裁剪误判。"""
        if self.province is None or len(text) < 2 or text[0] not in ("豫", "陕", "川"):
            return text
        try:
            preds = self.province.predict_batch([c.image for c in group])
            # 优先保留高置信度的候选；同分时取第一个
            best_pred, best_conf = max(preds, key=lambda x: x[1])
            if best_conf >= 0.15 and best_pred != text[0]:
                return best_pred + text[1:]
        except Exception:
            pass
        return text

    def _fix_province(self, text: str, plate_bgr: np.ndarray) -> str:
        if self.province is None or len(text) < 2:
            return text
        try:
            pred, conf = self.province.predict_batch([plate_bgr])[0]
            # 只在“豫”这类已知高混淆结果上放宽；其他省份需要很高置信度才覆盖
            if text[0] == "豫":
                if conf >= 0.15 and pred != text[0]:
                    return pred + text[1:]
            elif conf >= 0.88 and pred != text[0]:
                return pred + text[1:]
        except Exception:
            pass
        return text

    def process(self, image_bgr: np.ndarray) -> list[PlateResult]:
        if image_bgr is None or image_bgr.size == 0:
            return []
        dets = self.detector.detect(image_bgr, tiling=self.tiling)
        if not dets:
            fallback = self._fallback_process(image_bgr)
            return fallback if fallback else self._ocr_search(image_bgr)
        # 去掉高度重叠的框
        kept: list[Detection] = []
        for det in dets:
            if any(_iou(det.box, other.box) > 0.55 for other in kept):
                continue
            kept.append(det)
        results: list[PlateResult] = []
        candidate_groups: list[list[RectifiedPlate]] = []
        flat_crops: list[np.ndarray] = []
        h_img, w_img = image_bgr.shape[:2]
        for det in kept:
            group = [rectify_plate(image_bgr, det.box)]
            # 兜底候选：直接使用检测框裁剪，避免颜色掩膜选错区域
            x1, y1, x2, y2 = det.box
            bw, bh = max(1.0, x2 - x1), max(1.0, y2 - y1)
            fx1 = max(0, int(round(x1 - bw * 0.02)))
            fy1 = max(0, int(round(y1 - bh * 0.10)))
            fx2 = min(w_img, int(round(x2 + bw * 0.02)))
            fy2 = min(h_img, int(round(y2 + bh * 0.10)))
            crop = image_bgr[fy1:fy2, fx1:fx2]
            if crop.size:
                fallback = cv2.resize(crop, (192, 48), interpolation=cv2.INTER_CUBIC)
                color, cconf = classify_color(fallback)
                quad = np.asarray([[fx1, fy1], [fx2 - 1, fy1], [fx2 - 1, fy2 - 1], [fx1, fy2 - 1]], dtype=np.float32)
                group.append(RectifiedPlate(fallback, quad, color, cconf, "box_fallback"))
            candidate_groups.append(group)
            flat_crops.extend([c.image for c in group])
        prefer_lens = [8 if c.color == "绿牌" else 7 for group in candidate_groups for c in group]
        recs = self.recognizer.recognize_batch(flat_crops, tta=self.tta, prefer_lens=prefer_lens)
        green_idx = [i for i, n in enumerate(prefer_lens) if n == 8]
        if green_idx:
            green_crops = [flat_crops[i] for i in green_idx]
            r288 = self.recognizer.recognize_batch(
                green_crops, tta=self.tta, prefer_lens=[8] * len(green_crops), widths=(288,)
            )
            r320 = self.recognizer.recognize_batch(
                green_crops, tta=self.tta, prefer_lens=[8] * len(green_crops), widths=(320,)
            )
            for k, i in enumerate(green_idx):
                candidates = [recs[i], r288[k], r320[k]]
                valid8 = [c for c in candidates if len(c[0]) == 8 and is_valid_plate(c[0])]
                pool = valid8 if valid8 else [c for c in candidates if is_valid_plate(c[0])]
                if not pool:
                    continue
                votes: dict[str, int] = {}
                for text, _ in pool:
                    votes[text[0]] = votes.get(text[0], 0) + 1
                province = max(votes, key=votes.get)
                same = [c for c in pool if c[0][0] == province]
                if not same:
                    continue
                chosen = max(same, key=lambda c: text_score(*c))
                if text_score(*chosen) >= text_score(*recs[i]) - 0.03:
                    recs[i] = chosen
        cursor = 0
        for det, group in zip(kept, candidate_groups):
            best_idx = 0
            best_score = -1e9
            for j, cand in enumerate(group):
                text, conf = recs[cursor + j]
                score = text_score(text, conf)
                if cand.method == "box_fallback":
                    score -= 0.015  # 同分时优先四点矫正
                if score > best_score:
                    best_score = score
                    best_idx = j
            cursor += len(group)
            text, conf = recs[cursor - len(group) + best_idx]
            rect = group[best_idx]
            text = self._fix_province_group(text, group)
            char_boxes = segment_characters(rect.image, rect.color, expected=len(text))
            results.append(
                PlateResult(
                    box=det.box,
                    det_score=det.score,
                    rectified=rect,
                    text=text,
                    rec_conf=conf,
                    color=rect.color,
                    color_conf=rect.color_conf,
                    char_count=len(text),
                    char_boxes=char_boxes,
                    valid=is_valid_plate(text),
                    candidates=list(group),
                )
            )
        results.sort(key=lambda r: (r.box[1], r.box[0]))
        best_valid = max([r.rec_conf for r in results if r.valid], default=0.0)
        if best_valid < 0.85:
            fallback = self._fallback_process(image_bgr)
            if fallback:
                fb_best = max(r.rec_conf for r in fallback)
                if fb_best > best_valid:
                    results = fallback
                    best_valid = fb_best
            if best_valid < 0.90:
                searched = self._ocr_search(image_bgr)
                if searched and searched[0].rec_conf > best_valid:
                    results = searched
        if len(results) > 1:
            valid_confs = [r.rec_conf for r in results if r.valid]
            if valid_confs:
                threshold = max(valid_confs) - 0.18
                filtered = [r for r in results if r.valid and r.rec_conf >= threshold]
                if filtered:
                    results = filtered
        # 绿牌 8 位后处理：宽输入 + 排掉已知的“豫”混淆
        for r in results:
            if r.color != "绿牌":
                continue
            if len(r.text) == 8 and not r.text.startswith("豫"):
                continue
            for width in (320, 288):
                t, c = self.recognizer.recognize_batch(
                    [r.rectified.image], tta=self.tta, prefer_lens=[8], widths=(width,)
                )[0]
                if len(t) == 8 and is_valid_plate(t) and not t.startswith("豫"):
                    r.text = t
                    r.rec_conf = c
                    r.char_count = 8
                    r.valid = True
                    r.char_boxes = segment_characters(r.rectified.image, r.color, expected=len(r.text))
                    break
        for r in results:
            if r.color == "绿牌":
                self._green_suffix_vote(r)
        # 绿牌省份最终仲裁：皖在绿牌字体下容易被误判为豫/川/陕
        if self.province is not None:
            for r in results:
                if r.color != "绿牌" or len(r.text) < 2 or r.text[0] not in ("豫", "川", "陕"):
                    continue
                try:
                    pred, conf = self.province.predict_batch([r.rectified.image])[0]
                    if pred == "皖" and conf >= 0.15:
                        r.text = "皖" + r.text[1:]
                except Exception:
                    pass
        return results

    def _fallback_process(self, image_bgr: np.ndarray) -> list[PlateResult]:
        """YOLO 漏检时，用颜色/轮廓候选 + 识别结果格式校验做兜底。"""
        quads = detect_color_quads(image_bgr)
        if not quads:
            return []
        rects = [rectified_from_quad(image_bgr, quad) for _, _, quad in quads]
        recs = self.recognizer.recognize_batch(
            [r.image for r in rects], tta=self.tta,
            prefer_lens=[8 if r.color == "绿牌" else 7 for r in rects],
        )
        candidates = []
        for (score, color, _), rect, (text, conf) in zip(quads, rects, recs):
            if not is_valid_plate(text) or conf < 0.55:
                continue
            text = self._fix_province(text, rect.image)
            if not is_valid_plate(text):
                continue
            x1, x2 = float(rect.quad[:, 0].min()), float(rect.quad[:, 0].max())
            y1, y2 = float(rect.quad[:, 1].min()), float(rect.quad[:, 1].max())
            candidates.append((text_score(text, conf) + score * 0.05, PlateResult(
                box=(x1, y1, x2, y2),
                det_score=float(score),
                rectified=rect,
                text=text,
                rec_conf=conf,
                color=rect.color,
                color_conf=rect.color_conf,
                char_count=len(text),
                char_boxes=segment_characters(rect.image, rect.color, expected=len(text)),
                valid=True,
            )))
        candidates.sort(key=lambda x: x[0], reverse=True)
        kept: list[PlateResult] = []
        for _, res in candidates:
            if any(_iou(res.box, k.box) > 0.5 for k in kept):
                continue
            kept.append(res)
            if len(kept) >= 3:
                break
        if kept:
            max_conf = max(r.rec_conf for r in kept)
            kept = [r for r in kept if r.rec_conf >= max_conf - 0.12]
        kept.sort(key=lambda r: (r.box[1], r.box[0]))
        return kept

    def _edge_windows(self, image_bgr: np.ndarray, max_windows: int = 16) -> list[tuple[int, int, int, int]]:
        """基于边缘密度的粗候选窗口，供极端难例的 OCR 搜索使用。"""
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        edges = (cv2.Canny(gray, 50, 150) > 0).astype(np.uint8)
        integ = cv2.integral(edges)
        h, w = gray.shape[:2]
        raw = []
        for ww in (110, 130, 150, 170, 190, 210):
            for ar in (2.8, 3.2, 3.6, 4.0):
                hh = max(24, int(ww / ar))
                if hh >= h or ww >= w:
                    continue
                for y in range(0, h - hh, 12):
                    for x in range(0, w - ww, 12):
                        s = (integ[y + hh, x + ww] - integ[y, x + ww] - integ[y + hh, x] + integ[y, x]) / (ww * hh)
                        if s > 0.14:
                            raw.append((float(s), x, y, ww, hh))
        raw.sort(reverse=True)
        # 按 IoU 去重
        kept = []
        for s, x, y, ww, hh in raw:
            box = (x, y, x + ww, y + hh)
            if any(_iou(box, (k[1], k[2], k[1] + k[3], k[2] + k[4])) > 0.35 for k in kept):
                continue
            kept.append((s, x, y, ww, hh))
            if len(kept) >= max_windows:
                break
        return [(x, y, ww, hh) for _, x, y, ww, hh in kept]

    def _ocr_search(self, image_bgr: np.ndarray) -> list[PlateResult]:
        """极端难例：边缘窗口 + 多尺度扩展 + 识别验证。"""
        h_img, w_img = image_bgr.shape[:2]
        windows = self._edge_windows(image_bgr)
        if not windows:
            return []
        crops = []
        infos = []
        for x, y, w, h in windows:
            cx, cy = x + w / 2.0, y + h / 2.0
            for fw in (1.0, 1.15, 1.3):
                for fh in (1.8, 2.2, 2.6):
                    for dx in (-8, 0, 8):
                        for dy in (-8, 0, 8):
                            nw, nh = int(w * fw), int(h * fh)
                            nx = int(cx + dx - nw / 2)
                            ny = int(cy + dy - nh / 2)
                            nx = max(0, min(w_img - nw, nx))
                            ny = max(0, min(h_img - nh, ny))
                            if nw < 40 or nh < 20 or nx + nw > w_img or ny + nh > h_img:
                                continue
                            crop = image_bgr[ny:ny + nh, nx:nx + nw]
                            if crop.size == 0:
                                continue
                            crops.append(cv2.resize(crop, (192, 48), interpolation=cv2.INTER_CUBIC))
                            infos.append((nx, ny, nw, nh))
        if not crops:
            return []
        recs = self.recognizer.recognize_batch(crops, tta=True)
        best = None
        best_score = -1e9
        for (x, y, w, h), (text, conf) in zip(infos, recs):
            if not is_valid_plate(text):
                continue
            score = text_score(text, conf)
            if score > best_score:
                best_score = score
                best = (x, y, w, h, text, conf)
        if best is None or best[5] < 0.75:
            return []
        x, y, w, h, text, conf = best
        crop = image_bgr[y:y + h, x:x + w]
        rect_img = cv2.resize(crop, (192, 48), interpolation=cv2.INTER_CUBIC)
        text = self._fix_province(text, rect_img)
        color, cconf = classify_color(rect_img)
        quad = np.asarray([[x, y], [x + w - 1, y], [x + w - 1, y + h - 1], [x, y + h - 1]], dtype=np.float32)
        rect = RectifiedPlate(rect_img, quad, color, cconf, "ocr_search")
        return [PlateResult(
            box=(float(x), float(y), float(x + w), float(y + h)),
            det_score=0.0,
            rectified=rect,
            text=text,
            rec_conf=conf,
            color=color,
            color_conf=cconf,
            char_count=len(text),
            char_boxes=segment_characters(rect_img, color, expected=len(text)),
            valid=True,
        )]

    def _green_suffix_vote(self, r: PlateResult) -> None:
        """绿牌后缀多候选投票，修正 9/0、4/缺失 等单模型抖动。"""
        if not r.candidates or len(r.text) != 8:
            return
        texts: list[tuple[str, float]] = [(r.text, r.rec_conf)]
        for cand in r.candidates:
            for width in (192, 288, 320):
                t, cf = self.recognizer.recognize_batch(
                    [cand.image], tta=self.tta, prefer_lens=[8], widths=(width,)
                )[0]
                if len(t) == 8 and is_valid_plate(t):
                    texts.append((t, cf))
        if len(texts) < 3:
            return
        chars = [r.text[0]]
        for pos in range(1, 8):
            counts: dict[str, list[float]] = {}
            for t, cf in texts:
                counts.setdefault(t[pos], []).append(cf)
            ch = max(counts, key=lambda c: (len(counts[c]), max(counts[c])))
            chars.append(ch)
        new_text = "".join(chars)
        if is_valid_plate(new_text):
            r.text = new_text
            r.rec_conf = max(cf for t, cf in texts if t == new_text) if any(t == new_text for t, _ in texts) else r.rec_conf
            r.char_count = 8
            r.char_boxes = segment_characters(r.rectified.image, r.color, expected=len(r.text))

    def draw(self, image_bgr: np.ndarray, results: list[PlateResult], show_crop: bool = True) -> np.ndarray:
        from PIL import Image, ImageDraw, ImageFont

        img = Image.fromarray(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)).convert("RGB")
        draw = ImageDraw.Draw(img)
        font_path = find_font()
        try:
            font = ImageFont.truetype(font_path, max(16, img.width // 55)) if font_path else ImageFont.load_default()
        except Exception:
            font = ImageFont.load_default()
        for idx, res in enumerate(results, 1):
            quad = res.rectified.quad.astype(int)
            draw.line([tuple(p) for p in quad] + [tuple(quad[0])], fill=(0, 255, 80), width=4)
            label = f"{idx}. {res.formatted}  {res.color}  {res.rec_conf * 100:.0f}%"
            x = int(max(0, min(quad[:, 0]) - 2))
            y = int(max(0, min(quad[:, 1]) - 28))
            _put_chinese_text(draw, (x, y), label, font, fill=(0, 255, 120), bg=(0, 30, 0))
        # 左上角汇总
        summary = f"检测到 {len(results)} 个车牌" if results else "未检测到车牌"
        _put_chinese_text(draw, (12, 10), summary, font, fill=(255, 255, 0), bg=(0, 0, 0))
        out = cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR)
        if show_crop and results:
            thumb_h = 64
            thumbs = []
            for res in results:
                ratio = thumb_h / res.rectified.image.shape[0]
                thumb = cv2.resize(res.rectified.image, (int(res.rectified.image.shape[1] * ratio), thumb_h))
                thumbs.append(thumb)
            if thumbs:
                strip = np.hstack(thumbs)
                if strip.shape[1] > out.shape[1]:
                    strip = cv2.resize(strip, (out.shape[1], thumb_h))
                canvas = np.zeros((out.shape[0] + thumb_h + 8, out.shape[1], 3), dtype=np.uint8)
                canvas[:out.shape[0]] = out
                canvas[out.shape[0] + 8:, :strip.shape[1]] = strip
                out = canvas
        return out


def _iou(a, b) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    ua = max(1e-6, (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter)
    return inter / ua


def _uniform_boxes(width: int, n: int) -> list[tuple[int, int]]:
    return [(int(round(i * width / n)), int(round((i + 1) * width / n))) for i in range(n)]


def segment_characters(
    plate_bgr: np.ndarray,
    color: str = "蓝牌",
    expected: int | None = None,
) -> list[tuple[int, int]]:
    """基于垂直投影/连通域的字符分割，返回每个字符的 (x1, x2)。

    仅用于可视化/字符数校验；识别主路径是 CTC，不依赖分割结果。
    当分割数量与识别字符数不一致时，退化为等分框，保证 GUI 可视化稳定。
    """
    if plate_bgr is None or plate_bgr.size == 0:
        return []
    base_w = plate_bgr.shape[1]
    gray = cv2.cvtColor(plate_bgr, cv2.COLOR_BGR2GRAY) if plate_bgr.ndim == 3 else plate_bgr
    gray = cv2.resize(gray, (256, 64), interpolation=cv2.INTER_CUBIC)
    # 蓝牌/黑牌：亮字符；绿/黄/白牌：暗字符
    if color in ("蓝牌", "黑牌"):
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    else:
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    binary[:, :3] = 0
    binary[:, -3:] = 0
    proj = (binary > 0).sum(axis=0).astype(np.float32)
    proj = np.convolve(proj, np.ones(3) / 3, mode="same")
    thresh = max(1.5, 0.10 * binary.shape[0])
    runs = []
    in_run = False
    start = 0
    for i, v in enumerate(proj):
        if v > thresh and not in_run:
            in_run = True
            start = i
        elif v <= thresh and in_run:
            in_run = False
            if i - start >= 3:
                runs.append((start, i))
    if in_run and len(proj) - start >= 3:
        runs.append((start, len(proj)))
    # 合并过窄的间隙，并过滤明显噪声
    merged: list[list[int]] = []
    for s, e in runs:
        if merged and s - merged[-1][1] <= 2:
            merged[-1][1] = e
        else:
            merged.append([s, e])
    min_w = 0.025 * binary.shape[1]
    merged = [r for r in merged if (r[1] - r[0]) >= min_w]
    # 若碎块过多，保留宽度最大的 10 个再按 x 排序
    if len(merged) > 10:
        merged = sorted(merged, key=lambda r: r[1] - r[0], reverse=True)[:10]
        merged.sort(key=lambda r: r[0])
    boxes = [(int(s), int(e)) for s, e in merged]

    # 分割数量与识别字符数不匹配时，用连通域再试；仍不匹配则等分可视化
    if expected:
        if len(boxes) != expected:
            n, _labels, stats, _ = cv2.connectedComponentsWithStats(binary, 8)
            comps = []
            for i in range(1, n):
                x, y, ww, hh, area = stats[i]
                if hh >= 0.30 * binary.shape[0] and 0.02 * binary.shape[1] <= ww <= 0.25 * binary.shape[1] and area >= 20:
                    comps.append((int(x), int(x + ww)))
            comps.sort()
            boxes = comps if len(comps) == expected else _uniform_boxes(256, expected)

    scale = base_w / 256.0
    return [(max(0, int(round(s * scale))), min(base_w, int(round(e * scale)))) for s, e in boxes]


def save_results(
    out_dir: str | Path,
    image_path: str | Path,
    image_bgr: np.ndarray,
    annotated: np.ndarray,
    results: list[PlateResult],
) -> dict:
    """保存标注图、车牌裁剪图与 JSON。"""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = Path(image_path).stem
    annotated_path = out_dir / f"{stem}_result.jpg"
    cv2.imencode(".jpg", annotated)[1].tofile(str(annotated_path))
    plates_json = []
    for i, res in enumerate(results, 1):
        crop_path = out_dir / f"{stem}_plate_{i}.jpg"
        cv2.imencode(".jpg", res.rectified.image)[1].tofile(str(crop_path))
        char_dir = out_dir / f"{stem}_plate_{i}_chars"
        char_dir.mkdir(exist_ok=True)
        for j, (x1, x2) in enumerate(res.char_boxes, 1):
            char = res.rectified.image[:, x1:x2]
            if char.size:
                cv2.imencode(".jpg", char)[1].tofile(str(char_dir / f"char_{j:02d}.jpg"))
        plates_json.append({
            "index": i,
            "text": res.text,
            "formatted": res.formatted,
            "color": res.color,
            "color_confidence": round(res.color_conf, 4),
            "char_count": res.char_count,
            "recognition_confidence": round(res.rec_conf, 4),
            "detection_confidence": round(res.det_score, 4),
            "box_xyxy": [round(float(v), 2) for v in res.box],
            "quad": [[round(float(x), 2), round(float(y), 2)] for x, y in res.rectified.quad],
            "rectify_method": res.rectified.method,
            "char_boxes_x": res.char_boxes,
            "valid_format": res.valid,
            "crop_file": crop_path.name,
        })
    payload = {
        "image": str(image_path),
        "image_width": int(image_bgr.shape[1]),
        "image_height": int(image_bgr.shape[0]),
        "plate_count": len(results),
        "plates": plates_json,
    }
    with open(out_dir / f"{stem}_result.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    return payload

