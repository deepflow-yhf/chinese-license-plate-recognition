"""生成合成车牌样本，补充稀有省份/高分辨率字体/8 位绿牌。

生成图直接写入指定图片目录，并可把标签追加到已有 CSV。
"""
from __future__ import annotations

import argparse
import csv
import os
import random
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from plate_rec.charset import LETTERS, PROVINCES  # noqa: E402

FONT_PATHS = [
    r"C:\Windows\Fonts\simhei.ttf",
    r"C:\Windows\Fonts\msyh.ttc",
    r"C:\Windows\Fonts\simsun.ttc",
]
FONTS_7: list[ImageFont.FreeTypeFont] = []
FONTS_8: list[ImageFont.FreeTypeFont] = []


def init_fonts() -> None:
    global FONTS_7, FONTS_8
    FONTS_7, FONTS_8 = [], []
    for p in FONT_PATHS:
        if not os.path.exists(p):
            continue
        for size, bucket in ((48, FONTS_7), (40, FONTS_8)):
            try:
                bucket.append(ImageFont.truetype(p, size))
            except Exception:
                pass
    if not FONTS_7:
        FONTS_7 = [ImageFont.load_default()]
    if not FONTS_8:
        FONTS_8 = FONTS_7


def random_plate(rng: random.Random, length: int) -> str:
    prov = rng.choice(PROVINCES)
    second = rng.choice(LETTERS)
    rest = "".join(rng.choice(LETTERS + "0123456789") for _ in range(length - 2))
    return prov + second + rest


def render_plate(rng: random.Random) -> tuple[np.ndarray, str]:
    length = 8 if rng.random() < 0.32 else 7
    plate = random_plate(rng, length)
    # 绿牌固定 8 位；黄/白/蓝大多 7 位
    kind = rng.choices(["blue", "green", "yellow", "white"], weights=[0.50, 0.28, 0.14, 0.08])[0]
    if kind == "green":
        length = 8
        plate = random_plate(rng, 8)
    if kind == "blue":
        bg, fg = (24, 65, 155), (245, 245, 245)
    elif kind == "green":
        bg, fg = (0, 160, 80), (10, 10, 10)
    elif kind == "yellow":
        bg, fg = (250, 200, 20), (10, 10, 10)
    else:
        bg, fg = (238, 238, 238), (10, 10, 10)

    W, H = 384, 96
    img = Image.new("RGB", (W, H), bg)
    draw = ImageDraw.Draw(img)
    # 轻微渐变
    for y in range(H):
        k = 1.0 + (rng.random() - 0.5) * 0.02
        color = tuple(max(0, min(255, int(c * (0.92 + 0.08 * y / H) * k))) for c in bg)
        draw.line([(0, y), (W, y)], fill=color)
    border = (245, 245, 245) if kind in ("blue", "green") else (20, 20, 20)
    draw.rectangle([1, 1, W - 2, H - 2], outline=border, width=3)

    font = rng.choice(FONTS_8 if length == 8 else FONTS_7)
    # 字符宽度自适应
    text_w = 0
    char_ws = []
    for ch in plate:
        bbox = draw.textbbox((0, 0), ch, font=font)
        w = max(2, bbox[2] - bbox[0])
        char_ws.append(w)
        text_w += w
    gap = max(1, (W - 26 - text_w) // max(1, len(plate)))
    x = 13
    asc, desc = font.getmetrics()
    base_y = (H - (asc + desc)) // 2
    for i, (ch, cw) in enumerate(zip(plate, char_ws)):
        draw.text((x, base_y), ch, font=font, fill=fg)
        x += cw + gap
        if i == 1:
            # 省份与字母后的圆点（不参与标签）
            r = 4
            draw.ellipse([x - gap // 2 - r, H // 2 - r, x - gap // 2 + r, H // 2 + r], fill=fg)
    arr = cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR)
    # 透视 + 旋转 + 模糊 + 噪声
    h, w = arr.shape[:2]
    d = 0.02
    src = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
    dst = src + np.float32([
        [rng.uniform(-d, d) * w, rng.uniform(-d, d) * h],
        [rng.uniform(-d, d) * w, rng.uniform(-d, d) * h],
        [rng.uniform(-d, d) * w, rng.uniform(-d, d) * h],
        [rng.uniform(-d, d) * w, rng.uniform(-d, d) * h],
    ])
    arr = cv2.warpPerspective(arr, cv2.getPerspectiveTransform(src, dst), (w, h), borderMode=cv2.BORDER_REPLICATE)
    angle = rng.uniform(-3, 3)
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, rng.uniform(0.96, 1.04))
    arr = cv2.warpAffine(arr, m, (w, h), borderMode=cv2.BORDER_REPLICATE)
    arr = cv2.convertScaleAbs(arr, alpha=rng.uniform(0.78, 1.22), beta=rng.uniform(-22, 22))
    if rng.random() < 0.55:
        k = rng.choice([3, 3, 5])
        arr = cv2.GaussianBlur(arr, (k, k), 0)
    if rng.random() < 0.5:
        noise = np.random.normal(0, rng.uniform(2, 8), arr.shape).astype(np.float32)
        arr = np.clip(arr.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    arr = cv2.resize(arr, (192, 48), interpolation=cv2.INTER_AREA)
    return arr, plate


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "datasets" / "rec_synth" / "images" / "train"))
    ap.add_argument("--csv", default="", help="追加标签的 CSV（默认 out/labels_synth.csv）")
    ap.add_argument("--num", type=int, default=15000)
    ap.add_argument("--seed", type=int, default=2024)
    ap.add_argument("--weights", default="", help="可选：省份权重文件，每行 省 权重")
    args = ap.parse_args()
    init_fonts()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)
    rows = []
    for i in range(args.num):
        arr, plate = render_plate(rng)
        name = f"synth_{i:06d}.jpg"
        cv2.imencode(".jpg", arr, [int(cv2.IMWRITE_JPEG_QUALITY), 92])[1].tofile(str(out / name))
        rows.append((name, plate))
    csv_path = Path(args.csv) if args.csv else out.parent.parent / "labels_synth.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["filename", "plate"])
        writer.writerows(rows)
    print(f"生成 {len(rows)} 张 -> {out}\n标签 -> {csv_path}")


if __name__ == "__main__":
    main()
