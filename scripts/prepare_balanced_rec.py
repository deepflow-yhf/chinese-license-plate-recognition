"""构建“省份均衡”的字符识别训练集。

CCPD 中皖牌占 90% 以上，直接训练会让模型强烈偏向“皖”。
本脚本按省份分层抽样，并混入绿牌 8 位样本，用于第二阶段微调。

用法：
    python scripts/prepare_balanced_rec.py --out datasets/rec_balanced
"""
from __future__ import annotations

import argparse
import csv
import os
import random
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import cv2
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from plate_rec.ccpd import (  # noqa: E402
    crop_plate_for_recognition,
    imread_unicode,
    imwrite_unicode,
    parse_ccpd_name,
    plate_from_filename,
)

CATEGORIES = [
    "ccpd_base", "ccpd_tilt", "ccpd_challenge", "ccpd_blur",
    "ccpd_db", "ccpd_fn", "ccpd_rotate", "ccpd_weather",
]

# 每个省最多取多少张；皖牌适当多留一些，但远低于原始比例
CAPS = {"皖": 4000}
DEFAULT_CAP = 1200
VAL_PER_PROVINCE = 120


def collect(root: Path) -> dict[str, list[str]]:
    by_prov: dict[str, list[str]] = {}
    for sub in CATEGORIES:
        folder = root / sub
        if not folder.is_dir():
            continue
        for fn in os.listdir(folder):
            if not fn.lower().endswith(".jpg"):
                continue
            p = str(folder / fn)
            ann = parse_ccpd_name(p)
            if ann is None:
                continue
            by_prov.setdefault(ann.plate[0], []).append(p)
    return by_prov


def select(by_prov: dict[str, list[str]], seed: int) -> tuple[list[str], list[str]]:
    rng = random.Random(seed)
    train, val = [], []
    for prov, items in sorted(by_prov.items()):
        rng.shuffle(items)
        cap = CAPS.get(prov, DEFAULT_CAP)
        n_val = min(VAL_PER_PROVINCE, max(10, len(items) // 10))
        val.extend(items[:n_val])
        train.extend(items[n_val:n_val + cap])
    rng.shuffle(train)
    rng.shuffle(val)
    return train, val


def _save(item: tuple[str, str, bool], img_dir: Path) -> tuple[str, str, bool]:
    path, split, use_vertices = item
    try:
        ann = parse_ccpd_name(path)
        if ann is None:
            return "", "", False
        image = imread_unicode(path)
        if image is None:
            return "", "", False
        crop = crop_plate_for_recognition(image, ann, out_size=(192, 48), use_vertices=use_vertices)
        if crop is None or crop.size == 0:
            return "", "", False
        name = f"{split}__{Path(path).parent.name}__{Path(path).stem}.jpg"
        if not imwrite_unicode(img_dir / name, crop, quality=95):
            return "", "", False
        return name, ann.plate, True
    except Exception:
        return "", "", False


def build_split(items: list[str], img_dir: Path, split: str, seed: int) -> list[tuple[str, str]]:
    rng = random.Random(seed)
    img_dir.mkdir(parents=True, exist_ok=True)
    rows: list[tuple[str, str]] = []
    tasks = [(p, split, rng.random() < 0.7) for p in items]
    with ThreadPoolExecutor(max_workers=12) as pool:
        futures = [pool.submit(_save, t, img_dir) for t in tasks]
        for fut in tqdm(as_completed(futures), total=len(futures), desc=f"balanced/{split}"):
            name, plate, ok = fut.result()
            if ok:
                rows.append((name, plate))
    return rows


def add_green(rows: list[tuple[str, str]], green_dir: Path, img_dir: Path, repeat: int, seed: int) -> list[tuple[str, str]]:
    if not green_dir.exists():
        return rows
    rng = random.Random(seed)
    entries = []
    for p in sorted(green_dir.iterdir()):
        if not p.is_file() or p.suffix.lower() not in (".jpg", ".jpeg", ".png", ".bmp"):
            continue
        plate = plate_from_filename(p)
        if plate:
            entries.append((p, plate))
    rng.shuffle(entries)
    for p, plate in tqdm(entries, desc="green"):
        image = imread_unicode(p)
        if image is None:
            continue
        crop = cv2.resize(image, (192, 48), interpolation=cv2.INTER_CUBIC)
        name = f"green__{p.stem}.jpg"
        if imwrite_unicode(img_dir / name, crop, quality=95):
            for _ in range(max(1, repeat)):
                rows.append((name, plate))
            rows.append((name, plate))  # 至少保留一份验证/基础权重
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ccpd-root", default=r"D:\My_Messy_Space\SJTU\schoolwork\2nd\视频多媒体探索实践\group_work\project_A\CCPD2019\CCPD2019")
    ap.add_argument("--green-dir", default=r"D:\My_Messy_Space\SJTU\schoolwork\2nd\视频多媒体探索实践\group_work\project_A\绿牌数据集\绿牌")
    ap.add_argument("--out", default=str(ROOT / "datasets" / "rec_balanced"))
    ap.add_argument("--green-repeat", type=int, default=12)
    ap.add_argument("--seed", type=int, default=2024)
    args = ap.parse_args()

    out = Path(args.out)
    root = Path(args.ccpd_root)
    print("扫描 CCPD 文件名 ...")
    by_prov = collect(root)
    print("省份分布：", {k: len(v) for k, v in sorted(by_prov.items(), key=lambda kv: -len(kv[1]))})
    train_items, val_items = select(by_prov, args.seed)
    print(f"训练 {len(train_items)}，验证 {len(val_items)}")

    train_rows = build_split(train_items, out / "images" / "train", "train", args.seed)
    val_rows = build_split(val_items, out / "images" / "val", "val", args.seed + 1)
    train_rows = add_green(train_rows, Path(args.green_dir), out / "images" / "train", args.green_repeat, args.seed)
    val_rows = add_green(val_rows, Path(args.green_dir), out / "images" / "val", 1, args.seed + 1)

    for name, rows in (("train", train_rows), ("val", val_rows)):
        p = out / f"labels_{name}.csv"
        with open(p, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["filename", "plate"])
            w.writerows(rows)
        print(f"{name}: {len(rows)} -> {p}")


if __name__ == "__main__":
    main()
