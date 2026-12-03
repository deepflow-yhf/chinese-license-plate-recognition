"""准备训练数据。

1) 检测数据：从 CCPD2019 抽样整图，生成 YOLO 格式 labels。
2) 识别数据：按 CCPD 四边形/矩形裁剪车牌，缩放为 160x48，并保存标签 CSV。
3) 绿牌数据：把自带绿牌图片统一尺寸，按文件名生成标签。

用法（在 plate_system 目录下）：
    python scripts/prepare_data.py --ccpd-root D:/.../CCPD2019/CCPD2019
"""
from __future__ import annotations

import argparse
import csv
import os
import random
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import cv2
import numpy as np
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

CATEGORY_MIX = {
    "ccpd_base": 0.55,
    "ccpd_tilt": 0.20,
    "ccpd_challenge": 0.12,
    "ccpd_blur": 0.04,
    "ccpd_db": 0.03,
    "ccpd_fn": 0.03,
    "ccpd_rotate": 0.02,
    "ccpd_weather": 0.01,
}


def list_images(folder: Path, limit: int | None = None) -> list[Path]:
    files = sorted(
        p for p in folder.iterdir()
        if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp")
    )
    if limit is not None:
        files = files[:limit]
    return files


def sample_ccpd(root: Path, total: int, seed: int, include_np: int = 0) -> list[tuple[Path, str]]:
    """按类别比例抽样，返回 (路径, 类别名)。"""
    rng = random.Random(seed)
    picked: list[tuple[Path, str]] = []
    for category, ratio in CATEGORY_MIX.items():
        folder = root / category
        if not folder.exists():
            print(f"[warn] 缺少目录 {folder}，跳过")
            continue
        n = max(1, int(total * ratio))
        files = list_images(folder)
        rng.shuffle(files)
        picked.extend((p, category) for p in files[:n])
    if include_np:
        folder = root / "ccpd_np"
        if folder.exists():
            files = list_images(folder)
            rng.shuffle(files)
            picked.extend((p, "ccpd_np") for p in files[:include_np])
    rng.shuffle(picked)
    # 按路径去重
    seen = set()
    unique = []
    for p, c in picked:
        key = str(p).lower()
        if key not in seen:
            seen.add(key)
            unique.append((p, c))
    return unique


def yolo_label_line(box: tuple[int, int, int, int], w: int, h: int) -> str:
    x1, y1, x2, y2 = box
    x1 = max(0, min(w - 1, x1))
    x2 = max(0, min(w, x2))
    y1 = max(0, min(h - 1, y1))
    y2 = max(0, min(h, y2))
    cx = (x1 + x2) / 2.0 / w
    cy = (y1 + y2) / 2.0 / h
    bw = (x2 - x1) / w
    bh = (y2 - y1) / h
    return f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}\n"


def _copy_det_item(item: tuple[Path, str], src_root: Path, img_dir: Path, lbl_dir: Path) -> tuple[bool, bool]:
    """返回 (是否有车牌, 是否成功)。"""
    path, category = item
    dst_img = img_dir / f"{category}__{path.name}"
    dst_lbl = lbl_dir / f"{category}__{path.stem}.txt"
    if dst_img.exists() and dst_lbl.exists():
        return category != "ccpd_np", True
    try:
        image = imread_unicode(path)
        if image is None:
            return False, False
        h, w = image.shape[:2]
        if category == "ccpd_np":
            label = ""
            has_plate = False
        else:
            ann = parse_ccpd_name(path)
            if ann is None:
                return False, False
            label = yolo_label_line(ann.bbox, w, h)
            has_plate = True
        shutil.copy2(path, dst_img)
        dst_lbl.write_text(label, encoding="utf-8")
        return has_plate, True
    except Exception:
        return False, False


def prepare_detection(root: Path, out: Path, n_train: int, n_val: int, seed: int = 2024) -> None:
    print(f"\n=== 检测数据：train={n_train}, val={n_val} ===")
    items = sample_ccpd(root, n_train + n_val, seed, include_np=max(50, (n_train + n_val) // 100))
    random.Random(seed).shuffle(items)
    # 负样本按比例分到 train/val
    positives = [it for it in items if it[1] != "ccpd_np"]
    negatives = [it for it in items if it[1] == "ccpd_np"]
    train_items = positives[:n_train] + negatives[: max(1, len(negatives) * 2 // 3)]
    val_items = positives[n_train:n_train + n_val] + negatives[max(1, len(negatives) * 2 // 3):]

    for split, split_items in (("train", train_items), ("val", val_items)):
        img_dir = out / "det" / "images" / split
        lbl_dir = out / "det" / "labels" / split
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)
        ok = pos = 0
        with ThreadPoolExecutor(max_workers=12) as pool:
            futures = [pool.submit(_copy_det_item, it, root, img_dir, lbl_dir) for it in split_items]
            for fut in tqdm(as_completed(futures), total=len(futures), desc=f"det/{split}"):
                has_plate, success = fut.result()
                if success:
                    ok += 1
                    pos += int(has_plate)
        print(f"  {split}: {ok}/{len(split_items)} 张（含车牌 {pos}，负样本 {ok - pos}）")

    yaml_text = (
        f"path: {out.as_posix()}/det\n"
        "train: images/train\n"
        "val: images/val\n"
        "names:\n"
        "  0: plate\n"
    )
    (out / "det" / "data.yaml").write_text(yaml_text, encoding="utf-8")
    print(f"  写入 {out / 'det' / 'data.yaml'}")


def _save_rec_item(item: tuple[Path, str], out_img: Path, use_vertices: bool) -> tuple[str, str, bool]:
    path, _ = item
    try:
        ann = parse_ccpd_name(path)
        if ann is None:
            return "", "", False
        image = imread_unicode(path)
        if image is None:
            return "", "", False
        crop = crop_plate_for_recognition(image, ann, out_size=(160, 48), use_vertices=use_vertices)
        if crop is None or crop.size == 0:
            return "", "", False
        name = f"{path.parent.name}__{path.stem}.jpg"
        if not imwrite_unicode(out_img / name, crop, quality=95):
            return "", "", False
        return name, ann.plate, True
    except Exception:
        return "", "", False


def prepare_recognition(root: Path, out: Path, n_train: int, n_val: int, seed: int = 2024) -> None:
    print(f"\n=== 识别数据：train={n_train}, val={n_val} ===")
    items = sample_ccpd(root, n_train + n_val, seed)
    rng = random.Random(seed)
    rng.shuffle(items)
    train_items = items[:n_train]
    val_items = items[n_train:n_train + n_val]
    for split, split_items in (("train", train_items), ("val", val_items)):
        img_dir = out / "rec" / "images" / split
        img_dir.mkdir(parents=True, exist_ok=True)
        rows: list[tuple[str, str]] = []
        with ThreadPoolExecutor(max_workers=12) as pool:
            futures = []
            for it in split_items:
                # 70% 用四点透视矫正，30% 用矩形裁剪，模拟定位误差
                use_vertices = rng.random() < 0.7
                futures.append(pool.submit(_save_rec_item, it, img_dir, use_vertices))
            for fut in tqdm(as_completed(futures), total=len(futures), desc=f"rec/{split}"):
                name, plate, ok = fut.result()
                if ok:
                    rows.append((name, plate))
        csv_path = out / "rec" / f"labels_{split}.csv"
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["filename", "plate"])
            writer.writerows(rows)
        print(f"  {split}: {len(rows)} 张 -> {csv_path}")


def prepare_green(green_dir: Path, out: Path, seed: int = 2024) -> None:
    print("\n=== 绿牌数据 ===")
    if not green_dir.exists():
        print(f"[warn] 绿牌目录不存在：{green_dir}")
        return
    files = sorted(
        p for p in green_dir.iterdir()
        if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp")
    )
    entries = []
    for p in files:
        plate = plate_from_filename(p)
        if plate is None:
            continue
        entries.append((p, plate))
    random.Random(seed).shuffle(entries)
    n_val = max(10, len(entries) // 5)
    splits = {"val": entries[:n_val], "train": entries[n_val:]}
    for split, split_items in splits.items():
        img_dir = out / "rec_green" / "images" / split
        img_dir.mkdir(parents=True, exist_ok=True)
        rows = []
        for p, plate in tqdm(split_items, desc=f"green/{split}"):
            image = imread_unicode(p)
            if image is None:
                continue
            crop = cv2.resize(image, (160, 48), interpolation=cv2.INTER_CUBIC)
            name = p.stem + ".jpg"
            if imwrite_unicode(img_dir / name, crop, quality=95):
                rows.append((name, plate))
        csv_path = out / "rec_green" / f"labels_{split}.csv"
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["filename", "plate"])
            writer.writerows(rows)
        print(f"  {split}: {len(rows)} 张 -> {csv_path}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ccpd-root", default=r"D:\My_Messy_Space\SJTU\schoolwork\2nd\视频多媒体探索实践\group_work\project_A\CCPD2019\CCPD2019")
    ap.add_argument("--green-dir", default=r"D:\My_Messy_Space\SJTU\schoolwork\2nd\视频多媒体探索实践\group_work\project_A\绿牌数据集\绿牌")
    ap.add_argument("--out", default=str(ROOT / "datasets"))
    ap.add_argument("--det-train", type=int, default=18000)
    ap.add_argument("--det-val", type=int, default=2000)
    ap.add_argument("--rec-train", type=int, default=40000)
    ap.add_argument("--rec-val", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=2024)
    ap.add_argument("--skip-det", action="store_true")
    ap.add_argument("--skip-rec", action="store_true")
    ap.add_argument("--skip-green", action="store_true")
    args = ap.parse_args()

    root = Path(args.ccpd_root)
    if not root.exists():
        raise SystemExit(f"CCPD 根目录不存在：{root}")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    if not args.skip_det:
        prepare_detection(root, out, args.det_train, args.det_val, args.seed)
    if not args.skip_rec:
        prepare_recognition(root, out, args.rec_train, args.rec_val, args.seed)
    if not args.skip_green:
        prepare_green(Path(args.green_dir), out, args.seed)
    print("\n数据准备完成。")


if __name__ == "__main__":
    main()
