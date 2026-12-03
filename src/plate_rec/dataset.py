"""车牌识别数据集与增强。"""
from __future__ import annotations

import csv
import random
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from .charset import text_to_indices
from .ccpd import imread_unicode

IMG_W, IMG_H = 192, 48


class PlateRecDataset(Dataset):
    def __init__(self, root: str | Path, csv_path: str | Path, augment: bool = False,
                 img_size: tuple[int, int] = (IMG_W, IMG_H)):
        self.root = Path(root)
        self.img_size = img_size
        self.augment = augment
        self.items: list[tuple[Path, str, list[int]]] = []
        with open(csv_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                p = self.root / row["filename"]
                plate = row["plate"].strip()
                if not p.exists() or not plate:
                    continue
                try:
                    target = text_to_indices(plate)
                except ValueError:
                    continue
                self.items.append((p, plate, target))
        if not self.items:
            raise RuntimeError(f"数据集为空：{csv_path}")

    def __len__(self) -> int:
        return len(self.items)

    def _augment(self, img: np.ndarray) -> np.ndarray:
        h, w = img.shape[:2]
        # 几何：旋转 + 缩放 + 平移 + 轻微错切
        angle = random.uniform(-4.0, 4.0)
        scale = random.uniform(0.94, 1.06)
        tx = random.uniform(-0.02, 0.02) * w
        ty = random.uniform(-0.03, 0.03) * h
        m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, scale)
        m[0, 2] += tx
        m[1, 2] += ty
        if random.random() < 0.25:
            shear = random.uniform(-0.04, 0.04)
            m[0, 1] += shear
        img = cv2.warpAffine(img, m, (w, h), flags=cv2.INTER_LINEAR,
                             borderMode=cv2.BORDER_REPLICATE)
        # 透视
        if random.random() < 0.30:
            d = 0.015
            src = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
            dst = src + np.float32([
                [random.uniform(-d, d) * w, random.uniform(-d, d) * h],
                [random.uniform(-d, d) * w, random.uniform(-d, d) * h],
                [random.uniform(-d, d) * w, random.uniform(-d, d) * h],
                [random.uniform(-d, d) * w, random.uniform(-d, d) * h],
            ])
            pm = cv2.getPerspectiveTransform(src, dst)
            img = cv2.warpPerspective(img, pm, (w, h), flags=cv2.INTER_LINEAR,
                                      borderMode=cv2.BORDER_REPLICATE)
        # 亮度/对比度/gamma
        if random.random() < 0.85:
            alpha = random.uniform(0.75, 1.25)
            beta = random.uniform(-25, 25)
            img = cv2.convertScaleAbs(img, alpha=alpha, beta=beta)
        if random.random() < 0.30:
            gamma = random.uniform(0.75, 1.25)
            table = np.array([((i / 255.0) ** gamma) * 255 for i in range(256)]).astype("uint8")
            img = cv2.LUT(img, table)
        # 模糊
        if random.random() < 0.25:
            k = random.choice([3, 3, 5])
            img = cv2.GaussianBlur(img, (k, k), 0)
        # 噪声
        if random.random() < 0.20:
            noise = np.random.normal(0, random.uniform(3, 9), img.shape).astype(np.float32)
            img = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
        # 小面积遮挡
        if random.random() < 0.12:
            rw = random.randint(3, max(4, w // 12))
            rh = random.randint(3, max(4, h // 6))
            x = random.randint(0, w - rw)
            y = random.randint(0, h - rh)
            img[y:y + rh, x:x + rw] = int(np.mean(img))
        return img

    def __getitem__(self, index: int):
        path, plate, target = self.items[index]
        img = imread_unicode(path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            img = np.full((self.img_size[1], self.img_size[0]), 127, dtype=np.uint8)
        if img.shape[1] != self.img_size[0] or img.shape[0] != self.img_size[1]:
            img = cv2.resize(img, self.img_size, interpolation=cv2.INTER_CUBIC)
        if self.augment:
            img = self._augment(img)
        img = img.astype(np.float32) / 255.0
        img = (img - 0.5) / 0.5
        tensor = torch.from_numpy(img).unsqueeze(0)  # 1, H, W
        return tensor, torch.tensor(target, dtype=torch.long), plate


def collate_fn(batch):
    images, targets, plates = zip(*batch)
    images = torch.stack(images, 0)
    target_lengths = torch.tensor([len(t) for t in targets], dtype=torch.long)
    targets = torch.cat(targets, 0)
    return images, targets, target_lengths, list(plates)
