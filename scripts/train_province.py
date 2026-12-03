"""训练省份首字分类器，用于纠正 CTC 的省份混淆。"""
from __future__ import annotations

import argparse
import csv
import random
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import ConcatDataset, DataLoader, Dataset, WeightedRandomSampler
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from plate_rec.ccpd import imread_unicode  # noqa: E402
from plate_rec.charset import PROVINCES  # noqa: E402
from plate_rec.province import PROVINCE_TO_INDEX, ProvinceNet, crop_province  # noqa: E402


class ProvinceDataset(Dataset):
    def __init__(self, root: Path, csv_path: Path, augment: bool = False, limit: int = 0):
        self.root = root
        self.augment = augment
        self.items = []
        with open(csv_path, encoding="utf-8") as f:
            for row in csv.DictReader(f):
                p = root / row["filename"]
                plate = row["plate"]
                if p.exists() and plate and plate[0] in PROVINCE_TO_INDEX:
                    self.items.append((p, PROVINCE_TO_INDEX[plate[0]]))
        if limit:
            self.items = self.items[:limit]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        path, label = self.items[idx]
        img = imread_unicode(path)
        crop = crop_province(img) if img is not None else np.full((48, 48), 127, np.uint8)
        if self.augment:
            h, w = crop.shape
            # 轻微平移/缩放
            scale = random.uniform(0.92, 1.08)
            tx, ty = random.uniform(-0.06, 0.06) * w, random.uniform(-0.08, 0.08) * h
            m = cv2.getRotationMatrix2D((w / 2, h / 2), random.uniform(-3, 3), scale)
            m[0, 2] += tx
            m[1, 2] += ty
            crop = cv2.warpAffine(crop, m, (w, h), borderMode=cv2.BORDER_REPLICATE)
            crop = cv2.convertScaleAbs(crop, alpha=random.uniform(0.8, 1.2), beta=random.uniform(-20, 20))
            if random.random() < 0.25:
                crop = cv2.GaussianBlur(crop, (3, 3), 0)
        x = crop.astype(np.float32) / 255.0
        x = (x - 0.5) / 0.5
        return torch.from_numpy(x).unsqueeze(0), label


def evaluate(model, loader, device):
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            pred = model(x).argmax(1)
            correct += int((pred == y).sum())
            total += len(y)
    return correct / max(1, total)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bal-root", default=str(ROOT / "datasets" / "rec_balanced" / "images" / "train"))
    ap.add_argument("--bal-csv", default=str(ROOT / "datasets" / "rec_balanced" / "labels_train.csv"))
    ap.add_argument("--syn-root", default=str(ROOT / "datasets" / "rec_synth" / "images" / "train"))
    ap.add_argument("--syn-csv", default=str(ROOT / "datasets" / "rec_synth" / "labels_synth.csv"))
    ap.add_argument("--val-root", default=str(ROOT / "datasets" / "rec_balanced" / "images" / "val"))
    ap.add_argument("--val-csv", default=str(ROOT / "datasets" / "rec_balanced" / "labels_val.csv"))
    ap.add_argument("--out", default=str(ROOT / "models" / "province_best.pt"))
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=2024)
    args = ap.parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    real = ProvinceDataset(Path(args.bal_root), Path(args.bal_csv), augment=True)
    synth = ProvinceDataset(Path(args.syn_root), Path(args.syn_csv), augment=True)
    train_ds = ConcatDataset([real, synth])
    # 合成样本占约 1/3，避免压过真实字体
    weights = [1.0] * len(real) + [0.55] * len(synth)
    sampler = WeightedRandomSampler(weights, num_samples=len(real) + len(synth) // 2, replacement=True)
    train_loader = DataLoader(train_ds, batch_size=args.batch, sampler=sampler,
                              num_workers=4, pin_memory=True, drop_last=True)
    val_ds = ProvinceDataset(Path(args.val_root), Path(args.val_csv), augment=False)
    val_loader = DataLoader(val_ds, batch_size=args.batch, shuffle=False, num_workers=4, pin_memory=True)

    model = ProvinceNet().to(args.device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.03)
    scaler = torch.amp.GradScaler("cuda", enabled=args.device.startswith("cuda"))
    best = 0.0
    print(f"训练 {len(train_ds)}，验证 {len(val_ds)}")
    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        for x, y in tqdm(train_loader, desc=f"epoch {epoch}/{args.epochs}", leave=False):
            x, y = x.to(args.device), y.to(args.device)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=args.device.startswith("cuda")):
                loss = criterion(model(x), y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            total_loss += float(loss.item())
        scheduler.step()
        acc = evaluate(model, val_loader, args.device)
        print(f"[{epoch}] loss={total_loss / max(1, len(train_loader)):.4f} val_acc={acc:.4f}")
        if acc >= best:
            best = acc
            torch.save(model.state_dict(), args.out)
    print(f"最佳省份准确率 {best:.4f} -> {args.out}")


if __name__ == "__main__":
    main()
