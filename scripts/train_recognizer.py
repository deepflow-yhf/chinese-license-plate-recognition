"""训练 CRNN 车牌字符识别模型。

示例：
    python scripts/train_recognizer.py --epochs 25 --batch 256
    python scripts/train_recognizer.py --init models/rec_best.pt --epochs 6 \
        --green-root datasets/rec_green/images/train --green-csv datasets/rec_green/labels_train.csv
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import ConcatDataset, DataLoader, WeightedRandomSampler
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from plate_rec.charset import ctc_greedy_decode  # noqa: E402
from plate_rec.dataset import PlateRecDataset, collate_fn  # noqa: E402
from plate_rec.model import build_model  # noqa: E402


def evaluate(model, loader, criterion, device) -> dict:
    model.eval()
    total_loss = 0.0
    n_batches = 0
    exact = 0
    total = 0
    char_ok = 0
    char_total = 0
    errors = []
    with torch.no_grad():
        for images, targets, target_lengths, plates in tqdm(loader, desc="val", leave=False):
            images = images.to(device, non_blocking=True)
            logits = model(images)
            input_lengths = torch.full((images.size(0),), logits.size(0), dtype=torch.long)
            loss = criterion(logits, targets, input_lengths, target_lengths)
            total_loss += float(loss.item())
            n_batches += 1
            preds = logits.argmax(2).permute(1, 0).cpu().numpy()
            for i, gt in enumerate(plates):
                pred, _ = ctc_greedy_decode(logits[:, i, :].detach(), blank=0)
                total += 1
                if pred == gt:
                    exact += 1
                # 字符级：按编辑距离计算正确字符数
                m, n = len(pred), len(gt)
                dp = list(range(n + 1))
                for a in range(1, m + 1):
                    prev = dp[0]
                    dp[0] = a
                    for b in range(1, n + 1):
                        cur = dp[b]
                        cost = 0 if pred[a - 1] == gt[b - 1] else 1
                        dp[b] = min(dp[b] + 1, dp[b - 1] + 1, prev + cost)
                        prev = cur
                dist = dp[n]
                char_ok += max(0, max(m, n) - dist)
                char_total += max(m, n)
                if pred != gt and len(errors) < 50:
                    errors.append({"gt": gt, "pred": pred})
    return {
        "loss": total_loss / max(1, n_batches),
        "exact": exact,
        "total": total,
        "exact_acc": exact / max(1, total),
        "char_acc": char_ok / max(1, char_total),
        "errors": errors,
    }


def make_loader(dataset, batch_size, shuffle, workers, sampler=None):
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle if sampler is None else False,
        sampler=sampler,
        num_workers=workers,
        pin_memory=True,
        drop_last=False,
        collate_fn=collate_fn,
        persistent_workers=workers > 0,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default=str(ROOT / "datasets" / "rec" / "images" / "train"))
    ap.add_argument("--train-csv", default=str(ROOT / "datasets" / "rec" / "labels_train.csv"))
    ap.add_argument("--val-root", default=str(ROOT / "datasets" / "rec" / "images" / "val"))
    ap.add_argument("--val-csv", default=str(ROOT / "datasets" / "rec" / "labels_val.csv"))
    ap.add_argument("--green-root", default="")
    ap.add_argument("--green-csv", default="")
    ap.add_argument("--green-val-root", default="")
    ap.add_argument("--green-val-csv", default="")
    ap.add_argument("--green-repeat", type=int, default=12)
    ap.add_argument("--out", default=str(ROOT / "models"))
    ap.add_argument("--init", default="")
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=2024)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    train_ds = PlateRecDataset(args.data_root, args.train_csv, augment=True)
    datasets = [train_ds]
    weights = [1.0] * len(train_ds)
    if args.green_root and args.green_csv:
        green_ds = PlateRecDataset(args.green_root, args.green_csv, augment=True)
        datasets.append(green_ds)
        weights.extend([float(args.green_repeat)] * len(green_ds))
        print(f"绿牌训练集：{len(green_ds)} 张，重复权重 {args.green_repeat}")
    train_dataset = ConcatDataset(datasets) if len(datasets) > 1 else train_ds
    if args.limit:
        train_dataset = torch.utils.data.Subset(train_dataset, list(range(min(args.limit, len(train_dataset)))))

    if len(datasets) > 1:
        sampler = WeightedRandomSampler(weights, num_samples=len(train_dataset), replacement=True)
        train_loader = make_loader(train_dataset, args.batch, False, args.workers, sampler=sampler)
    else:
        train_loader = make_loader(train_dataset, args.batch, True, args.workers)

    val_ds = PlateRecDataset(args.val_root, args.val_csv, augment=False)
    val_loader = make_loader(val_ds, args.batch, False, args.workers)

    model = build_model(args.init if args.init else None, device=args.device)
    criterion = nn.CTCLoss(blank=0, reduction="mean", zero_infinity=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    total_steps = max(1, args.epochs * len(train_loader))
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=args.lr, total_steps=total_steps, pct_start=0.05, anneal_strategy="cos"
    )
    scaler = torch.amp.GradScaler("cuda", enabled=args.device.startswith("cuda"))

    print(f"训练集 {len(train_dataset)} 张，验证集 {len(val_ds)} 张，设备 {args.device}")
    best_acc = 0.0
    log_path = out / "rec_train_log.csv"
    with open(log_path, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow(["epoch", "lr", "train_loss", "val_loss", "val_exact_acc", "val_char_acc", "minutes"])

    for epoch in range(1, args.epochs + 1):
        model.train()
        t0 = time.time()
        running = 0.0
        n = 0
        for images, targets, target_lengths, _ in tqdm(train_loader, desc=f"epoch {epoch}/{args.epochs}"):
            images = images.to(args.device, non_blocking=True)
            targets = targets.to(args.device, non_blocking=True)
            target_lengths = target_lengths.to(args.device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=args.device.startswith("cuda")):
                logits = model(images)
                input_lengths = torch.full((images.size(0),), logits.size(0), dtype=torch.long, device=args.device)
                loss = criterion(logits, targets, input_lengths, target_lengths)
            if not torch.isfinite(loss):
                print("[warn] loss 非有限值，跳过该 batch")
                continue
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            running += float(loss.item())
            n += 1

        metrics = evaluate(model, val_loader, criterion, args.device)
        elapsed = (time.time() - t0) / 60.0
        lr = optimizer.param_groups[0]["lr"]
        print(
            f"[epoch {epoch}] train_loss={running / max(1, n):.4f} "
            f"val_loss={metrics['loss']:.4f} exact={metrics['exact_acc']:.4f} "
            f"char={metrics['char_acc']:.4f} ({elapsed:.1f} min)"
        )
        with open(log_path, "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow([
                epoch, f"{lr:.6g}", f"{running / max(1, n):.6f}", f"{metrics['loss']:.6f}",
                f"{metrics['exact_acc']:.6f}", f"{metrics['char_acc']:.6f}", f"{elapsed:.2f}",
            ])
        if metrics["exact_acc"] >= best_acc:
            best_acc = metrics["exact_acc"]
            torch.save(model.state_dict(), out / "rec_best.pt")
            with open(out / "rec_best_metrics.json", "w", encoding="utf-8") as f:
                json.dump(metrics, f, ensure_ascii=False, indent=2)
        if epoch % 5 == 0 or epoch == args.epochs:
            torch.save(model.state_dict(), out / f"rec_epoch{epoch}.pt")

    print(f"最佳验证整牌准确率：{best_acc:.4f}")


if __name__ == "__main__":
    main()
