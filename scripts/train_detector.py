"""训练 YOLO 车牌检测器。

首次运行会下载 yolo11n.pt 预训练权重（放在 D 盘项目目录）。
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "datasets" / "det" / "data.yaml"))
    ap.add_argument("--model", default="yolo11n.pt", help="预训练权重或 yaml；下载失败时用 yolo11n.yaml")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--device", default="0")
    ap.add_argument("--project", default=str(ROOT / "runs"))
    ap.add_argument("--name", default="det")
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    # 把 ultralytics 的配置/权重缓存也放到 D 盘项目内
    os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / ".ultralytics"))
    os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".matplotlib"))

    from ultralytics import YOLO

    data_path = Path(args.data)
    if not data_path.exists():
        raise SystemExit(f"找不到数据配置：{data_path}，请先运行 scripts/prepare_data.py")

    model_path = args.model
    if model_path == "yolo11n.pt" and not (ROOT / model_path).exists():
        # 优先从项目目录或当前目录找；否则让 ultralytics 下载到项目目录
        pass
    model = YOLO(model_path)
    model.train(
        data=str(data_path),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        workers=args.workers,
        device=args.device,
        project=args.project,
        name=args.name,
        exist_ok=True,
        pretrained=model_path.endswith(".pt"),
        optimizer="AdamW",
        lr0=0.001,
        lrf=0.01,
        cos_lr=True,
        patience=args.patience,
        save=True,
        plots=True,
        val=True,
        amp=True,
        cache=False,
        close_mosaic=5,
        degrees=6.0,
        translate=0.10,
        scale=0.45,
        shear=2.0,
        perspective=0.0005,
        fliplr=0.0,
        flipud=0.0,
        hsv_h=0.015,
        hsv_s=0.6,
        hsv_v=0.4,
        mosaic=1.0,
        mixup=0.0,
        copy_paste=0.0,
    )

    best = Path(args.project) / args.name / "weights" / "best.pt"
    if best.exists():
        target = ROOT / "models" / "det_best.pt"
        target.parent.mkdir(parents=True, exist_ok=True)
        import shutil
        shutil.copy2(best, target)
        print(f"已复制最佳权重到 {target}")


if __name__ == "__main__":
    main()
