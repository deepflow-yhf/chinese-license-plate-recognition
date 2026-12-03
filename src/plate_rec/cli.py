"""命令行入口。

示例：
    python -m plate_rec.cli 图片.jpg --out outputs
    python -m plate_rec.cli 某个文件夹 --out outputs --recursive
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import cv2

from .ccpd import imread_unicode
from .paths import app_dir, choose_model
from .pipeline import PlatePipeline, save_results

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def collect_images(target: Path, recursive: bool = False) -> list[Path]:
    if target.is_file():
        return [target] if target.suffix.lower() in IMAGE_EXTS else []
    pattern = "**/*" if recursive else "*"
    return sorted(p for p in target.glob(pattern) if p.is_file() and p.suffix.lower() in IMAGE_EXTS)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="中文车牌检测与识别")
    ap.add_argument("input", help="图片文件或图片文件夹")
    ap.add_argument("--out", default=str(app_dir() / "outputs"), help="输出目录")
    ap.add_argument("--det-model", default="", help="检测模型路径（默认 models/det_best.onnx|pt）")
    ap.add_argument("--rec-model", default="", help="识别模型路径（默认 models/rec_best.onnx|pt）")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--tiling", action="store_true", help="2x2 切片检测，提升小目标召回")
    ap.add_argument("--no-tta", action="store_true", help="关闭识别 TTA")
    ap.add_argument("--recursive", action="store_true")
    ap.add_argument("--json", action="store_true", help="只输出 JSON 摘要")
    args = ap.parse_args(argv)

    target = Path(args.input)
    if not target.exists():
        print(f"输入不存在：{target}", file=sys.stderr)
        return 2
    images = collect_images(target, args.recursive)
    if not images:
        print("没有找到支持的图片文件（jpg/png/bmp/webp/tif）", file=sys.stderr)
        return 2

    det_model = Path(args.det_model) if args.det_model else choose_model("det")
    rec_model = Path(args.rec_model) if args.rec_model else choose_model("rec")
    if not det_model.exists() or not rec_model.exists():
        print(f"模型不存在：\n  det={det_model}\n  rec={rec_model}\n请先训练并导出模型。", file=sys.stderr)
        return 3

    pipe = PlatePipeline(
        det_model, rec_model, device=args.device, imgsz=args.imgsz,
        det_conf=args.conf, tiling=args.tiling, tta=not args.no_tta,
    )
    out_root = Path(args.out)
    all_rows = []
    summaries = []
    for path in images:
        image = imread_unicode(path)
        if image is None:
            print(f"[skip] 无法读取：{path}", file=sys.stderr)
            continue
        results = pipe.process(image)
        annotated = pipe.draw(image, results)
        payload = save_results(out_root, path, image, annotated, results)
        summaries.append(payload)
        for res in results:
            all_rows.append({
                "image": str(path),
                "text": res.text,
                "formatted": res.formatted,
                "color": res.color,
                "char_count": res.char_count,
                "rec_conf": round(res.rec_conf, 4),
                "det_conf": round(res.det_score, 4),
                "valid": res.valid,
            })
        if not args.json:
            if results:
                print(f"{path.name}: {len(results)} 个车牌 -> " + " | ".join(
                    f"{r.formatted}({r.color},{r.rec_conf:.2f})" for r in results
                ))
            else:
                print(f"{path.name}: 未检测到车牌")

    out_root.mkdir(parents=True, exist_ok=True)
    with open(out_root / "summary.csv", "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=["image", "text", "formatted", "color", "char_count", "rec_conf", "det_conf", "valid"])
        writer.writeheader()
        writer.writerows(all_rows)
    with open(out_root / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summaries, f, ensure_ascii=False, indent=2)
    if args.json:
        print(json.dumps({"images": len(summaries), "plates": len(all_rows), "results": summaries}, ensure_ascii=False, indent=2))
    else:
        print(f"\n完成：{len(summaries)} 张图片，{len(all_rows)} 个车牌，结果保存在 {out_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
