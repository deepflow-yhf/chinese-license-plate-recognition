"""在带文件名真值的测试集上评估，并生成逐图表格与拼图。

用法：
    python scripts/evaluate.py --test-dir "C:/.../test_images" --out outputs/eval_28
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from plate_rec.ccpd import imread_unicode, plate_from_filename  # noqa: E402
from plate_rec.paths import choose_model  # noqa: E402
from plate_rec.pipeline import PlatePipeline, save_results  # noqa: E402

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def edit_correct(pred: str, gt: str) -> int:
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
    return max(0, max(m, n) - dp[n])


def contact_sheet(items: list[tuple[np.ndarray, str]], out_path: Path, cols: int = 4, cell_w: int = 420) -> None:
    from PIL import Image, ImageDraw, ImageFont

    if not items:
        return
    cells = []
    font = ImageFont.load_default()
    for img, caption in items:
        h, w = img.shape[:2]
        scale = cell_w / w
        im = cv2.resize(img, (cell_w, max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
        canvas = Image.new("RGB", (cell_w, im.shape[0] + 24), (20, 20, 20))
        canvas.paste(Image.fromarray(cv2.cvtColor(im, cv2.COLOR_BGR2RGB)), (0, 24))
        d = ImageDraw.Draw(canvas)
        d.text((4, 4), caption, font=font, fill=(255, 255, 0))
        cells.append(canvas)
    cell_h = max(c.height for c in cells)
    rows = (len(cells) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * cell_w, rows * cell_h), (10, 10, 10))
    for i, c in enumerate(cells):
        sheet.paste(c, ((i % cols) * cell_w, (i // cols) * cell_h))
    sheet.save(out_path, quality=92)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--test-dir", default=r"C:\Users\Lenovo\Desktop\DSH-多媒体\test_images")
    ap.add_argument("--out", default=str(ROOT / "outputs" / "eval_28"))
    ap.add_argument("--det-model", default="")
    ap.add_argument("--rec-model", default="")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--tiling", action="store_true")
    ap.add_argument("--no-tta", action="store_true")
    args = ap.parse_args()

    test_dir = Path(args.test_dir)
    images = sorted(p for p in test_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
    gt_map = {p: plate_from_filename(p) for p in images}
    images = [p for p in images if gt_map[p]]
    print(f"测试图片：{len(images)} 张")

    det_model = Path(args.det_model) if args.det_model else choose_model("det")
    rec_model = Path(args.rec_model) if args.rec_model else choose_model("rec")
    pipe = PlatePipeline(det_model, rec_model, device=args.device, imgsz=args.imgsz,
                         det_conf=args.conf, tiling=args.tiling, tta=not args.no_tta)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    sheet_items = []
    exact = 0
    char_ok = 0
    char_total = 0
    detected = 0
    for path in images:
        gt = gt_map[path]
        image = imread_unicode(path)
        if image is None:
            rows.append({"image": path.name, "gt": gt, "pred": "", "status": "READ_ERROR", "detected": 0})
            continue
        results = pipe.process(image)
        preds = [r.text for r in results]
        best = preds[0] if preds else ""
        if results:
            detected += 1
            # 若多检，选择与 GT 最接近的一个用于整牌判定
            best = max(preds, key=lambda t: edit_correct(t, gt))
        ok = best == gt
        exact += int(ok)
        char_ok += edit_correct(best, gt)
        char_total += max(len(best), len(gt))
        status = "OK" if ok else ("MISS" if not results else "WRONG")
        rows.append({
            "image": path.name,
            "gt": gt,
            "pred": best,
            "all_preds": "|".join(preds),
            "status": status,
            "detected": len(results),
            "color": results[0].color if results else "",
            "rec_conf": round(results[0].rec_conf, 4) if results else 0,
            "det_conf": round(results[0].det_score, 4) if results else 0,
            "char_count": len(best),
            "valid_format": results[0].valid if results else False,
        })
        annotated = pipe.draw(image, results)
        save_results(out_dir / "per_image", path, image, annotated, results)
        caption = f"{path.name}  GT={gt}  PRED={best or '-'}  {status}"
        sheet_items.append((annotated, caption))
        print(f"{path.name:24s} GT={gt:9s} PRED={best or '-':9s} {status:5s} n={len(results)}")

    with open(out_dir / "evaluation.csv", "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    summary = {
        "total": len(rows),
        "detected": detected,
        "detection_rate": detected / max(1, len(rows)),
        "exact_correct": exact,
        "exact_accuracy": exact / max(1, len(rows)),
        "char_accuracy": char_ok / max(1, char_total),
        "failures": [r for r in rows if r["status"] != "OK"],
    }
    with open(out_dir / "evaluation.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    contact_sheet(sheet_items, out_dir / "contact_sheet.jpg")
    print("\n================ 汇总 ================")
    print(f"检测到车牌：{detected}/{len(rows)}")
    print(f"整牌完全正确：{exact}/{len(rows)} = {exact / max(1, len(rows)):.2%}")
    print(f"字符准确率：{summary['char_accuracy']:.2%}")
    if summary["failures"]:
        print("失败样例：")
        for r in summary["failures"]:
            print(f"  {r['image']}: GT={r['gt']} PRED={r['pred']} ({r['status']})")
    print(f"结果目录：{out_dir}")


if __name__ == "__main__":
    main()
