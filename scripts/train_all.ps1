# 一键训练 + 导出（按顺序执行，避免两个模型同时抢 GPU）
$ErrorActionPreference = "Stop"
$proj = Split-Path -Parent $PSScriptRoot
Set-Location $proj
$py = Join-Path $proj ".venv\Scripts\python.exe"
if (-not (Test-Path $py)) { $py = "python" }
$env:PYTHONPATH = Join-Path $proj "src"
$env:YOLO_CONFIG_DIR = Join-Path $proj ".ultralytics"
$env:MPLCONFIGDIR = Join-Path $proj ".matplotlib"
$env:PYTHONIOENCODING = "utf-8"

Write-Host "==> 1/7 准备基础数据"
& $py scripts\prepare_data.py --out datasets

Write-Host "==> 2/7 训练检测器（25 epochs）"
& $py scripts\train_detector.py --epochs 25 --imgsz 640 --batch 16 --workers 4

Write-Host "==> 3/7 训练识别器第一阶段（30 epochs）"
Copy-Item models\rec_best.pt models\rec_base_ccpd.pt -Force -ErrorAction SilentlyContinue
& $py scripts\train_recognizer.py --epochs 30 --batch 192 --workers 4 --out models

Write-Host "==> 4/7 省份均衡识别数据 + 第二阶段微调"
& $py scripts\prepare_balanced_rec.py --out datasets\rec_balanced
& $py scripts\train_recognizer.py `
    --data-root datasets\rec_balanced\images\train `
    --train-csv datasets\rec_balanced\labels_train.csv `
    --val-root datasets\rec_balanced\images\val `
    --val-csv datasets\rec_balanced\labels_val.csv `
    --init models\rec_best.pt --epochs 12 --batch 128 --lr 1e-4 --out models\bal
Copy-Item models\bal\rec_best.pt models\rec_best.pt -Force

Write-Host "==> 5/7 合成车牌 + 省份分类器"
& $py scripts\make_synthetic_plates.py --num 15000
& $py scripts\train_province.py --epochs 15 --batch 512 --out models\province_best.pt

Write-Host "==> 6/7 导出 ONNX"
& $py scripts\export_models.py --imgsz 960

Write-Host "==> 7/7 评估 28 张"
& $py scripts\evaluate.py --test-dir "C:\Users\Lenovo\Desktop\DSH-多媒体\test_images" --out outputs\eval_28 --tiling

Write-Host ""
Write-Host "全部完成。"
Write-Host "检测：models\det_best.pt / det_best.onnx（注意：最终 28/28 使用第 1 轮权重，见 README 7.3）"
Write-Host "识别：models\rec_best.pt / rec_best.onnx"
Write-Host "省份：models\province_best.pt / province_best.onnx"
