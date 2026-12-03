"""把训练好的 PyTorch 模型导出为 ONNX，供 GUI/exe 使用。"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from plate_rec.model import build_model  # noqa: E402
from plate_rec.province import ProvinceNet  # noqa: E402


def export_detector(det_pt: Path, out: Path, imgsz: int = 960) -> Path:
    from ultralytics import YOLO

    model = YOLO(str(det_pt))
    exported = model.export(format="onnx", imgsz=imgsz, opset=12, simplify=False, dynamic=False)
    exported = Path(exported)
    out.parent.mkdir(parents=True, exist_ok=True)
    if exported.resolve() != out.resolve():
        shutil.copy2(exported, out)
    print(f"检测模型已导出：{out}")
    return out


def export_recognizer(rec_pt: Path, out: Path) -> Path:
    model = build_model(str(rec_pt), device="cpu")
    model.eval()
    dummy = torch.randn(1, 1, 48, 192)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        model,
        dummy,
        str(out),
        input_names=["input"],
        output_names=["logits"],
        opset_version=12,
        dynamic_axes={
            "input": {0: "batch", 3: "width"},
            "logits": {0: "time", 1: "batch"},
        },
        do_constant_folding=True,
        dynamo=False,
    )
    print(f"识别模型已导出：{out}")
    return out


def export_province(prov_pt: Path, out: Path) -> Path:
    model = ProvinceNet()
    state = torch.load(str(prov_pt), map_location="cpu", weights_only=True)
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    model.load_state_dict(state)
    model.eval()
    dummy = torch.randn(1, 1, 48, 48)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        model,
        dummy,
        str(out),
        input_names=["input"],
        output_names=["logits"],
        opset_version=12,
        dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
        do_constant_folding=True,
        dynamo=False,
    )
    print(f"省份模型已导出：{out}")
    return out


def verify(onnx_path: Path) -> None:
    import onnxruntime as ort

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    shape = sess.get_inputs()[0].shape
    print(f"验证 {onnx_path.name}，输入 {shape}")
    if len(shape) == 4 and shape[1] == 1:
        h = shape[2] if isinstance(shape[2], int) else 48
        w = shape[3] if isinstance(shape[3], int) else 192
        x = np.random.randn(1, 1, h, w).astype(np.float32)
    else:
        h = shape[2] if len(shape) > 2 and isinstance(shape[2], int) else 640
        w = shape[3] if len(shape) > 3 and isinstance(shape[3], int) else 640
        x = np.random.randn(1, 3, h, w).astype(np.float32)
    y = sess.run(None, {sess.get_inputs()[0].name: x})[0]
    print(f"  输出 shape={y.shape}, dtype={y.dtype}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--det-pt", default=str(ROOT / "models" / "det_best.pt"))
    ap.add_argument("--rec-pt", default=str(ROOT / "models" / "rec_best.pt"))
    ap.add_argument("--prov-pt", default=str(ROOT / "models" / "province_best.pt"))
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--out-dir", default=str(ROOT / "models"))
    ap.add_argument("--skip-det", action="store_true")
    ap.add_argument("--skip-rec", action="store_true")
    ap.add_argument("--skip-prov", action="store_true")
    args = ap.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if not args.skip_det:
        det_pt = Path(args.det_pt)
        if not det_pt.exists():
            raise SystemExit(f"找不到检测权重：{det_pt}")
        det_onnx = export_detector(det_pt, out_dir / "det_best.onnx", args.imgsz)
        verify(det_onnx)
    if not args.skip_rec:
        rec_pt = Path(args.rec_pt)
        if not rec_pt.exists():
            raise SystemExit(f"找不到识别权重：{rec_pt}")
        rec_onnx = export_recognizer(rec_pt, out_dir / "rec_best.onnx")
        verify(rec_onnx)
    if not args.skip_prov:
        prov_pt = Path(args.prov_pt)
        if not prov_pt.exists():
            raise SystemExit(f"找不到省份权重：{prov_pt}")
        prov_onnx = export_province(prov_pt, out_dir / "province_best.onnx")
        verify(prov_onnx)


if __name__ == "__main__":
    main()
