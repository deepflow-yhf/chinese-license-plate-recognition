"""省份字符分类器：对 CTC 识别结果的首字做二次校验/纠正。"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

try:
    import torch
    import torch.nn as nn
except ImportError:  # 纯 ONNX 部署环境不需要 torch
    torch = None
    nn = None

from .charset import PROVINCES

PROVINCE_LIST = list(PROVINCES)
PROVINCE_TO_INDEX = {p: i for i, p in enumerate(PROVINCE_LIST)}


def crop_province(plate_bgr: np.ndarray, out_size: int = 48) -> np.ndarray:
    """截取车牌左侧省份汉字区域。"""
    if plate_bgr is None or plate_bgr.size == 0:
        return np.full((out_size, out_size), 127, dtype=np.uint8)
    h, w = plate_bgr.shape[:2]
    # 第一个汉字大约占宽度的 0~18%，上下留一点边
    crop = plate_bgr[0:h, 0:max(8, int(w * 0.19))]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    return cv2.resize(gray, (out_size, out_size), interpolation=cv2.INTER_CUBIC)


if nn is not None:
    class ProvinceNet(nn.Module):
        def __init__(self, num_classes: int = len(PROVINCE_LIST)):
            super().__init__()
            self.features = nn.Sequential(
                nn.Conv2d(1, 32, 3, padding=1, bias=False), nn.BatchNorm2d(32), nn.ReLU(inplace=True),
                nn.MaxPool2d(2),  # 24
                nn.Conv2d(32, 64, 3, padding=1, bias=False), nn.BatchNorm2d(64), nn.ReLU(inplace=True),
                nn.MaxPool2d(2),  # 12
                nn.Conv2d(64, 128, 3, padding=1, bias=False), nn.BatchNorm2d(128), nn.ReLU(inplace=True),
                nn.MaxPool2d(2),  # 6
                nn.Conv2d(128, 128, 3, padding=1, bias=False), nn.BatchNorm2d(128), nn.ReLU(inplace=True),
                nn.AdaptiveAvgPool2d(1),
            )
            self.fc = nn.Linear(128, num_classes)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.fc(self.features(x).flatten(1))
else:
    class ProvinceNet:  # type: ignore
        def __init__(self, *args, **kwargs):
            raise ImportError("当前环境未安装 PyTorch，无法使用 ProvinceNet；请使用 province_best.onnx")


class ProvinceClassifier:
    def __init__(self, model_path: str | Path, device: str = "cuda", backend: str = "auto"):
        self.device = device
        self.backend = backend
        self.model = None
        self.session = None
        suffix = Path(model_path).suffix.lower()
        if backend == "auto":
            backend = "onnx" if suffix == ".onnx" else "torch"
        self.backend = backend
        if backend != "onnx" and torch is None:
            raise ImportError("当前环境未安装 PyTorch，请改用 province_best.onnx")
        if backend == "onnx":
            import onnxruntime as ort

            available = set(ort.get_available_providers())
            wanted = ["CUDAExecutionProvider", "CPUExecutionProvider"] if device.startswith("cuda") else ["CPUExecutionProvider"]
            providers = [p for p in wanted if p in available] or ["CPUExecutionProvider"]
            self.session = ort.InferenceSession(str(model_path), providers=providers)
            self.input_name = self.session.get_inputs()[0].name
        else:
            self.model = ProvinceNet()
            state = torch.load(str(model_path), map_location="cpu", weights_only=True)
            if isinstance(state, dict) and "state_dict" in state:
                state = state["state_dict"]
            self.model.load_state_dict(state)
            self.model.to(device).eval()

    def predict_batch(self, plates: list[np.ndarray]) -> list[tuple[str, float]]:
        if not plates:
            return []
        batch = []
        for p in plates:
            g = crop_province(p).astype(np.float32) / 255.0
            batch.append((g - 0.5) / 0.5)
        x = np.stack(batch, 0)[:, None, :, :].astype(np.float32)
        if self.backend == "onnx":
            logits = self.session.run(None, {self.input_name: x})[0]
            logits = np.asarray(logits)
        else:
            with torch.no_grad():
                logits = self.model(torch.from_numpy(x).to(self.device)).cpu().numpy()
        probs = np.exp(logits - logits.max(axis=1, keepdims=True))
        probs /= probs.sum(axis=1, keepdims=True)
        idx = probs.argmax(axis=1)
        conf = probs.max(axis=1)
        return [(PROVINCE_LIST[int(i)], float(c)) for i, c in zip(idx, conf)]
