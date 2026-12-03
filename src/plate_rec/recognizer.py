"""车牌字符识别推理封装（PyTorch / ONNX Runtime）。"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from .charset import (
    LETTERS,
    PROVINCE_SET,
    ctc_greedy_decode,
    ctc_prefix_beam_search,
    normalize_plate,
)

IMG_W, IMG_H = 192, 48
MEAN = 0.5
STD = 0.5


def preprocess_plate(image_bgr: np.ndarray, size: tuple[int, int] = (IMG_W, IMG_H)) -> np.ndarray:
    if image_bgr is None or image_bgr.size == 0:
        image_bgr = np.full((size[1], size[0], 3), 127, dtype=np.uint8)
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY) if image_bgr.ndim == 3 else image_bgr
    if gray.shape[1] != size[0] or gray.shape[0] != size[1]:
        gray = cv2.resize(gray, size, interpolation=cv2.INTER_CUBIC)
    x = gray.astype(np.float32) / 255.0
    x = (x - MEAN) / STD
    return x[None, None, :, :]  # 1,1,H,W


def text_score(text: str, conf: float) -> float:
    """对外暴露的格式先验评分。"""
    return _score_text(text, conf)


def _score_text(text: str, conf: float) -> float:
    """在置信度上加入车牌格式先验，供 TTA 选优。"""
    score = conf
    if len(text) == 7:
        score += 0.04
    elif len(text) == 8:
        score += 0.04
    else:
        score -= 0.08
    if text and text[0] in PROVINCE_SET:
        score += 0.03
    else:
        score -= 0.10
    if len(text) > 1 and text[1] in LETTERS:
        score += 0.02
    else:
        score -= 0.05
    return score


class PlateRecognizer:
    def __init__(self, model_path: str | Path, backend: str = "auto", device: str = "cuda"):
        self.model_path = str(model_path)
        suffix = Path(model_path).suffix.lower()
        if backend == "auto":
            backend = "onnx" if suffix == ".onnx" else "torch"
        self.backend = backend
        self.device = device
        self._model = None
        self._session = None
        self._input_name = None
        if backend == "onnx":
            import onnxruntime as ort

            available = set(ort.get_available_providers())
            wanted = ["CUDAExecutionProvider", "CPUExecutionProvider"] if device.startswith("cuda") else ["CPUExecutionProvider"]
            providers = [p for p in wanted if p in available] or ["CPUExecutionProvider"]
            self._session = ort.InferenceSession(self.model_path, providers=providers)
            self._input_name = self._session.get_inputs()[0].name
        else:
            import torch
            from .model import build_model

            self._torch = torch
            self._model = build_model(self.model_path, device=device)
            self._model.eval()

    def _forward(self, batch: np.ndarray) -> np.ndarray:
        if self.backend == "onnx":
            return self._session.run(None, {self._input_name: batch})[0]
        tensor = self._torch.from_numpy(batch).to(self.device)
        with self._torch.no_grad():
            logits = self._model(tensor)  # T,B,C
        return logits.detach().cpu().numpy()

    def recognize_batch(
        self,
        images: list[np.ndarray],
        tta: bool = False,
        prefer_lens: list[int] | None = None,
        widths: tuple[int, ...] = (IMG_W,),
    ) -> list[tuple[str, float]]:
        if not images:
            return []
        variants = ["none"]
        if tta:
            variants = ["none", "bright", "contrast", "sharpen"]
        results: list[tuple[str, float]] = [("", -1.0)] * len(images)
        for variant in variants:
            batch_imgs = []
            for img in images:
                im = img
                if variant == "bright":
                    im = cv2.convertScaleAbs(im, alpha=1.15, beta=8)
                elif variant == "contrast":
                    im = cv2.convertScaleAbs(im, alpha=1.28, beta=-12)
                elif variant == "sharpen":
                    blur = cv2.GaussianBlur(im, (0, 0), 1.2)
                    im = cv2.addWeighted(im, 1.6, blur, -0.6, 0)
                batch_imgs.append((im, variant))
            for width in widths:
                batch = np.concatenate([preprocess_plate(im, (width, IMG_H)) for im, _ in batch_imgs], axis=0)
                logits = self._forward(batch)
                # ONNX 输出可能是 (T,B,C) 或 (B,T,C)
                if logits.ndim != 3:
                    continue
                if logits.shape[0] == len(images):
                    logits = np.transpose(logits, (1, 0, 2))
                for i in range(len(images)):
                    text, conf = ctc_greedy_decode(logits[:, i, :], blank=0)
                    text = normalize_plate(text)
                    score = _score_text(text, conf)
                    if prefer_lens and prefer_lens[i] == 8:
                        beam_text, beam_conf = ctc_prefix_beam_search(
                            logits[:, i, :], blank=0, beam_width=16, prefer_len=8
                        )
                        beam_text = normalize_plate(beam_text)
                        beam_score = _score_text(beam_text, beam_conf)
                        if len(beam_text) == 8 and beam_score > score:
                            text, conf, score = beam_text, beam_conf, beam_score
                    if score > results[i][1]:
                        results[i] = (text, conf)
        return results

    def recognize(self, image_bgr: np.ndarray, tta: bool = False) -> tuple[str, float]:
        return self.recognize_batch([image_bgr], tta=tta)[0]
