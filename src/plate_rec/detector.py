"""车牌检测器：支持 Ultralytics/PyTorch 与 ONNX Runtime 两种后端。"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass
class Detection:
    box: tuple[float, float, float, float]  # x1, y1, x2, y2
    score: float


def _letterbox(image: np.ndarray, new_shape: tuple[int, int], color: tuple[int, int, int] = (114, 114, 114)):
    h, w = image.shape[:2]
    new_h, new_w = new_shape
    r = min(new_h / h, new_w / w)
    resized = cv2.resize(image, (int(round(w * r)), int(round(h * r))), interpolation=cv2.INTER_LINEAR)
    dw = new_w - resized.shape[1]
    dh = new_h - resized.shape[0]
    top, bottom = dh // 2, dh - dh // 2
    left, right = dw // 2, dw - dw // 2
    padded = cv2.copyMakeBorder(resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)
    return padded, r, (left, top)


def _nms(boxes: np.ndarray, scores: np.ndarray, iou_thres: float = 0.45) -> list[int]:
    if len(boxes) == 0:
        return []
    xywh = []
    for x1, y1, x2, y2 in boxes:
        xywh.append([float(x1), float(y1), float(x2 - x1), float(y2 - y1)])
    indices = cv2.dnn.NMSBoxes(xywh, scores.astype(float).tolist(), 0.0, iou_thres)
    if len(indices) == 0:
        return []
    return [int(i) for i in np.asarray(indices).reshape(-1)]


class PlateDetector:
    def __init__(
        self,
        model_path: str | Path,
        backend: str = "auto",
        device: str = "cuda",
        imgsz: int = 960,
        conf: float = 0.25,
        iou: float = 0.45,
    ):
        self.model_path = str(model_path)
        self.imgsz = int(imgsz)
        self.conf = float(conf)
        self.iou = float(iou)
        self.device = device
        suffix = Path(model_path).suffix.lower()
        if backend == "auto":
            backend = "onnx" if suffix == ".onnx" else "torch"
        self.backend = backend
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
            shape = self._session.get_inputs()[0].shape
            if len(shape) == 4 and isinstance(shape[2], int):
                self.imgsz = int(shape[2])
        else:
            from ultralytics import YOLO

            self._model = YOLO(self.model_path)

    # ------------------------------------------------------------------ torch
    def _detect_torch(self, image: np.ndarray) -> list[Detection]:
        results = self._model.predict(
            source=image,
            imgsz=self.imgsz,
            conf=self.conf,
            iou=self.iou,
            device=self.device,
            verbose=False,
            max_det=20,
        )
        out: list[Detection] = []
        if not results:
            return out
        boxes = results[0].boxes
        if boxes is None:
            return out
        xyxy = boxes.xyxy.cpu().numpy()
        confs = boxes.conf.cpu().numpy()
        for (x1, y1, x2, y2), score in zip(xyxy, confs):
            out.append(Detection((float(x1), float(y1), float(x2), float(y2)), float(score)))
        return out

    # ------------------------------------------------------------------- onnx
    def _detect_onnx(self, image: np.ndarray) -> list[Detection]:
        h, w = image.shape[:2]
        inp, r, (pad_x, pad_y) = _letterbox(image, (self.imgsz, self.imgsz))
        inp = cv2.cvtColor(inp, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        inp = np.transpose(inp, (2, 0, 1))[None, ...]
        outputs = self._session.run(None, {self._input_name: inp})
        pred = outputs[0]
        if pred.ndim == 3:
            pred = pred[0]
        # 兼容 (4+nc, N) 与 (N, 4+nc)
        if pred.shape[0] < pred.shape[1]:
            pred = pred.transpose(1, 0)
        if pred.shape[1] < 5:
            return []
        boxes_xywh = pred[:, :4]
        cls_scores = pred[:, 4:]
        scores = cls_scores.max(axis=1)
        keep = scores >= self.conf
        boxes_xywh = boxes_xywh[keep]
        scores = scores[keep]
        if len(boxes_xywh) == 0:
            return []
        boxes = np.empty_like(boxes_xywh)
        boxes[:, 0] = boxes_xywh[:, 0] - boxes_xywh[:, 2] / 2
        boxes[:, 1] = boxes_xywh[:, 1] - boxes_xywh[:, 3] / 2
        boxes[:, 2] = boxes_xywh[:, 0] + boxes_xywh[:, 2] / 2
        boxes[:, 3] = boxes_xywh[:, 1] + boxes_xywh[:, 3] / 2
        boxes[:, [0, 2]] = (boxes[:, [0, 2]] - pad_x) / r
        boxes[:, [1, 3]] = (boxes[:, [1, 3]] - pad_y) / r
        boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]], 0, w - 1)
        boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]], 0, h - 1)
        indices = _nms(boxes, scores, self.iou)
        return [Detection(tuple(float(v) for v in boxes[i]), float(scores[i])) for i in indices]

    def _detect_single(self, image: np.ndarray) -> list[Detection]:
        if self.backend == "onnx":
            raw = self._detect_onnx(image)
        else:
            raw = self._detect_torch(image)
        out = []
        for det in raw:
            x1, y1, x2, y2 = det.box
            bw, bh = x2 - x1, y2 - y1
            if bw < 12 or bh < 6:
                continue
            ratio = bw / max(1e-6, bh)
            if not (1.4 <= ratio <= 9.0):
                continue
            out.append(det)
        out.sort(key=lambda d: d.score, reverse=True)
        return out

    def detect(self, image: np.ndarray, tiling: bool = False) -> list[Detection]:
        """返回检测框。

        先跑整图；整图没有结果且 tiling=True 时，做 4x4 重叠切片。
        切片会把小/倾斜车牌放大，是难例召回的关键。
        """
        if image is None or image.size == 0:
            return []
        full = self._detect_single(image)
        if full or not tiling:
            return full
        h, w = image.shape[:2]
        all_dets: list[Detection] = []
        tw, th = max(80, int(w * 0.36)), max(80, int(h * 0.36))
        step_x, step_y = max(40, tw // 2), max(40, th // 2)
        xs = list(range(0, max(1, w - tw) + 1, step_x))
        ys = list(range(0, max(1, h - th) + 1, step_y))
        if xs[-1] != max(0, w - tw):
            xs.append(max(0, w - tw))
        if ys[-1] != max(0, h - th):
            ys.append(max(0, h - th))
        for y0 in ys:
            for x0 in xs:
                tile = image[int(y0):int(y0) + th, int(x0):int(x0) + tw]
                if tile.size == 0:
                    continue
                for det in self._detect_single(tile):
                    x1, y1, x2, y2 = det.box
                    all_dets.append(Detection((x1 + x0, y1 + y0, x2 + x0, y2 + y0), det.score))
        if not all_dets:
            return []
        boxes = np.asarray([d.box for d in all_dets], dtype=np.float32)
        scores = np.asarray([d.score for d in all_dets], dtype=np.float32)
        keep = _nms(boxes, scores, self.iou)
        out = [all_dets[i] for i in keep]
        out.sort(key=lambda d: d.score, reverse=True)
        return out
