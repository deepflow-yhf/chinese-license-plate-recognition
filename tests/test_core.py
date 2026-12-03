"""核心模块自测：python -m unittest discover -s tests -v"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from plate_rec.ccpd import parse_ccpd_name  # noqa: E402
from plate_rec.charset import (  # noqa: E402
    NUM_CLASSES,
    decode_ccpd_indices,
    is_valid_plate,
    normalize_plate,
    text_to_indices,
)
from plate_rec.rectify import classify_color, order_quad, rectify_plate  # noqa: E402


class TestCharset(unittest.TestCase):
    def test_ccpd_decode(self):
        self.assertEqual(decode_ccpd_indices([0, 0, 22, 10, 26, 29, 24]), "皖AYL250")

    def test_normalize(self):
        self.assertEqual(normalize_plate("皖A·D13727"), "皖AD13727")
        self.assertEqual(normalize_plate("京H99999"), "京H99999")

    def test_valid(self):
        self.assertTrue(is_valid_plate("皖AD13727"))
        self.assertTrue(is_valid_plate("京H99999"))
        self.assertFalse(is_valid_plate("ABC123"))
        self.assertFalse(is_valid_plate("皖A123"))

    def test_indices(self):
        idx = text_to_indices("皖A12345")
        self.assertEqual(len(idx), 7)
        self.assertLess(max(idx), NUM_CLASSES)


class TestCcpd(unittest.TestCase):
    def test_parse(self):
        name = "00205459770115-90_85-352&516_448&547-444&547_368&549_364&517_440&515-0_0_22_10_26_29_24-128-7.jpg"
        ann = parse_ccpd_name(name)
        self.assertIsNotNone(ann)
        self.assertEqual(ann.bbox, (352, 516, 448, 547))
        self.assertEqual(ann.vertices.shape, (4, 2))
        self.assertEqual(ann.plate, "皖AYL250")


class TestRectify(unittest.TestCase):
    def test_order_quad(self):
        pts = np.array([[10, 10], [90, 12], [88, 40], [12, 38]], dtype=np.float32)
        q = order_quad(pts)
        self.assertTrue(np.allclose(q[0], [10, 10]))
        self.assertTrue(np.allclose(q[2], [88, 40]))

    def test_color_blue(self):
        img = np.zeros((48, 192, 3), dtype=np.uint8)
        img[:] = (180, 60, 20)  # BGR 蓝色
        color, conf = classify_color(img)
        self.assertEqual(color, "蓝牌")
        self.assertGreater(conf, 0.5)

    def test_rectify_synthetic(self):
        img = np.full((300, 500, 3), 220, dtype=np.uint8)
        cv2 = __import__("cv2")
        cv2.rectangle(img, (120, 180), (380, 250), (180, 60, 20), -1)
        rect = rectify_plate(img, (120, 180, 380, 250))
        self.assertEqual(rect.image.shape, (48, 192, 3))
        self.assertIn(rect.method, ("color", "edge", "box"))


class TestModel(unittest.TestCase):
    def test_forward(self):
        import torch
        from plate_rec.model import CRNN
        model = CRNN()
        model.eval()
        with torch.no_grad():
            out = model(torch.randn(2, 1, 48, 192))
        self.assertEqual(out.shape[0], 24)
        self.assertEqual(out.shape[1], 2)
        self.assertEqual(out.shape[2], NUM_CLASSES)


class TestProvince(unittest.TestCase):
    def test_forward(self):
        import torch
        from plate_rec.province import ProvinceNet
        model = ProvinceNet()
        model.eval()
        with torch.no_grad():
            out = model(torch.randn(2, 1, 48, 48))
        self.assertEqual(tuple(out.shape), (2, 31))

    def test_crop(self):
        from plate_rec.province import crop_province
        img = np.zeros((48, 192, 3), dtype=np.uint8)
        crop = crop_province(img)
        self.assertEqual(crop.shape, (48, 48))


class TestOnnxModels(unittest.TestCase):
    def test_models_if_present(self):
        import onnxruntime as ort
        models = ROOT / "models"
        for name, shape in (("rec_best.onnx", (1, 1, 48, 192)), ("province_best.onnx", (1, 1, 48, 48))):
            p = models / name
            if not p.exists():
                continue
            sess = ort.InferenceSession(str(p), providers=["CPUExecutionProvider"])
            x = np.random.randn(*shape).astype(np.float32)
            y = sess.run(None, {sess.get_inputs()[0].name: x})[0]
            self.assertEqual(y.ndim, 3 if name.startswith("rec") else 2)


if __name__ == "__main__":
    unittest.main()
