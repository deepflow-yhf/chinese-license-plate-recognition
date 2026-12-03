"""车牌识别系统 GUI（Tkinter）。

运行：
    python -m plate_rec.gui
或打包后的 PlateRecognition.exe。
"""
from __future__ import annotations

import json
import os
import sys
import threading
import time
import traceback
from pathlib import Path

import cv2
import numpy as np
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from PIL import Image, ImageTk

from .ccpd import imread_unicode
from .paths import app_dir, choose_model
from .pipeline import PlatePipeline, save_results

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
PREVIEW_MAX = (1100, 720)


class PlateApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("中文车牌检测与识别系统 —— 深度学习版")
        self.root.geometry("1380x860")
        self.root.minsize(1100, 720)
        self.root.configure(bg="#f4f6f9")

        self.pipeline: PlatePipeline | None = None
        self.pipeline_error: str | None = None
        self.current_path: Path | None = None
        self.current_image: np.ndarray | None = None
        self.annotated: np.ndarray | None = None
        self.results = []
        self._photo: ImageTk.PhotoImage | None = None
        self._crop_photo: ImageTk.PhotoImage | None = None
        self._busy = False

        self._build_style()
        self._build_ui()
        self.root.after(200, self._try_load_models)

    # ------------------------------------------------------------------ UI
    def _build_style(self) -> None:
        style = ttk.Style()
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass
        style.configure("TButton", font=("Microsoft YaHei UI", 10), padding=6)
        style.configure("Accent.TButton", font=("Microsoft YaHei UI", 10, "bold"), padding=6)
        style.configure("TLabel", font=("Microsoft YaHei UI", 10), background="#f4f6f9")
        style.configure("Title.TLabel", font=("Microsoft YaHei UI", 16, "bold"), foreground="#1f3b73",
                        background="#f4f6f9")
        style.configure("Treeview", font=("Microsoft YaHei UI", 10), rowheight=28)
        style.configure("Treeview.Heading", font=("Microsoft YaHei UI", 10, "bold"))

    def _build_ui(self) -> None:
        header = tk.Frame(self.root, bg="#1f3b73", height=64)
        header.pack(fill=tk.X)
        tk.Label(header, text="🚗  中文车牌检测与识别系统", font=("Microsoft YaHei UI", 18, "bold"),
                 fg="white", bg="#1f3b73").pack(side=tk.LEFT, padx=20, pady=12)
        tk.Label(header, text="YOLO 检测 + CRNN/CTC 识别", font=("Microsoft YaHei UI", 10),
                 fg="#cfe0ff", bg="#1f3b73").pack(side=tk.RIGHT, padx=20)

        toolbar = ttk.Frame(self.root, padding=(12, 10))
        toolbar.pack(fill=tk.X)
        self.btn_open = ttk.Button(toolbar, text="📂 打开图片", command=self.open_image)
        self.btn_open.pack(side=tk.LEFT, padx=4)
        self.btn_folder = ttk.Button(toolbar, text="🗂 批量识别文件夹", command=self.open_folder)
        self.btn_folder.pack(side=tk.LEFT, padx=4)
        self.btn_run = ttk.Button(toolbar, text="▶ 开始识别", style="Accent.TButton", command=self.run_recognition)
        self.btn_run.pack(side=tk.LEFT, padx=4)
        self.btn_save = ttk.Button(toolbar, text="💾 保存结果", command=self.save_current)
        self.btn_save.pack(side=tk.LEFT, padx=4)
        self.btn_clear = ttk.Button(toolbar, text="🧹 清空", command=self.clear)
        self.btn_clear.pack(side=tk.LEFT, padx=4)
        ttk.Button(toolbar, text="ℹ 关于", command=self.show_about).pack(side=tk.RIGHT, padx=4)

        body = ttk.Panedwindow(self.root, orient=tk.HORIZONTAL)
        body.pack(fill=tk.BOTH, expand=True, padx=12, pady=(0, 8))

        left = ttk.Frame(body)
        body.add(left, weight=3)
        self.canvas = tk.Canvas(left, bg="#20242b", highlightthickness=0)
        self.canvas.pack(fill=tk.BOTH, expand=True)
        self.canvas.bind("<Configure>", lambda e: self._refresh_canvas())

        right = ttk.Frame(body, width=440)
        body.add(right, weight=1)
        right.pack_propagate(False)

        info = ttk.LabelFrame(right, text="识别结果", padding=8)
        info.pack(fill=tk.BOTH, expand=True)
        columns = ("idx", "plate", "color", "chars", "conf")
        self.tree = ttk.Treeview(info, columns=columns, show="headings", height=9)
        for col, title, width in [
            ("idx", "序号", 45), ("plate", "车牌号", 150), ("color", "颜色", 60),
            ("chars", "字符数", 60), ("conf", "置信度", 70),
        ]:
            self.tree.heading(col, text=title)
            self.tree.column(col, width=width, anchor=tk.CENTER)
        self.tree.pack(fill=tk.X)
        self.tree.bind("<<TreeviewSelect>>", self._on_select)

        preview_frame = ttk.LabelFrame(right, text="车牌裁剪 / 字符分割", padding=6)
        preview_frame.pack(fill=tk.X, pady=(8, 0))
        self.preview_label = tk.Label(preview_frame, bg="#20242b", height=8)
        self.preview_label.pack(fill=tk.X)

        detail_frame = ttk.LabelFrame(right, text="详细信息", padding=6)
        detail_frame.pack(fill=tk.BOTH, expand=True, pady=(8, 0))
        self.detail = tk.Text(detail_frame, height=8, wrap=tk.WORD, font=("Consolas", 10),
                              bg="#fbfcfe", relief=tk.FLAT)
        self.detail.pack(fill=tk.BOTH, expand=True)

        self.status = tk.StringVar(value="就绪。请先打开一张图片。")
        status_bar = tk.Frame(self.root, bg="#e8edf5", height=30)
        status_bar.pack(fill=tk.X, side=tk.BOTTOM)
        tk.Label(status_bar, textvariable=self.status, anchor=tk.W, bg="#e8edf5",
                 font=("Microsoft YaHei UI", 9), fg="#334155").pack(fill=tk.X, padx=12, pady=5)

    # ------------------------------------------------------------- models
    def _try_load_models(self) -> None:
        det = choose_model("det")
        rec = choose_model("rec")
        if not det.exists() or not rec.exists():
            self.pipeline_error = f"未找到模型：\n检测：{det}\n识别：{rec}\n请先训练/导出模型。"
            self.status.set("模型未就绪：请先运行训练与导出脚本。")
            return
        device = "cuda"
        try:
            import torch
            if not torch.cuda.is_available():
                device = "cpu"
        except Exception:
            device = "cpu"
        try:
            self.pipeline = PlatePipeline(
                det, rec, device=device, imgsz=960, det_conf=0.25, tiling=True, tta=True
            )
            self.status.set(f"模型加载完成（{det.suffix} / {rec.suffix}，{device}）。")
        except Exception as exc:
            self.pipeline_error = f"模型加载失败：{exc}"
            self.status.set("模型加载失败，请查看详细信息。")
            traceback.print_exc()

    def _ensure_pipeline(self) -> bool:
        if self.pipeline is not None:
            return True
        if self.pipeline_error:
            messagebox.showerror("模型未就绪", self.pipeline_error)
        return False

    # ------------------------------------------------------------- actions
    def open_image(self) -> None:
        path = filedialog.askopenfilename(
            title="选择图片",
            filetypes=[("图片文件", "*.jpg *.jpeg *.png *.bmp *.webp *.tif *.tiff"), ("所有文件", "*.*")],
        )
        if not path:
            return
        p = Path(path)
        if p.suffix.lower() not in IMAGE_EXTS:
            messagebox.showwarning("文件类型不支持", f"不支持的文件类型：{p.suffix}\n请选择 jpg/png/bmp/webp/tif 图片。")
            return
        img = imread_unicode(p)
        if img is None:
            messagebox.showerror("读取失败", "图片无法读取，可能已损坏或不是有效图片。")
            return
        self.current_path = p
        self.current_image = img
        self.annotated = None
        self.results = []
        self.tree.delete(*self.tree.get_children())
        self.detail.delete("1.0", tk.END)
        self.preview_label.configure(image="")
        self._refresh_canvas()
        self.status.set(f"已打开：{p.name}（{img.shape[1]}×{img.shape[0]}）")
        self.root.title(f"中文车牌检测与识别系统 —— {p.name}")

    def run_recognition(self) -> None:
        if self._busy:
            return
        if self.current_image is None:
            messagebox.showinfo("提示", "请先打开一张图片。")
            return
        if not self._ensure_pipeline():
            return
        self._busy = True
        self.btn_run.configure(state=tk.DISABLED)
        self.status.set("正在检测与识别，请稍候……")
        image = self.current_image.copy()
        t0 = time.time()

        def worker():
            try:
                results = self.pipeline.process(image)
                annotated = self.pipeline.draw(image, results)
                self.root.after(0, lambda: self._on_done(image, annotated, results, time.time() - t0, None))
            except Exception as exc:
                err = traceback.format_exc()
                self.root.after(0, lambda: self._on_done(image, None, [], time.time() - t0, (exc, err)))

        threading.Thread(target=worker, daemon=True).start()

    def _on_done(self, image, annotated, results, elapsed, error) -> None:
        self._busy = False
        self.btn_run.configure(state=tk.NORMAL)
        if error:
            self.status.set("识别失败。")
            messagebox.showerror("识别失败", f"{error[0]}\n\n详细信息已打印到控制台。")
            print(error[1])
            return
        self.results = results
        self.annotated = annotated
        self.tree.delete(*self.tree.get_children())
        for i, r in enumerate(results, 1):
            self.tree.insert("", tk.END, iid=str(i - 1), values=(
                i, r.formatted, r.color, r.char_count, f"{r.rec_conf * 100:.1f}%"
            ))
        if results:
            self.tree.selection_set("0")
            self._on_select(None)
        self._refresh_canvas()
        if results:
            self.status.set(f"识别完成：{len(results)} 个车牌，用时 {elapsed:.2f}s")
        else:
            self.status.set(f"未检测到车牌，用时 {elapsed:.2f}s")

    def _on_select(self, _event) -> None:
        sel = self.tree.selection()
        if not sel:
            return
        idx = int(sel[0])
        if idx >= len(self.results):
            return
        r = self.results[idx]
        crop = r.rectified.image.copy()
        # 画出字符分割框
        for j, (x1, x2) in enumerate(r.char_boxes):
            cv2.rectangle(crop, (x1, 2), (x2, crop.shape[0] - 2), (0, 0, 255), 1)
        crop = cv2.resize(crop, (crop.shape[1] * 3, crop.shape[0] * 3), interpolation=cv2.INTER_NEAREST)
        crop_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        im = Image.fromarray(crop_rgb)
        im.thumbnail((420, 180))
        self._crop_photo = ImageTk.PhotoImage(im)
        self.preview_label.configure(image=self._crop_photo)
        self.detail.delete("1.0", tk.END)
        info = {
            "车牌号": r.text,
            "格式化": r.formatted,
            "颜色": f"{r.color}（{r.color_conf:.1%}）",
            "字符数": r.char_count,
            "字符分割框": r.char_boxes,
            "识别置信度": f"{r.rec_conf:.4f}",
            "检测置信度": f"{r.det_score:.4f}",
            "矫正方法": r.rectified.method,
            "检测框": [round(float(v), 1) for v in r.box],
            "格式合法": r.valid,
        }
        self.detail.insert(tk.END, json.dumps(info, ensure_ascii=False, indent=2))

    def save_current(self) -> None:
        if self.current_image is None or not self.results:
            messagebox.showinfo("提示", "当前没有可保存的识别结果。")
            return
        out = filedialog.askdirectory(title="选择输出目录")
        if not out:
            return
        annotated = self.annotated if self.annotated is not None else self.pipeline.draw(self.current_image, self.results)
        payload = save_results(out, self.current_path, self.current_image, annotated, self.results)
        messagebox.showinfo("保存成功", f"已保存 {payload['plate_count']} 个车牌的结果到：\n{out}")

    def open_folder(self) -> None:
        if self._busy:
            return
        if not self._ensure_pipeline():
            return
        folder = filedialog.askdirectory(title="选择图片文件夹")
        if not folder:
            return
        files = sorted(p for p in Path(folder).rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
        if not files:
            messagebox.showinfo("提示", "该文件夹中没有支持的图片。")
            return
        out = filedialog.askdirectory(title="选择批量结果输出目录")
        if not out:
            return
        if not messagebox.askyesno("确认", f"共 {len(files)} 张图片，开始批量识别？"):
            return
        self._busy = True
        self.btn_run.configure(state=tk.DISABLED)
        self.btn_folder.configure(state=tk.DISABLED)
        self.status.set(f"批量识别中：0/{len(files)}")

        def worker():
            rows = []
            ok = 0
            for i, p in enumerate(files, 1):
                try:
                    img = imread_unicode(p)
                    if img is None:
                        continue
                    res = self.pipeline.process(img)
                    ann = self.pipeline.draw(img, res)
                    save_results(Path(out) / "batch_results", p, img, ann, res)
                    for r in res:
                        rows.append({"image": str(p), "plate": r.text, "color": r.color,
                                     "char_count": r.char_count, "conf": r.rec_conf})
                    ok += 1
                except Exception:
                    traceback.print_exc()
                self.root.after(0, lambda i=i: self.status.set(f"批量识别中：{i}/{len(files)}"))
            self.root.after(0, lambda: self._batch_done(rows, ok, len(files), out))

        threading.Thread(target=worker, daemon=True).start()

    def _batch_done(self, rows, ok, total, out) -> None:
        self._busy = False
        self.btn_run.configure(state=tk.NORMAL)
        self.btn_folder.configure(state=tk.NORMAL)
        self.status.set(f"批量完成：{ok}/{total} 张，识别到 {len(rows)} 个车牌。结果目录：{out}")
        try:
            import csv
            with open(Path(out) / "batch_summary.csv", "w", newline="", encoding="utf-8-sig") as f:
                writer = csv.DictWriter(f, fieldnames=["image", "plate", "color", "char_count", "conf"])
                writer.writeheader()
                writer.writerows(rows)
        except Exception:
            traceback.print_exc()
        messagebox.showinfo("批量完成", f"处理 {ok}/{total} 张图片，识别到 {len(rows)} 个车牌。\n结果已保存到：\n{out}")

    def clear(self) -> None:
        self.current_path = None
        self.current_image = None
        self.annotated = None
        self.results = []
        self.tree.delete(*self.tree.get_children())
        self.detail.delete("1.0", tk.END)
        self.preview_label.configure(image="")
        self.canvas.delete("all")
        self.status.set("已清空。")
        self.root.title("中文车牌检测与识别系统 —— 深度学习版")

    def show_about(self) -> None:
        messagebox.showinfo(
            "关于",
            "中文车牌检测与识别系统\n\n"
            "检测：YOLO11n（CCPD2019 微调）\n"
            "识别：CRNN + CTC（支持蓝/绿/黄牌，7/8 位）\n"
            "功能：单图/批量、多车牌、颜色、字符数、字符分割、JSON/CSV 导出\n\n"
            "课程：视频多媒体探索实践 · 大作业",
        )

    # ------------------------------------------------------------- display
    def _display_image(self, image_bgr: np.ndarray) -> None:
        if image_bgr is None:
            return
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        pil = Image.fromarray(rgb)
        cw = max(1, self.canvas.winfo_width())
        ch = max(1, self.canvas.winfo_height())
        pil.thumbnail((max(100, cw - 8), max(100, ch - 8)))
        self._photo = ImageTk.PhotoImage(pil)
        self.canvas.delete("all")
        self.canvas.create_image(cw // 2, ch // 2, image=self._photo, anchor=tk.CENTER)

    def _refresh_canvas(self) -> None:
        img = self.annotated if self.annotated is not None else self.current_image
        if img is not None:
            self._display_image(img)


def main() -> None:
    root = tk.Tk()
    app = PlateApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
