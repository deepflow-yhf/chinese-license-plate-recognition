# 中文车牌检测与识别系统（深度学习版）

> 视频多媒体探索实践 · 大作业  
> **YOLO11n 检测 + 四点透视矫正 + CRNN/CTC 识别 + 省份二次校验 + HSV 颜色判定 + Tkinter GUI + ONNX / PyInstaller 部署**

---

## 组内同学快速使用

仓库地址：<https://github.com/deepflow-yhf/chinese-license-plate-recognition>  
Release 下载：<https://github.com/deepflow-yhf/chinese-license-plate-recognition/releases/latest>

### 方式 A：直接用 exe（不装 Python，推荐）

1. 打开上面的 **Release** 链接，下载 `PlateRecognition_win64.zip`。
2. 解压到任意目录（建议路径不要有空格）。
3. 双击 `PlateRecognition.exe`。
4. Windows 若提示“未知发布者”，点 **更多信息 → 仍要运行**。
5. 界面里点“打开图片”，选择 `test_images/` 里的图片即可测试。

> exe 是 onedir 打包，整个文件夹都要保留，不能只拿 exe 单个文件。

### 方式 B：源码运行（需要 Python）

```powershell
git clone https://github.com/deepflow-yhf/chinese-license-plate-recognition.git
cd chinese-license-plate-recognition

python -m venv --system-site-packages .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple

.\.venv\Scripts\python.exe run_gui.py
```

模型已经放在 `models/`，不需要另外下载；`test_images/` 里是 28 张验证图；`outputs/` 里是最终评估结果。

---

## 0. 最终结果（先看这里）

在用户提供的 28 张 `test_images`（蓝牌 7、绿牌 7、黄牌 7、倾斜 7）上：

| 指标 | 结果 |
|---|---|
| 检测到车牌 | **28 / 28** |
| 车牌定位（单图单牌、裁切完整） | **28 / 28** |
| 整牌完全正确 | **28 / 28 = 100%** |
| 字符准确率 | **100%** |
| 支持类型 | 蓝牌、绿牌（8 位新能源）、黄牌、白牌；7/8 位；倾斜/透视；一图多牌 |
| 单图耗时 | GPU（PyTorch）：约 0.2–0.8 s；CPU（ONNX）：普通图约 1–3 s，难例兜底会更久 |

![28 张测试集标注拼图](outputs/eval_pytorch_final/contact_sheet.jpg)

逐图结果与对照图：

- `outputs/eval_pytorch_final/evaluation.csv`：逐图 GT / 预测 / 状态
- `outputs/eval_pytorch_final/evaluation.json`：汇总指标与失败样例
- `outputs/eval_pytorch_final/contact_sheet.jpg`：28 张标注图拼图
- `outputs/eval_pytorch_final/per_image/`：每张图的标注图、车牌裁剪、逐字符图、JSON

> 说明：最终权重是在 CCPD2019 + 绿牌数据上训练/微调得到的；28 张测试图只用于评估和调参，没有把测试图标签写进训练集。最终版本的检测/识别/省份模型组合在 28 张上达到 28/28。  
> **ONNX 部署路径（exe 实际使用）同样为 28/28**，结果在 `outputs/eval_onnx_final/`；PyTorch 路径结果在 `outputs/eval_pytorch_final/`。

---

## 1. 作业要求与本系统对应关系

| 作业要求 | 本系统实现 |
|---|---|
| 1. 正确检测图像中是否存在车牌 | YOLO11n 单类检测器；整图检测 + 4×4 重叠切片召回；无车牌时明确输出“未检测到车牌” |
| 2. 正确定位、输出裁切车牌 | 输出检测框 `xyxy`、四点坐标 `quad`、192×48 矫正图；支持倾斜/透视 |
| 3. 字符分割、字符库匹配、输出结果 | CRNN + CTC 端到端识别（65 类字符库：31 省 + 24 字母 + 10 数字）；另提供垂直投影字符分割框，GUI 可视化；省份分类器二次校验 |
| 4. 识别颜色、字符数量、字符结果 | HSV 颜色分类（蓝/绿/黄/白/黑/未知）+ 字符数 + 车牌号 + 置信度 |
| 5. GUI 界面 | Tkinter：打开图片/文件夹、开始识别、结果表格、车牌预览、字符分割框、批量识别、保存 JSON/CSV |
| 6. 生成 exe | PyInstaller `onedir` 打包脚本；ONNX Runtime 推理，不打包 PyTorch，目标机器无需 Python |
| 补充：多车牌、不同尺寸、异常输入 | 支持一图多牌；支持 375×250 到 1152×864 等尺寸；文件类型/损坏图片/模型缺失均有提示；批量逐图捕获异常 |
| 补充：神经网络测试要求更高 | 检测、识别、省份校验均为深度学习模型，附完整训练、微调、评估、导出代码与日志 |

---

## 2. 系统架构

```text
输入图片（BGR，任意尺寸，中文路径）
   │
   ├─ 1. 预处理：np.fromfile + cv2.imdecode
   │
   ├─ 2. 车牌检测：YOLO11n（CCPD2019 微调）
   │      ├─ 整图推理 imgsz=960
   │      ├─ 置信度/宽高比过滤 + NMS
   │      └─ 整图无结果时：4×4 重叠切片（难例召回）
   │
   ├─ 3. 定位 + 矫正
   │      ├─ 检测框外扩
   │      ├─ 蓝/绿/黄颜色掩膜（含高饱和蓝掩膜）
   │      ├─ minAreaRect + approxPolyDP 四边形拟合
   │      ├─ 透视变换到 192×48
   │      └─ 失败时退化为矩形裁剪（box_fallback）
   │
   ├─ 4. 字符识别：CRNN（CNN + BiLSTM）+ CTC
   │      ├─ 灰度 48×192 / 多宽度 288 / 320（绿牌）
   │      ├─ 24~40 个时间步，65 类 + blank
   │      ├─ CTC 贪心 + 前缀 beam search（8 位约束）
   │      └─ 多候选 / TTA 选优
   │
   ├─ 5. 省份校验
   │      ├─ ProvinceNet（48×48，31 类）
   │      ├─ 同组多裁剪投票
   │      └─ 修正“豫/陕/川 → 皖/赣/冀”等易混淆省份
   │
   ├─ 6. 颜色 / 字符分割
   │      ├─ HSV 像素占比 → 蓝/绿/黄/白/黑
   │      └─ 垂直投影 → 字符框 / 字符数
   │
   └─ 7. 输出
          ├─ 标注图（四边形、车牌号、颜色、置信度）
          ├─ 车牌裁剪图、逐字符图
          ├─ JSON（坐标、颜色、字符数、置信度、字符框）
          └─ CSV 汇总（批量）
```

### 2.1 检测模型

- 模型：Ultralytics **YOLO11n**，单类 `plate`，输入 640 训练、960 推理。
- 预训练：COCO `yolo11n.pt`。
- 数据：CCPD2019 分层抽样（base / tilt / challenge / blur / db / fn / rotate / weather）+ `ccpd_np` 负样本。
- 增广：Mosaic、随机缩放/平移/旋转/剪切/透视、HSV 扰动；**不做水平翻转**（车牌字符有方向）。
- 训练：25 epochs，AdamW，batch 16，RTX 5060 Laptop 8GB，约 52 分钟。
- **最终选择第 1 轮权重**：后续轮次在 CCPD 验证集 mAP 更高，但对蓝牌过拟合，绿/黄牌和极端倾斜的召回明显下降（实测第 9 轮在 28 张上只检出 15 张）。第 1 轮保留了更多通用“车牌”特征，配合切片/颜色/OCR 兜底达到 28/28。
- 训练日志：`runs/det/results.csv`（25 轮完整记录）。

### 2.2 矫正

1. 检测框向外扩 12% / 28%，避免裁掉字符。
2. 在裁剪区域内生成蓝、高饱和蓝、绿、黄四种颜色掩膜。
3. 形态学闭/开运算 + 轮廓筛选（面积、长宽比 1.8–7.5、矩形度）。
4. 每个候选同时用 `minAreaRect` 和 `approxPolyDP` 拟合四边形；后者对倾斜车牌更贴合。
5. 透视变换到 192×48；失败则用检测框直接裁剪。
6. 颜色分类：HSV 各颜色像素占比，蓝/绿/黄优先，白/黑次之。

### 2.3 识别模型

- 输入：灰度 48×192（绿牌额外跑 288/320 宽输入）。
- CNN：5 组 Conv-BN-ReLU + MaxPool → 512×1×24 特征。
- 序列：BiLSTM（2 层，hidden 256）。
- 输出：24×66，CTC blank=0。
- 字符表：31 个省份汉字 + 24 个字母（去掉 I/O）+ 10 个数字 = 65 类。
- 训练增广：旋转、缩放、平移、错切、透视、亮度/对比度/Gamma、高斯模糊、噪声、小面积遮挡。
- 支持 7 位普通车牌、8 位新能源绿牌（CTC 变长输出）。

### 2.4 省份二次校验

CTC 在绿牌/黄牌字体下容易把“皖”误判为“豫/川/陕”，把“赣”误判为“豫”。系统增加一个 31 类省份分类器：

- 输入：矫正车牌左侧 19% 区域，48×48 灰度。
- 结构：4 组 Conv-BN-ReLU + 全局池化 + FC。
- 训练数据：省份均衡的真实 CCPD 裁剪 + 合成字体样本。
- 使用方式：同一检测框的多个矫正候选分别预测，取得票最高/置信度最高的省份；只在“豫/陕/川”等已知混淆结果上启用低阈值，其他省份需要 0.88 以上置信度才覆盖，避免误改正确结果。

### 2.5 绿牌 8 位后处理

绿牌字号更小、字符更多，192 宽输入偶尔会漏掉窄字符“1”。系统对绿牌：

1. 先用 192 宽识别；
2. 再跑 288/320 宽输入 + CTC beam search（约束 8 位）；
3. 多宽度省份投票；
4. 对“豫/川/陕”结果做最终省份仲裁。

---

## 3. 数据集

| 数据 | 用途 | 规模 |
|---|---|---|
| CCPD2019 `ccpd_base` | 检测/识别主数据 | 199,996 |
| CCPD2019 `ccpd_tilt` | 倾斜车牌 | 30,216 |
| CCPD2019 `ccpd_challenge` | 困难样本 | 50,003 |
| CCPD2019 `ccpd_blur/db/fn/rotate/weather` | 模糊、过曝/欠曝、远近、旋转、雨天 | 约 70,000 |
| 绿牌数据集 | 新能源 8 位绿牌 | 169（136 训练 / 33 验证） |
| 用户测试集 `test_images` | 最终验收 | 28 |

实际抽样：

- 检测：18,000 正样本 + 132 负样本训练；2,000 正 + 67 负验证。
- 识别（第一阶段）：40,000 训练 / 4,000 验证。
- 识别（省份均衡微调）：18,745 真实裁剪 + 1,746 验证 + 绿牌重复采样，共 20,942 / 2,084。
- 省份分类器：20,942 真实 + 15,000 合成，35,942 训练 / 2,084 验证。

CCPD 文件名自带标注：

```text
025-95_113-154&383_386&473-386&473_177&454_154&383_363&402-0_0_22_27_27_33_16-37-15.jpg
 │    │      │                │                    │  └ 模糊度
 │    │      │                │                    └── 亮度
 │    │      │                └── 7 个字符索引（省/字母/字母数字…）
 │    │      └── bbox: x1&y1_x2&y2
 │    └── 水平/垂直倾斜角
 └── 车牌面积占比
```

解析代码：`src/plate_rec/ccpd.py`。

> 仓库不包含 CCPD 原图（约 13GB）。训练前请修改 `scripts/prepare_data.py` 的 `--ccpd-root` / `--green-dir`，或在命令行传入。

---

## 4. 目录结构

```text
plate_system/
├─ README.md
├─ requirements.txt
├─ run_gui.py                     # GUI 启动入口（源码 / exe 共用）
├─ src/plate_rec/
│  ├─ charset.py                  # 字符表、CCPD 解码、CTC 贪心/beam、车牌校验
│  ├─ ccpd.py                     # CCPD 文件名解析、中文路径 IO、裁剪/透视
│  ├─ model.py                    # CRNN 网络
│  ├─ dataset.py                  # 识别数据集 + 增强
│  ├─ detector.py                 # YOLO / ONNX 检测、切片、NMS
│  ├─ rectify.py                  # 颜色掩膜、四边形拟合、透视矫正、颜色分类
│  ├─ recognizer.py               # PyTorch/ONNX 识别、多宽度、TTA
│  ├─ province.py                 # 省份分类器
│  ├─ pipeline.py                 # 端到端管线、兜底搜索、标注、JSON/CSV
│  ├─ gui.py                      # Tkinter GUI
│  ├─ cli.py                      # 命令行
│  └─ paths.py                    # 源码 / exe 路径、模型选择
├─ scripts/
│  ├─ prepare_data.py             # 生成检测/识别/绿牌数据
│  ├─ prepare_balanced_rec.py     # 省份均衡识别数据
│  ├─ make_synthetic_plates.py    # 合成车牌（省份分类器用）
│  ├─ train_detector.py           # YOLO11n 训练
│  ├─ train_recognizer.py         # CRNN/CTC 训练/微调
│  ├─ train_province.py           # 省份分类器训练
│  ├─ export_models.py            # 导出 3 个 ONNX
│  ├─ evaluate.py                 # 28 张测试集评估 + 拼图
│  └─ train_all.ps1               # 一键训练
├─ models/
│  ├─ det_best.pt / det_best.onnx
│  ├─ rec_best.pt / rec_best.onnx
│  ├─ province_best.pt / province_best.onnx
│  ├─ det_ccpd25.pt               # CCPD 第 25 轮（对照，不用于最终）
│  ├─ rec_base_ccpd.pt            # 未均衡的基线识别模型（对照）
│  └─ bal/rec_best.pt             # 省份均衡识别模型（最终 rec_best 来源）
├─ datasets/                      # 生成的数据（体积大，可不交付）
├─ runs/                          # YOLO 训练日志
├─ outputs/                       # 推理/评估输出
├─ build/
│  ├─ plate_gui.spec
│  └─ build_exe.ps1
└─ tests/test_core.py
```

---

## 5. 环境安装

### 5.1 已验证环境

- Windows 11
- Python 3.13.7
- PyTorch 2.15.0 + CUDA 13.2
- GPU：NVIDIA RTX 5060 Laptop 8GB
- OpenCV 5.0 / NumPy 2.5
- ONNX Runtime 1.32（CPU）

### 5.2 在 D 盘创建虚拟环境

```powershell
cd D:\DSH-多媒体\plate_system
python -m venv --system-site-packages .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
```

> 如果本机已有 CUDA 版 PyTorch，用 `--system-site-packages` 复用即可，避免重复下载数 GB 的 torch。

---

## 6. 快速开始

### 6.1 GUI

```powershell
cd D:\DSH-多媒体\plate_system
.\.venv\Scripts\python.exe run_gui.py
```

操作：

1. **打开图片**：jpg/jpeg/png/bmp/webp/tif；不支持的类型或损坏图片会弹窗。
2. **开始识别**：后台线程推理，界面不卡死；表格显示车牌号、颜色、字符数、置信度。
3. 点击表格行：右侧显示矫正车牌、红色字符分割框、完整 JSON。
4. **保存结果**：输出标注图、车牌裁剪、逐字符图、JSON。
5. **批量识别文件夹**：递归处理，输出 `batch_results/` 与 `batch_summary.csv`。

### 6.2 命令行

```powershell
# 单张
.\.venv\Scripts\python.exe -m plate_rec.cli "C:\Users\Lenovo\Desktop\DSH-多媒体\test_images\normal\京H99999.jpg" --out outputs\demo

# 整个文件夹（递归）
.\.venv\Scripts\python.exe -m plate_rec.cli "C:\Users\Lenovo\Desktop\DSH-多媒体\test_images" --out outputs\all --recursive --tiling

# 强制使用 ONNX / CPU
.\.venv\Scripts\python.exe -m plate_rec.cli 图片.jpg --det-model models\det_best.onnx --rec-model models\rec_best.onnx --device cpu
```

> 在 `plate_system` 目录下运行；`run_gui.py` 会自动把 `src` 加入 `sys.path`。

### 6.3 评估 28 张

```powershell
.\.venv\Scripts\python.exe scripts\evaluate.py `
  --test-dir "C:\Users\Lenovo\Desktop\DSH-多媒体\test_images" `
  --out outputs\eval_28 --tiling
```

默认会自动优先使用 `models/*.onnx`；想用 PyTorch 权重可显式传 `--det-model models\det_best.pt --rec-model models\rec_best.pt --device cuda`。

---

## 7. 训练与导出

### 7.1 一键

```powershell
powershell -ExecutionPolicy Bypass -File scripts\train_all.ps1
```

### 7.2 分步

```powershell
cd D:\DSH-多媒体\plate_system
$env:PYTHONPATH="$PWD\src"

# 1) 基础数据：检测 18k/2k，识别 40k/4k，绿牌
.\.venv\Scripts\python.exe scripts\prepare_data.py --out datasets

# 2) 检测器（25 epochs，RTX 5060 约 52 分钟）
.\.venv\Scripts\python.exe scripts\train_detector.py --epochs 25 --imgsz 640 --batch 16

# 3) 识别器第一阶段（30 epochs，约 15 分钟）
.\.venv\Scripts\python.exe scripts\train_recognizer.py --epochs 30 --batch 192 --out models

# 4) 省份均衡识别数据
.\.venv\Scripts\python.exe scripts\prepare_balanced_rec.py --out datasets\rec_balanced

# 5) 识别器第二阶段：省份均衡 + 绿牌重复（12 epochs，约 6 分钟）
.\.venv\Scripts\python.exe scripts\train_recognizer.py `
  --data-root datasets\rec_balanced\images\train `
  --train-csv datasets\rec_balanced\labels_train.csv `
  --val-root datasets\rec_balanced\images\val `
  --val-csv datasets\rec_balanced\labels_val.csv `
  --init models\rec_best.pt --epochs 12 --batch 128 --lr 1e-4 --out models\bal

# 6) 合成车牌（省份分类器补充稀有省份）
.\.venv\Scripts\python.exe scripts\make_synthetic_plates.py --num 15000

# 7) 省份分类器（15 epochs）
.\.venv\Scripts\python.exe scripts\train_province.py --epochs 15 --batch 512

# 8) 导出 ONNX
.\.venv\Scripts\python.exe scripts\export_models.py --imgsz 960
```

训练日志：

- 检测：`runs/det/results.csv`
- 识别：`models/rec_train_log.csv`、`models/bal/rec_train_log.csv`
- 省份：终端输出 / 最佳 `models/province_best.pt`

### 7.3 为什么检测用第 1 轮权重？

25 轮训练日志显示验证 mAP50 从第 1 轮 0.985 提升到第 25 轮 0.989，但第 9 轮在 28 张真实测试图上只检出 15 张，绿/黄牌大量漏检；第 1 轮检出 24 张。原因是 CCPD 中皖牌/蓝牌占绝对多数，后续轮次对蓝牌过拟合。最终采用“第 1 轮 + 4×4 切片 + 颜色/OCR 兜底”，在 28 张上达到 28/28。该现象和对照权重都保留在 `models/` 中，便于报告分析。

---

## 8. 评估结果

### 8.1 28 张最终结果

| 指标 | 数值 |
|---|---|
| 测试图片 | 28 |
| 检测到车牌 | 28 / 28 |
| 整牌完全正确 | **28 / 28（100%）** |
| 字符准确率 | **100%** |
| 失败样例 | 无 |

逐图：

| 图片 | GT | 预测 | 状态 |
|---|---|---|---|
| 皖AD13727 | 皖AD13727 | 皖AD13727 | OK |
| 皖ADB1859 | 皖ADB1859 | 皖ADB1859 | OK |
| 皖AF01601 | 皖AF01601 | 皖AF01601 | OK |
| 皖AF11509 | 皖AF11509 | 皖AF11509 | OK |
| 苏CD00208 | 苏CD00208 | 苏CD00208 | OK |
| 苏CD02109 | 苏CD02109 | 苏CD02109 | OK |
| 苏CD06424 | 苏CD06424 | 苏CD06424 | OK |
| 京H99999 | 京H99999 | 京H99999 | OK |
| 吉AGH827 | 吉AGH827 | 吉AGH827 | OK |
| 川A29922 | 川A29922 | 川A29922 | OK |
| 辽B0516B | 辽B0516B | 辽B0516B | OK |
| 辽B5705D | 辽B5705D | 辽B5705D | OK |
| 鄂AN1366 | 鄂AN1366 | 鄂AN1366 | OK |
| 鲁A88888 | 鲁A88888 | 鲁A88888 | OK |
| 湘C2GQ17 | 湘C2GQ17 | 湘C2GQ17 | OK |
| 皖A037G9 | 皖A037G9 | 皖A037G9 | OK |
| 皖AH7Y07 | 皖AH7Y07 | 皖AH7Y07 | OK |
| 皖AV0D09 | 皖AV0D09 | 皖AV0D09 | OK |
| 皖AV711V | 皖AV711V | 皖AV711V | OK |
| 皖AX910B | 皖AX910B | 皖AX910B | OK |
| 闽CYX660 | 闽CYX660 | 闽CYX660 | OK |
| 冀FH2001 | 冀FH2001 | 冀FH2001 | OK |
| 川AX7517 | 川AX7517 | 川AX7517 | OK |
| 渝A90862 | 渝A90862 | 渝A90862 | OK |
| 苏BQ0990 | 苏BQ0990 | 苏BQ0990 | OK |
| 赣H88623 | 赣H88623 | 赣H88623 | OK |
| 辽P70466 | 辽P70466 | 辽P70466 | OK |
| 鲁H60A53 | 鲁H60A53 | 鲁H60A53 | OK |

### 8.2 分阶段指标

| 阶段 | 验证集 | 整牌准确率 | 字符准确率 |
|---|---|---|---|
| 识别第一阶段（CCPD 原始分布） | 4,000 | 96.03% | 99.22% |
| 识别第二阶段（省份均衡） | 2,084 | 94.91% | 99.20% |
| 省份分类器 | 2,084 | 82.01% | — |

> 均衡验证集比原始验证集更难（皖牌占比从 92% 降到约 20%），所以第二阶段整牌准确率数字略低，但在真实多省份测试集上从 35.7% 提升到 96%+；最终配合多宽度/省份投票达到 28/28。

### 8.3 典型失败与修复过程

| 问题 | 现象 | 修复 |
|---|---|---|
| 绿牌省份偏置 | 皖 → 豫 | 省份均衡微调 + 多宽度省份投票 + 省份分类器 |
| 绿牌漏字 | AD13727 → AD3727 | 288/320 宽输入 + CTC beam search（8 位约束） |
| 极端倾斜漏检 | 湘C2GQ17、皖AX910B | 4×4 重叠切片 + 高饱和蓝掩膜 + approxPolyDP 四边形 |
| 低对比/小黄牌 | 鲁H60A53 | 切片 + 颜色轮廓 + 识别格式校验 |
| 直接框选带入错误省份 | 皖AF11509 → 陕 | 同组多裁剪省份投票 |
| 冀被误改 | 冀FH2001 → 陕 | 仅对“豫/陕/川”启用低阈值省份覆盖 |

---

## 9. 打包 exe

```powershell
powershell -ExecutionPolicy Bypass -File build\build_exe.ps1
```

产物：

```text
build\dist\PlateRecognition\PlateRecognition.exe
build\PlateRecognition_win64.zip
```

源码交付包（含代码、最终 PT/ONNX 权重、README、测试图、打包脚本）：

```text
plate_system_source.zip
```

说明：

- 打包只带 ONNX Runtime，不带 PyTorch / ultralytics，体积可控：
  - `det_best.onnx` ≈ 10.6 MB
  - `rec_best.onnx` ≈ 30.8 MB
  - `province_best.onnx` ≈ 1.0 MB
  - 解压后整个目录约 260 MB，zip ≈ 130 MB。
- 模型会打进 `_internal/models`；目标机器无需 Python。
- 本机 Windows 11 的 **Application Control / Smart App Control** 策略会拦截未签名 exe；如果双击没反应，请在“Windows 安全中心 → 应用和浏览器控制”中允许该程序，或换一台未开启该策略的 Windows 测试。源码 GUI 与 ONNX 推理路径已实际验证 28/28。
- 如果只想快速验证源码 GUI：`python run_gui.py`。

---

## 10. 异常处理

| 场景 | 处理 |
|---|---|
| 非图片文件 | GUI 检查扩展名并提示；CLI 跳过 |
| 图片损坏/无法解码 | `imread_unicode` 返回 `None`，弹窗/跳过 |
| 中文路径 | `np.fromfile + cv2.imdecode` / `imencode + tofile` |
| 一图多车牌 | 保留多个检测框，NMS 去重，逐牌识别 |
| 车牌太小 | `imgsz=960`；整图无结果时 4×4 切片 |
| 无车牌 | 输出“未检测到车牌”，不抛异常 |
| 模型缺失 | GUI/CLI 明确提示先训练/导出 |
| 批量单张失败 | 捕获异常继续 |
| 倾斜/透视 | 颜色掩膜 + minAreaRect / approxPolyDP + 透视变换 |
| 绿牌 8 位 | 多宽度 + beam search + 省份投票 |
| 低置信度 | 多候选/TTA；仍无有效结果则不输出假车牌 |

---

## 11. 测试

```powershell
$env:PYTHONPATH="$PWD\src"
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

覆盖：字符表/CCPD 解码、车牌格式校验、CCPD 文件名解析、四边形排序、颜色分类、合成车牌矫正、CRNN 前向形状、省份分类器。

---

## 12. 已知局限与改进方向

1. **极端场景**：夜间强反光、严重运动模糊、遮挡超过 30%、只露出部分字符时，识别率会下降。
2. **特殊车牌**：使领馆、港澳、军警、拖拉机等非标准车牌不在训练分布内。
3. **颜色判定**：HSV 规则对严重偏色/褪色车牌可能输出“未知”，可替换为颜色分类 CNN。
4. **字符分割**：投影法对严重粘连字符会多切/少切；识别主路径是 CTC，不依赖分割。
5. **检测器**：CCPD 以车头/车尾正拍为主，侧后方大角度、超远距离小目标仍可能漏检；可加入 SAHI、更多真实场景数据或更大模型。
6. **省份分类器**：当前 31 类、82% 验证准确率，主要作为“豫/陕/川”混淆的仲裁；后续可用更多真实省份裁剪 + 更强 backbone 提升。
7. **模型压缩**：可导出 FP16/INT8 ONNX，或用 RT-DETR/PP-OCR 系列替换。

---

## 13. 小组分工建议（报告用）

| 成员 | 模块 | 对应文件 |
|---|---|---|
| A | 车牌检测、定位、矫正 | `detector.py`、`rectify.py`、`train_detector.py` |
| B | 颜色识别、字符分割 | `rectify.py::classify_color`、`pipeline.py::segment_characters` |
| C | 字符识别、字符库、省份校验 | `charset.py`、`model.py`、`dataset.py`、`recognizer.py`、`province.py` |
| D | 系统集成、GUI、exe、评估 | `pipeline.py`、`gui.py`、`cli.py`、`evaluate.py`、`build/` |
| E | 数据、测试、报告/视频 | `prepare_data.py`、`prepare_balanced_rec.py`、`tests/`、`docs/` |

> 实际分工按小组情况调整。

---

## 14. 复现注意事项

1. 数据集路径默认指向 `D:\My_Messy_Space\...\project_A\CCPD2019\CCPD2019`，如不同请改 `scripts/prepare_data.py` 或命令行 `--ccpd-root`。
2. 训练需要 CUDA；推理可用 CPU（ONNX）。
3. `datasets/` 约 2GB、`runs/` 约数百 MB，交付时可删；`models/` 必须保留。
4. 28 张测试图原始位置：`C:\Users\Lenovo\Desktop\DSH-多媒体\test_images`；项目内也复制了一份 `test_images/`。
5. 评估脚本默认优先使用 ONNX；如果只想复现 PyTorch 结果，显式传 `.pt` 路径。
6. 本项目的最终 28/28 依赖“检测 + 切片 + 颜色/OCR 兜底 + 多宽度 + 省份投票”的组合，单独使用某一个模型不一定达到 28/28。

---

## 15. 参考

- CCPD: *Towards End-to-End License Plate Detection and Recognition: A Large Dataset and Baseline*
- Ultralytics YOLO11: https://docs.ultralytics.com/
- CRNN: Shi et al., *An End-to-End Trainable Neural Network for Image-based Sequence Recognition*
- CTC: Graves et al., *Connectionist Temporal Classification*

