# 模型文件说明

| 文件 | 说明 | 用途 |
|---|---|---|
| `det_best.pt` | YOLO11n，CCPD 第 1 轮权重（最终采用） | PyTorch 检测 |
| `det_best.onnx` | 同上，固定输入 640×640 | ONNX/CPU、exe |
| `rec_best.pt` | CRNN+CTC，省份均衡微调后的最终识别模型 | PyTorch 识别 |
| `rec_best.onnx` | 同上，输入 1×1×48×W（W 动态 192/288/320） | ONNX/CPU、exe |
| `province_best.pt` | 31 类省份分类器 | PyTorch 省份校验 |
| `province_best.onnx` | 同上，输入 1×1×48×48 | ONNX/CPU、exe |
| `det_ccpd25.pt` | CCPD 第 25 轮检测权重（对照，mAP 更高但绿/黄牌召回差） | 仅实验对照 |
| `rec_base_ccpd.pt` | 未做省份均衡的基线识别模型（96.0% CCPD val） | 仅实验对照 |
| `bal/rec_best.pt` | 省份均衡识别模型（最终 `rec_best.pt` 来源） | 训练产物 |
| `rec_epoch*.pt` | 识别训练过程快照 | 可删 |

> 最终 28/28 使用的是 `det_best.onnx`/`det_best.pt`（epoch 1）+ `rec_best`（均衡）+ `province_best` 的组合；单独使用 `det_ccpd25.pt` 会明显漏检绿/黄牌。
