# experiments/dewarp — 曲面展平实验

本目录包含两类实验：

- `run_compare.py`：E01 曲面展平四路对比实验，输出 `result_compare.json` 与 `result_compare.md`
- `run_visualize.py`：四路可视化与合成失败案例分析，输出 `result_failure.json`、`result_failure.md`
  与 `out_viz/` 目录下的 PNG（PNG 已被 `.gitignore` 忽略）

## 运行

```bash
# 汇总对比实验（两种方式等价，均可在仓库根目录执行）
.venv\Scripts\python.exe -m experiments.dewarp.run_compare
.venv\Scripts\python.exe experiments\dewarp\run_compare.py
```

依赖与前置条件：

- Python 3.13+、`opencv-python`、`numpy`；D 路模型展平还需要 `onnxruntime`（`pip install -e ".[dewarp]"`）
  和 `models/uvdoc-grid/UVDoc_grid.onnx`（及同目录的 `UVDoc_grid.onnx.data`，见 `models/README.md`）；
  权重或依赖缺失时 D 路按契约返回 `success=False` 与可解释的 message，不伪造成功
- 合成真值图只在脚本内存中确定性生成（固定随机种子，不向 `data/` 提交图片），
  脚本只写出 `result_compare.json` 和 `result_compare.md`，不写图片文件
- `data/raw` 下的六张真图按文件名排序全部参与评测

可调参数都在 `run_compare.py` 顶部常量：`WIDTH = 1440`（输入长边封顶）、`REPEATS = 5`
（每路重复次数）、`SEED = 20261216`（合成图随机种子）、`MODEL_SHRINKS = (1.0, 1.12)`
（模型两档）、以及合成图的页面矩形、文字行数、采样点数与位移幅度 `SYNTH_AMP_PX = 34.0`。

## 四路与评测口径

- **A 原图**：直通，不做处理，作为基线
- **B 平面透视校正**：`core.quad.detect_page(bgr)` 找四角 + `core.scan.warp(...)` 透视拉正；
  `detect_page` 拒识时如实记录 `success=False` 与原因
- **C 传统展平**：`dewarp_document(image, method="traditional")`，只估计纵向位移场
- **D 模型展平**：`dewarp_document(image, method="model", shrink=...)`，`shrink=1.0` 与 `shrink=1.12` 各记一组

输入分辨率统一沿用 `app.scan_one` 口径：`core.scan.load_and_resize(path, width=1440, color=True)`，
即长边封顶 1440 px、不放大；因此六张真图载入后为 1080×1440 或 1440×1080（宽×高）。
合成真值图直接按 1080×1440（宽×高）生成，长边同为 1440。

### 文字行直线度

复用 `evaluation/dewarp_metrics.py` 的 `lines_straightness`：每行基线点做正交最小二乘
（PCA / 总体最小二乘）拟合，取各点到拟合直线的垂直距离 RMS，再除以输出图高度，越小越直。

- **真图**：没有人工标注的文字行基线真值，一律写 `N/A`，不用算法自检线条冒充。
- **合成图**：脚本内已知真值基线点（平直基线上的 21 个采样点经已知纵向位移场前向映射到输入像素坐标）。
  映射到各方法输出的方式：
  - A：恒等映射（输入坐标即输出坐标）
  - B：`scan.warp(..., return_h=True)` 返回的输入→输出单应矩阵 `H`，`cv2.perspectiveTransform`
  - C/D：各方法返回的输出→输入反向网格 `grid`，用 Newton + 双线性插值数值反演求解
    `grid(x_out, y_out) = (x_in, y_in)`（本次反演最大残差 < 0.001 px，210/210 点全部映射成功）

### CER

当前环境没有 OCR 引擎，也没有人工参考文本，所有行的 CER 均写 `N/A`，不编造数字。
代码保留了接口 `_cer_or_na()`，内部复用 `evaluation.dewarp_metrics.compute_cer`；
后续接入 OCR 得到识别文本并提供参考文本后可直接计算。

### 耗时

每路每张图重复 5 次，取墙钟毫秒中位数（`evaluation.dewarp_metrics.summarize_times`），
`result_compare.md` 同时列出 5 次样本。模型首次加载单独做一次预热并用 `model_first_load`
记录：墙钟包含 `onnxruntime` 懒导入与会话加载，`diagnostics.model_load_ms` 仅计会话加载。
之后 5 次重复均为会话缓存命中，因此表中模型耗时不包含首次加载。

## 本次实测结果

以下数字来自当前 `result_compare.json` / `result_compare.md`（生成环境：Windows 11 AMD64，
CPU Intel64 Family 6 Model 183 Stepping 1，20 逻辑核心；Python 3.13.0，OpenCV 5.1.0，
NumPy 2.5.5，onnxruntime 1.32.0）。

### 合成真值图 `synth_curl`（1080×1440，种子 20261216）

| 方法 | success | 输出 (宽×高) | valid_ratio | 中位耗时 (ms) | 直线度 (RMS/高) |
|---|---|---|---|---|---|
| A 原图 | True | 1080×1440 | 1.000 | 0.00 | 0.005868 |
| B 平面透视校正 | True | 880×1160 | 1.000 | 43.06 | 0.007276 |
| C 传统展平 | True | 1080×1440 | 0.991 | 70.50 | 0.000268 |
| D 模型展平 shrink=1.0 | True | 1080×1440 | 1.000 | 109.28 | 0.003358 |
| D 模型展平 shrink=1.12 | True | 1080×1440 | 1.000 | 113.40 | 0.003113 |

### 真图 `data/raw` 六张汇总

| 方法 | 成功 | 中位耗时范围 (ms) | valid_ratio 范围 | 备注 |
|---|---|---|---|---|
| A 原图 | 6/6 | 0.00 | 1.000 | 直通基线 |
| B 平面透视校正 | 5/6 | 39.36–53.99 | 1.000 | `1_grid.jpg` 被 `detect_page` 拒识（`status=insufficient`） |
| C 传统展平 | 6/6 | 78.03–107.60 | 0.924–0.999 | 全部检测到 ≥3 条文字行并返回网格 |
| D 模型展平 shrink=1.0 | 6/6 | 109.13–140.51 | 1.000 | 模型默认档 |
| D 模型展平 shrink=1.12 | 6/6 | 112.54–135.32 | 0.912–0.992 | 外扩采样，可见 `valid_ratio` 下降 |

模型首次加载（预热图 `1_grid.jpg`）：墙钟 2441.91 ms（含 `onnxruntime` 懒导入），
`model_load_ms = 128.82 ms`，`session_cached = False`。真图直线度与 CER 均为 N/A。

### 结论（仅基于上述实测）

- 合成真值图上，A 原图基线直线度为 0.005868，B 透视校正 0.007276，未拉直非线性弯曲；
  C 传统展平降至 0.000268（约为原图残差的 1/21.9），在该受控纵向弯曲场上最接近真值基线。
- D 模型展平在合成图上优于 A（shrink=1.0 为 0.003358，shrink=1.12 为 0.003113），
  但不如 C；这是合成图采用受控纵向位移场的结果，不能外推为真实文档上的优劣排序。
- 真图六张中，B 仅在 `1_grid.jpg` 失败（`detect_page` 拒识，失败归因已写入结果文件）；
  C 与 D 两档均全部成功。真图没有人工基线真值与 OCR 参考文本，无法给出直线度和 CER 结论。
- 耗时上 B 约 39–54 ms，C 约 70–108 ms，D 两档约 109–141 ms（稳态、会话缓存命中）；
  模型首次加载相对稳态耗时明显更大，已在结果中单独记录。

## 已知局限

- 传统展平只估计纵向位移场，不做横向非线性拉伸；文字行少于 3 行时失败。
- 模型展平默认 `shrink=1.0` 忠实模型输出，可能把纸边推出画框；`shrink=1.12`
  可外扩采样范围保住纸边，但 `valid_ratio` 会下降、边缘有拉伸。
- 合成图是受控的纵向位移场（页面四边位移为 0、内部文字行弯曲），不是真实纸张弯曲模型；
  直线度只反映真值基线的几何拉直程度，不代表阅读效果或 OCR 准确率。
- 真图没有人工标注基线与 OCR 参考文本，直线度与 CER 均为 N/A，未用算法自检线条或编造数字替代。
- 耗时受机器负载影响；模型耗时为 `onnxruntime` 会话缓存命中后的稳态值。
