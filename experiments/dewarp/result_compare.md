# 曲面展平四路对比实验结果（E01）

本文件由 `experiments/dewarp/run_compare.py` 自动生成；合成真值图固定随机种子 `SEED = 20261216`，在脚本内确定性生成，不向 `data/` 提交图片。所有数值为本次实测结果，未编造。

## 实验环境与口径

- 平台：`Windows-11-10.0.26200-SP0`，`AMD64`，CPU：`Intel64 Family 6 Model 183 Stepping 1, GenuineIntel`，逻辑核心数 20
- 版本：Python `3.13.0`，OpenCV `5.1.0`，NumPy `2.5.5`，onnxruntime `1.32.0`
- 模型权重存在：`True`
- 输入分辨率：沿用 app.scan_one 口径：core.scan.load_and_resize(path, width=1440, color=True) 长边封顶 1440 px、不放大；真图长边封顶 1440 px，合成图尺寸 1080×1440（宽×高）
- 耗时：耗时均为墙钟毫秒，每路重复 5 次取中位数（summarize_times）；模型首次加载单独在预热调用中记录一次（model_first_load，墙钟含 onnxruntime 懒导入与会话加载，diagnostics.model_load_ms 仅会话加载），之后 5 次重复均为 onnxruntime 会话缓存命中，因此表中模型耗时不包含首次加载。
- 模型首次加载预热：图片 `1_grid.jpg`，墙钟 2441.91 ms（含 onnxruntime 懒导入），诊断 model_load_ms=128.82 ms（仅会话加载），session_cached=False，success=True
- 直线度口径：直线度定义复用 evaluation.dewarp_metrics.lines_straightness（PCA/总体最小二乘拟合后的垂直距离 RMS / 输出图高度）；真图无人工基线真值，一律 N/A；合成图用脚本已知真值点并映射到各方法输出。
- CER 口径：当前环境无 OCR 引擎和人工参考文本，所有行 CER 写 N/A；接口保留在 _cer_or_na / evaluation.dewarp_metrics.compute_cer，具备参考文本与识别文本后可直接计算。

## 真图结果（data/raw 六张）

| 图片 | 方法 | success | 输出尺寸 (宽×高) | valid_ratio | 中位耗时 (ms) | message / 失败归因 |
|---|---|---|---|---|---|---|
| `1_grid.jpg` | A 原图 | True | 1080×1440 | 1.000 | 0.00 | ok: 原图直通（未处理） |
| `1_grid.jpg` | B 平面透视校正 | False | — | — | 47.69 | 原图拒识：quad.detect_page status=insufficient（detect_page 未检测到有效纸张四角（status=insufficient，既有拒识情况）） |
| `1_grid.jpg` | C 传统展平 | True | 1080×1440 | 0.944 | 96.67 | ok: 8 text lines, degree=3, max_shift=503.65px |
| `1_grid.jpg` | D 模型展平 shrink=1.0 | True | 1080×1440 | 1.000 | 140.51 | ok: model=uvdoc-grid shrink=1 output=1080x1440 valid_ratio=1.000 |
| `1_grid.jpg` | D 模型展平 shrink=1.12 | True | 1080×1440 | 0.970 | 128.68 | ok: model=uvdoc-grid shrink=1.12 output=1080x1440 valid_ratio=0.970 |
| `1_shadow.jpg` | A 原图 | True | 1080×1440 | 1.000 | 0.00 | ok: 原图直通（未处理） |
| `1_shadow.jpg` | B 平面透视校正 | True | 938×1211 | 1.000 | 48.38 | ok: detect_page + scan.warp |
| `1_shadow.jpg` | C 传统展平 | True | 1080×1440 | 0.996 | 101.55 | ok: 37 text lines, degree=3, max_shift=79.39px |
| `1_shadow.jpg` | D 模型展平 shrink=1.0 | True | 1080×1440 | 1.000 | 125.85 | ok: model=uvdoc-grid shrink=1 output=1080x1440 valid_ratio=1.000 |
| `1_shadow.jpg` | D 模型展平 shrink=1.12 | True | 1080×1440 | 0.975 | 135.32 | ok: model=uvdoc-grid shrink=1.12 output=1080x1440 valid_ratio=0.975 |
| `1_shant.jpg` | A 原图 | True | 1440×1080 | 1.000 | 0.00 | ok: 原图直通（未处理） |
| `1_shant.jpg` | B 平面透视校正 | True | 1356×786 | 1.000 | 53.99 | ok: detect_page + scan.warp |
| `1_shant.jpg` | C 传统展平 | True | 1440×1080 | 0.924 | 105.31 | ok: 28 text lines, degree=3, max_shift=191.57px |
| `1_shant.jpg` | D 模型展平 shrink=1.0 | True | 1440×1080 | 1.000 | 131.49 | ok: model=uvdoc-grid shrink=1 output=1440x1080 valid_ratio=1.000 |
| `1_shant.jpg` | D 模型展平 shrink=1.12 | True | 1440×1080 | 0.992 | 118.18 | ok: model=uvdoc-grid shrink=1.12 output=1440x1080 valid_ratio=0.992 |
| `1_shant_avg_light.jpg` | A 原图 | True | 1440×1080 | 1.000 | 0.00 | ok: 原图直通（未处理） |
| `1_shant_avg_light.jpg` | B 平面透视校正 | True | 856×585 | 1.000 | 41.65 | ok: detect_page + scan.warp |
| `1_shant_avg_light.jpg` | C 传统展平 | True | 1440×1080 | 0.999 | 107.60 | ok: 97 text lines, degree=3, max_shift=40.03px |
| `1_shant_avg_light.jpg` | D 模型展平 shrink=1.0 | True | 1440×1080 | 1.000 | 120.67 | ok: model=uvdoc-grid shrink=1 output=1440x1080 valid_ratio=1.000 |
| `1_shant_avg_light.jpg` | D 模型展平 shrink=1.12 | True | 1440×1080 | 0.912 | 115.83 | ok: model=uvdoc-grid shrink=1.12 output=1440x1080 valid_ratio=0.912 |
| `20261117-2034_raw.jpg` | A 原图 | True | 1080×1440 | 1.000 | 0.00 | ok: 原图直通（未处理） |
| `20261117-2034_raw.jpg` | B 平面透视校正 | True | 882×1011 | 1.000 | 39.36 | ok: detect_page + scan.warp |
| `20261117-2034_raw.jpg` | C 传统展平 | True | 1080×1440 | 0.993 | 78.03 | ok: 20 text lines, degree=3, max_shift=58.20px |
| `20261117-2034_raw.jpg` | D 模型展平 shrink=1.0 | True | 1080×1440 | 1.000 | 109.13 | ok: model=uvdoc-grid shrink=1 output=1080x1440 valid_ratio=1.000 |
| `20261117-2034_raw.jpg` | D 模型展平 shrink=1.12 | True | 1080×1440 | 0.975 | 112.54 | ok: model=uvdoc-grid shrink=1.12 output=1080x1440 valid_ratio=0.975 |
| `2_pair_lite.jpg` | A 原图 | True | 1440×1080 | 1.000 | 0.00 | ok: 原图直通（未处理） |
| `2_pair_lite.jpg` | B 平面透视校正 | True | 1308×910 | 1.000 | 46.98 | ok: detect_page + scan.warp |
| `2_pair_lite.jpg` | C 传统展平 | True | 1440×1080 | 0.995 | 79.63 | ok: 29 text lines, degree=3, max_shift=13.51px |
| `2_pair_lite.jpg` | D 模型展平 shrink=1.0 | True | 1440×1080 | 1.000 | 112.20 | ok: model=uvdoc-grid shrink=1 output=1440x1080 valid_ratio=1.000 |
| `2_pair_lite.jpg` | D 模型展平 shrink=1.12 | True | 1440×1080 | 0.960 | 115.05 | ok: model=uvdoc-grid shrink=1.12 output=1440x1080 valid_ratio=0.960 |

真图直线度与 CER 均为 N/A：真图没有人工标注基线真值（不用算法自检线条冒充），且当前环境没有 OCR 引擎与人工参考文本。

## 合成真值图结果

`synth_curl`：1080×1440 纸面合成图：平直文字行经已知纵向位移场 shift(x,y)=34*sin(pi*u)*(0.78+0.44*v)*fade_y 前向映射后生成弯曲输入，四边位移为 0（fade 在页面上下 5% 过渡），再叠加固定种子亮度梯度与噪声；真值基线点 = 平直基线上的 21 个采样点经同一前向位移得到，位于输入图像素坐标。

| 方法 | success | 输出尺寸 (宽×高) | valid_ratio | 中位耗时 (ms) | 直线度 (RMS/高) | message |
|---|---|---|---|---|---|---|
| A 原图 | True | 1080×1440 | 1.000 | 0.00 | 0.005868 (10/10 行, 210/210 点) | ok: 原图直通（未处理） |
| B 平面透视校正 | True | 880×1160 | 1.000 | 43.06 | 0.007276 (10/10 行, 210/210 点) | ok: detect_page + scan.warp |
| C 传统展平 | True | 1080×1440 | 0.991 | 70.50 | 0.000268 (10/10 行, 210/210 点) | ok: 10 text lines, degree=3, max_shift=70.15px |
| D 模型展平 shrink=1.0 | True | 1080×1440 | 1.000 | 109.28 | 0.003358 (10/10 行, 210/210 点) | ok: model=uvdoc-grid shrink=1 output=1080x1440 valid_ratio=1.000 |
| D 模型展平 shrink=1.12 | True | 1080×1440 | 1.000 | 113.40 | 0.003113 (10/10 行, 210/210 点) | ok: model=uvdoc-grid shrink=1.12 output=1080x1440 valid_ratio=1.000 |

### 合成图真值点映射说明

- A 原图：A 原图直通：输入坐标恒等映射；输出高 1440 px，有效行 10/10，映射点 210/210，mean=0.005868
- B 平面透视校正：B 透视校正：用 scan.warp 返回的输入→输出单应矩阵 H 做 perspectiveTransform；输出高 1160 px，有效行 10/10，映射点 210/210，mean=0.007276
- C 传统展平：C/D 展平：对每行真值输入点求解 grid(x_out, y_out)=(x_in, y_in) （输出→输入反向网格的 Newton+双线性数值反演），得到输出坐标；反演最大残差 0.0009766 px；输出高 1440 px，有效行 10/10，映射点 210/210，mean=0.000268
- D 模型展平 shrink=1.0：C/D 展平：对每行真值输入点求解 grid(x_out, y_out)=(x_in, y_in) （输出→输入反向网格的 Newton+双线性数值反演），得到输出坐标；反演最大残差 0.0007671 px；输出高 1440 px，有效行 10/10，映射点 210/210，mean=0.003358
- D 模型展平 shrink=1.12：C/D 展平：对每行真值输入点求解 grid(x_out, y_out)=(x_in, y_in) （输出→输入反向网格的 Newton+双线性数值反演），得到输出坐标；反演最大残差 0.0009992 px；输出高 1440 px，有效行 10/10，映射点 210/210，mean=0.003113

## 失败样本归因

- `1_grid.jpg` / B 平面透视校正：原图拒识：quad.detect_page status=insufficient（detect_page 未检测到有效纸张四角（status=insufficient，既有拒识情况））

## 耗时样本与诊断补充

表中耗时均为每路 5 次重复的墙钟中位数（ms）。下表给出每张图各路 5 次样本，便于查看波动。

| 图片 | 方法 | 5 次样本 (ms) | 中位/均值 |
|---|---|---|---|
| `1_grid.jpg` | A 原图 | 0.00, 0.00, 0.00, 0.00, 0.00 | 0.00 / 0.00 |
| `1_grid.jpg` | B 平面透视校正 | 66.59, 43.33, 44.19, 47.69, 48.32 | 47.69 / 50.02 |
| `1_grid.jpg` | C 传统展平 | 97.16, 96.34, 94.80, 99.32, 96.67 | 96.67 / 96.86 |
| `1_grid.jpg` | D 模型展平 shrink=1.0 | 141.32, 140.51, 144.98, 138.81, 132.56 | 140.51 / 139.64 |
| `1_grid.jpg` | D 模型展平 shrink=1.12 | 129.87, 119.04, 137.76, 128.68, 124.61 | 128.68 / 127.99 |
| `1_shadow.jpg` | A 原图 | 0.00, 0.00, 0.00, 0.00, 0.00 | 0.00 / 0.00 |
| `1_shadow.jpg` | B 平面透视校正 | 46.14, 54.68, 54.70, 47.26, 48.38 | 48.38 / 50.23 |
| `1_shadow.jpg` | C 传统展平 | 107.59, 95.41, 101.55, 108.36, 91.99 | 101.55 / 100.98 |
| `1_shadow.jpg` | D 模型展平 shrink=1.0 | 137.17, 110.87, 118.91, 125.85, 141.48 | 125.85 / 126.86 |
| `1_shadow.jpg` | D 模型展平 shrink=1.12 | 137.97, 135.32, 133.70, 143.25, 115.88 | 135.32 / 133.22 |
| `1_shant.jpg` | A 原图 | 0.00, 0.00, 0.00, 0.00, 0.00 | 0.00 / 0.00 |
| `1_shant.jpg` | B 平面透视校正 | 52.43, 58.55, 56.33, 53.99, 52.94 | 53.99 / 54.85 |
| `1_shant.jpg` | C 传统展平 | 109.68, 105.31, 116.54, 92.27, 87.99 | 105.31 / 102.36 |
| `1_shant.jpg` | D 模型展平 shrink=1.0 | 123.23, 142.84, 131.49, 140.84, 125.04 | 131.49 / 132.69 |
| `1_shant.jpg` | D 模型展平 shrink=1.12 | 119.85, 118.18, 111.72, 112.54, 120.55 | 118.18 / 116.57 |
| `1_shant_avg_light.jpg` | A 原图 | 0.00, 0.00, 0.00, 0.00, 0.00 | 0.00 / 0.00 |
| `1_shant_avg_light.jpg` | B 平面透视校正 | 40.56, 44.78, 38.83, 41.65, 47.03 | 41.65 / 42.57 |
| `1_shant_avg_light.jpg` | C 传统展平 | 107.59, 114.49, 107.60, 109.21, 94.90 | 107.60 / 106.76 |
| `1_shant_avg_light.jpg` | D 模型展平 shrink=1.0 | 120.67, 110.93, 116.45, 122.40, 121.56 | 120.67 / 118.40 |
| `1_shant_avg_light.jpg` | D 模型展平 shrink=1.12 | 123.41, 121.83, 115.83, 113.53, 108.07 | 115.83 / 116.54 |
| `20261117-2034_raw.jpg` | A 原图 | 0.00, 0.00, 0.00, 0.00, 0.00 | 0.00 / 0.00 |
| `20261117-2034_raw.jpg` | B 平面透视校正 | 38.59, 40.05, 42.29, 39.36, 37.15 | 39.36 / 39.49 |
| `20261117-2034_raw.jpg` | C 传统展平 | 84.20, 78.03, 72.04, 75.86, 78.56 | 78.03 / 77.74 |
| `20261117-2034_raw.jpg` | D 模型展平 shrink=1.0 | 109.14, 107.86, 112.91, 116.48, 107.23 | 109.13 / 110.72 |
| `20261117-2034_raw.jpg` | D 模型展平 shrink=1.12 | 114.22, 112.54, 106.53, 115.66, 105.39 | 112.54 / 110.87 |
| `2_pair_lite.jpg` | A 原图 | 0.01, 0.00, 0.00, 0.00, 0.00 | 0.00 / 0.00 |
| `2_pair_lite.jpg` | B 平面透视校正 | 51.22, 45.06, 44.42, 49.46, 46.98 | 46.98 / 47.43 |
| `2_pair_lite.jpg` | C 传统展平 | 79.63, 84.10, 81.50, 78.17, 77.35 | 79.63 / 80.15 |
| `2_pair_lite.jpg` | D 模型展平 shrink=1.0 | 121.67, 110.64, 128.01, 111.23, 112.20 | 112.20 / 116.75 |
| `2_pair_lite.jpg` | D 模型展平 shrink=1.12 | 111.24, 115.28, 115.05, 130.66, 114.02 | 115.05 / 117.25 |
| `synth_curl` | A 原图 | 0.00, 0.00, 0.00, 0.00, 0.00 | 0.00 / 0.00 |
| `synth_curl` | B 平面透视校正 | 44.93, 43.53, 40.16, 37.66, 43.06 | 43.06 / 41.87 |
| `synth_curl` | C 传统展平 | 80.50, 75.59, 65.79, 70.50, 66.51 | 70.50 / 71.78 |
| `synth_curl` | D 模型展平 shrink=1.0 | 121.86, 107.72, 109.28, 108.78, 110.67 | 109.28 / 111.66 |
| `synth_curl` | D 模型展平 shrink=1.12 | 104.29, 113.40, 107.55, 116.39, 119.82 | 113.40 / 112.29 |

## 已知局限

- 传统展平（C）只估计纵向位移场，不做横向非线性拉伸；文字行少于 3 行时直接失败。
- 模型展平（D）默认 `shrink=1.0` 忠实模型输出，可能把纸边推到画框外；`shrink=1.12` 可外扩采样范围保住纸边，代价是边缘拉伸。
- 合成图是受控的纵向位移场，不是真实纸张弯曲模型；其直线度只反映真值基线的几何拉直程度，不代表阅读效果或 OCR 准确率。
- 真图没有人工基线真值与 OCR 参考文本，直线度和 CER 均为 N/A，未用自检线条或编造数字替代。
- 耗时受机器负载影响；模型耗时为 onnxruntime 会话缓存命中后的稳态值，首次加载耗时见上方单列记录。
