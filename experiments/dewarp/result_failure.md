# 展平失败案例记录

本文件由 `experiments/dewarp/run_visualize.py` 自动生成；合成案例固定随机种子 `SEED = 20261216`，在脚本内确定性生成，不向 `data/` 提交图片。输入与对比图保存在 `experiments/dewarp/out_viz/`，该目录下的 PNG 已被 `.gitignore` 忽略。

## 结果总表

| 案例 | 失败类型 | 方法 | success | 耗时 (ms) | message |
|---|---|---|---|---|---|
| `fold_crease` | 折叠/折痕 | `traditional` | True | 39.53 | ok: 9 text lines, degree=3, max_shift=40.77px |
| `fold_crease` | 折叠/折痕 | `model` | True | 82.12 | ok: model=uvdoc-grid shrink=1 output=800x1000 valid_ratio=1.000 |
| `severe_occlusion` | 严重遮挡 | `traditional` | False | 9.60 | 检测到的文字行不足：1 < 3，无法估计弯曲趋势 |
| `severe_occlusion` | 严重遮挡 | `model` | True | 81.81 | ok: model=uvdoc-grid shrink=1 output=800x1000 valid_ratio=1.000 |
| `insufficient_texture` | 纹理不足 | `traditional` | False | 9.18 | 检测到的文字行不足：1 < 3，无法估计弯曲趋势 |
| `insufficient_texture` | 纹理不足 | `model` | True | 88.08 | ok: model=uvdoc-grid shrink=1 output=800x1000 valid_ratio=1.000 |

## 案例构造

- `fold_crease`（折叠/折痕，种子 `20261216`，输入 1000×800）：高 1000 × 宽 800 的合成文字页（9 行印刷文字），沿 x≈53% 处竖直折痕，右半页相对左半页纵向错位 24px，折痕附近叠加暗带阴影与高光折线。
- `severe_occlusion`（严重遮挡，种子 `20261217`，输入 1000×800）：高 1000 × 宽 800 的合成文字页（9 行印刷文字），中央覆盖近黑色大矩形（x 12%–88%，y 17%–86%），遮住第 2–9 行文字，只留顶部 1 行完整文字。
- `insufficient_texture`（纹理不足，种子 `20261218`，输入 1000×800）：高 1000 × 宽 800 的近乎空白合成纸面：轻微亮度梯度 + 固定种子噪声，只有一个很淡的短词，缺少可检测的文字行纹理。

## 各方法输出与诊断

- `fold_crease` / `traditional`：成功，耗时 39.53 ms（墙钟 39.55 ms），message：`ok: 9 text lines, degree=3, max_shift=40.77px`；诊断：detected_text_lines=9，curve_degree=3，max_abs_shift_px=40.77485623899805，shift_clamped=False，valid_ratio=0.98924875
- `fold_crease` / `model`：成功，耗时 82.12 ms（墙钟 82.42 ms），message：`ok: model=uvdoc-grid shrink=1 output=800x1000 valid_ratio=1.000`；诊断：valid_ratio=1.0，grid_warp_mean=0.05305589362978935，shrink=1.0，model_load_ms=0.0
- `severe_occlusion` / `traditional`：失败，耗时 9.60 ms（墙钟 10.00 ms），message：`检测到的文字行不足：1 < 3，无法估计弯曲趋势`；诊断：detected_text_lines=1
- `severe_occlusion` / `model`：成功，耗时 81.81 ms（墙钟 82.15 ms），message：`ok: model=uvdoc-grid shrink=1 output=800x1000 valid_ratio=1.000`；诊断：valid_ratio=1.0，grid_warp_mean=0.06965775787830353，shrink=1.0，model_load_ms=0.0
- `insufficient_texture` / `traditional`：失败，耗时 9.18 ms（墙钟 9.21 ms），message：`检测到的文字行不足：1 < 3，无法估计弯曲趋势`；诊断：detected_text_lines=1
- `insufficient_texture` / `model`：成功，耗时 88.08 ms（墙钟 88.42 ms），message：`ok: model=uvdoc-grid shrink=1 output=800x1000 valid_ratio=1.000`；诊断：valid_ratio=1.0，grid_warp_mean=0.08088225871324539，shrink=1.0，model_load_ms=0.0

## 如何解读

- `success=True` 只表示算法返回了满足契约的图像/网格，不等于视觉上展平正确：传统方法在检测到足够文字行时仍可能拟合到折痕/遮挡造成的异常基线；UVDoc 在内容稀少时也会输出网格（除非权重、依赖或推理出错）。
- `success=False` 时 `image` 为 `None`，message 给出拒识原因，没有伪造输出。
- 耗时列是 `DewarpResult.elapsed_ms`，墙钟时间包含调用开销，均按实测记录；模型首次调用包含 onnxruntime 会话加载，后续复用缓存。
- 合成案例的输入与对比图保存在 `experiments/dewarp/out_viz/`，文件名以 `failure_` 开头。
