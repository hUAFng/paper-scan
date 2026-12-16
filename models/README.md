# models/ —— 模型权重存放约定与核验结论

V0 阶段这里**没有**权重文件，目录先立规矩，免得后期各自往不同位置塞。
第 8 点做完后，这里补上了实际核验过的结论（见下方「已核验」）。

## 为什么单独建目录

- 权重通常 10 MB – 1 GB，不适合跟着仓库走（§10 第 8 条：排除不必要的大文件）。
- 但「用了哪个模型、哪个版本、什么许可」必须写清楚，否则实验结果无法复现，也没法回答「这能商用吗」（§10 第 4 条）。

## 约定

| 位置 | 用途 | 进仓库 |
|---|---|---|
| `models/` 下的 `*.onnx` / `*.pt` / `*.pth` / `*.pkl` | 实际权重 | 否，`.gitignore` 已排除 |
| `models/<name>/README.md` | 来源链接、版本、许可、输入输出规格、校验和 | **是** |
| `models/README.md`（本文件） | 总约定与核验结论 | 是 |

权重文件放谁都行（本地磁盘、网盘、对象存储），只要 README 里写清下载地址与 sha256。

## 已核验（2026-12，第 8 点）

### UVDoc —— 采用，许可允许商用

| 项 | 值 |
|---|---|
| 论文 | UVDoc: Neural Grid-based Document Unwarping（SIGGRAPH Asia 2023, ETH Zürich） |
| 原始仓库 | https://github.com/tanguymagne/UVDoc |
| 原始许可 | **MIT**（仓库根目录有 LICENSE，2023 Tanguy MAGNE） |
| 我们实际用的权重 | `models/uvdoc-grid/`，来自 https://huggingface.co/fredcallagan/uvdoc-grid-onnx |
| 该导出的许可 | **Apache-2.0**（同一作者权重的重新导出，未重新训练） |
| 体积 | `UVDoc_grid.onnx` 237 KB + `UVDoc_grid.onnx.data` 31.6 MB（外部数据格式，两文件必须同目录） |
| 推理依赖 | `onnxruntime`（已在 `pyproject.toml` 的 `dewarp` 组） |
| 输入 | `(1, 3, 720, 496)`，RGB，`[0,1]` 归一化，NCHW |
| 输出 | `(1, 2, 45, 31)` 坐标网格，`[-1,1]`，用 `cv2.remap` 对**原分辨率**图采样 |
| CPU 单页耗时 | 0.08 s（本机，另加传统校正 0.25–0.40 s） |

为什么选「网格版」而不是「图像版」：图像版只输出 488x712 的成品图，放大回原尺寸后笔画发软；
网格版输出坐标，采样作用在原图上，细节不丢。两者都实测过，结论见 `experiments/uvdoc/README.md`。

下载（在项目根目录执行，全程落在 E 盘的 `models/` 内）：

```bash
mkdir -p models/uvdoc-grid
cd models/uvdoc-grid
base=https://huggingface.co/fredcallagan/uvdoc-grid-onnx/resolve/main
curl -sSL -O $base/UVDoc_grid.onnx
curl -sSL -O $base/UVDoc_grid.onnx.data
curl -sSL -O $base/LICENSE
```

### DocTr —— 排除

仓库里**没有** LICENSE 文件，README 末尾写明 "For commercial usage, please contact ..."。
学术用途可用，商用需作者书面授权。既然项目要回答「能不能商用」，这条路直接排除，不再评估。

### YOLO 系列 —— 暂不采用

AGPL 系许可对分发方式有传染性要求，商用风险比前两个大。若将来要用，先谈许可再谈集成。

## 交付前必须回答

1. 权重从哪来，能不能再分发 —— 见上表；UVDoc 可再分发（MIT / Apache-2.0，保留版权声明）。
2. 推理依赖 —— `onnxruntime`，当前实测 1.32.0。
3. CPU 单页耗时 —— 0.08 s（网格版，仅模型；含传统流程见实验记录）。
4. 输入尺寸/归一化/颜色顺序 —— 720x496、RGB、`[0,1]`、NCHW；**与图像版的 712x488 不同，别混用。**

第 4 条一旦确定，写进 `core/contracts.py` 的 diagnostics 或单独的参数文件，不要散在代码里。
这四条参数已迁至 `core/dewarp/uvdoc.py` 顶部常量，并随每次调用写入 `DewarpResult.diagnostics`（`model_input_size` / `model_grid_size` / `runtime` 等）；`experiments/uvdoc/run_grid.py` 保留实验副本。
