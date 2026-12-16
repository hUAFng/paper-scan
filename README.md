# paper-scan

手机随手拍的纸面照片 → 一张端正、干净、可读的电子图。

github: https://github.com/hUAFng/paper-scan

```
输入：斜拍、带阴影、桌面入镜、光照不均的照片
处理：自动找纸面四角 → 透视校正 → 局部白场 + 对比增强 → 锐化
输出：纸面被拉正、背景推白、笔画保住的灰度图
```

## 安装

需要 Python 3.13+。

```bash
pip install -e ".[dev]"        # 算法本身 + 测试工具（推荐先装这个）
pip install -e ".[desktop]"    # 需要弹窗看图时再装（PySide6）
```

主依赖只有 `opencv-python` 和 `numpy`；`PySide6`、推理框架、画图工具都拆成了可选的依赖组（`base` / `desktop` / `dewarp` / `web` / `eval` / `dev`，见 `pyproject.toml`）。不装 PySide6 时 `--no-gui` 照常可用。

## 干净环境复现

换一台机器时按这段走，全部落在项目目录内，不往 C 盘塞东西（第 7 点实测，2026-12）：

```bash
python -m venv .venv                                   # 虚拟环境建在项目里
export PIP_CACHE_DIR="$PWD/.cache/pip"                 # pip 下载缓存也放项目里（Windows 用 set）
.venv/Scripts/python.exe -m pip install -e ".[dev]"
```

装完应当同时满足：

| 检查 | 命令 | 期望 |
|---|---|---|
| 单元测试 | `py -m pytest` | `35 passed` |
| 找边自检 | `py -m core.quad --self-check` | 四图 IoU 全 1.0000 |
| 单张跑通 | `py -m app.cli data/raw/1_shadow.jpg --no-gui` | 退出码 0，写出 `runs/product/.../result.png` |

实测占用：`.venv` 约 294 MB，`models/` 约 31 MB（仅当装了 `dewarp` 组并下载权重时）。

**换机器 / 新人接手**：照 [`docs/环境验证清单.md`](docs/环境验证清单.md) 走一遍，
里面写了每条命令的期望输出（含 md5 指纹）、常见失败对照和结果回报模板。四条全对才叫环境就绪。

## 使用

```bash
paper-scan photo.jpg          # 单张：弹窗显示结果，可「另存为」到你选的位置
paper-scan ./photos           # 目录：只处理根下前 5 张，逐张弹窗
paper-scan photo.jpg --no-gui # 不弹窗，写到 runs/product/<文件名>/result.png

# 端到端展平入口：找边透视 → 展平 → 原有增强（不加 --dewarp 时保持原流程不变）
paper-scan photo.jpg --no-gui --dewarp traditional
paper-scan photo.jpg --no-gui --dewarp model --shrink 1.12
paper-scan ./photos --no-gui --dewarp model --all --out runs/dewarp
```

没装成命令也能直接跑：

```bash
py -m app.cli photo.jpg --no-gui
```

- 交互模式默认**不落盘**，只有点「另存为」才写文件（PNG + 同名 `.json` 记录参数与 md5）。
- 找不到可信四角时**拒识并跳过**，不会硬凑一个框交给你；此时退出码为 1。
- `--dewarp` 可选 `traditional`（文字行拟合）或 `model`（UVDoc 网格版；需 `pip install -e ".[dewarp]"` 与权重，见 `models/README.md`）。`--shrink` 仅 `model` 有效，默认 `1.0`，`>1` 外扩采样保住纸边。
- `--out DIR` 修改 `--no-gui` 的输出根目录（默认 `runs/product`）；目录输入加 `--all` 才处理全部图片。
- 展平失败（如文字行不足、权重或推理依赖缺失）按失败跳过，终端打印原因，不写假图。
- 退出码：`0` 全部成功、`1` 有跳过、`2` 用法错误。

## 结构

| 路径 | 内容 |
|---|---|
| `app/` | 命令行入口（`cli.py`）与结果窗口（`viewer.py`） |
| `core/scan.py` | 主流水线：读图 → 透视校正 → 增强 → 降噪，纯函数（数组进、数组出） |
| `core/quad.py` | 自动找边：灰度/色度双线索边图 → 直线检测 → 聚簇 → 求交 → 覆盖度打分 |
| `core/const.py` | 所有阈值与尺寸常量集中在此 |
| `core/contracts.py` | 跨模块接口契约：`DewarpResult` / `FusionResult` 及校验函数，改它要升 `CONTRACT_VERSION` |
| `core/dewarp/` | 曲面展平：传统文字行拟合 + UVDoc 网格版模型，统一走 `dewarp_document()` |
| `core/fusion/` | 多帧融合（V0 占位，接口已定） |
| `core/eval/` | 四张样图的四角真值 |
| `evaluation/` | 评测指标：锐度/白度/对比/直线度 |
| `experiments/baseline/` | 六图基线回归，产物 `result.json` + `result.md` |
| `tests/` | `pytest` 测试（契约 + 管线占位 + 指标） |
| `models/` | 模型权重约定（权重不进库，见其中 README） |
| `data/raw/` | 样图 |
| `docs/` | 项目简介、实验记录、自动找边指导、两份规划 |

协作分工、分支规则、验收门槛见 [`AGENTS.md`](AGENTS.md)；完整规划见 [`docs/PROJECT_PLAN.md`](docs/PROJECT_PLAN.md)。

## 自检

```bash
py -m pytest                     # 全部测试
py -m core.quad --self-check     # 用真值反查评测器：四张图必须全部 IoU=1.0000
py -m experiments.baseline.run_baseline   # 六图基线：找边两套 + 流水线 + 输出指标
```

## 说明

- 输出长边按纸面在原图里的真实像素决定（上限 `core/const.py` 的 `DELIVER_LONG`），不做无意义的插值放大。
- 这是传统算子实现（Canny/Hough/单应变换/局部阈值），不含学习型模型。
- 已知限制：纸面超出画面、或桌面与纸亮度几乎相同且色度差极小的时候，找边会拒识；此时请自行指定四角（`py -m core.scan <图> --corners '<json>'`）。

更多背景见 [`docs/PROJECT_PLAN.md`](docs/PROJECT_PLAN.md)；自动找边的实现细节见 `core/quad.py` 顶部说明（`py -m core.quad --help` 有全部用法）。
