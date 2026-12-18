# AGENTS.md — 协作与实现约定

纸面自动校正：手机拍的纸面照片 → 端正、干净、可读的电子图。
更完整的规范在 `docs/PROJECT_PLAN.md`，本文件只写「每天要用到的那几条」。

## 目录归属（谁能改什么）

| 路径 | 归属 | 说明 |
|---|---|---|
| `core/quad.py`、`core/scan.py`、`core/const.py`、`app/__init__.py`、`app/cli.py`、`app/viewer.py` | A | 找边、校正、增强、原有入口；B 只读不改 |
| `app/web/` | B | 六页 Gradio 网页 UI、后端适配、合成示例、评估数据及网页入口 |
| `core/contracts.py` | 共同 | 改它 = 改接口，必须先商量并升 `CONTRACT_VERSION` |
| `core/dewarp/`、`evaluation/` | A | 曲面展平与其评测 |
| `core/fusion/` | B | 多帧配准、质量评价、融合 |
| `tests/` | 各自建各自的文件 | `test_quad_*.py` / `test_fusion_*.py`，不改对方的 |
| `experiments/` | 各自建各自的 | 一次实验一个目录，含配置与结果 |
| `docs/histroy/` | 只读 | 历史记录，不再改动 |

只改自己那一栏；要动别人的，先发消息说清改哪一行、为什么。

## 环境与常用命令

Python 3.13+。

```bash
pip install -e ".[dev]"          # 算法 + pytest/ruff（不含 Qt，够跑测试和 --no-gui）
pip install -e ".[desktop]"      # 要弹窗看图时才装（PySide6）
pip install -e ".[eval]"         # 画曲线、写 notebook 时再加

py -m core.quad --self-check     # 找边评测自检：四张真值必须全 IoU=1.0000
py -m app.cli data/raw/1_shadow.jpg --no-gui   # 单张跑通
py -m app.web                                # 六页 Gradio 网页
py -m pytest                     # 全部测试
py -m pytest tests/test_contracts.py -q        # 只跑契约测试
py -m experiments.baseline.run_baseline        # 六图基线：重写 experiments/baseline/result.{json,md}
```

依赖分六组（`base` / `desktop` / `dewarp` / `web` / `eval` / `dev`，见 `pyproject.toml`）：主依赖只有 `opencv-python` 和 `numpy`，基础算法路径不加载 Qt 和推理框架。

## 接口契约

所有跨模块调用都走 `core/contracts.py`：

- `dewarp_document()` 返回 `DewarpResult`
- `fuse_documents()` 返回 `FusionResult`
- 返回值进测试前先过 `assert_dewarp_result()` / `assert_fusion_result()`
- 未实现的方法返回 `not_implemented(...)`（`message` 以 `NOT_IMPLEMENTED:` 开头），**不许返回假图**

硬约定：图像 = BGR uint8 `H×W×3`；掩膜 = `H×W` bool；网格 = `Hout×Wout×2` float32 的**反向**采样坐标 `(x_in, y_in)`；失败 = `success=False` + `message` + `image=None`。

## 分支与提交

- `main` 只放双方确认过的内容，永远可跑
- 自己的工作在自己的分支上：`feature/dewarp`、`feature/fusion`、`setup/collaboration`
- 一个提交只做一件事；说明写「为什么」，不写「改了哪些文件」
- 推送前必须：`py -m pytest` 全绿 + `py -m core.quad --self-check` 4/4

## 验收门槛

一个改动算「过」，要同时满足：

1. `py -m pytest` 全绿
2. `core/quad --self-check` 四图 IoU 全 1.0000（改了找边才需要）
3. 六张 `data/raw` 图里没有新增找边失败（当前已知：`1_grid.jpg` 拒识，属既有情况）
4. 返回值过 `assert_*_result()`，没伪造成功

## 不要做

- 不写死本机绝对路径，不默认落盘（写文件必须由调用方显式要求）
- 不原地修改调用方传进来的数组
- 不在 `core/` 里 import Qt；`--no-gui` 路径必须能在无 GUI 环境跑
- 不把个人资料、未授权图片提交进仓库；`data/` 只用自制打印文档
- 不为了「看起来成功」把拒识改成硬凑一个框
