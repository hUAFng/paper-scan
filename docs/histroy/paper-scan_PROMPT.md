# 任务：给 picture 项目加一层 `paper-scan` 产品外壳（不动算法）

## 0. 你的身份与边界

- 工作目录 `E:\Code\coding\picture`（Windows，Python 3.13，启动器 `py`）。所有命令在仓库根执行。
- 这是一个 OpenCV 图像处理教学项目。`core/` 是算法层：已定稿、已用 md5 冻结、有回归基线。**你的任务只是在它外面套一层产品入口，算法一个像素都不归你管。**
- 你干的是「外壳 + 接线」，不是「改算法」。任何一条验收线如果看起来「必须改 core 才能过」，说明你的实现路径错了 —— 停下来写报告，不要动手。

## 1. 交付物（只允许这些文件）

| # | 路径 | 类型 | 职责 |
|---|---|---|---|
| 1 | `app/__init__.py` | 新建 | 纯逻辑：文件枚举、调 core、md5、落盘 |
| 2 | `app/viewer.py` | 新建 | PySide6 结果窗（结果图 + 另存为 + 放弃） |
| 3 | `app/cli.py` | 新建 | 参数解析与调度，`main(argv) -> int` |
| 4 | `pyproject.toml` | 新建 | 注册 `paper-scan` 命令 |

额外只允许一处改动：`.gitignore` **最多追加两行**（`*.egg-info/`、`build/`），因为要装成 editable 包。

不允许新建：`tests/`、`README*`、`docs/` 下任何文件、`app/` 之外的模块、`requirements.txt`、`Makefile`、`app/` 里的第五个 `.py`。一次性验证脚本可以写，但**必须跑完删除**。

## 2. 现状（本机 2026-11-17 实测，不是猜的）

### 2.1 现有入口（必须原样保留）

```
py -m core.scan <img> [--auto | --corners <json|path>] [--width 1440] [--out-long 1600]
                    [--mode gray|bw|color] [--k 3] [--gamma 1.6]
```

参数名、默认值、`runs/<tag>/<stem>/` 目录结构、stdout 那一行 `path  shape  md5=...  N ms` —— 一个字节都不许变。`paper-scan` 是**新增的第二个入口**，不是替换。

### 2.2 你要调的函数（签名照抄）

```python
# core/scan.py
def run_pipeline(path, corners=None, width=1440, out_long=None, mode='gray', k=3,
                 gamma=COLOR_GAMMA, auto=False, info=None):
    """corners 为归一化 [0,1]；out_long=None 表示原生尺寸；
    取角优先级：corners 显式给出 > auto 自动找边 > 弹窗手点。
    成功时回填 info['source']（'file'|'auto'|'manual'）、
    info['corners']（真正用掉的归一化角点 list[4][2]），
    auto 时另回填 info['detect'] = {clusters,candidates,area,cov_min,cov_avg,score}。"""
# 返回 np.uint8：mode='gray'/'bw' 是 2D (H,W)；mode='color' 是 3D (H,W,3) BGR
```

- 找边失败的现行行为**已经定了**：core 先往 stderr 打一行 `自动找边失败：候选不足 clusters=.. candidates=..`，然后 `raise SystemExit(3)`。注意 `SystemExit` 继承自 `BaseException`，`except Exception` 抓不到。
- `out_long` 请从 `core.const.DELIVER_LONG` 取，不要写字面量 1600。
- `core/eval/truth_corners.json` 是 P3 评测真值，**不是**基线角点。拿它跑基线得到的 md5 是另一套（如 `c7320deabe24`），对不上，会让你误判。

### 2.3 md5 定义（必须一致，否则所有验收线对不上）

```python
hashlib.md5(img.tobytes()).hexdigest()[:12]   # 对流水线返回的 ndarray，不是对文件字节
```

### 2.4 冻结基线（5 条，任何改动后必须一条不差）

全部在 `data/raw/1_shant.jpg` 上，`width=1440`，`out_long=1600`：

| # | 调用 | 期望 md5 |
|---|---|---|
| B1 | `corners=C0, mode=gray, k=3` | `89cb5e4c9a25` |
| B2 | `corners=C0, mode=bw, k=3` | `e2838319469b` |
| B3 | `corners=C0, mode=bw, k=5` | `8fb009583916` |
| B4 | `corners=C0, mode=color` | `b37bb73b1285` |
| B5 | 不给 corners，`auto=True`，`mode=gray, k=3` | `b39f5062ee28` |

`C0 = json.loads("[[0.1125,0.2383],[0.9125,0.2117],[0.8875,0.8133],[0.14,0.9133]]")`
（全精度版在 `runs/bw_k3/1_shant/params.json` 的 `corners` 字段；四位小数已实测逐字节等价。）

### 2.5 环境

opencv-python 4.12.0.88、numpy 2.2.4、PySide6 6.11.2、setuptools 81.0.0、pip 25.2 —— 全部已装。不要联网装任何东西。

### 2.6 中文路径

`cv2.imwrite` 在中文路径下**静默失败**（返回 False、不抛、文件不出现）。落盘一律：

```python
ok, buf = cv2.imencode(".png", img)
if not ok:
    raise IOError("PNG 编码失败")
buf.tofile(str(path))
```

## 3. 产品契约（已定稿：不许改、不许加、不许「顺便优化」）

### 3.1 命令

`paper-scan <path> [--no-gui]`。`path` 必填，可以是单张图片，也可以是一个目录。

### 3.2 目录语义

- 只取该目录**根下**的图片：`p.is_file()` 且后缀在 `{".png",".jpg",".jpeg",".bmp",".tif",".tiff",".webp"}` 内（大小写不敏感）。不递归、不进子目录。
- 排序：`sorted(files, key=lambda p: p.name)` —— 区分大小写的码点序。**不要**用 `.lower()`，也不要按资源管理器直觉排。参考：`1_shant.jpg` 排在 `1_shant_avg_light.jpg` 之前（`.`=0x2E < `_`=0x5F）。
- 只处理前 5 张。第 6 张起不处理，输出 `已忽略 N 张`（N = 图片总数 − 5）。N=0 时**不输出**这句。
- 目录里 0 张图片 → 报错退出码 2，不弹空窗口。

### 3.3 处理链（固定参数，不许调）

每张图调用一次：

```python
core.scan.run_pipeline(path, corners=None, width=1440,
                       out_long=core.const.DELIVER_LONG,
                       mode="gray", k=3, auto=True, info=info)
```

即：自动找边 → 透视校正 → 增强 → 中值降噪（k=3）。产物是 2D uint8 灰度、长边 1600。

app 层**不许**再加工：不许 resize、不许二次增强、不许 cvtColor、不许调 PNG 压缩参数、不许换 PIL 重编码。落盘像素必须与 `run_pipeline` 返回值逐字节一致。

### 3.4 交互模式（默认）

- 每张结果弹**一个模态窗口**，窗口里只有三样：结果图、按钮「另存为」、按钮「放弃」。
- 明确不做：模式切换（gray/bw/color）、原图对比、缩略图列表、参数面板、失败点角兜底（不许退化成手点四角）、批量网格。
- **默认零落盘**：窗口弹出后，用户点「放弃」或直接关窗（X），磁盘上不许新增/修改任何文件。
- 「另存为」→ 保存对话框（默认目录 = 输入图所在目录，默认文件名 `<stem>_scan.png`）→ 写 PNG（见 2.6）+ 旁边同名 `.json`（见 4.1 `build_meta`）。对话框取消 → 留在窗口，不关窗、不写文件。
- 文件夹批次串行：一张一个窗口。某张失败 → 先弹失败提示（模态），再继续下一张。全部失败 → 最后弹一句汇总提示后退出。

### 3.5 `--no-gui` 模式

- 不弹任何窗口，**不 import PySide6**。
- 每张成功写 `runs/product/<stem>/result.png`（相对当前工作目录，自动建目录）。
- 自动化判定用 ASCII 行，每张一行，及时 flush：

```
ok=<path> md5=<12hex> shape=<H>x<W>
skip=<path> reason=detect|decode|io
ignored=<N>
```

- 中文人话提示（`已忽略 N 张`、失败原因）照打，但不参与判定 —— Windows 控制台代码页不是 UTF-8 时中文可能显示成乱码，那不算失败。

### 3.6 失败语义（硬要求）

- 找不到可信四角（`SystemExit(3)`）：**必须提示 + 跳过**。不许崩溃、不许静默、不许重试、不许降级到手点。
  - GUI：`QMessageBox.warning`，文案必须含 `<文件名>`、`找不到可信四角`、`已跳过` 三个要素。
  - no-gui：`skip=<path> reason=detect`。
- 解码失败（`FileNotFoundError` / `ValueError: File exists but cannot decode image`）、写盘 IO 失败：同样「提示 + 跳过」，`reason=decode|io`。
- 单张失败不影响同批其它张。任何情况下不许把 traceback 甩给用户。

### 3.7 退出码

| 码 | 含义 |
|---|---|
| 0 | 全部成功（用户点「放弃」不影响退出码） |
| 1 | 至少一张被跳过，其余照常完成 |
| 2 | 用法错误：路径不存在、不是图片、目录里没图片、参数非法（argparse 默认 2 保留） |

## 4. 文件与函数签名

### 4.1 `app/__init__.py`（纯逻辑，**不许 import PySide6**）

```python
IMAGE_SUFFIXES: frozenset[str] = frozenset({".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"})
MAX_FILES = 5
WIDTH = 1440
MODE = "gray"
K = 3

def md5_hex(img: np.ndarray) -> str:
    """与 core 完全同定义（2.3）。"""

def iter_inputs(target: Path) -> tuple[list[Path], int]:
    """单文件 → ([该文件], 0)。目录 → 根下图片按 3.2 排序取前 5，第二项 = 被忽略张数。
    目录不存在 → FileNotFoundError；目录里 0 张图片 → ValueError（由 cli 转成退出码 2）。"""

def scan_one(path: Path) -> tuple[np.ndarray | None, dict]:
    """调用 run_pipeline(..., auto=True, info=info)。
    成功 → (img, info)。
    失败 → (None, info)，并写 info["error"] = "detect" | "decode" | "io" 与人读的 info["error_detail"]。
    先 except SystemExit，再 except Exception；不许 except BaseException；不许把异常抛上去。"""

def build_meta(path: Path, img: np.ndarray, info: dict) -> dict:
    """写 json 的元数据。键固定（与 core 的 params.json 同名同义，便于并排 diff）：
    input(str(Path(path).resolve())) / corners / width / out_long / mode / k / gamma(None) /
    shape / md5 / source；info 里有 detect 时原样带上。
    不加时间戳 —— 同一张图处理两次必须得到同样的 json。"""

def save_result(img: np.ndarray, png_path: Path, meta: dict) -> Path:
    """imencode + tofile 写 PNG；再写 png.with_suffix('.json')：UTF-8、
    ensure_ascii=False、indent=2、行尾 '\\n'。目录不存在要 parents=True 建。返回 png_path。"""
```

### 4.2 `app/viewer.py`

```python
def _ask_save_path(parent, suggested: str) -> Path | None:
    """模块级函数，内部用 QFileDialog.getSaveFileName；取消返回 None。
    单独抽成函数是为了让 GUI 验收能 monkeypatch 掉对话框。"""

class ResultWindow(QDialog):
    def __init__(self, img: np.ndarray, meta: dict, title: str, parent=None): ...
    # 布局：QVBoxLayout[ QLabel(结果图),
    #                 QHBoxLayout[ QPushButton("另存为"), QPushButton("放弃") ] ]
    # 只允许这两个按钮。不许 QComboBox / QTabWidget / QListWidget / QSplitter / 菜单栏 / 工具栏 / 状态栏。
    # 显示缩放走 QPixmap.scaled(size, Qt.KeepAspectRatio, Qt.SmoothTransformation)，只影响显示；
    # 另存时用原始 ndarray。QImage 不拥有 numpy 内存，必须 .copy() 或持引用，否则花屏/崩。
    # 2D → QImage.Format_Grayscale8；3 通道 BGR → 先 cvtColor 到 RGB 再构造。

def show_result(img, meta: dict, title: str) -> tuple[str, Path | None]:
    """模态显示。「另存为」保存成功 → ('saved', png_path)；「放弃」/ 关窗 → ('discard', None)。"""

def show_skip(path: Path, detail: str) -> None:
    """QMessageBox.warning，文案含 3.6 要求的三要素。"""

def show_ignored(n: int) -> None:
    """QMessageBox.information，文案 `已忽略 {n} 张`。n <= 0 时调用方不调用。"""
```

### 4.3 `app/cli.py`

```python
def build_parser() -> argparse.ArgumentParser: ...
def main(argv: list[str] | None = None) -> int: ...
# 文件末尾：if __name__ == "__main__": sys.exit(main())
```

- 位置参数 `path`（`type=Path`，required）；开关 `--no-gui`（`action="store_true"`）。
- `main` 顺序：解析 → 校验（路径/类型/空目录）→ `iter_inputs` → 逐张 `scan_one` → 落盘或弹窗 → 汇总 → 返回退出码。
- PySide6 只在 GUI 分支内 `from .viewer import ...`；`--no-gui` 分支不许触发任何 Qt import（模块顶层也不行）。
- GUI 模式下目录批次：先 `show_ignored(m)`（m > 0 时）再进第一张。

### 4.4 `pyproject.toml`

```toml
[build-system]
requires = ["setuptools>=68"]
build-backend = "setuptools.build_meta"

[project]
name = "picture-scan"
version = "0.1.0"
requires-python = ">=3.13"
dependencies = ["opencv-python>=4.10", "numpy>=2.0", "PySide6>=6.11"]

[project.scripts]
paper-scan = "app.cli:main"

[tool.setuptools.packages.find]
include = ["app*", "core*"]
namespaces = true
```

`include` 里必须带 `core*`：`core` 是没有 `__init__.py` 的命名空间包，装成包之后从任意目录跑 `paper-scan` 也要 `import core` 成功。**不许**用 `sys.path.append` 之类补丁糊过去（那会把打包问题藏起来）。也不许把 `data/`、`runs/`、`docs/`、`web/`、`metrics/` 卷进包。

## 5. 验收线

### 5.0 动手之前：先确认基线还是基线的样子

写一个一次性脚本（跑完删），逐条打印 PASS/FAIL：

```python
import hashlib, json
from pathlib import Path
import core.scan as scan

C0 = json.loads("[[0.1125,0.2383],[0.9125,0.2117],[0.8875,0.8133],[0.14,0.9133]]")
IMG = Path("data/raw/1_shant.jpg")

for mode, k, want in [("gray", 3, "89cb5e4c9a25"),
                      ("bw",   3, "e2838319469b"),
                      ("bw",   5, "8fb009583916"),
                      ("color", 3, "b37bb73b1285")]:
    img = scan.run_pipeline(IMG, corners=C0, width=1440, out_long=1600, mode=mode, k=k)
    got = hashlib.md5(img.tobytes()).hexdigest()[:12]
    print("PASS" if got == want else "FAIL", f"corners {mode} k={k}", got, "期望", want)

img = scan.run_pipeline(IMG, width=1440, out_long=1600, mode="gray", k=3, auto=True)
got = hashlib.md5(img.tobytes()).hexdigest()[:12]
print("PASS" if got == "b39f5062ee28" else "FAIL", "auto gray k=3", got, "期望 b39f5062ee28")
```

5 条全 PASS 才能往下做。有一条 FAIL → **停手**，报告里贴输出，说明仓库/环境和规格不一致，等指令。

说明：这一阶段**不要**用 `py -m core.scan` 去看 md5 —— 它会重写 `runs/<tag>/1_shant/params.json` 的 `proc_ms`/`corners`。确实要跑 CLI 时，先把 `runs/{gray_k3,bw_k3,bw_k5,color}/1_shant/params.json` 复制备份，跑完复制回来并核对 sha256。

### 5.1 A 组：可自动化

| 编号 | 命令 / 操作 | 期望 |
|---|---|---|
| A1 | `py -m core.scan data/raw/1_shant.jpg --auto` | stdout 含 `md5=b39f5062ee28`；`runs/gray_k3/1_shant/result.png` 存在 |
| A2 | `py -m core.scan data/raw/1_shadow.jpg --auto` | stdout 含 `md5=a6b8af31ce3b` |
| A3 | `paper-scan data/raw/1_shant.jpg --no-gui` | 有一行含 `md5=b39f5062ee28` 和 `shape=927x1600`；`runs/product/1_shant/result.png` 存在；用 `cv2.IMREAD_UNCHANGED` 回读该 PNG 后 `md5(img.tobytes())[:12]` 仍是 `b39f5062ee28` |
| A4 | `paper-scan data/raw/1_grid.jpg --no-gui` | 不崩、无 traceback；有 `skip=` 行且 `reason=detect`；退出码 1；`runs/product/1_grid/` **不存在** |
| A5 | `paper-scan data/raw --no-gui` | 处理 5 张：`1_grid.jpg`(skip)、`1_shadow.jpg`、`1_shant.jpg`、`1_shant_avg_light.jpg`、`2_pair_lite.jpg`；有 `ignored=7`；退出码 1 |
| A6 | 承接 A5，回读相关 `runs/product/*/result.png` | `1_shadow` → `a6b8af31ce3b`，`1_shant` → `b39f5062ee28`，`1_shant_avg_light` → `3c1e5213d1f1`，`2_pair_lite` → `aaed2f72b4a8`；`1_grid` 无目录 |
| A7 | `mkdir runs\验收测试`；`copy data\raw\1_shant.jpg "runs\验收测试\手写页 1.jpg"`；`paper-scan "runs\验收测试\手写页 1.jpg" --no-gui` | 行内 `md5=b39f5062ee28`；`runs\product\手写页 1\result.png` 存在、非 0 字节、可解码 |
| A8 | `py -m pip install -e . --no-deps --no-build-isolation`，然后切到 `%TEMP%` 执行 `paper-scan E:\Code\coding\picture\data\raw\1_shant.jpg --no-gui` | 安装成功；**没有** `ModuleNotFoundError: core`；输出含 `md5=b39f5062ee28`。若 `paper-scan` 不在 PATH，改用 `"%LOCALAPPDATA%\Programs\Python\Python313\Scripts\paper-scan.exe"` 全路径执行并在报告注明 |
| A9 | `paper-scan --help`；`paper-scan`（缺 path）；`paper-scan 不存在.jpg`；`paper-scan docs`（目录里没有图片） | `--help` 正常打印、退出码 0；其余三条中文报错、退出码 2 |
| A10 | `py -c "import sys; sys.modules['PySide6']=None; import app.cli as c; print(c.main(['data/raw/1_shant.jpg','--no-gui']))"` | 打印 0，不抛 ImportError（证明 `--no-gui` 不碰 Qt） |
| A11 | `git status --short`；`git diff --stat -- core/`；`git diff --stat` | 只出现 `app/`、`pyproject.toml`（可能加 `.gitignore` 两行）；`core/` 一条都没有 |
| A12 | 连跑两次 A3，比较两次输出 | md5 相同；`runs/product/1_shant/result.png` 像素一致（可复现） |

### 5.2 B 组：GUI（用一次性 offscreen 脚本，跑完删除）

`QT_QPA_PLATFORM=offscreen`，monkeypatch `app.viewer._ask_save_path` 返回固定中文路径。

| 编号 | 断言 |
|---|---|
| B1 | 窗口里按钮文本集合恰好 `{"另存为","放弃"}`；只有 1 个显示图的 QLabel；没有 QComboBox/QTabWidget/QListWidget/QSplitter/菜单栏/工具栏 |
| B2 | 只点「放弃」→ 前后对比 `runs/` 与输入图所在目录的文件清单与 mtime，**零变化** |
| B3 | 点「另存为」存到 `runs\验收测试\另存 结果.png` → PNG 存在且可解码；`另存 结果.json` 存在；json 含 `input/corners/width/out_long/mode/k/shape/md5/source`；`md5 == b39f5062ee28` |
| B4 | 对 `1_grid.jpg` 走 GUI → 先出现含 `找不到可信四角` 与 `已跳过` 的提示框，紧随其后进程正常结束（退出码 1），无结果窗口、无输出文件 |
| B5 | 对 `data/raw` 走 GUI → 恰好 1 次「已忽略」提示、4 个结果窗口、1 次失败提示，顺序与 A5 一致 |

若 offscreen 下有额外限制跑不通，可以退化成人工短验（开窗、点放弃、点另存为到中文路径、核对 json），但必须在报告写明用了哪种方式，并贴上能贴的证据（断言输出或截图路径）。

### 5.3 一条都不能少

5.0 的 5 条 + A1–A12 + B1–B5，全部要有记录。没做的写「未做 + 原因」，不许留空，不许写「应该没问题」。

## 6. 禁止项（违反任意一条 = 本轮任务失败）

1. 不许改 `core/` 里任何文件 —— 包括「只加一个 `__init__.py`」、改注释、改 docstring、改 `const.py` 的阈值。判据：`git diff --stat -- core/` 为空。
2. 不许为了对齐 md5 去调阈值/参数/尺寸；不许对结果图做后处理；不许改 PNG 编码参数。
3. 不许把期望 md5 写进产品代码做比对、校验或「修正」；也不许写进 `.py` 做断言（一次性验证脚本除外）。
4. 不许删、改、绕过现有 `py -m core.scan` 入口（含 `--auto`/`--corners`/`--mode`/`--k`/`--out-long` 与输出格式）。
5. 不许 `git add` / `git commit` / `git push` / `git checkout` / `git restore`。**不要提交任何东西**，改动留在工作区。
6. 不许改 `.gitignore` 的既有行；只允许追加 `*.egg-info/` 和 `build/`。
7. 不许改 `docs/`、`web/`、`metrics/`、`data/`、`m0_task.py`、`m1_warp.py`、`m2.py`、`m3_denoise.py`；不许手工编辑 `runs/` 下既有基线文件。
8. 不许引入新依赖（不用 PIL/Pillow、不用 tkinter、不用 qimage2ndarray），不许升降 PySide6/opencv 版本。
9. 不许让 `--no-gui` 路径 import PySide6；不许在模块顶层 import Qt。
10. 不许静默：任何失败都要有用户可见的提示或 `skip=` 行 + 相应退出码。
11. 不许把 `SystemExit` 当成功吞掉；不许裸 `except BaseException` 吞掉 `KeyboardInterrupt`。
12. 不许「顺手」重构 `app/` 之外的东西；不许新建第五个产品文件。

## 7. 卡住了怎么办

- 某条验收线过不了，先自查接线：参数是否传全、`out_long` 是否用了 `DELIVER_LONG`、md5 是否对 ndarray 算的、路径是否中文、异常是否漏抓 `SystemExit`。
- 如果结论是「必须改 core 才能过」：**停手**，别改。报告里写清是哪条线、实测值、期望值、你判断的根因、需要谁来决策。
- 不要用「再跑一遍看看」掩盖不确定性。同一命令两次结果不同 = 有 bug，先查清再往下。

## 8. 回报格式（严格按这个结构，中文）

```markdown
# paper-scan 实现报告

## 1. 交付清单
| 文件 | 新增/修改 | 行数 | 一句话职责 |

## 2. core 未改动证据
- `git status --short` 原文
- `git diff --stat -- core/` 原文
- 冻结基线：B1..B5 的实测值 / 期望值 / PASS|FAIL

## 3. 验收结果
| 编号 | 验收线 | 命令或操作（原文） | 期望 | 实测（原文关键行） | 结论 |
（A1–A12、B1–B5 逐行，一条不落）

## 4. 关键实现决定
3–6 条：函数为什么这么切、SystemExit 怎么处理、`_ask_save_path` 为什么要单独抽出来、
packaging 为什么 include core*。

## 5. 偏差与未覆盖
- 与规格不一致的地方（如有）
- 没做的验收线 + 原因
- 已知风险（例如 offscreen 与真实窗口的差异）

## 6. 我改了但需求没要求的东西
（应为「无」；如有，逐条列并说明为什么不得不改）
```

凡「命令输出」一律原文粘贴：可以裁掉中间的进度行，但报错行、md5 行、退出码行必须完整。不许用「已测试通过」代替实测输出。
