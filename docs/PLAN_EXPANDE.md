# 发行版本演进计划（P0–P3）

> **编号约定**（2026-11-13 定，两份 PLAN 共用）
> - `M*` = **实验版本**：根目录 `m0_task.py` / `m1_warp.py` / `m2.py` / `m3_denoise.py`，三题实验用，**已冻结**，见 [PLAN.md](PLAN.md)。
> - `P*` = **发行版本**：`core/` 下的产品化代码，目前只有 `core/scan.py`（约 210 行，全部是 `ndarray in → ndarray out` 纯函数）。
> - 两套编号**互不指代**。本节以后说的"现状"都指发行版。

## 1. 现状

| 环节 | 发行版实现 | 状态 |
|---|---|---|
| 几何校正 | `core/scan.py:86` `warp()`，归一化四角 + 一次采样重采样 | 完成 |
| 增强 | `core/scan.py:150` `enhance(mode="gray" \| "bw")`：除背景 → 推白 → 压黑 | 完成两档，**`color` 未实现** |
| 阴影/笔画判读 | `enhance(mode="bw")` + `core/scan.py:143` `_to_bw(radius=25, offset=25)` | 完成（实验版 `m2.py` 的 `radius=8/offset=10` 保留作对照口径） |
| 降噪 | `core/scan.py:166` `denoise(k=3)`，固定窗口，**不按长边放大** | 完成 |
| 尺寸统一 | `warp(out_long)` + `DELIVER_LONG=1600` | 完成 |
| 质量指标 | `core/scan.py:171` `sharpness()`，先归一化到长边 640 再算 | 完成 |
| 入口与落盘 | 无 | **缺 CLI、缺 `params.json`** |

`run_pipeline(path, corners, width=1440, out_long)`（`core/scan.py:192`）已把四步串起来，但只接受代码调用。
历史：P0 拆纯函数 → P1 三阶增强 → P2 输出尺寸可控 → P2b 尺度无关参数（σ、k）。记录见 [P2_experienxce.md](P2_experienxce.md)。

## 2. 与扫描 App 的差距

扫描 App = 自动找边 → 透视校正 → 彩色增强 → 可打印输出。我们已有第二块和半块第三块。

- **无自动找边**：`_pick_corners`（`core/scan.py:51`）是鼠标手点，没有算法。
- **无 `color` 档**：`enhance` 只接受单通道灰度（`if gray.ndim != 2: raise`），彩色路径没写。
- **无一条命令入口**：`core/scan.py` 没有 `__main__`，不落 `params.json`，无法用"重跑同 md5"自查。

## 3. 阶段与状态

| 阶段 | 内容 | 状态 |
|---|---|---|
| **P0 拆纯函数** | 三步处理逻辑抽成 `ndarray in → ndarray out`，不读不存 | 完成 |
| **P1 增强** | `enhance(gray, mode)`，`gray` / `bw` / `color` 三档 | 完成（`color` 在 `f858f22` 补齐） |
| **P2 统一尺寸** | `out_long` 决定输出尺寸，corners 与 `width` 解耦；σ/k 尺度无关 | 完成 |
| **P2 收尾（欠账）** | ① `mode` 透传 ② `color` 档 ③ CLI + `params.json` | 完成（`f858f22`） |
| **P3 自动找边** | 边图（灰度+色度）→ HoughLinesP 分段 → θ/ρ 聚簇 → 跨族求交 → 边覆盖度打分与拒识；失败显式 `exit 3`，不静默退回手点 | 完成（`2e62613`，1_grid 按素材限制拒识） |

顺序：P0 → P1 → P2 → **收尾** → P3。收尾不是新阶段，是把 P1/P2 自己承诺过、但没兑现的三件事补上；它之所以排在 P3 前，是因为 **P3 的"失败回退手点"必须有一个入口才谈得上回退**。

### 收尾三件事（历史规格，已在 `f858f22` 全部完成）

1. **`mode` 透传**：`run_pipeline` 加 `mode="gray"` 形参并传给 `enhance`。
   - 附带决定（实测被推翻）：曾担心「`bw` 之后中值会把 1px 窄笔画削断」，实测后置 `k=3` 砍掉 445 个孤立点、墨占比只掉 1%、笔画宽度中位不变，所以**保留 `enhance → denoise` 顺序**，不做前置降噪。
2. **`color` 档**：新增 `enhance_color(bgr, ...)`。光照估计复用灰度的 `bg`（同一束光对所有通道相同），逐通道做 `divide`，再纠白与限幅，避免色偏。
   - 验收（原写法两条后来被实测否掉）：~~纸面 R≈G≈B~~ —— 素材纸本身微偏蓝（`b=-1.7`），等值不成立；~~色度 std 前后比 ≤1.1~~ —— 除光照本就放大色度对比（0.8→1.3）。**改用**：逐像素三通道比值不变（色相不偏）+ 几何框对不对（彩色档比灰度档更能暴露框越界）。
3. **CLI + `params.json`**：`core/scan.py` 加 `if __name__ == "__main__"`，参数 `--corners <json> | --auto | 弹窗手点 --width --out-long --mode --k --gamma`，输出 `runs/<mode>_k<k>/<stem>/result.png` 与 `params.json`（input、corners、width、out_long、mode、k、gamma、shape、md5、proc_ms、source、detect）。
   - `--corners` 与 `--auto` 互斥（`exit 2`）；`--auto` 找边失败 `exit 3` 且不落盘。

## 4. 完成判据

| # | 判据 | 现状 |
|---|---|---|
| 1 | `py core/scan.py data/raw/xxx.jpg ...` 一条命令出「校正 + 提亮 + 干净」的可读图像 | 达成（`py -m core.scan data/raw/1_shant.jpg`） |
| 2 | 输出尺寸正确（长边 = `out_long`） | 达成（`DELIVER_LONG=1600`，跨尺寸 mean 1.37） |
| 3 | 色彩三档正确（`gray`/`bw`/`color`） | 达成（color 加 `COLOR_GAMMA=1.6`，四档 md5 冻结） |
| 4 | 参数落 `params.json` | 达成（input/corners/width/out_long/mode/k/gamma/shape/md5/proc_ms/source/detect） |
| 5 | 同参数重跑同 md5 | 达成 |
| 6 | 自动找边：四张纸面图 3 张成功、1 张显式拒识，且拒识不产出图 | 达成（P3，误差最大 1.83% 长边） |

判据 1/3/4 即上面"收尾三件事"，已在 `f858f22` 补齐；判据 6 见 `docs/P3_GUIDE.md` §8。

**`params.json` 的 `corners` 记"真正用掉的角点"**：`--auto` 时 `corners` 入参是 `None`，早期版本会写成 `null`，交付图就再也复现不出来。现在 `--auto` 也写全精度角点，喂回 `--corners` 得同一 md5。

## 5. 验收口径

改任何参数都按 [P2_experienxce.md](P2_experienxce.md) 第六节报四个指标，不要另立口径：

- `tenengrad` ≥ 0.85 × 同参数不降噪基线
- `lap_var` ≥ 0.70 × 基线
- `noise` ≤ 基线 + 1.0 灰阶
- 纸面 `p90` = 255 且墨 `p1` ≤ 0.5 × 纸面

纸面取 `p90`、墨取 `p1`（`sharpness()["ink"]`）。**墨不能取 p3**：手写页墨迹只占 2.8%~7%，p3 正好压在墨/纸边界，跨图 75~127 漂移。
`sharpness()` 内部先缩到长边 640 再算，所以这两个值是归一化尺度灰阶，跨尺寸可比，不能与原生分辨率绝对值混用。

## 6. 不在本计划内

- 弯曲书页校正（破坏平面假设，需曲面模型）
- OCR / 版面分析（本机无 tesseract，且不属于三题范围）
- 彩色 ICC / 打印网点（超出实验目标）
