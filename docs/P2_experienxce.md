# P2 实验记录：输出尺寸可控 + 尺度无关参数

P0 把流水线拆成纯函数后，`warp` 的输出尺寸完全由手点四角决定：`1_shant` 733×415、`1_shant_avg_light` 446×344、`2_pair_lite` 722×501、`2_pair_shadow` 687×467。四张图尺寸各异，无法逐像素比较，M2 的 `--ref` IoU 只能到 0.0556 有一半是这个原因。
P2 目标：输出尺寸由参数决定，与 corners 在哪张尺度的图上量出来无关；同一内容在任何 `out_long` 下结果应一致。

## 一、P2 本体遇到的四个 bug

1. **`run_pipeline` 把算好的像素坐标覆盖回 0~1**。`core/scan.py` 里残留一行 `quad = _order_corners(corners) if corners else _pick_corners(gray)`，`_to_pixels` 的结果被覆盖，`_target_size` 量出 0.77×0.92，`out_long` 一放大就**强制成正方形**：800→(800,800)、1600→(1600,1600)。全程不报错，是静默错误。
2. **`out_long=0` 报错指向错误**。原判 `out_long < 0`，传 0 时 `w=s=0`，`max(...,1)` 把 dst 压成四点重合，最后抛 `degenerate quad`，看着像角点错，实际是参数错。改为 `<= 0`。
3. **docstring 写在函数外面**。`"""out_long:..."""` 落在 `def` 之前，成了模块级表达式，`scan.warp.__doc__` 是 `None`。移进函数体第一行。
4. **旧契约残留**。`run_pipeline` 的 docstring 仍写「corners 属于 load_and_resize 的输出坐标系」，与新的归一化契约矛盾，删掉。

两处设计决定：
- `corners` 采用**归一化坐标** [0,1]。像素坐标与 `width` 强耦合，800 图上量的角喂给 1200 的图不报错但框到纸外（实测内容 maxdiff 194、均值 21.3）。
- 归一化只在接口边界存在，进 `warp` 前必须乘回 `(W,H)`。直接把归一化 src 喂 `getPerspectiveTransform` 再 `warpPerspective`，点 (640,40) 映到 (−138716.7, 465.0)，整图跑飞（maxdiff 119）。
- `warp` 用一次采样：`dsize` 直接给目标尺寸，不做「先 warp 到原生尺寸再 resize」。实测一次采样比两步法锐 1.91 倍（1200）/ 1.86 倍（1600）。

## 二、P2b：跨尺寸不可比的真凶是像素单位参数

P2 验收时发现：同一 corners、`out_long=None` 与 `1600`，把 1600 缩回 640 后与原生的 meandiff 有 **14.50**，而只到 warp 阶段只有 0.73。

先排除了两个猜测：

| 猜测 | 实测 | 结论 |
|---|---|---|
| 几何错（仿射/单应采样差） | 只到 warp mean **0.73** | 排除 |
| 分位数漂移（`_whiten` 用 p80、`_stretch` 用 p0.5/p99.5） | 强制用原尺寸的分位数，mean 反而 **21.81**（更差） | 排除 |

真正原因：`_estimate_background(gray, radius=50)` 的 `radius` 是**高斯 σ，单位是像素**。1600 输出比 640 大 2.589 倍，同一个 σ 覆盖的纸面比例缩了 2.589 倍，背景估出来的东西就不是同一个。实测把 σ 乘 2.589：

| 1600 用的 σ | 与原生 meandiff |
|---|---|
| 50（不缩放） | 14.50 |
| 100 | 5.27 |
| **129（=50×2.589）** | **2.13** |
| 150 | 5.54 |

最优值恰好落在等比上，验证了假设。

修法：σ 不写像素，写「长边的百分比」。新增 `REF_LONG = 618`（现有已验证输出长边）与 `_sigma(gray, radius, ref_long)`，`enhance` 与 `_to_bw` 在调用 `_estimate_background` 前换算。618 长边时 σ 仍等于 50，旧路径逐字节不变（md5 `e9fa57bff1b4`）。

同一个病还有两处：

- **`denoise(k=5)`**：5×5 是像素窗口。只修 σ 时全程 mean 仍是 **4.98**（max 230）。`k` 跟着等比放大到 17 后降到 **1.22**。
- **`m2.py` 的 `estimate_background(radius=8)` 与 `ink_mask(offset=10)`**：同病，未改。改了会让 M2 那批已验证数字（V0 ink 0.7521、宽中位 185.84、合成 IoU 0.9508/0.8862/0.7422）全部漂移，需单独一轮重跑重记。`offset` 是绝对灰阶差，早前已用「按纸-墨差等比缩放」绕开。

## 三、验收结果

用纸面真实四角（`data/raw/1_shant.jpg`，归一化 `[[0.1125,0.2383],[0.9125,0.2117],[0.8875,0.8133],[0.14,0.9133]]`）：

| # | 验收项 | 判据 | 实测 | 结果 |
|---|---|---|---|---|
| 1 | 向后兼容 | 618 路径 md5 不变 | `e9fa57bff1b4` 逐字节相同 | 过 |
| 2 | 尺寸可控 | `out_long` 决定长边 | 406/508/705/1015/1269 短边，长边 640/800/1112/1600/2000 | 过 |
| 3 | 跨尺寸一致 | mean ≤ 3 | 800/1112/1600/2000 → **1.63 / 1.23 / 1.40 / 1.44** | 过 |
| 4 | 尺度无关 | 放大 2 倍再缩回 mean ≤ 3 | **1.30**（NEAREST 0.09 / CUBIC 1.47） | 过 |
| 5 | 可复现 | 两次 md5 相同 | 同 | 过 |
| 6 | 一次采样更锐 | 梯度能量高于两步法 | 1.91× / 1.86× | 过 |
| 7 | 守卫 | 参数错要报对 | `out_long<=0` 报 `must be positive`；`_to_pixels` 越界报 `corners must be normalized to [0,1], got min=... max=...` | 过 |

## 四、已知限制

1. **残留 ~1% 像素差在笔画边缘**。`>20` 灰阶的像素占 1.03%（1112）/ 1.11%（1600）。`_stretch_contrast` 增益约 2.6 倍，边缘半像素的差被放大成几十灰阶。要彻底消掉只能同分辨率比，或换容忍平移的指标（SSIM / 边缘 IoU）。**不要说「完全一致」**。
2. **`out_long` 不造细节**。1600 从 640 放大，真实细节上限仍是纸在照片里的像素数；梯度能量 load800 149.47 vs load1440 287.52（1.9 倍）。正确配置是 `load(width) >= out_long`。
3. **大尺寸变慢**：618 61 ms / 1600 885 ms / 2000 1900 ms。`enhance` 是大头（σ 到 129，两次全图 `percentile`）。提速应降采样算背景再上采样，不是砍 `out_long`。
4. **`_pick_corners` 曾整段崩**：`setMouseCallback` 写在 `namedWindow` 之前，报 `NULL window: 'pick cprners'`；窗口名还拼错了。已换序并改回 `"pick corners"`。
5. **`load_and_resize` 只收 `Path`**。传 `str` 抛 `AttributeError: 'str' object has no attribute 'exists'`，应改成接受 `str | Path` 或显式 `TypeError`。
6. **宽中位判据要重标**。P1 定的「`width_median` 必须 2.00」只在 σ=50 时成立；σ 随尺度变后 `1_shant` 与 `2_pair_shadow` 变 2.8。建议改为「纸-墨差 ≥90 且宽中位 ≤3.0」。

## 五、产物

`runs/p2/1_shant/`（本地证据，`.gitignore` 排除 png/json）：
`native.png` `ol800.png` `ol1112.png` `ol1600.png` `ol2000.png` `01_sizes.png`（五档并排）`02_diff.png`（原生 vs 1600 缩回 + 差值热图）`03_crop2x.png`（局部 2 倍）`04_before_after.png`（增强前后）`p2_params.json`。
