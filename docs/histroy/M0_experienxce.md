# M0 实验记录：统一读图与三连留证

三题共用的底座，本身不做任何图像处理。目标：把「图从哪来、中间长什么样、最后输出什么」固化成可复现的记录，
让后面 M1–M3 每加一步都有对照物。

## 一、五个步骤干了什么

`load_image` → `to_gray` → `resize_to_width` → `placeholder_result` → `save_outputs`

1. `load_image` 用 `np.fromfile` + `cv2.imdecode`，不用 `cv2.imread`——后者在 Windows 上遇中文路径直接返回 `None`。
2. `to_gray` 走 OpenCV 固定的权重，实测 `0.114×153 + 0.587×158 + 0.299×156 = 156.83`，cv2 输出 157（四舍五入）。
3. `resize_to_width` 按**长边**缩到 800，用 `INTER_AREA`。实测灰度分位数 p2/p50/p98 = 20/179/201，缩放前后**完全一致**，证明缩放没动亮度。
4. `placeholder_result` 返回 `middle.copy()`，占位但要拷一份——M1 开始会原地改，不拷会污染中间图。
5. `save_outputs` 落五件套：`origin.*`（逐字节拷贝）、`middle.png`、`result.png`、`params.json`、`output.txt`。

## 二、调试中撞到的两个真 bug

1. **`origin.jpg` 被改装了**。原写法用 `cv2.imwrite` 存原图，JPEG 质量 95 重新编码，843120 字节变成 369862。
   所谓「原图」已经不是原图，后面所有对比都缺了基准。改为 `shutil.copyfile` 直接拷字节，并把后缀跟着输入走。
2. **`output.txt` 里是字面的反斜杠 n**。写的是 `line + "\\n"`，文件末尾真的出现两个字符 `\n`。改成 `"\n"`，
   两处 `write_text` 补 `newline="\n"`，否则 Windows 会把换行再翻成 `\r\n`。

## 三、顺手修掉的四个设计问题

| 问题 | 后果 | 改法 |
|---|---|---|
| `result` 存 JPEG q95 | 与内存中的中间图最大差 **9 个灰阶**，M2 二值化时看到的「笔画丢失」有一部分是压缩假象 | 改存 `result.png` |
| 同版本目录互相覆盖 | 先跑 shadow 再跑 slant，前一份产物被静默删掉 | `runs/<version>/<stem>/` |
| `proc_ms` 混进落盘时间 | 算不出「算法本身多快」 | 拆成 `proc_ms` 与 `io_ms` |
| `steps` 重复赋值 | `params.json` 里字段被 `**params` 覆盖，看不出实际执行顺序 | 删掉重复项 |

## 四、实测数字

`py m0_task.py data/raw/1_shant.jpg`：

| 项 | 值 |
|---|---|
| 输入 | 1440×1080，816612 字节 |
| middle / result | 800×600（长边缩到 800，scale 0.5556） |
| proc_ms | 23.73 |
| io_ms | 42.16 |
| `middle.png` vs `result.png` | md5 相同，最大差 0 |

**I/O 比计算还慢**（42 vs 24 ms）：这版只读图存图，真瓶颈在磁盘。到 M1 做重采样、M3 做中值滤波时才会反过来。

## 五、验收状态

通过：五件套齐全且命名固定；`origin.*` 与输入逐字节一致（md5 对得上）；连跑两次除耗时外 `params.json` 完全相同；
`result.png` 与 `middle.png` 逐像素相同；负向测试三条——路径不存在报 `FileNotFoundError: data\raw\nope.jpg does not exist`、
坏文件报 `ValueError: File exists but cannot decode image`、中文文件名（后缀 `.png` 装 JPEG 字节）仍能正常输出 `runs/v0/测试_中文名/`。

未做：`run_all.py` 批量入口（用户已删，尚未补）。

已知局限：`target_width=800` 是硬编码默认值，三题都按这个尺寸比，换分辨率后数字不可直接对照。
