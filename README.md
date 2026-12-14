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
pip install -e .
```

依赖：`opencv-python`、`numpy`、`PySide6`（不装 PySide6 时 `--no-gui` 仍可用）。

## 使用

```bash
paper-scan photo.jpg          # 单张：弹窗显示结果，可「另存为」到你选的位置
paper-scan ./photos           # 目录：只处理根下前 5 张，逐张弹窗
paper-scan photo.jpg --no-gui # 不弹窗，写到 runs/product/<文件名>/result.png
```

没装成命令也能直接跑：

```bash
py -m app.cli photo.jpg --no-gui
```

- 交互模式默认**不落盘**，只有点「另存为」才写文件（PNG + 同名 `.json` 记录参数与 md5）。
- 找不到可信四角时**拒识并跳过**，不会硬凑一个框交给你；此时退出码为 1。
- 退出码：`0` 全部成功、`1` 有跳过、`2` 用法错误。

## 结构

| 路径 | 内容 |
|---|---|
| `app/` | 命令行入口（`cli.py`）与结果窗口（`viewer.py`） |
| `core/scan.py` | 主流水线：读图 → 透视校正 → 增强 → 降噪，纯函数（数组进、数组出） |
| `core/quad.py` | 自动找边：灰度/色度双线索边图 → 直线检测 → 聚簇 → 求交 → 覆盖度打分 |
| `core/const.py` | 所有阈值与尺寸常量集中在此 |
| `core/eval/` | 四张样图的四角真值 + 误差/IoU 评测 |
| `data/raw/` | 样图 |
| `docs/` | 项目简介、实验记录、自动找边指导、两份规划 |

## 自检

```bash
py -m core.quad --self-check     # 用真值反查评测器：四张图必须全部 IoU=1.0000
```

## 说明

- 输出长边按纸面在原图里的真实像素决定（上限 `core/const.py` 的 `DELIVER_LONG`），不做无意义的插值放大。
- 这是传统算子实现（Canny/Hough/单应变换/局部阈值），不含学习型模型。
- 已知限制：纸面超出画面、或桌面与纸亮度几乎相同且色度差极小的时候，找边会拒识；此时请自行指定四角（`py -m core.scan <图> --corners '<json>'`）。

更多背景见 [`docs/项目简介.md`](docs/项目简介.md)，自动找边的实现细节见 [`docs/P3_GUIDE.md`](docs/P3_GUIDE.md)。
