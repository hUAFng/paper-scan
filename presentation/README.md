# 纸面校正 · Paper Scan — 网页 PPT

10 页横向翻页演示，电子杂志 × 电子墨水风格（indigo-porcelain 主题），内嵌 7.2 分钟讲稿。

## 打开

推荐在 `presentation/` 目录起本地服务（保证本地动画库与字体正常加载）：

```bash
python -m http.server 8765 --bind 127.0.0.1
# 浏览器打开 http://127.0.0.1:8765/
```

也可以直接双击 `index.html`；此时浏览器会拦截本地 ES module，动画库回退到 CDN、字体从 Google Fonts 加载，需要联网。

## 操作

| 操作 | 说明 |
|---|---|
| `←` `→` / 滚轮 / 触屏左右滑 | 翻页；第 3 页流水线会按步推进 |
| `Space` / `PageDown` / `PageUp` | 翻页 |
| `Home` / `End` | 首页 / 尾页 |
| `B` | 动态 / 静态（低功耗）切换 |
| `Esc` | 页面总览 |
| `P` | 演讲者视图（当前页、下一页、讲稿、计时、观众屏） |

演讲者视图内：`?` 看快捷键，`A` 自动翻页，`R` 排练，`L` 激光笔，`C` 圈选，`X` 清除，`B`/`W`/`F` 观众屏黑屏/白屏/冻结。

## 文件

- `index.html`：完整单文件演示（内嵌 CSS / JS / 讲稿 / 8 张项目图片）
- `assets/motion.min.js`：本地动画库（来自 guizang-ppt-skill）

## 内容口径

- 391 项 pytest、4/4 IoU、6/6 真实图两路展平成功、12 个联合组合（4 OK / 8 LOCAL_RISK）、六页 Web、31 例 777 个文件。
- 合成真值直线度误差：输入 0.0059 → 传统 0.00027 / UVDoc 0.0034（来自 `runs/final-merge-20261218/experiments/dewarp/result_compare.md`）。
- 真实双帧不确定像素 64.6%，状态 `LOCAL_RISK`（来自融合验收结果）。
- 公网入口：魔搭创空间 `huiguo/Paper-Scan`。

## 校验（修改后重跑）

使用 guizang-ppt-skill 自带的脚本，把 `<skill-dir>` 换成本机技能目录：

```bash
node "<skill-dir>/scripts/validate-presenter-mode.mjs" index.html --target-minutes 8
node "<skill-dir>/scripts/check-presenter-runtime-sync.mjs" index.html
```
