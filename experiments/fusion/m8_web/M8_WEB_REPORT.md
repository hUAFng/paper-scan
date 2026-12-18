# M8 网页系统开发报告

本目录提供成员 B 的网页原型和后端适配层。网页不复制融合或展平算法，所有处理调用 `core.joint.recover()`，普通扫描保留 `app.scan_one()` 的原有灰度行为。

## 当前实现

- 首页、普通扫描、曲面展平、多帧融合、联合恢复、实验评估六个页面。
- 上传校验、1 张或 2–8 张数量限制、单文件15 MiB、总量80 MiB、单图2000万像素、输出尺寸上限。
- 原色、增强、融合中间结果、反向网格可视化、valid/unreliable/uncertain 掩膜和权重热力图。
- BA / AB、平均 / 中值 / M4.1 weighted、traditional / model、参考帧与工作长边参数。
- 失败时清空本次结果，部分融合结果明确标为“仅融合中间图”。
- 下载原色、增强、掩膜、诊断 JSON 和可选 OCR TXT。临时上传副本在调用结束后清理，结果目录按一小时过期清理。
- OCR 使用 Python 3.13 可用的 `rapidocr`，没有真值时只展示文字，不计算 CER。

## 运行

```powershell
cd D:\paper-scan
.\.venv\Scripts\python.exe -m experiments.fusion.m8_web.web_app
```

服务默认绑定 `127.0.0.1:7860`，不启用公开分享。

## 约束

当前 AGENTS.md 将 `app/` 登记为成员 A 所有，因此 M8 原型暂存于成员 B 的实验目录，未修改 `app/`、`core/contracts.py`、`core/fusion/`、`core/dewarp/` 或冻结算法。正式迁移到 `app/` 需双方在集成分支上再次确认。

## 已知限制

- UVDoc model 路径要求本机已有 `models/uvdoc-grid/` 权重，缺失时显示真实依赖/模型失败。
- Standard 彩色模式与原有灰度 `scan_one()` 是两条不同路径。
- 风险掩膜只代表已检测证据，不能保证共同遮挡内容正确。
