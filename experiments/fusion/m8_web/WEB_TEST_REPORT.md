# M8 Web test report

已执行：

- `python -m compileall -q experiments/fusion/m8_web`
- `python -m ruff check experiments/fusion/m8_web tests/test_fusion_m8_web.py`
- `python -m pytest tests/test_fusion_m8_web.py -q`
- 后端真实 smoke：原有灰度扫描、传统展平、平均融合、BA 传统联合恢复。
- Gradio `build_app()` 成功创建 70 个组件。
- 浏览器实际加载 `http://127.0.0.1:7860/`，首页和联合恢复页均可见。
- 真实 J01 输入的七种核心组合均已运行，结果和耗时见 `performance.csv`。
- RapidOCR 3.10.1 在 Python 3.13.5 上实际运行，识别61项，未计算 CER。

真实 smoke 结果记录在最终 M8 汇报中。统一彩色 Standard Scan 对 `data/raw/1_shadow.jpg` 返回 `DETECTION_FAILED`，该拒识被保留而没有伪造图像。
