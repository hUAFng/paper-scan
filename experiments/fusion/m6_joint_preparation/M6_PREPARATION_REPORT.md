# M6 联合恢复前置验收 · 2026-12-16

结论：两条真实展平实现都能接收冻结融合器的合成输入，返回的像素坐标方向与图像一致。两条路径均有局部风险。尚无新拍联合样本，不能评价真实曲面恢复质量或处理顺序优劣。

## Git 与隔离验收

|远端分支|本轮开发前复核 SHA|
|---|---|
|main|2d6aaffd00b5b728aa2e6f1f2490c5b81f6af521|
|setup/collaboration|b0e7eac06c113b24d766b617bca2fcd341dcbbed|
|feature/fusion|b92c23651cabae838cacca751d4684ef285ea581|
|feature/dewarp|c4ffcf92dcf7a1c8004565ea97035323961e6608|

git fetch origin 后检查 A 的传统文字行拟合、UVDoc 网格推理、CLI、E01 报告及测试。传统路径至少需要三条可拟合文字行。两边 core/contracts.py 同一 Git 对象 9f8bf2459b980c3822f3b3f918cab2a7e1e8e763，CONTRACT_VERSION 1.0，pyproject.toml 与归属规则一致。A 的融合和 B 的展平各自仍为占位。没有合并或切换分支。

通过 git archive 导出 A 的测试所需目录。首次普通 pytest 加载了本机可编辑安装的 B 融合实现，导致 A 的占位断言失败（132 通过、1 失败、7 跳过）。改用 python -S 手动追加依赖目录并核实模块路径，未改测试。A 快照无权重 133 通过、7 跳过；配置模型后 140 通过、0 跳过。每次 6 条 NumPy 空样本统计警告，来自 tests/test_pipeline.py 两个 TestMetrics 用例。没有据此认定真实曲面验收完成。

模型依赖 dewarp 可选组 onnxruntime>=1.19。使用已有 OCR 环境 1.32.0，输入 RGB 1×3×720×496，输出 1×2×45×31，转换为绝对反向坐标。仅在本地快照放置 [UVDoc 网格权重](https://huggingface.co/fredcallagan/uvdoc-grid-onnx/tree/39c8284d324446cfbbba3fd0695c2b3358fefaca)，SHA-256 如下。

- UVDoc_grid.onnx 044b406398e8accf2b8c896043f22d318221e443bb095c55d184e97f3eb003f7
- UVDoc_grid.onnx.data 3a58a04944e59578200d7b0ed02ccb3ade934e9d88efa21454fbb8b53fa40f02

## 合成实验

synthetic.py 的 9 张网格含奇数画布、恒等、四向平移、90° 旋转、放大、三倍缩小、亚像素平移。逐像素对照独立索引真值，668 个输出位置 × 4 个布尔层（有效、不可靠、不确定、越界），差异 0。pytest 另测空洞、全无效、非有限值、三次插值、细小风险、退化、拒帧、融合失败、展平失败、占位、缺依赖、成功缺网格及异常尺寸等。

probe.py 对 A 快照的展平源码与指定 Git 对象逐文件核对，在独立模块名下使用相同契约。随机种子 6 生成 600×400 弯行图案和右移 3、下移 2 像素的第二帧，两帧均采用，第二帧实际走 homography。输出宽 501、高 333，共 166833 像素。下表为 OCR 环境一次运行，耗时含融合至增强，不含独立复算和存盘。整个探测进程峰值工作集 262037504 字节。

|实现|状态|耗时 ms|有效|越界|不可靠|不确定|网格复算最大通道差|
|---|---|---:|---:|---:|---:|---:|---:|
|B 当前占位|NOT_IMPLEMENTED|220.99|—|—|—|—|—|
|A traditional|LOCAL_RISK|282.57|160442|6391|6391|1184|0|
|A model|LOCAL_RISK|740.28|157625|0|9208|0|0|

A 的两条路径均用最近邻处理几何掩膜。实验额外使用与图像插值相符的保守支撑。传统为双线性、白色常量边界，模型为三次插值、复制边界。模型网格左上角差分行列式有 7564 个零、0 个负值。与低分辨率网格放大时边缘重复相符，尚需 A 确认边缘策略。四角检查后将涉及的 9208 个顶点标为无效及不可靠，未将其解释为光度损失。几何一致不代表弯行已经校直。指定外部环境也实测传统路径通过，模型缺 onnxruntime 时返回 DEPENDENCY_MISSING，无最终图。

## 回归、复现和本地证据

Windows，Python 3.13.5，opencv-python 5.1.0.95，NumPy 2.5.5。使用项目内 .venv 的 pytest 9.2.0 和 Ruff 0.17.7。原有 119、新增 31 分别运行并合跑 150 通过，合跑 6 条同源警告。Ruff 检查 core/fusion、M6 工具与新测试通过。core.quad --self-check 为 4/4，IoU 均 1，仅代表评测器自检。

|app.cli --no-gui 输入|MD5 前缀|shape|退出码|
|---|---|---|---|
|1_grid.jpg|找不到可信四角|—|1|
|1_shadow.jpg|86b111aa7ff5|1211x938|0|
|1_shant.jpg|7d7ee6b37381|786x1356|0|
|1_shant_avg_light.jpg|0ce3592dbb5d|585x856|0|
|20261117-2034_raw.jpg|b6f368b4e96b|1011x882|0|
|2_pair_lite.jpg|9fc8b7a6495a|910x1308|0|

六张首行结果与 M4 记录一致。core、app、pyproject.toml、.gitignore 相对 54d2aa30bfcccdb7119077fcbb7934e9a4f3cf36 无差异。历史清单 5954 个文件 SHA-256 一致，覆盖原图、DOCX、OCR 真值及此前实验，不含 Python 缓存。

从仓库根目录执行。普通测试和 synthetic 不要求历史私有数据。evidence 与 regression 依赖本地 M5 清单，probe 依赖 evidence 快照。模型测试另需按 A 的 models/README.md 将两个文件放入快照 member_a/models/uvdoc-grid，使用装有运行时的解释器。

~~~powershell
$m = "experiments.fusion.m6_joint_preparation"
$py = "D:/paper-scan.venv/Scripts/python.exe"
& $py -m "$m.evidence"
& $py -m "$m.synthetic"
& $py -m "$m.probe"
& D:/paper-scan-ocr.venv/Scripts/python.exe -m "$m.probe"
& .venv/Scripts/python.exe -m pytest tests/test_fusion_m6.py
& .venv/Scripts/python.exe -m "$m.regression"
~~~

本次 runs/ 仅留本地。preflight-20261216-160543-458605 保存清单、A 快照及 a_isolated.log、a_weights.log。synthetic-20261216-161343-806082 保存逐点 NPZ 和 checks.json。probe-20261216-161345-049999 与 probe-20261216-161419-200108 分别保存外部基础环境和 OCR 环境结果。accept-20261216-161308-975706 保存回归日志与 integrity.json。

后续见 [处理规范](JOINT_PIPELINE_SPEC.md)、[待拍清单](JOINT_CAPTURE_PLAN.md) 和 [网页提案](WEB_FUNCTION_SPEC.md)。双方确认提交和退化边界处理后再建立共同集成分支。
