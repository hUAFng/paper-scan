# 联合运行环境

Windows，Python 3.13.5。开发解释器为项目内 .venv/Scripts/python.exe。没有修改全局 Python 或 pyproject.toml。PowerShell 在当前进程将已有相邻 paper-scan-ocr.venv 的 Lib/site-packages 加入 PYTHONPATH，同时设置 OMP_NUM_THREADS=2、OPENBLAS_NUM_THREADS=1、MKL_NUM_THREADS=1。NumPy 2.5.5、opencv-python 5.1.0.95（cv2 5.1.0）、onnxruntime 1.32.0、rapidocr-onnxruntime 1.2.3、RapidFuzz 3.14.7、pytest 9.2.0、Ruff 0.17.7。OCR 使用 M5 引擎，CPU 会话内 4 线程、会话间 1 线程。E06 和性能实验 OpenCV 4 线程。

从项目根运行。当前机器真实实验一条命令（复用已有 OCR 解释器）如下。

~~~powershell
& ..\paper-scan-ocr.venv\Scripts\python.exe -m experiments.fusion.m7_integration.experiment
~~~

与本次开发环境一致的完整执行方式如下。数据路径、输入名和固定版面见 audit.py 与 evaluate.py。新页面需另行标注；该评价入口只接受已核对的印刷稿。

~~~powershell
$env:PYTHONUTF8 = '1'
$env:PYTHONPATH = (Resolve-Path ..\paper-scan-ocr.venv\Lib\site-packages).Path
$env:OMP_NUM_THREADS = '2'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$py = '.\.venv\Scripts\python.exe'
$m = 'experiments.fusion.m7_integration'
& $py -m "$m.validate"
& $py -m "$m.synthetic"
& $py -m "$m.experiment"
& $py -m "$m.performance"
& $py -m pytest
& $py -m ruff check .
& $py -m core.quad --self-check
~~~

本次实际将 experiment --no-ocr 与 recognize.recognize、evaluate.evaluate 分段运行，共用独立时间戳目录。单次性能测试另起进程串行执行。启动器使用 python -m，不依赖其他 worktree。core 是命名空间包，实际包含当前仓库 core 与已有 editable 查找器。已核对 core.fusion.pipeline、core.dewarp.pipeline、core.joint 的 __file__ 全部位于本仓库对应源码目录。回放历史快照时用 -S 加源目录优先和显式依赖路径，避免加载其他可编辑安装。

按 models/README.md 核对 UVDoc 原仓库 MIT、[网格导出](https://huggingface.co/fredcallagan/uvdoc-grid-onnx/tree/39c8284d324446cfbbba3fd0695c2b3358fefaca) Apache-2.0。本地从 M6 已验证缓存复制两个文件和 LICENSE 至 models/uvdoc-grid，核对 Apache License 2.0 正文及 SHA-256。权重未进 Git。

|文件|SHA-256|
|---|---|
|UVDoc_grid.onnx|044b406398e8accf2b8c896043f22d318221e443bb095c55d184e97f3eb003f7|
|UVDoc_grid.onnx.data|3a58a04944e59578200d7b0ed02ccb3ade934e9d88efa21454fbb8b53fa40f02|
