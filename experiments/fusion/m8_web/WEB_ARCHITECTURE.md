# M8 Web architecture

`web_app.py` 只负责 Gradio Blocks、控件和显示。`web_backend.py` 负责受控临时复制、格式/尺寸/数量校验、核心调用、BGR→RGB 边界转换、掩膜编码、摘要清理和下载文件。

每次请求先在系统临时目录建立随机任务目录。上传源文件不暴露给核心算法，文件名重写为 `frame-N.image`。结果使用随机目录，诊断摘要剔除本机路径、原始输入列表和 NumPy 大数组。请求完成后删除上传副本，旧下载每小时清理。

状态映射保留 `OK`、`LOCAL_RISK` 和所有真实失败状态。`Result.partial` 只有在融合对象成功且有图像时才显示部分结果。
