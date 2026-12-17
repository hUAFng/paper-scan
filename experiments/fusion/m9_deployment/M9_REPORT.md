# M9 本地验收记录 · 2026-12-17

已完成本机部署准备，尚未验证账号空间和实际费用，未上线。没有公网测速、正式访问地址或二维码。操作见 [部署指南](DEPLOYMENT.md)。

- 仓库 Python 3.13 环境运行 339 项既有测试和 9 项部署测试，348 passed，6 条原有 NumPy 警告。M9 Ruff 通过。四角自检 4/4，IoU 均为 1.0000。六图 scan_one 五张成功，仅 1_grid.jpg 既有拒识。
- M9 隔离 Windows Python 3.12.16 环境检查 57 个包通过。Gradio 从 6.33.1 换为平台默认 6.29.1，因其要求 Pillow <13，改用 12.3.0。opencv-python-headless 5.1.0.95、NumPy 2.5.5、onnxruntime 1.32.0、pandas 3.1.2。未动主环境或 M8.1。
- uv 对 CPython 3.12、x86_64-manylinux_2_35 仅二进制解析 56 个包。Docker 引擎未运行，自动审批拒绝启动，未实测 Linux 预装镜像。公开接口快照见 runs 下 hardware、base-images、sdk-versions 三个 JSON。
- 从空缓存下载两份固定版本模型，SHA-256 与原清单相同。ONNX 为 044b406398e8accf2b8c896043f22d318221e443bb095c55d184e97f3eb003f7，外部数据为 3a58a04944e59578200d7b0ed02ccb3ade934e9d88efa21454fbb8b53fa40f02。本地启动再次校验用时 0.19 秒，CPU 会话首次创建 680.7 毫秒。未测冷下载耗时。
- 解压版浏览器首页已显示模型就绪。真实 Gradio API 17 组均产图并用 Pillow 校验，7 次 OK、10 次 LOCAL_RISK。部分测试与 pytest 并行，以下是 Windows 单次功能记录，不用于性能排名。跑通后仅整理导入格式、等价字典写法与卡片元数据，最终包再跑全套 pytest。
- 最终 runs/modelscope.zip 共 31 项，SHA-256 为 7b4ef2bd81dce665df7dd5bc821b761e455a050e280dd325a2860d5d9b74804c。仅发布白名单源码、汇总指标、配置与许可，未包含模型、私人文档或历史图片。ZIP 和环境保留本机。

## 实际请求记录

单独融合忽略展平和顺序，单独展平忽略融合和顺序。

- ('多帧融合', '平均', '传统', 'BA · 先融合') OK · 服务端 6.47 s · CPU 5.06 s
- ('多帧融合', '中值', '传统', 'BA · 先融合') OK · 服务端 6.42 s · CPU 5.11 s
- ('多帧融合', '自适应 M4.1', '传统', 'BA · 先融合') LOCAL_RISK · 服务端 7.63 s · CPU 6.45 s
- ('曲面展平', '平均', '传统', 'BA · 先融合') LOCAL_RISK · 服务端 1.95 s · CPU 1.50 s
- ('曲面展平', '平均', 'UVDoc', 'BA · 先融合') OK · 服务端 2.74 s · CPU 16.53 s
- ('联合恢复', '平均', '传统', 'BA · 先融合') LOCAL_RISK · 服务端 9.83 s · CPU 6.11 s
- ('联合恢复', '平均', '传统', 'AB · 先展平') LOCAL_RISK · 服务端 8.63 s · CPU 7.58 s
- ('联合恢复', '平均', 'UVDoc', 'BA · 先融合') OK · 服务端 9.91 s · CPU 20.66 s
- ('联合恢复', '平均', 'UVDoc', 'AB · 先展平') OK · 服务端 10.93 s · CPU 52.42 s
- ('联合恢复', '中值', '传统', 'BA · 先融合') LOCAL_RISK · 服务端 6.64 s · CPU 6.50 s
- ('联合恢复', '中值', '传统', 'AB · 先展平') LOCAL_RISK · 服务端 6.37 s · CPU 5.44 s
- ('联合恢复', '中值', 'UVDoc', 'BA · 先融合') OK · 服务端 3.36 s · CPU 14.34 s
- ('联合恢复', '中值', 'UVDoc', 'AB · 先展平') OK · 服务端 8.09 s · CPU 41.66 s
- ('联合恢复', '自适应 M4.1', '传统', 'BA · 先融合') LOCAL_RISK · 服务端 9.28 s · CPU 8.80 s
- ('联合恢复', '自适应 M4.1', '传统', 'AB · 先展平') LOCAL_RISK · 服务端 8.34 s · CPU 7.78 s
- ('联合恢复', '自适应 M4.1', 'UVDoc', 'BA · 先融合') LOCAL_RISK · 服务端 4.64 s · CPU 15.84 s
- ('联合恢复', '自适应 M4.1', 'UVDoc', 'AB · 先展平') LOCAL_RISK · 服务端 5.75 s · CPU 40.36 s
