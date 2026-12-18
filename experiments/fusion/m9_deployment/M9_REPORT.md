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

## 联合异常分类修复同步验收 · 2026-12-17

- 修复提交 `731e9b9af5f8fd125b89a6704e2ef79880248eaa` 已分别快进同步到 GitHub `integration/joint`（远程 SHA `eb6ff7f8df2e834de4ff9476b6cd2722d2e3adc6`）和 `feature/web`（远程 SHA `25ed05fdd42e381dc419438dd28cda6c3fd3a430`）。网页分支原有 M9 提交 `7c9d48c`、`1093ee9` 均保留。没有推送 `main`。
- `integration/joint` 全量 pytest：333 passed，6 条 NumPy 警告。`feature/web` 全量 pytest：374 passed，6 条相同警告。修改范围 Ruff 通过，四角自检 4/4 且 IoU=1.0000。目录扫描观察到 `1_grid.jpg` 被既有拒识，其余四张在批处理输出成功；单独补跑 `2_pair_lite.jpg` 成功（MD5 `9fc8b7a6495a`，尺寸 `910x1308`）。
- 新版 ZIP SHA-256：`2caac775ece34001220b3277db0769825aadc06047859d17ca99e2e7c7bee15f`。包内 `core/joint/pipeline.py` 含 `INVALID_DEWARP`、`INVALID_GRID`、`NO_VALID_OUTPUT` 分类，且没有私人照片、DOCX、真值或凭据。M9 本地 smoke 连接实际 Gradio 服务并覆盖17个合法组合，其中10个合成结果带图像返回，7个 UVDoc 组合因当前网络无法下载模型而正确返回 `DEPENDENCY_MISSING`；因此整组 smoke 以失败退出，未把 UVDoc 记为通过。此前下载并校验的固定模型记录仍见上文，但本次启动未能复用缓存。
- 创空间页面当前仍显示“未部署”，内容是旧上传包。已打开上传表单，但当前浏览器的本地文件选择器没有弹出，尚未替换文件。没有完成 Linux 容器构建、空间部署、匿名公网测试、云端性能测试或费用确认，因此没有公网访问链接或二维码。未触发部署，也未产生付费资源。
- 修复只改变 `core/joint/pipeline.py` 的异常分类和专项测试。`core/contracts.py` 公共契约仍为 1.0，冻结融合实现未改，成员 A 的 `core/dewarp/` 文件未进入本次修复提交。

## 修复包上传及联网复验（2026-12-17）

本节更新上次未上传、未通过模型测试的记录。两个分支分别应用了 731e9b9 的补丁，保留各自父提交。创空间 master 提交 a9f6549028f7f5572d8453b39d46828674303289 中的 app.py、modelscope.zip、README.md、requirements.txt、UVDoc-LICENSE 与修复包一致。

Windows Python 3.12 隔离环境运行修复包 app.start(local=True)，固定版本 UVDoc 下载与双文件 SHA-256 校验耗时 52.13 s，首次 ONNX 会话加载 728.7 ms。使用 smoke 模块请求本机 7889 端口，17/17 组合均返回可校验的图像，退出码 0。7 项模型路径全部产图。自适应 M4.1 + UVDoc 的 BA 和 AB 分别耗时 9.61 s 和 12.37 s，均提示 LOCAL_RISK。该测试只验证请求和产图，不保证恢复质量。网页分支 pytest 再次通过 374 项，四角自检 4/4。

创空间部署向导显示免费按需 2 vCPU、8 GB、Ubuntu 22.04、Python 3.12、Gradio 6.29.1。以上性能均为本机数据，云端构建和访问仍待验收。

## 首次公网验收（2026-12-17，部分通过）

[创空间入口](https://www.modelscope.cn/studios/huiguo/Paper-Scan) · [已解码核对的二维码](Paper-Scan.png)

魔搭 master a9f65490 在上述免费 CPU 上完成构建并显示运行中。已登录浏览器通过创空间页面实测，仅合成输入，没有上传或 OCR。实验评估页显示历史指标。独立匿名客户端访问应用子域 /config 收到 403，尚未验证免登录访问。

| M4.1 合成任务 | 服务端秒 | CPU 秒 | 进程峰值 MiB |
|---|---:|---:|---:|
| 融合 | 3.97 | 3.09 | 535.1 |
| 传统 BA | 3.65 | 3.68 | 683.0 |
| 传统 AB | 4.20 | 4.33 | 987.2 |

各一次，均提示 LOCAL_RISK。峰值为进程累计高水位。云端 UVDoc 初始化出现 URLError，未取得云端模型加载时间，不能认定全部功能通过。

离线候选包在原 ZIP 内新增经校验的两个未修改模型文件及来源与 MIT 声明，保留 Apache 2.0 许可。固定版本模型卡和上游 LICENSE 均已读取。新 ZIP SHA-256 为 65f4d9c0aa5752a5eb9c5c0c65049c2c6f8d64999b04b15d90586a8be4a192c2。本机解包后校验 0.17 s，会话加载 437.0 ms。须成对更新 app.py 和 modelscope.zip 并重新验收云端模型。GitHub 不收录模型。

## 离线模型版公网复验

魔搭 master d24a1e57 已通过网页同步 app.py 和 modelscope.zip 并重新部署，沿用免费 CPU。状态运行中。无需从容器访问 Hugging Face。云端 UVDoc 获取与校验 0.06 s，首次会话加载 192.5 ms，缓存 False。仅合成示例，上传及 OCR 关闭。

| 浏览器实测 | 状态 | 服务端秒 | CPU 秒 | 进程峰值 MiB |
|---|---|---:|---:|---:|
| UVDoc 单帧 | OK | 1.17 | 1.61 | 539.0 |
| M4.1 + UVDoc BA | LOCAL_RISK | 3.69 | 4.27 | 810.4 |
| M4.1 + UVDoc AB | LOCAL_RISK | 4.55 | 5.99 | 840.2 |

每项单次。局部风险提示保留。两轮公网实测覆盖关键路径，17 项全覆盖来自本机。未验证匿名浏览器和完整容器冷启动耗时。上节的模型不可用问题已解决。
