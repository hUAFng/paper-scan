# 合成演示部署预演

在仓库根执行 python -m experiments.fusion.m81_web_validation.package_space。将 runs/space.zip 解压到新目录，使用 Python 3.13 安装 python -m pip install -r requirements.txt，启动 python app.py。默认回环 7860，在 Space 使用 SPACE_ID 和 PORT。仅准备文件，未创建服务。禁止发布整个仓库或运行完整版入口。

README YAML 指定 Gradio 6.33.1、Python 3.13 和 app.py。packages.txt 列出 Debian 系统依赖。UVDoc Apache-2.0 导出固定为 fredcallagan/uvdoc-grid-onnx 提交 39c8284d324446cfbbba3fd0695c2b3358fefaca，两项摘要均与公开 API 的 LFS SHA-256 一致。启动时缺失才下载到 models/uvdoc-grid，校验失败中止。缓存随临时磁盘重建。models/README.md 是历史说明，部署以 space_entry.py 为准。失败先查 Build Logs 中 Python 和 wheel，再查 Runtime Logs 的模型校验及端口。公开仓库文件和生成结果一律视为公开。无需 Token，未来敏感变量只用 Settings 的 Secrets。

官方 Spaces Overview 说明 CPU Basic 2 核 16 GB，计算硬件无小时费，创建 Gradio 计算型 Space 有付费计划门槛。未核实本人账户资格，需登录确认权限、可见性和费用，不自动升级。核查资料见 [概览](https://huggingface.co/docs/hub/spaces-overview)、[配置](https://huggingface.co/docs/hub/spaces-config-reference)、[依赖](https://huggingface.co/docs/hub/spaces-dependencies)。

Windows 3.13.5 新 venv 先安装项目 web/dewarp/eval，随后离线核对六个直接固定版本，pip check 正常。解压到独立临时目录并断言实际模块根，在无权重时返回 DEPENDENCY_MISSING，放入本地已校验副本后三示例分别 OK、LOCAL_RISK、LOCAL_RISK。未实测远程冷下载、最小依赖从零构建及 Linux 运行，Docker 未连接，WSL 枚举被拒。
