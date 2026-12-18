# M9 · ModelScope 创空间交付与验收

2026-12-17 在 feature/web 的 a90f723 基础上验证。发布前必须核实当前账号、空间所有者和零费用配置。未确认时停止，不开通 PAI-EAS、GPU、付费存储或其他计费服务。

## 平台选择

[创建指南](https://modelscope.cn/docs/studios/create)和[卡片规范](https://modelscope.cn/docs/studios/studio-card)要求根目录提供 README.md。Gradio 默认运行 app.py，本包同时声明 deployspec.entry_file。requirements.txt 每行一个 Python 包。若需系统依赖平台会先装 packages.txt。本包使用 headless OpenCV，省去桌面图形依赖。

[资源说明](https://modelscope.cn/docs/studios/resource-selections)描述 2v CPU/16 GB，新用户免费资源闲置后休眠，访问可唤醒。实查[硬件接口](https://modelscope.cn/openapi/v1/studios/hardware)仅列出 free 的 platform/2v-cpu-8g-mem，支持 Gradio。按较小规格准备。没有确认固定休眠时长或个人配额。[镜像](https://modelscope.cn/openapi/v1/studios/base-images)默认 ubuntu22.04-py312-torch2.10.0-modelscope1.37.0，[SDK](https://modelscope.cn/openapi/v1/studios/sdk-versions?sdk_type=gradio)默认 Gradio 6.29.1。均需在空间设置复核。

## 构建与复验

在仓库根目录执行以下 PowerShell 命令。打包器临时复制 M8.1 package_space.py 和模板，走原白名单后替换入口和依赖，排除会遮蔽 app.py 的本地 app 包。正式仓库要求 Python 3.13+，独立部署包只运行已验证的源码子集，不在 3.12 安装整个项目。

~~~powershell
$m = 'experiments/fusion/m9_deployment'
.venv/Scripts/python.exe $m/package_studio.py
.venv/Scripts/python.exe -m pytest
.venv/Scripts/python.exe -m core.quad --self-check
uv pip compile --python-version 3.12 --python-platform x86_64-manylinux_2_35 --only-binary :all: $m/requirements.txt -o $m/runs/linux-lock.txt
uv venv --python 3.12 $m/runs/recheck
$x = (Resolve-Path $m/runs/recheck/Scripts/python.exe).Path
uv pip install --python $x -r $m/requirements.txt
uv pip check --python $x
$dir = Join-Path $m ('runs/test-' + [guid]::NewGuid())
& $x -m zipfile -e $m/runs/modelscope.zip $dir
Push-Location $dir
& $x -c 'import app; app.main(True)'
Pop-Location
~~~

另一个终端在仓库根目录执行以下命令。服务端串行处理，队列最多 4，页面只提交四个枚举，图片均为服务端合成。校验脚本会逐一检查首帧、恢复图、风险图。

~~~powershell
experiments/fusion/m9_deployment/runs/recheck/Scripts/python.exe -m experiments.fusion.m9_deployment.smoke http://127.0.0.1:7889
~~~

## 发布步骤

1. 登录[创空间](https://modelscope.cn/studios)。如提示实名或验证码，由本人在官方页面完成。不要在聊天、源码或 Git 地址中提供令牌。先查本人已有 Paper-Scan 空间。如不存在，选择编程式自定义创建，公开，Gradio，确认免费 CPU、无付费附加项和正确的项目许可。已有空间先比对文件，保留所有者配置与许可。
2. 只提交本次 ZIP 全新解压的内容，保持目录层级。当前干净目录为 runs/publish。禁止上传 runs 本身、stage、cold、项目根目录或模型缓存。根目录应有 app.py、README.md、requirements.txt、UVDoc-LICENSE、core、experiments 和 models（仅说明）。不要直接把 ZIP 当入口。空间文件页可添加文件，也可在独立的空间 Git 仓库审查差异后提交，不更改项目 origin。
3. 在空间内容选择立即发布或在设置选择上线，更新后按平台提示重启。实际监听 0.0.0.0:7860，不开 share。检查日志有无预装 OpenCV 冲突、NumPy ABI 错误、缺失动态库或构建超时。失败时停止发布或下线并恢复上一已验收空间版本，不切换付费资源。
4. 模型由 M8 space_entry.initialize 从 fredcallagan/uvdoc-grid-onnx 的 39c8284d324446cfbbba3fd0695c2b3358fefaca 获取。下载、缓存均逐文件校验。未通过时禁用模型路径，不替换成传统输出。普通运行盘重启可能清空。若魔搭无法连接 Hugging Face，先验证网络与许可，再由双方另行批准可信镜像，保留相同摘要，不自动传权重或关闭校验。
5. 从未登录窗口验证实际公开 URL、首屏和实验评估表。运行全部组合，记录冷启动、热运行及失败，区分排队、网络与页面显示的服务端秒数。CPU 秒是进程时间差，Linux RSS 是进程累计高水位，均不等于实例总量。再核对平台监控。确认匿名可访问和 UVDoc 可用后，才为稳定的空间地址生成二维码并扫码复核。
