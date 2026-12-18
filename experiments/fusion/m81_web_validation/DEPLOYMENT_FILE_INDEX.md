# 部署文件

- package_space.py 生成 runs/space.zip。包含 core 的 Python 源码、app 包入口、网页模块、根入口和系统依赖，排除历史实验、测试素材及权重。
- deployment/ 提供 README 模板、requirements.txt 与 UVDoc-LICENSE。
- 正式网页源码现在位于 app/web/。space_entry.py 校验模型并启动合成版，examples.py 生成演示，evaluation_data.py 提供历史指标。
- experiments/fusion/m8_web/ 保留为 M8 阶段实验记录和原型快照；M9/M9.1 部署文件不随本次源码迁移改动。
- 本机保留 clean_environment_install.log、runs/requirements.log、runs/final.log 和 screenshots/。
