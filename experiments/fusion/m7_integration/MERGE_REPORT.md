# M7 本地合并记录

2026-12-17 执行 git status、git fetch origin --prune、git branch -avv、git log --graph --oneline --decorate --all -n 50。远端未见 integration/joint。初始本地 feature/fusion 与远端相同，无已跟踪修改。未跟踪 5 份 DOCX，另有被忽略的照片、权重、虚拟环境及旧实验。原始 40 个文件先复制到本地 runs/preflight-20261217-010051-787/original 并校验 SHA-256。仅通过本地 .git/info/exclude 排除 data/joint/。

|引用|SHA|
|---|---|
|共同祖先、本地 main|2d6aaffd00b5b728aa2e6f1f2490c5b81f6af521|
|origin/feature/dewarp|7f50e3085c12e70c012e435912e5768bee847463|
|origin/main，合并第一父|111a2cfa4ad3c407ad2bf229c4b9a2b0ccaf39dd|
|origin/feature/fusion，第二父|d4c81173d74f96bd17f0eb1c1a7e4f064ab038cc|
|integration/joint 合并点|c9925c82928c8f17cd4a7fc65b9a28833d8ca8b2|

A 已进入 main，B 尚未进入。先在分离 HEAD 的独立工作树执行 --no-ff --no-commit 试合并。对照新文件路径无碰撞后，原仓库使用 --no-overwrite-ignore 从 origin/main 建 integration/joint，再做同样合并。试合并工作树在核实仅有预期变更后结束试合并，留作 main 静态对照。

共同修改仅 tests/test_pipeline.py，自动合并无文本冲突。复核 TestDewarpEntry、两边未知方法、weighted 恒等、输入校验和 TestMetrics 均保留。将 TestFusionPlaceholder 更新为 TestFusionEntry，调整测试名与说明。契约测试和 M6 的故障注入继续检查 NOT_IMPLEMENTED。旧探针的 B 占位断言仅在 d4c8117 隔离快照运行。

core/fusion 与 54d2aa30bfcccdb7119077fcbb7934e9a4f3cf36 一致。core/dewarp、core/scan.py、core/contracts.py、app 与第一父一致。保留公共契约 1.0 和原依赖配置。未调整权重、配准、展平或风险阈值。
