# 集成冻结多帧融合与曲面展平，提供双顺序恢复和 E06 验收记录

建议从 integration/joint 向 main 发起草稿 PR，等待双方审阅。

- 保留 B 的多帧融合提交与 A 已合入的展平实现。公共契约保持 1.0，原 CLI、网页入口和权重参数未变。
- 引入 core/joint 无界面后端，保留锚点、反向网格、拒帧原因和三类掩膜。合并双方真实入口测试，保留未知方法和参数校验。
- 运行 python -m pytest 得到 307 项通过、6 条原有警告。python -m core.quad --self-check 为 4/4，默认扫描六图与两个基准一致。python -m ruff check . 有 20 条 main 遗留问题，变更范围检查通过。
- UVDoc 旧规则网格 7564 个零面积单元复测为 0。真实五组共 20 次联合调用均产图。J05 的共同遮挡无法恢复，风险层存在漏报。不同展平方法的原色 CER 顺序不同。
- 请重点审查掩膜传播、AB 帧序映射、失败语义、增强前版本保留、联合路径内存和 J05 局限。私有照片、文字、模型及运行产物均未上传。

详细记录见 experiments/fusion/m7_integration/M7_INTEGRATION_REPORT.md。
