# 联合恢复前的检查清单

2026-12-16 核查时 GitHub 仅见 main、setup/collaboration 和 feature/fusion。未见 feature/dewarp。main 的 core/dewarp/pipeline.py 仍为占位，契约 1.0。传入合法 BGR 和 bool 掩膜的本地同版调用通过失败契约检查，success=False、NOT_IMPLEMENTED、image/grid/valid_mask 均为空。tests/test_contracts.py 有数据结构、网格形状及类型检查，未见真实展平效果、几何逆映射或掩膜传播验收。不能据远程状态判断成员 A 的未推送进度。

## 联调顺序

原始照片 → EXIF 方向与统一尺寸 → SIFT 双向匹配及 RANSAC → M4.1 鲁棒融合 → 成员 A 展平 → 最终彩色或灰度增强 → 恢复图与风险叠加。

- [x] 冻结 54d2aa3，确认 fuse_documents、FusionResult 与共同契约 1.0。无参考图参与生产输入。
- [ ] A 提供实现 SHA、方法、模型来源和依赖、有效输入范围、输出尺寸和失败语义。B 提供 image、valid_mask、unreliable_mask、diagnostics["uncertain_mask"] 及参考帧编号。保存 frame_indices 和原图到工作画布的变换。
- [ ] 先 assert_fusion_result。失败停止，不能把失败图交给展平。用 dewarp_document(image, valid_mask=valid_mask) 后 assert_dewarp_result，另验证成功时 grid 和 valid_mask 非空。占位或缺网格时明确返回不可联调状态。
- [ ] 确认 grid[y,x]=(x_in,y_in) 为展平输出到融合图的反向像素坐标，float32、Hout×Wout×2，有限且尺度与像素中心一致。图像只重采样一次。A 已返回展平图时只对掩膜复用网格。
- [ ] 对连续坐标检查边界。以同一双线性支撑采样 float(valid_mask)，要求所有正贡献邻点有效，并与 A.valid_mask、边界条件相交。边界外按无效处理。风险和不确定性分别用正贡献邻点的逻辑或，风险再并入输出无效区。最近邻可用于显示，不能让细小风险在缩放中静默消失。禁止把不确定性当作共同损失。
- [ ] 验证单位网格、正负平移、奇数尺寸、旋转、局部空洞、越界、非有限值、输出异尺寸、全无效、部分拒识及共同遮挡。逐像素比较坐标标志和三类掩膜。保存折叠、空洞、时间和峰值工作集。
- [ ] 预先冻结新数据和评价规范，分别测试先融合、先展平的代价与失败率。既有 M5 同一页不再用于模型选择。本轮没有实现或合并联合算法。
