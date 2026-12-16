# 联合处理实验约定

## 坐标与执行顺序

从仓库根目录导入 experiments.fusion.m6_joint_preparation.joint。from_paths(paths, reference_index=0, method="traditional", output_size=None) 返回 Outcome 和逐帧预处理记录。仅传原始输入列表，锚点是其中一帧。prepare 按 EXIF 和画布方向处理，参考长边封顶 1200，不放大参考。保留 records 中的原图到画布矩阵，结合 diagnostics.registration 的 H 和 frame_indices 追踪来源。

recover 接收同尺寸 H×W×3 BGR uint8 和逐帧 H×W bool 掩膜。调用 fuse_documents(images, method="weighted", reference_index=0, valid_masks=None)，使用冻结的配准和权重。普通不同帧经 SIFT 双向匹配与 RANSAC，保留既有拒绝与恒等路径。用 assert_fusion_result 和额外掩膜检查验证 FusionResult，至少两帧。只将融合图和几何有效掩膜交给 dewarp_document(image, method="traditional", valid_mask=None, output_size=None)。A 增加的 shrink=1.0 保持默认。output_size 按 (宽, 高) 传递。

assert_dewarp_result 检查 DewarpResult。实验要求成功时另有非空有效掩膜与有限 float32 网格 Hout×Wout×2。grid[y,x] 是融合画布上的绝对像素中心 (x_in,y_in)。输出图不再做几何变换，仅对其副本执行 enhance_color，独立保留未增强图。probe 的额外 remap 是独立校验，永不进入输出链。

## 三层传播

- geometry.unsafe_pixels 检查每个网格单元四角的局部有向面积，非正则屏蔽相邻四个顶点。假设页面保持朝向，不支持镜像。单行或单列没有二维单元。局部检查不能排除全局自交。
- mask_propagation.propagate 拒绝 NaN、Inf、错误类型或形状。有限中心若越界，outside 为真、valid 为假、unreliable 为真，不从边界复制 uncertain。
- 传统路径取双线性正贡献邻点。UVDoc 使用三次插值，非整数轴取四个可能非零的抽头，包含负系数，越界抽头按复制边界裁到源内。每个源轴再按输出水平、垂直两个方向的最大单侧绝对步长之和 s，向两侧各扩 max(0,(s−1)/2) 像素并向外取整，与插值范围取包围框。用积分图查询。它能覆盖规则缩小中容易漏掉的细线；旋转和剧烈非线性处可能多报，不能保证任意断裂网格都覆盖所有源区域。
- valid = 中心在界内 AND A.valid_mask AND 无退化 AND 框中源 valid 全真。unreliable = 非 valid OR 框中任一 unreliable。uncertain 独立取 OR，不等于信息丢失。仅在 valid 内解释共同损失，失效区单列。掩膜对应增强前后同一输出坐标，描述几何与输入证据，不衡量增强算子的邻域影响。

## 失败处理

|状态|操作|
|---|---|
|INSUFFICIENT_INPUT / INVALID_INPUT|返回数量、格式、索引或解码问题，停止|
|REGISTRATION_FAILED / INSUFFICIENT_FRAMES|保留匹配拒绝记录，检查重叠与锚点，至少两帧才继续|
|FUSION_FAILED / INVALID_FUSION|停止，不传空图，不展示非法融合结果|
|NOT_IMPLEMENTED / DEPENDENCY_MISSING / DEWARP_FAILED|明确占位、缺权重或运行时、文字行不足等实际原因，保留融合中间结果|
|INVALID_GRID / INVALID_DEWARP / NO_VALID_OUTPUT|拒绝缺失或非法网格、掩膜异常、全无效输出，不伪造恒等网格|
|ENHANCEMENT_FAILED|保留中间诊断，不返回最终图|
|LOCAL_RISK / OK|仅表示流程产出图像。前者必须附风险层，局部原文可能无法恢复，后者也不保证文字正确|

## 集成门槛

先融合只需展平一次，前提是各帧纸形稳定。先展平可能减少几何差异，也可能引入各帧不同的局部偏差。待双方确认 A、B 稳定 SHA 后再建 integration/joint，核对 tests/test_pipeline.py 两侧修改，保留两边用例。复查契约、可选依赖和权重校验、输出尺寸及掩膜坐标，再跑原扫描、独立融合、独立展平、联合回归。按相同原图、锚点、输出预算和增强对照两种顺序，后者逐帧传播有效性再配准。预先固定行直线度、可见区和整页 CER、有效覆盖、风险漏报、失败率、冷暖耗时与峰值工作集。按页配对汇报，不调 M4.1。
