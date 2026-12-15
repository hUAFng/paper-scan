# M4.1 冻结模型与联调约定

2026-12-15 · 成员 B · CONTRACT_VERSION 1.0 · 上一稳定版 eaa5f5bce9a48baa68593b1fe61124c5ddf63b47

## 调用

```python
from core.contracts import assert_fusion_result
from core.fusion import fuse_documents

result = assert_fusion_result(fuse_documents(
    images, method="weighted", reference_index=0, valid_masks=None
))
if not result.success:
    raise RuntimeError(result.message)
image = result.image
valid = result.valid_mask
unreliable = result.unreliable_mask
uncertain = result.diagnostics["uncertain_mask"]
```

输入 2–8 张等尺寸 BGR uint8，掩膜可选，每张 H×W bool。先统一 EXIF 和画布，推荐长边 1200，保留彩色光度。选择清晰、无大面积反光、与其他帧重叠充分的实际输入作参考。评价用的 reference.jpg 不参与。不要逐张透视拉正或预先增强。输入不合法可抛 ValueError。参考无效或可靠帧少于两张返回失败和空图。

## 从输入到输出

1. 在参考坐标下对齐。SIFT 最多 3500 点，双向比值 0.76，RANSAC 3 px。至少 12 内点、比例 ≥0.32、凸包覆盖 ≥0.055、平均误差 ≤1.8 px、重叠 ≥0.5，另做投影形状和尺度检查。几何上近似固定的帧可用单位阵。双线性采样涉及无效像素时排除该来源。未启用 ECC。
2. 定义 R(x;a,b)=clip((x−a)/(b−a),0,1)。背景 B 是 15×15 闭运算后 σ6 掩膜高斯估计。局部清晰度 Q=(梯度均值+0.25×截断拉普拉斯均值)/(1+0.04×噪声估计)。σ4 统计用有效邻域。纹理损失 T=R((max Q−Q)/(max Q+1);.08,.65)R(max Q;1,5)。
3. A 为 σ3 平滑的反光置信度，由高背景、相对过亮、纹理或对比损失及饱和共同决定。目标背景 B*=maxᵢ[Bᵢ(1−.45Aᵢ)]。阴影置信度 D=G₄R(max(B*−B,0)/(B*+1);.035,.25)。曝光 E=(.08+.92R(B;18,90))(1−.85 K X)，K 为所有通道 ≥252 的 σ3 局部比例，X=R(局部亮度−有效最低局部亮度;8,48)。
4. r=Y−G₂Y，P=box₁₇(r²)，ρ=box₁₇(rᵢr₀)/√(PᵢP₀+1)。S=exp[−3R(.96−ρ;0,.5)R(min(Pᵢ,P₀);9,64)]。参考自身及 33×33 有效支撑不足处令 S=1。S'=1−(1−T₀)exp(−5A₀)(1−S)。下标 0 表示接纳列表中重映射后的参考索引。
5. 初始权重 pᵢ=normalize[G₂(Eᵢ exp(−4Dᵢ−5Aᵢ−2Tᵢ) S'ᵢ)]。各帧分别进行掩膜归一化平滑。非有限、非正和无效来源置零。总和 ≤1e−12 时按几何有效来源均分，无来源全零。
6. **M4.1 鲁棒修正**。当 p₀>0.5 时参考观测本身就是加权中值。门控 g=R(p₀;.5,.75) exp(−5A₀−4D₀−2T₀) R(Q₀;1,5)。光照相似度 Lᵢ=1−R(|Bᵢ−B₀|;10,32)，Huber 因子 hᵢ=20/max(20,|Yᵢ−Y₀|)。最终 wᵢ=normalize[pᵢ(1−g Lᵢ(1−hᵢ))]。无多数锚点时保留初始权重。只修正一次，不锐化或补写内容。
7. 输出为 clip(round(Σwᵢ Iᵢ),0,255)。weighted 的 weight_maps 是输入相关的实际线性系数，三通道共用。以返回的 aligned_images 顺序重建，frame_indices 指向原始输入，未接纳帧不占位。average 等权，median 逐通道中值，后者仅返回参与度。

## 风险与坐标传播

- valid_mask 表示至少一个几何来源。几何空洞输出零并标为不可靠。共同剪切、极暗、共同模糊、共同强反光和归一化回退亦标为不可靠，保留有效观测。共同剪切核心为 K>.98，含邻域筛查、7 px 受约束扩展及大面积白纸保护。极暗背景阈值通常为 35，白纸保护时为 8。
- 局部模糊扩展要求 15×15 邻域共同模糊比例 >.40 且全部有效 Q<2.2。原模糊证据需对比度 >4、梯度 >.4、截断拉普拉斯均值低于梯度的 .48 倍。平滑区域本身不足以确认损失。
- diagnostics["risk"]["conflict"] 保留结构冲突。新 uncertain_mask 单独记录冲突、可信来源数为零或最大权重 >.92。trusted_count 统计有效、反光因子 >.45、阴影及光度清晰度因子均 >.4、曝光 >.3 且无模糊证据的来源。concentrated 为权重集中提示。两类掩膜可重叠。不要把所有 risk 项直接取并集替代 unreliable_mask。
- registration 中 H 从规范化输入映射到参考帧。若后续展平，按返回的反向网格同步采样融合图、有效和风险掩膜，边界外标无效；保守传播邻域风险。统一在最后增强。该联调尚未实施。

## 使用限制

单应模型不能解决曲面视差。参考帧的几何偏差可能被多数权重放大。共同遮挡与同样的印刷色块无法仅靠这些观测区分。深色块可能误报，局部失焦仍会漏报。开发照片与合成试验不能证明真实 OCR 准确率。实测五帧全诊断约 3.4 秒，进程峰值约 587 MiB，集成前应评估并发内存。详见 [实验报告](M41_ADVANCED_REPORT.md)。
