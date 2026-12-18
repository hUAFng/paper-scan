# 联合恢复后端

~~~python
from core.joint import Options, recover

out = recover(paths, Options(order="BA", dewarp="model", fusion="weighted",
                             reference_index=0, shrink=1.0))
if out.success:
    display_image = out.image
elif out.partial:
    fusion_only = out.fusion.image
~~~

Options.mode 支持 standard（自动找边、透视、彩色增强）、dewarp、fusion、joint 和评价用 original。单帧模式严格一张，多帧 2–8 张。standard 使用原有 detect_page 与 warp 并统一彩色增强，原生 CLI 的灰度扫描仍由 app.scan_one 提供。默认传路径列表，prepare 解码、处理 EXIF、按锚点长边封顶 1200 并保留几何矩阵。rotate180 适用于整组倒置。也可传等尺寸 BGR uint8 数组与同画布 bool 掩膜。数组由调用方预先规范化。输入与输出图均为 H×W×3，output_size 按 (宽, 高) 给展平路径，最小 2×2。shrink 为正有限数，只有 model 允许非 1.0，外扩可能造成无效边界。没有模型时显式返回失败，不切换方法。

## 顺序

- BA 默认先调用冻结的 fuse_documents（average、median 或 weighted），再将融合图和几何有效层送入 traditional 或 model。统一传播后仅执行一次 enhance_color。
- AB 每帧用相同方法和输出尺寸调用 dewarp_document，保留原始索引下的 dewarps 和 propagated。锚点失败立即返回。非锚点失败记录原因并移出，剩余不足两帧拒绝。传入逐帧保守有效层，继续调用原有 SIFT 双向匹配和 RANSAC 配准，拒绝标准不变。以展平后锚点为最终坐标，融合后的风险层直接使用，无需再次变换。单帧无源不推断为所有来源丢失。
- diagnostics.fusion_inputs 将融合内部编号映射回原始列表。Result.frame_indices、rejected、dewarps 使用原始编号，Result.fusion 保留未修改契约对象。配准矩阵 H 方向为待配准帧到锚点，展平 grid 方向为输出到输入。BA 先查 grid 再逆 H，AB 先逆 H 再查对应帧 grid，最后逆输入规范化矩阵。

## 掩膜和失败

使用 M6 的 geometry.py 和 masks.py，针对两种插值逐点对照历史实现。非有限、尺寸或类型错误的网格拒绝。四角有向面积非正的单元屏蔽四顶点。连续坐标须在界内且满足 A 的有效掩膜。双线性取全部贡献点，三次插值包含负系数抽头，按局部步长向外扩充缩小采样范围。积分图执行有效层全真、不可靠层任一真或无效、不确定层单独任一真。保守包围框可能多报，局部检测不能排除全局自交。无不确定性来源时返回 None，界面应显示未提供。

Result.raw 为增强前输出，image 为最终下载图。LOCAL_RISK 表示有图但需要检查。输入不足、格式、参考帧、解码、找边、配准、有效帧不足、模型缺失或失败、非法网格、全部无效、增强失败均不返回最终图。部分恢复只展示已成功的融合中间图，明确标注未完成阶段。稳定遮挡可能未触发风险，用户仍应检查原始多帧。

## 网页接入

后端无 GUI 或实验目录依赖。使用 inputs、times、diagnostics 与逐帧原因构造摘要。BGR 在显示边界转 RGB，下载用无损 PNG，掩膜用独立 0/255 PNG。大数组、原始路径和私有文件不直接序列化。上线前约束上传像素、输出预算、并发、超时和缓存清理。展示增强前后版本、三类图层和拒绝信息。传统灰度入口与统一彩色入口需在网页上区分。
