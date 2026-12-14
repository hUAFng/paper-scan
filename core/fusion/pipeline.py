"""多帧融合入口 —— V0 占位。

真实实现在 M2 之后补：配准 → 几何一致性检查 → 质量评价 → 自适应权重 → 融合。
参考帧坐标系固定，不把每帧各自拉伸成不同尺寸再融合（§5 末段）。
"""

from __future__ import annotations

from ..contracts import (
    FusionResult,
    check_image,
    check_images,
    check_mask,
    not_implemented,
)


def fuse_documents(images, method="weighted", reference_index=0, valid_masks=None) -> FusionResult:
    """把同一页的多帧照片融合成一张。签名与 PROJECT_PLAN §5 一致。

    参数
    ----
    images          : 2–8 张 BGR uint8 H×W×3；同尺寸同通道
    method          : "weighted" | 后续可扩展
    reference_index : 参考帧下标，输出用它的坐标系
    valid_masks     : 可选，与 images 等长的 H×W bool 列表

    返回
    ----
    FusionResult。未实现时 success=False，message 以 NOT_IMPLEMENTED 开头。
    """
    frames = check_images(images, "images", min_count=2)
    n = len(frames)
    if not 0 <= reference_index < n:
        raise ValueError(f"reference_index 必须在 [0, {n}) 内，收到 {reference_index}")

    first_hw = frames[0].shape[:2]
    for i, img in enumerate(frames[1:], start=1):
        if img.shape[:2] != first_hw:
            raise ValueError(
                f"images[{i}] 尺寸 {img.shape[:2]} 与 images[0] {first_hw} 不一致；"
                "融合前必须先统一画幅（见 §5「不能各自拉伸后直接融合」）")

    if valid_masks is not None:
        masks = list(valid_masks)
        if len(masks) != n:
            raise ValueError(f"valid_masks 有 {len(masks)} 个，与 images 的 {n} 张不一致")
        for i, mask in enumerate(masks):
            check_mask(mask, first_hw, f"valid_masks[{i}]")

    return not_implemented(
        method,
        kind="fusion",
        reference_index=reference_index,
        frames=n,
        frame_shape=[first_hw[0], first_hw[1], frames[0].shape[2]],
        has_valid_masks=valid_masks is not None,
    )
