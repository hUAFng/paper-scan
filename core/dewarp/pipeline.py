"""曲面展平入口 —— V0 占位。

真实实现在 M2 之后补：先做传统方法（拟合曲面网格 → 反向重采样），
再评估预训练模型（UVDoc / DocTr），两条路都返回 `DewarpResult`。

现在返回 NOT_IMPLEMENTED，让调用方和测试可以先把链路接起来，
而不会拿到一张假的「已经展平好了」的图。
"""

from __future__ import annotations

from ..contracts import (
    DewarpResult,
    check_image,
    check_mask,
    not_implemented,
)


def dewarp_document(image, method="traditional", valid_mask=None, output_size=None) -> DewarpResult:
    """把纸面图展平成正视矩形。签名与 PROJECT_PLAN §5 一致。

    参数
    ----
    image       : BGR uint8 H×W×3，不原地修改
    method      : "traditional" | "model"；V0 两者都只返回占位失败
    valid_mask  : 可选 H×W bool，表示输入里哪些像素属于有效文档区域
    output_size : 可选 (width, height)；None 表示按内容自动决定

    返回
    ----
    DewarpResult。未实现时 success=False，message 以 NOT_IMPLEMENTED 开头。
    """
    check_image(image, "image")
    h, w = image.shape[:2]
    if valid_mask is not None:
        check_mask(valid_mask, (h, w), "valid_mask")
    if output_size is not None:
        ow, oh = output_size
        if not (isinstance(ow, int) and isinstance(oh, int) and ow > 0 and oh > 0):
            raise ValueError(f"output_size 必须是正整数 (width, height)，收到 {output_size!r}")

    return not_implemented(
        method,
        image_shape=[h, w, image.shape[2]],
        has_valid_mask=valid_mask is not None,
        output_size=output_size,
    )
