"""曲面展平入口：传统非线性展平 + 预训练模型占位。

`method="traditional"` 走 `core/dewarp/traditional.py`：
先从文字行估计弯曲趋势，再生成反向采样网格并 cv2.remap。

`method="model"` 仍返回 NOT_IMPLEMENTED（预训练模型在后续里程碑接入），
不返回假图，让调用方和测试可以先把链路接起来。
"""

from __future__ import annotations

from ..contracts import (
    DewarpResult,
    check_image,
    check_mask,
    not_implemented,
)
from .traditional import dewarp_traditional


def _parse_output_size(output_size) -> tuple[int, int] | None:
    if output_size is None:
        return None
    try:
        ow, oh = output_size
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"output_size 必须是正整数 (width, height)，收到 {output_size!r}"
        ) from exc
    if (
        isinstance(ow, bool)
        or isinstance(oh, bool)
        or not (isinstance(ow, int) and isinstance(oh, int) and ow > 0 and oh > 0)
    ):
        raise ValueError(
            f"output_size 必须是正整数 (width, height)，收到 {output_size!r}"
        )
    return int(ow), int(oh)


def dewarp_document(image, method="traditional", valid_mask=None, output_size=None) -> DewarpResult:
    """把纸面图展平成正视矩形。签名与 PROJECT_PLAN §5 一致。

    参数
    ----
    image       : BGR uint8 H×W×3，不原地修改
    method      : "traditional" 走文字行拟合 + 纵向位移场；"model" 仍为占位
    valid_mask  : 可选 H×W bool，表示输入里哪些像素属于有效文档区域
    output_size : 可选 (width, height)；None 表示输出与输入同尺寸

    返回
    ----
    DewarpResult。传统方法失败（如文字行不足 3 行）时 success=False，
    image=None，message 说明原因；model 未实现时 message 以 NOT_IMPLEMENTED 开头。
    """
    check_image(image, "image")
    h, w = image.shape[:2]
    if valid_mask is not None:
        check_mask(valid_mask, (h, w), "valid_mask")
    _parse_output_size(output_size)

    if method == "traditional":
        return dewarp_traditional(
            image,
            valid_mask=valid_mask,
            output_size=output_size,
        )

    return not_implemented(
        method,
        image_shape=[h, w, image.shape[2]],
        has_valid_mask=valid_mask is not None,
        output_size=output_size,
    )
