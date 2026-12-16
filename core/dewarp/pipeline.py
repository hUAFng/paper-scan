"""曲面展平入口：传统非线性展平 + 预训练模型展平。

`method="traditional"` 走 `core/dewarp/traditional.py`：
先从文字行估计弯曲趋势，再生成反向采样网格并 cv2.remap。

`method="model"` 走 `core/dewarp/uvdoc.py`：
懒加载 UVDoc 网格版 ONNX（权重与 onnxruntime 缺失时返回明确 failure，
不伪造成功）；`shrink` 仅用于模型路径，默认 1.0 忠实模型输出。
其它未知 method 返回 NOT_IMPLEMENTED failure，让调用方和测试有据可查。
"""

from __future__ import annotations

from ..contracts import (
    DewarpResult,
    check_image,
    check_mask,
    not_implemented,
)
from . import uvdoc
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


def dewarp_document(
    image,
    method="traditional",
    valid_mask=None,
    output_size=None,
    shrink=1.0,
) -> DewarpResult:
    """把纸面图展平成正视矩形。签名与 PROJECT_PLAN §5 一致（末尾附加可选 shrink）。

    参数
    ----
    image       : BGR uint8 H×W×3，不原地修改
    method      : "traditional" 走文字行拟合 + 纵向位移场；
                  "model" 走 UVDoc 网格版预训练模型
    valid_mask  : 可选 H×W bool，表示输入里哪些像素属于有效文档区域
    output_size : 可选 (width, height)；None 表示输出与输入同尺寸
    shrink      : 仅 method="model" 可改，默认 1.0；>1 外扩采样范围以保住纸边

    返回
    ----
    DewarpResult。传统方法失败（如文字行不足 3 行）时 success=False，
    image=None，message 说明原因；模型权重或 onnxruntime 缺失时同样返回
    failure 与解决提示；未知 method 时 message 以 NOT_IMPLEMENTED 开头。
    """
    check_image(image, "image")
    h, w = image.shape[:2]
    if valid_mask is not None:
        check_mask(valid_mask, (h, w), "valid_mask")
    _parse_output_size(output_size)

    if method == "traditional":
        if isinstance(shrink, bool) or shrink != 1.0:
            raise ValueError('shrink 仅用于 method="model"')
        return dewarp_traditional(
            image,
            valid_mask=valid_mask,
            output_size=output_size,
        )

    if method == "model":
        return uvdoc.model_dewarp(
            image,
            valid_mask=valid_mask,
            output_size=output_size,
            shrink=shrink,
        )

    return not_implemented(
        method,
        image_shape=[h, w, image.shape[2]],
        has_valid_mask=valid_mask is not None,
        output_size=output_size,
    )
