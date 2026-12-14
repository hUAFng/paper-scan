"""契约测试 —— core/contracts.py。

对应 PROJECT_PLAN §5.1：输入类型/尺寸/通道检查、失败必须明确、不许伪造成功。
本文件只测契约本身，不测任何算法实现。
"""

import numpy as np
import pytest

from core import contracts as c


def _img(h: int = 10, w: int = 12) -> np.ndarray:
    return np.zeros((h, w, 3), np.uint8)


def test_contract_snapshot_is_stable():
    snap = c.contract_snapshot()
    assert snap["version"] == c.CONTRACT_VERSION
    assert snap["image_dtype"] == "uint8"
    assert snap["image_channels"] == 3
    assert snap["grid_dtype"] == "float32"


def test_not_implemented_is_explicit_failure():
    """§5 末段：占位必须返回 NOT_IMPLEMENTED，而不是假图。"""
    result = c.not_implemented("traditional")
    assert result.success is False
    assert result.image is None
    assert result.message.startswith(c.NOT_IMPLEMENTED)
    c.assert_dewarp_result(result)


def test_valid_dewarp_result_passes():
    img = _img()
    h, w = img.shape[:2]
    result = c.DewarpResult(
        image=img,
        grid=np.zeros((h, w, 2), np.float32),
        valid_mask=np.ones((h, w), bool),
        success=True,
        message="ok",
        elapsed_ms=1.5,
    )
    assert c.assert_dewarp_result(result) is result


def test_fake_success_is_rejected():
    """success=False 却有图 —— 最典型的伪造成功。"""
    with pytest.raises(c.ContractError, match="不得伪造成功"):
        c.assert_dewarp_result(c.DewarpResult(image=_img(), success=False, message="x"))


def test_failure_without_message_is_rejected():
    with pytest.raises(c.ContractError, match="必须给 message"):
        c.assert_dewarp_result(c.DewarpResult(success=False, message=""))


def test_success_without_image_is_rejected():
    with pytest.raises(c.ContractError, match="image 为 None"):
        c.assert_dewarp_result(c.DewarpResult(success=True, message="ok"))


@pytest.mark.parametrize(
    "bad, why",
    [
        (np.zeros((10, 12), np.uint8), "二维数组"),
        (np.zeros((10, 12, 4), np.uint8), "四通道"),
        (np.zeros((10, 12, 3), np.float32), "非 uint8"),
        (np.zeros((0, 12, 3), np.uint8), "空图"),
        ("photo.jpg", "不是 ndarray"),
    ],
)
def test_bad_image_rejected(bad, why):
    with pytest.raises(c.ContractError):
        c.check_image(bad)


def test_check_images_rejects_single_array():
    with pytest.raises(c.ContractError, match="必须是图像列表"):
        c.check_images(_img())


def test_mask_and_grid_shape_must_match_image():
    img = _img()
    h, w = img.shape[:2]
    for bad_mask in (np.ones((h + 1, w), bool), np.ones((h, w), np.uint8)):
        with pytest.raises(c.ContractError):
            c.check_mask(bad_mask, (h, w))
    with pytest.raises(c.ContractError):
        c.check_grid(np.zeros((h, w, 2), np.float64), (h, w))
    with pytest.raises(c.ContractError, match="NaN"):
        c.check_grid(np.full((h, w, 2), np.nan, np.float32), (h, w))


def test_fusion_result_ok():
    img = _img()
    h, w = img.shape[:2]
    result = c.FusionResult(
        image=img,
        valid_mask=np.ones((h, w), bool),
        unreliable_mask=np.zeros((h, w), bool),
        aligned_images=[img, img],
        weight_maps=[np.full((h, w), 0.5, np.float32)] * 2,
        frame_indices=[0, 1],
        success=True,
        message="ok",
        diagnostics={"reference_index": 0},
    )
    assert c.assert_fusion_result(result) is result


def test_fusion_count_mismatch_is_rejected():
    img = _img()
    with pytest.raises(c.ContractError, match="数量必须一致"):
        c.assert_fusion_result(c.FusionResult(
            image=img, success=True, message="ok",
            aligned_images=[img, img],
            weight_maps=[np.full(img.shape[:2], 0.5, np.float32)],
        ))


def test_fusion_aligned_size_mismatch_is_rejected():
    img = _img()
    h, w = img.shape[:2]
    with pytest.raises(c.ContractError, match="与融合图"):
        c.assert_fusion_result(c.FusionResult(
            image=img, success=True, message="ok",
            aligned_images=[_img(h + 2, w)],
            weight_maps=[np.full((h, w), 0.5, np.float32)],
        ))
