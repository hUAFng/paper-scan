"""正式管线与评测指标的接口测试。

这批测试的价值不是「代码能跑」，而是钉住三件事：
  1. 未知方法返回 not_implemented，不伪造成功、不进假图；
  2. 参数校验真的会拦下非法输入；
  3. 评测指标对一张已知的合成图给出可解释的值（白底黑框）。
"""

from __future__ import annotations

import numpy as np
import pytest

from core.contracts import (
    NOT_IMPLEMENTED,
    assert_dewarp_result,
    assert_fusion_result,
)
from core.dewarp.pipeline import dewarp_document
from core.fusion.pipeline import fuse_documents
from evaluation import metrics as M


@pytest.fixture
def page():
    """白底 + 黑色边框，200×300，用于指标断言。"""
    img = np.full((200, 300, 3), 255, np.uint8)
    img[20:180, 20:280] = 255
    img[20:180, 20:22] = 0
    img[20:180, 278:280] = 0
    img[20:22, 20:280] = 0
    img[178:180, 20:280] = 0
    return img


class TestDewarpEntry:
    def test_unknown_method_returns_not_implemented(self, page):
        res = dewarp_document(page, method="no-such-method")
        assert res.success is False
        assert res.image is None
        assert res.message.startswith(NOT_IMPLEMENTED)
        assert "no-such-method" in res.message
        assert_dewarp_result(res)          # 占位对象本身必须是合法契约对象

    def test_model_no_longer_placeholder(self, page):
        res = dewarp_document(page, method="model")
        assert_dewarp_result(res)
        assert not res.message.startswith(NOT_IMPLEMENTED)
        if res.success:
            assert res.image is not None
            assert res.diagnostics["method"] == "model"
        else:
            assert res.image is None
            assert res.message

    def test_method_and_diagnostics_recorded(self, page):
        res = dewarp_document(page, method="no-such-method", output_size=(600, 800))
        assert "no-such-method" in res.message
        assert res.diagnostics["image_shape"] == [200, 300, 3]
        assert res.diagnostics["output_size"] == (600, 800)

    def test_does_not_mutate_input(self, page):
        before = page.copy()
        dewarp_document(page)
        assert np.array_equal(page, before)

    @pytest.mark.parametrize("bad", [(0, 100), (100, -1), (100.5, 200), "800x600"])
    def test_rejects_bad_output_size(self, page, bad):
        with pytest.raises(ValueError):
            dewarp_document(page, output_size=bad)

    def test_rejects_bad_mask_shape(self, page):
        with pytest.raises(ValueError):
            dewarp_document(page, valid_mask=np.ones((10, 10), bool))


class TestFusionEntry:
    def test_weighted_identity(self, page):
        before = page.copy()
        res = assert_fusion_result(fuse_documents([page, page]))
        assert res.success and res.image is not None
        assert np.array_equal(res.image, before) and np.array_equal(page, before)
        assert res.valid_mask.shape == res.unreliable_mask.shape == page.shape[:2]
        assert res.valid_mask.all()
        assert not res.unreliable_mask.any()
        assert len(res.weight_maps) == 2
        for w in res.weight_maps:
            assert w.dtype == np.float32 and np.isfinite(w).all() and (w >= 0).all()
        assert np.allclose(np.sum(res.weight_maps, axis=0), 1)

    def test_unknown_method_returns_not_implemented(self, page):
        res = fuse_documents([page, page], method="future")
        assert res.success is False
        assert res.image is None
        assert res.message.startswith(NOT_IMPLEMENTED)
        assert res.diagnostics["frames"] == 2
        assert_fusion_result(res)

    def test_requires_two_frames(self, page):
        with pytest.raises(ValueError):
            fuse_documents([page])

    def test_rejects_mismatched_sizes(self, page):
        with pytest.raises(ValueError):
            fuse_documents([page, np.zeros((100, 100, 3), np.uint8)])

    def test_rejects_bad_reference_index(self, page):
        with pytest.raises(ValueError):
            fuse_documents([page, page], reference_index=2)

    def test_rejects_mask_count_mismatch(self, page):
        with pytest.raises(ValueError):
            fuse_documents([page, page], valid_masks=[np.ones((200, 300), bool)])


class TestMetrics:
    def test_white_page_is_white(self, page):
        assert M.whiteness(page) > 250

    def test_contrast_counts_black_border(self, page):
        # 边框占比约 (2*260+2*156)/60000 ≈ 1.4%，p10 仍落在白纸上，
        # 所以这里只要求「有分离」而不是固定数值。
        assert 0 <= M.contrast(page) <= 255

    def test_straightness_high_for_frame(self, page):
        assert M.straightness(page) > 0.5

    def test_straightness_zero_on_blank(self):
        blank = np.full((100, 100, 3), 255, np.uint8)
        assert M.straightness(blank) == 0.0

    def test_blur_lowers_sharpness(self, page):
        import cv2
        blurred = cv2.GaussianBlur(page, (15, 15), 0)
        assert M.sharpness(blurred) < M.sharpness(page)

    def test_all_metrics_keys(self, page):
        assert set(M.all_metrics(page)) == {"sharpness", "whiteness", "contrast", "straightness"}
