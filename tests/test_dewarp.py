"""传统非线性展平测试（core/dewarp/traditional.py + pipeline 接入）。

覆盖四类约束：
  1. 返回值必须满足 core.contracts 的 DewarpResult 契约，不许伪造成功；
  2. 输入校验真的拦下坏图像 / 坏掩膜 / 坏输出尺寸；
  3. 不原地修改调用方传入的数组；
  4. 合成弯曲文字行能被调通、输出形状正确，并且弯曲被真的拉直。
"""

from __future__ import annotations

import numpy as np
import pytest

from core.contracts import (
    NOT_IMPLEMENTED,
    ContractError,
    assert_dewarp_result,
)
from core.dewarp.pipeline import dewarp_document

H, W = 400, 600


def _make_curved_page() -> np.ndarray:
    """白底 5 行弯曲黑条，模拟手机拍摄后文字行的拱形弯曲。"""
    img = np.full((H, W, 3), 255, np.uint8)
    xs = np.arange(60, 540)
    for y0 in (80, 150, 220, 290, 360):
        ys = np.rint(y0 + 30.0 * np.sin(np.pi * (xs - 60) / 480.0)).astype(int)
        for x, y in zip(xs, ys):
            img[y - 3 : y + 4, x] = 0
    return img


def _make_straight_page(n_lines: int = 5) -> np.ndarray:
    img = np.full((H, W, 3), 255, np.uint8)
    for i in range(n_lines):
        y0 = 60 + i * 60
        img[y0 - 3 : y0 + 4, 40:560] = 0
    return img


def _dark_runs(column_bgr: np.ndarray) -> list[float]:
    """返回一列里暗像素连续段（文字行截面）的中心行坐标。"""
    dark = column_bgr.mean(axis=1) < 128
    ys = np.flatnonzero(dark)
    if ys.size == 0:
        return []
    splits = np.flatnonzero(np.diff(ys) > 1) + 1
    groups = np.split(ys, splits)
    return [float(g.mean()) for g in groups if g.size >= 2]


def _line_y_spans(img: np.ndarray, cols=(100, 200, 300, 400, 500)) -> list[float]:
    """对每个采样列按从上到下排序找暗条中心，返回每一行 y 中心随列变化的极差。"""
    per_col = []
    for c in cols:
        centers = _dark_runs(img[:, c])
        per_col.append(centers)
    n_lines = min(len(c) for c in per_col)
    spans = []
    for i in range(n_lines):
        vals = [c[i] for c in per_col]
        spans.append(max(vals) - min(vals))
    return spans


@pytest.fixture
def curved_page() -> np.ndarray:
    return _make_curved_page()


class TestTraditionalDewarp:
    def test_success_satisfies_contract(self, curved_page):
        res = dewarp_document(curved_page, method="traditional")
        assert_dewarp_result(res)
        assert res.success is True
        assert res.image is not None
        assert res.image.dtype == np.uint8
        assert res.image.shape == (H, W, 3)
        assert res.grid is not None
        assert res.grid.shape == (H, W, 2)
        assert res.grid.dtype == np.float32
        assert np.isfinite(res.grid).all()
        assert res.valid_mask is not None
        assert res.valid_mask.shape == (H, W)
        assert res.valid_mask.dtype == np.bool_
        assert res.valid_mask.any()
        assert res.elapsed_ms >= 0.0
        assert res.diagnostics["method"] == "traditional"
        assert res.diagnostics["detected_text_lines"] >= 3
        assert res.diagnostics["max_abs_shift_px"] > 0.0

    def test_curved_lines_become_straighter(self, curved_page):
        res = dewarp_document(curved_page)
        assert_dewarp_result(res)
        assert res.success
        spans_in = _line_y_spans(curved_page)
        spans_out = _line_y_spans(res.image)
        assert len(spans_in) == 5
        assert len(spans_out) == 5
        assert min(spans_in) > 10.0          # 输入确实弯
        assert max(spans_out) <= 3.0         # 输出拉直到 ±1.5px 内
        assert max(spans_out) < min(spans_in)

    def test_straight_lines_keep_identity_grid(self):
        page = _make_straight_page()
        res = dewarp_document(page)
        assert_dewarp_result(res)
        assert res.success
        xs = np.arange(W, dtype=np.float32)[None, :]
        ys = np.arange(H, dtype=np.float32)[:, None]
        assert np.allclose(res.grid[..., 0], xs, atol=1e-4)
        assert np.allclose(res.grid[..., 1], ys, atol=1e-4)
        assert np.array_equal(res.image, page)

    def test_output_size_uses_width_height_order(self, curved_page):
        res = dewarp_document(curved_page, output_size=(300, 200))
        assert_dewarp_result(res)
        assert res.success
        assert res.image.shape == (200, 300, 3)
        assert res.grid.shape == (200, 300, 2)
        assert res.valid_mask.shape == (200, 300)

    def test_valid_mask_is_propagated(self, curved_page):
        mask = np.zeros((H, W), np.bool_)
        mask[:, W // 2 :] = True
        res = dewarp_document(curved_page, valid_mask=mask)
        assert_dewarp_result(res)
        assert res.success
        assert not res.valid_mask[:, : W // 2].any()
        assert res.valid_mask[:, W // 2 :].any()

    def test_too_few_lines_fails_without_fake_image(self):
        page = _make_straight_page(n_lines=2)
        res = dewarp_document(page)
        assert_dewarp_result(res)
        assert res.success is False
        assert res.image is None
        assert res.grid is None
        assert res.valid_mask is None
        assert "文字行不足" in res.message
        assert res.diagnostics["detected_text_lines"] == 2

    def test_blank_page_fails(self):
        blank = np.full((H, W, 3), 255, np.uint8)
        res = dewarp_document(blank)
        assert_dewarp_result(res)
        assert res.success is False
        assert res.image is None
        assert res.message

    def test_all_false_mask_fails(self, curved_page):
        res = dewarp_document(curved_page, valid_mask=np.zeros((H, W), np.bool_))
        assert_dewarp_result(res)
        assert res.success is False
        assert res.image is None
        assert "valid_mask" in res.message

    def test_model_method_still_not_implemented(self, curved_page):
        res = dewarp_document(curved_page, method="model")
        assert_dewarp_result(res)
        assert res.success is False
        assert res.image is None
        assert res.message.startswith(NOT_IMPLEMENTED)
        assert "model" in res.message

    def test_does_not_mutate_input_or_mask(self, curved_page):
        image_before = curved_page.copy()
        mask = np.ones((H, W), np.bool_)
        mask[:10, :] = False
        mask_before = mask.copy()
        res = dewarp_document(
            curved_page, valid_mask=mask, output_size=(300, 200)
        )
        assert_dewarp_result(res)
        assert res.success
        assert np.array_equal(curved_page, image_before)
        assert np.array_equal(mask, mask_before)

    def test_failure_does_not_mutate_input(self):
        blank = np.full((H, W, 3), 255, np.uint8)
        before = blank.copy()
        res = dewarp_document(blank)
        assert_dewarp_result(res)
        assert res.success is False
        assert np.array_equal(blank, before)


class TestInputValidation:
    @pytest.mark.parametrize(
        "bad",
        [
            "not-an-image",
            None,
            np.zeros((10, 12), np.uint8),
            np.zeros((10, 12, 4), np.uint8),
            np.zeros((10, 12, 3), np.float32),
            np.zeros((0, 12, 3), np.uint8),
        ],
    )
    def test_rejects_bad_image(self, bad):
        with pytest.raises(ContractError):
            dewarp_document(bad)

    @pytest.mark.parametrize(
        "bad_mask",
        [
            np.ones((H, W), np.uint8),
            np.ones((10, 10), np.bool_),
            np.ones((H, W, 1), np.bool_),
            "mask",
        ],
    )
    def test_rejects_bad_valid_mask(self, curved_page, bad_mask):
        with pytest.raises(ContractError):
            dewarp_document(curved_page, valid_mask=bad_mask)

    @pytest.mark.parametrize(
        "bad_size",
        [
            (0, 100),
            (100, -1),
            (100.5, 200),
            (True, 100),
            "800x600",
            (100,),
            (100, 200, 300),
        ],
    )
    def test_rejects_bad_output_size(self, curved_page, bad_size):
        with pytest.raises(ValueError):
            dewarp_document(curved_page, output_size=bad_size)

    def test_rejects_bad_output_size_even_for_model_method(self, curved_page):
        with pytest.raises(ValueError):
            dewarp_document(curved_page, method="model", output_size=(0, 10))

    def test_tiny_image_returns_failure_not_crash(self):
        tiny = np.full((8, 8, 3), 255, np.uint8)
        res = dewarp_document(tiny)
        assert_dewarp_result(res)
        assert res.success is False
        assert res.image is None
        assert res.message
