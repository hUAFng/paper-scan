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
from core.dewarp import uvdoc
from core.dewarp.pipeline import dewarp_document

H, W = 400, 600
WEIGHTS_AVAILABLE = uvdoc.MODEL_PATH.is_file()
needs_weights = pytest.mark.skipif(
    not WEIGHTS_AVAILABLE,
    reason="UVDoc 权重未下载（models/uvdoc-grid/，见 models/README.md）",
)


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

    def test_unknown_method_returns_not_implemented(self, curved_page):
        res = dewarp_document(curved_page, method="no-such-method")
        assert_dewarp_result(res)
        assert res.success is False
        assert res.image is None
        assert res.message.startswith(NOT_IMPLEMENTED)
        assert "no-such-method" in res.message
        assert res.diagnostics["method"] == "no-such-method"

    def test_shrink_rejected_for_traditional(self, curved_page):
        with pytest.raises(ValueError):
            dewarp_document(curved_page, shrink=1.12)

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


def _unit_grid(
    gh: int = uvdoc.GRID_OUT_H, gw: int = uvdoc.GRID_OUT_W
) -> np.ndarray:
    xs = np.linspace(-1.0, 1.0, gw, dtype=np.float32)
    ys = np.linspace(-1.0, 1.0, gh, dtype=np.float32)
    return np.stack(np.meshgrid(xs, ys), axis=-1).astype(np.float32)


def _cell_det(grid: np.ndarray) -> np.ndarray:
    grid64 = grid.astype(np.float64)
    edge_x = grid64[:-1, 1:] - grid64[:-1, :-1]
    edge_y = grid64[1:, :-1] - grid64[:-1, :-1]
    return edge_x[..., 0] * edge_y[..., 1] - edge_x[..., 1] * edge_y[..., 0]


def _patch_fake_uvdoc_model(monkeypatch, grid_norm: np.ndarray) -> None:
    """绕过权重与 onnxruntime，让 model_dewarp 直接拿到给定网格。"""
    import sys
    import types
    from pathlib import Path

    fake_ort = types.ModuleType("onnxruntime")
    fake_ort.__version__ = "fake-1.0"
    monkeypatch.setitem(sys.modules, "onnxruntime", fake_ort)
    monkeypatch.setattr(uvdoc, "MODEL_PATH", Path(uvdoc.__file__))
    monkeypatch.setattr(
        uvdoc, "_get_session", lambda model_path, ort: (object(), True, 0.0)
    )
    monkeypatch.setattr(uvdoc, "_predict_grid", lambda session, bgr: grid_norm)


class TestGridUpsample:
    """网格放大（align_corners=True）的几何合法性与边界行为，不依赖权重。"""

    def test_unit_grid_501x333_has_no_degenerate_cells(self):
        grid = uvdoc._build_output_grid(_unit_grid(), 501, 333, 501, 333, 1.0)
        assert grid.shape == (333, 501, 2)
        assert grid.dtype == np.float32
        assert np.isfinite(grid).all()
        det = _cell_det(grid)
        assert det.shape == (332, 500)
        assert np.count_nonzero(det == 0) == 0
        assert np.count_nonzero(det < 0) == 0
        assert np.all(np.diff(grid[0, :, 0]) > 0)
        assert np.all(np.diff(grid[:, 0, 1]) > 0)

    def test_identity_grid_native_size_error_below_0_001_px(self):
        grid = uvdoc._build_output_grid(_unit_grid(), 501, 333, 501, 333, 1.0)
        expected_x = np.arange(501)[None, :]
        expected_y = np.arange(333)[:, None]
        assert np.max(np.abs(grid[..., 0] - expected_x)) < 1e-3
        assert np.max(np.abs(grid[..., 1] - expected_y)) < 1e-3

    @pytest.mark.parametrize(
        ("out_size", "shrink"),
        [
            ((501, 333), 1.0),
            ((501, 333), 1.12),
            ((333, 501), 1.0),
            ((500, 334), 1.12),
            ((300, 200), 1.0),
        ],
    )
    def test_corners_follow_mapping_formula_with_shrink(self, out_size, shrink):
        ow, oh = out_size
        w, h = 640, 480
        grid_norm = _unit_grid() * 0.5 + 0.1
        out = uvdoc._build_output_grid(grid_norm, w, h, ow, oh, shrink)
        assert out.shape == (oh, ow, 2)
        det = _cell_det(out)
        assert np.count_nonzero(det <= 0) == 0
        assert np.all(np.diff(out[0, :, 0]) > 0)
        assert np.all(np.diff(out[:, 0, 1]) > 0)
        for iy, ix in ((0, 0), (0, -1), (-1, 0), (-1, -1)):
            gx = grid_norm[iy, ix, 0]
            gy = grid_norm[iy, ix, 1]
            exp_x = ((gx * shrink + 1.0) / 2.0) * (w - 1)
            exp_y = ((gy * shrink + 1.0) / 2.0) * (h - 1)
            assert out[iy, ix, 0] == pytest.approx(exp_x, abs=1e-3)
            assert out[iy, ix, 1] == pytest.approx(exp_y, abs=1e-3)

    def test_shrink_scales_grid_about_center(self):
        w, h = 640, 480
        base = uvdoc._build_output_grid(_unit_grid(), w, h, 501, 333, 1.0)
        scaled = uvdoc._build_output_grid(_unit_grid(), w, h, 501, 333, 1.12)
        cx, cy = (w - 1) / 2.0, (h - 1) / 2.0
        assert np.allclose(
            scaled[..., 0] - cx,
            1.12 * (base[..., 0] - cx),
            rtol=1e-5,
            atol=1e-3,
        )
        assert np.allclose(
            scaled[..., 1] - cy,
            1.12 * (base[..., 1] - cy),
            rtol=1e-5,
            atol=1e-3,
        )

    def test_resize_does_not_mutate_input_grid(self):
        grid_norm = _unit_grid()
        before = grid_norm.copy()
        dense = uvdoc._resize_grid_align_corners(grid_norm, 501, 333)
        assert dense.shape == (333, 501, 2)
        assert dense.dtype == np.float32
        uvdoc._build_output_grid(grid_norm, 640, 480, 501, 333, 1.12)
        assert np.array_equal(grid_norm, before)

    @pytest.mark.parametrize("size", [(1, 100), (100, 1), (1, 1)])
    def test_rejects_single_row_or_column_output(self, size):
        img = np.full((32, 32, 3), 255, np.uint8)
        with pytest.raises(ValueError):
            uvdoc.model_dewarp(img, output_size=size)

    def test_folded_grid_keeps_negative_cells(self):
        grid_norm = _unit_grid()
        grid_norm[:, 10:21, 0] = grid_norm[:, 20:9:-1, 0]
        assert np.any(_cell_det(grid_norm) < 0)
        out = uvdoc._build_output_grid(grid_norm, 640, 480, 501, 333, 1.0)
        assert np.count_nonzero(_cell_det(out) < 0) > 0

    @pytest.mark.parametrize("bad_value", [np.nan, np.inf])
    def test_fake_model_rejects_non_finite_grid(self, monkeypatch, bad_value):
        img = np.full((64, 64, 3), 255, np.uint8)
        before = img.copy()
        grid_norm = _unit_grid()
        grid_norm[10, 5, 0] = bad_value
        _patch_fake_uvdoc_model(monkeypatch, grid_norm)
        res = uvdoc.model_dewarp(img, output_size=(32, 24))
        assert_dewarp_result(res)
        assert res.success is False
        assert res.image is None
        assert res.grid is None
        assert res.valid_mask is None
        assert "NaN/Inf" in res.message
        assert np.array_equal(img, before)

    def test_fake_model_end_to_end_valid_mask_and_geometry(self, monkeypatch):
        import cv2

        h, w = 120, 160
        ow, oh = 501, 333
        shrink = 1.12
        img = np.full((h, w, 3), 255, np.uint8)
        mask = np.zeros((h, w), np.bool_)
        mask[:, w // 2 :] = True
        img_before = img.copy()
        mask_before = mask.copy()
        _patch_fake_uvdoc_model(monkeypatch, _unit_grid())
        res = uvdoc.model_dewarp(
            img, valid_mask=mask, output_size=(ow, oh), shrink=shrink
        )
        assert_dewarp_result(res)
        assert res.success is True
        assert res.image is not None
        assert res.image.shape == (oh, ow, 3)
        assert res.grid is not None
        assert res.grid.shape == (oh, ow, 2)
        assert res.grid.dtype == np.float32
        assert np.count_nonzero(_cell_det(res.grid) <= 0) == 0
        exp_x0 = ((-shrink + 1.0) / 2.0) * (w - 1)
        exp_x1 = ((shrink + 1.0) / 2.0) * (w - 1)
        exp_y0 = ((-shrink + 1.0) / 2.0) * (h - 1)
        exp_y1 = ((shrink + 1.0) / 2.0) * (h - 1)
        assert res.grid[0, 0, 0] == pytest.approx(exp_x0, abs=1e-3)
        assert res.grid[0, -1, 0] == pytest.approx(exp_x1, abs=1e-3)
        assert res.grid[0, 0, 1] == pytest.approx(exp_y0, abs=1e-3)
        assert res.grid[-1, -1, 1] == pytest.approx(exp_y1, abs=1e-3)
        map_x = res.grid[..., 0]
        map_y = res.grid[..., 1]
        in_bounds = (
            (map_x >= 0) & (map_x <= w - 1) & (map_y >= 0) & (map_y <= h - 1)
        )
        sampled = cv2.remap(
            mask.astype(np.uint8),
            map_x,
            map_y,
            interpolation=cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
        expected = in_bounds & (sampled > 0)
        assert np.array_equal(res.valid_mask, expected)
        assert res.valid_mask.sum() < in_bounds.sum()
        assert res.diagnostics["valid_ratio"] == pytest.approx(
            float(res.valid_mask.mean())
        )
        assert np.array_equal(img, img_before)
        assert np.array_equal(mask, mask_before)


class TestModelDewarp:
    """UVDoc 网格版接入：失败不伪造、权重缺失/无依赖可解释、成功后满足契约。"""

    def test_missing_weights_returns_failure(self, curved_page, monkeypatch, tmp_path):
        missing = tmp_path / "UVDoc_grid.onnx"
        monkeypatch.setattr(uvdoc, "MODEL_PATH", missing)
        before = curved_page.copy()
        res = dewarp_document(curved_page, method="model")
        assert_dewarp_result(res)
        assert res.success is False
        assert res.image is None
        assert res.grid is None
        assert res.valid_mask is None
        assert "权重" in res.message
        assert "models/README.md" in res.message
        assert res.diagnostics["method"] == "model"
        assert np.array_equal(curved_page, before)

    def test_missing_weights_direct_call_returns_failure(
        self, curved_page, monkeypatch, tmp_path
    ):
        monkeypatch.setattr(uvdoc, "MODEL_PATH", str(tmp_path / "nope.onnx"))
        res = uvdoc.model_dewarp(curved_page)
        assert_dewarp_result(res)
        assert res.success is False
        assert res.image is None
        assert "UVDoc" in res.message

    @needs_weights
    def test_missing_onnxruntime_returns_failure(self, curved_page, monkeypatch):
        import sys

        monkeypatch.setattr(uvdoc, "_SESSIONS", {})
        monkeypatch.setitem(sys.modules, "onnxruntime", None)
        res = uvdoc.model_dewarp(curved_page)
        assert_dewarp_result(res)
        assert res.success is False
        assert res.image is None
        assert "onnxruntime" in res.message
        assert "dewarp" in res.message

    @needs_weights
    def test_success_satisfies_contract(self, curved_page):
        res = dewarp_document(curved_page, method="model")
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
        assert res.elapsed_ms > 0.0

        diag = res.diagnostics
        assert diag["method"] == "model"
        assert diag["shrink"] == pytest.approx(1.0)
        assert diag["model_input_size"] == [uvdoc.IN_W, uvdoc.IN_H]
        assert diag["output_size"] == [W, H]
        assert diag["runtime"].startswith("onnxruntime ")
        assert diag["valid_ratio"] == pytest.approx(float(res.valid_mask.mean()))

        # 无输入掩膜时 valid_mask 恰为网格越界判定
        map_x, map_y = res.grid[..., 0], res.grid[..., 1]
        in_bounds = (
            (map_x >= 0) & (map_x <= W - 1) & (map_y >= 0) & (map_y <= H - 1)
        )
        assert np.array_equal(res.valid_mask, in_bounds)

    @needs_weights
    def test_output_size_and_valid_mask(self, curved_page):
        res = dewarp_document(curved_page, method="model", output_size=(300, 200))
        assert_dewarp_result(res)
        assert res.success
        assert res.image.shape == (200, 300, 3)
        assert res.grid.shape == (200, 300, 2)
        assert res.valid_mask.shape == (200, 300)
        assert res.diagnostics["output_size"] == [300, 200]

        mask = np.zeros((H, W), np.bool_)
        mask[:, W // 2 :] = True
        full = uvdoc.model_dewarp(curved_page)
        masked = uvdoc.model_dewarp(curved_page, valid_mask=mask)
        assert_dewarp_result(full)
        assert_dewarp_result(masked)
        assert full.success and masked.success
        assert np.allclose(masked.grid, full.grid)
        # 掩膜按同一几何最近邻采样后与越界判定取交集（保守）
        assert np.array_equal(masked.valid_mask & full.valid_mask, masked.valid_mask)
        assert masked.valid_mask.sum() < full.valid_mask.sum()
        left_src = masked.grid[..., 0] < (W // 2 - 1)
        assert left_src.any()
        assert not masked.valid_mask[left_src].any()

    @needs_weights
    def test_shrink_scales_grid_about_center(self, curved_page):
        base = uvdoc.model_dewarp(curved_page)
        scaled = uvdoc.model_dewarp(curved_page, shrink=1.12)
        assert_dewarp_result(base)
        assert_dewarp_result(scaled)
        assert base.success and scaled.success
        assert scaled.diagnostics["shrink"] == pytest.approx(1.12)
        cx, cy = (W - 1) / 2.0, (H - 1) / 2.0
        assert np.allclose(
            scaled.grid[..., 0] - cx,
            1.12 * (base.grid[..., 0] - cx),
            rtol=1e-5,
            atol=1e-3,
        )
        assert np.allclose(
            scaled.grid[..., 1] - cy,
            1.12 * (base.grid[..., 1] - cy),
            rtol=1e-5,
            atol=1e-3,
        )

    @needs_weights
    def test_pipeline_forwards_shrink(self, curved_page):
        res = dewarp_document(curved_page, method="model", shrink=1.12)
        assert_dewarp_result(res)
        assert res.success
        assert res.diagnostics["shrink"] == pytest.approx(1.12)

    @needs_weights
    def test_does_not_mutate_input_or_mask(self, curved_page):
        image_before = curved_page.copy()
        mask = np.ones((H, W), np.bool_)
        mask[:20, :] = False
        mask_before = mask.copy()
        res = dewarp_document(
            curved_page,
            method="model",
            valid_mask=mask,
            output_size=(320, 220),
            shrink=1.05,
        )
        assert_dewarp_result(res)
        assert res.success
        assert np.array_equal(curved_page, image_before)
        assert np.array_equal(mask, mask_before)

    def test_all_false_mask_fails(self, curved_page):
        res = dewarp_document(
            curved_page, method="model", valid_mask=np.zeros((H, W), np.bool_)
        )
        assert_dewarp_result(res)
        assert res.success is False
        assert res.image is None
        assert "valid_mask" in res.message

    def test_tiny_image_returns_failure(self):
        tiny = np.full((8, 8, 3), 255, np.uint8)
        res = uvdoc.model_dewarp(tiny)
        assert_dewarp_result(res)
        assert res.success is False
        assert res.image is None
        assert res.message

    @pytest.mark.parametrize("bad", [0, -1, float("nan"), float("inf"), True, "abc"])
    def test_rejects_bad_shrink(self, curved_page, bad):
        with pytest.raises(ValueError):
            uvdoc.model_dewarp(curved_page, shrink=bad)

    def test_import_does_not_load_onnxruntime(self):
        import subprocess
        import sys
        from pathlib import Path

        root = Path(__file__).resolve().parents[1]
        code = (
            "import sys; import core.dewarp.pipeline, core.dewarp.uvdoc; "
            "assert 'onnxruntime' not in sys.modules, 'onnxruntime 被顶层导入'"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            cwd=str(root),
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr
