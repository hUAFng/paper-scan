"""展平可视化测试：draw_grid / draw_baseline / side_by_side / draw_result_strip。

覆盖：
  - 返回新的 uint8 BGR 图像、shape 正确；
  - 不修改输入图像、网格与基线点；
  - 缺网格、空基线、空面板等边界输入安全不抛异常；
  - 非法图像输入按契约抛 ContractError。
"""

from __future__ import annotations

import numpy as np
import pytest

from core.contracts import ContractError
from core.dewarp import visualize as V


@pytest.fixture
def bgr() -> np.ndarray:
    rng = np.random.default_rng(7)
    return rng.integers(0, 256, size=(60, 80, 3), dtype=np.uint8)


def _assert_unchanged(actual: np.ndarray, snapshot: np.ndarray) -> None:
    assert actual.dtype == snapshot.dtype
    assert actual.shape == snapshot.shape
    np.testing.assert_array_equal(actual, snapshot)


class TestDrawGrid:
    def test_returns_new_uint8_bgr_and_does_not_mutate(self, bgr):
        gh, gw = 12, 16
        yy, xx = np.mgrid[0:gh, 0:gw]
        grid = np.stack([xx * 4.0 + 2.0, yy * 4.0 + 1.0], axis=-1).astype(np.float32)
        img_snapshot = bgr.copy()
        grid_snapshot = grid.copy()

        out = V.draw_grid(bgr, grid, step=2)

        assert out.shape == bgr.shape
        assert out.dtype == np.uint8
        assert out is not bgr
        _assert_unchanged(bgr, img_snapshot)
        _assert_unchanged(grid, grid_snapshot)
        assert np.any(out != bgr)

    def test_missing_or_invalid_grid_returns_safe_copy(self, bgr):
        img_snapshot = bgr.copy()
        bad_grids = [
            None,
            np.empty((0, 0, 2), dtype=np.float32),
            np.zeros((4, 5), dtype=np.float32),
            np.zeros((3,), dtype=np.float32),
            np.full((6, 6, 2), np.nan, dtype=np.float32),
        ]
        for bad in bad_grids:
            out = V.draw_grid(bgr, bad)
            assert out.shape == bgr.shape
            assert out.dtype == np.uint8
            assert out is not bgr
            _assert_unchanged(bgr, img_snapshot)
            _assert_unchanged(out, img_snapshot)

    def test_partial_nonfinite_and_out_of_range_coordinates(self, bgr):
        grid = np.zeros((10, 10, 2), dtype=np.float32)
        yy, xx = np.mgrid[0:10, 0:10]
        grid[..., 0] = xx * 10.0
        grid[..., 1] = yy * 10.0
        grid[2, 3, :] = np.nan
        grid[4, 4, :] = np.inf
        grid[0, 0, :] = [1e9, -1e9]
        grid_snapshot = grid.copy()

        out = V.draw_grid(bgr, grid, step=1, thickness=1)

        assert out.shape == bgr.shape
        assert out.dtype == np.uint8
        _assert_unchanged(grid, grid_snapshot)
        assert np.any(out != bgr)

    def test_invalid_step_and_thickness_are_clamped(self, bgr):
        grid = np.zeros((4, 4, 2), dtype=np.float32)
        yy, xx = np.mgrid[0:4, 0:4]
        grid[..., 0] = xx * 10.0
        grid[..., 1] = yy * 10.0
        for step in (0, -3, "bad"):
            out = V.draw_grid(bgr, grid, step=step, thickness=0)
            assert out.shape == bgr.shape
            assert out.dtype == np.uint8

    def test_invalid_image_raises_contract_error(self, bgr):
        with pytest.raises(ContractError):
            V.draw_grid(bgr[..., 0], np.zeros((2, 2, 2), dtype=np.float32))
        with pytest.raises(ContractError):
            V.draw_grid(bgr.astype(np.float32), np.zeros((2, 2, 2), dtype=np.float32))


class TestDrawBaseline:
    def test_single_polyline_points_and_no_mutation(self, bgr):
        xs = np.linspace(5.0, 70.0, 12)
        pts = np.column_stack([xs, 30.0 + 5.0 * np.sin(xs / 10.0)]).astype(np.float64)
        img_snapshot = bgr.copy()
        pts_snapshot = pts.copy()

        out = V.draw_baseline(bgr, pts)

        assert out.shape == bgr.shape
        assert out.dtype == np.uint8
        assert out is not bgr
        _assert_unchanged(bgr, img_snapshot)
        _assert_unchanged(pts, pts_snapshot)
        assert np.any(out != bgr)

    def test_accepts_plain_points_list_and_multiple_ragged_lines(self, bgr):
        plain_points = [(5, 10), (30, 18), (60, 12)]
        out1 = V.draw_baseline(bgr, plain_points)
        assert out1.shape == bgr.shape and out1.dtype == np.uint8

        lines = [
            [[5, 15], [25, 17], [50, 20]],
            np.asarray([[10, 40], [40, 44], [70, 41]], dtype=np.float32),
        ]
        out2 = V.draw_baseline(bgr, lines, radius=0, fit_curve=False)
        assert out2.shape == bgr.shape and out2.dtype == np.uint8
        assert np.any(out2 != bgr)

    def test_empty_inputs_return_copy(self, bgr):
        img_snapshot = bgr.copy()
        for empty in (
            None,
            [],
            np.empty((0, 2), dtype=np.float32),
            np.empty((0, 0, 2), dtype=np.float32),
            [[], np.empty((0, 2), dtype=np.float64)],
        ):
            out = V.draw_baseline(bgr, empty)
            assert out.shape == bgr.shape
            assert out.dtype == np.uint8
            assert out is not bgr
            _assert_unchanged(bgr, img_snapshot)
            _assert_unchanged(out, img_snapshot)

    def test_nonfinite_points_are_skipped_safely(self, bgr):
        pts = np.asarray(
            [[5.0, 10.0], [np.nan, 20.0], [30.0, 25.0], [40.0, np.inf], [70.0, 30.0]]
        )
        out = V.draw_baseline(bgr, pts)
        assert out.shape == bgr.shape
        assert out.dtype == np.uint8
        assert np.any(out != bgr)

        only_nan = np.full((4, 2), np.nan, dtype=np.float64)
        out_nan = V.draw_baseline(bgr, only_nan)
        _assert_unchanged(out_nan, bgr)

    def test_invalid_image_raises_contract_error(self):
        with pytest.raises(ContractError):
            V.draw_baseline(np.zeros((4, 4), dtype=np.uint8), [[0, 0], [1, 1]])


class TestSideBySide:
    def test_with_labels_shape_and_no_mutation(self, bgr):
        img1 = bgr.copy()
        img2 = bgr[:30, :40].copy()
        snapshot1, snapshot2 = img1.copy(), img2.copy()

        out = V.side_by_side([img1, img2], labels=["left", "right"], padding=4)

        assert out.dtype == np.uint8
        assert out.shape[2] == 3
        assert out.shape[1] == img1.shape[1] + img2.shape[1] + 4 * 3
        assert out.shape[0] > img1.shape[0] + 2 * 4  # 顶部多了标签栏
        _assert_unchanged(img1, snapshot1)
        _assert_unchanged(img2, snapshot2)

    def test_without_labels_exact_shape(self, bgr):
        img2 = bgr[:30, :40].copy()
        out = V.side_by_side([bgr, img2], labels=None, padding=5)
        assert out.dtype == np.uint8
        assert out.shape == (
            max(bgr.shape[0], img2.shape[0]) + 2 * 5,
            bgr.shape[1] + img2.shape[1] + 3 * 5,
            3,
        )

    def test_empty_inputs(self):
        for empty in (None, [], ()):
            out = V.side_by_side(empty)
            assert out.shape == (0, 0, 3)
            assert out.dtype == np.uint8

    def test_labels_length_mismatch_and_non_ascii(self, bgr):
        img2 = bgr[:20, :30].copy()
        out_short = V.side_by_side([bgr, img2], labels=["only"], padding=2)
        out_long = V.side_by_side([bgr, img2], labels=["a", "b", "c"], padding=2)
        out_cn = V.side_by_side([bgr, img2], labels=["原图", "结果"], padding=2)
        for out in (out_short, out_long, out_cn):
            assert out.dtype == np.uint8
            assert out.shape[2] == 3

    def test_single_image_and_zero_padding(self, bgr):
        out = V.side_by_side([bgr], labels="one", padding=0)
        assert out.dtype == np.uint8
        assert out.shape[1] == bgr.shape[1]
        assert out.shape[0] >= bgr.shape[0]

    def test_invalid_panel_raises_contract_error(self, bgr):
        with pytest.raises(ContractError):
            V.side_by_side([bgr, "not-image"])
        with pytest.raises(ContractError):
            V.side_by_side(bgr)  # 单张 ndarray 会被展开成行，不是合法面板序列


class TestDrawResultStrip:
    def test_mixed_panel_forms(self, bgr):
        img1 = bgr.copy()
        img2 = bgr[:40, :50].copy()
        img3 = bgr[:25, :30].copy()
        snapshot1, snapshot2, snapshot3 = img1.copy(), img2.copy(), img3.copy()
        panels = [
            ("Alpha", img1),
            {"label": "Beta", "image": img2},
            img3,
        ]

        out = V.draw_result_strip(panels, padding=6)

        assert out.dtype == np.uint8
        assert out.shape[2] == 3
        expected_w = img1.shape[1] + img2.shape[1] + img3.shape[1] + 4 * 6
        assert out.shape[1] == expected_w
        _assert_unchanged(img1, snapshot1)
        _assert_unchanged(img2, snapshot2)
        _assert_unchanged(img3, snapshot3)

    def test_no_labels_matches_side_by_side(self, bgr):
        img2 = bgr[:30, :40].copy()
        out = V.draw_result_strip([bgr, img2], padding=3)
        expected = V.side_by_side([bgr, img2], labels=None, padding=3)
        np.testing.assert_array_equal(out, expected)

    def test_empty_and_invalid(self):
        out_none = V.draw_result_strip(None)
        out_empty = V.draw_result_strip([])
        assert out_none.shape == (0, 0, 3) and out_none.dtype == np.uint8
        assert out_empty.shape == (0, 0, 3) and out_empty.dtype == np.uint8
        with pytest.raises(ContractError):
            V.draw_result_strip(["manual"])  # 标签字符串不是合法面板
