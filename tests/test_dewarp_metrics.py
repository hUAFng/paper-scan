"""曲面展平评测指标测试（evaluation/dewarp_metrics.py）。

覆盖：
  1. 直线基线残差为 0；
  2. 正弦弯曲基线残差明显大于 0 且量级合理；
  3. 多行版本忽略不足 2 点的行；
  4. CER：完全相同为 0，单次替换/删除/插入手算正确，规范化可消除多余空白；
  5. 空参考文本返回 nan（不返回 0）；
  6. 耗时汇总的 median/mean/min/max 正确，空输入报错。
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from evaluation.dewarp_metrics import (
    compute_cer,
    levenshtein_distance,
    line_straightness,
    lines_straightness,
    normalize_text,
    summarize_times,
)

IMAGE_HEIGHT = 600.0


class TestLineStraightness:
    def test_straight_line_residual_is_zero(self):
        xs = np.array([10.0, 100.0, 250.0, 400.0, 590.0])
        ys = 0.25 * xs + 12.0
        points = np.column_stack([xs, ys])
        assert line_straightness(points, IMAGE_HEIGHT) == pytest.approx(
            0.0, abs=1e-12
        )

    def test_vertical_line_residual_is_zero(self):
        ys = np.linspace(0.0, 500.0, 11)
        points = np.column_stack([100.0 * np.ones_like(ys), ys])
        assert line_straightness(points, IMAGE_HEIGHT) == pytest.approx(
            0.0, abs=1e-12
        )

    def test_sine_curve_residual_positive_and_reasonable(self):
        xs = np.linspace(0.0, 500.0, 201)
        # 用关于 x=250 对称的余弦（正弦平移）：x 与 y 去中心化后协方差为 0，
        # 正交最小二乘直线就是水平线 y=300，理论 RMS = 20/sqrt(2) ≈ 14.14px
        ys = 300.0 + 20.0 * np.cos(2.0 * np.pi * (xs - 250.0) / 500.0)
        points = np.column_stack([xs, ys])
        residual = line_straightness(points, IMAGE_HEIGHT)
        # 归一化后 ≈ 14.14 / 600 ≈ 0.0236，留出采样与数值误差区间
        assert residual == pytest.approx(20.0 / math.sqrt(2.0) / IMAGE_HEIGHT, rel=0.02)
        assert residual > 0.015
        assert residual < 0.035

    def test_two_points_are_always_collinear(self):
        points = np.array([[0.0, 0.0], [30.0, 40.0]])
        assert line_straightness(points, IMAGE_HEIGHT) == 0.0

    def test_rejects_fewer_than_two_points(self):
        with pytest.raises(ValueError):
            line_straightness(np.array([[1.0, 2.0]]), IMAGE_HEIGHT)

    def test_rejects_bad_image_height(self):
        points = np.array([[0.0, 0.0], [10.0, 0.0]])
        for bad in (0, -1, float("nan"), float("inf")):
            with pytest.raises(ValueError):
                line_straightness(points, bad)


class TestLinesStraightness:
    def test_ignores_lines_with_fewer_than_two_points(self):
        straight = np.column_stack([[0.0, 100.0, 200.0], [50.0, 50.0, 50.0]])
        curved_xs = np.linspace(0.0, 500.0, 101)
        curved = np.column_stack(
            [curved_xs, 100.0 + 20.0 * np.sin(2.0 * np.pi * curved_xs / 500.0)]
        )
        lines = [
            np.empty((0, 2)),
            np.array([[10.0, 10.0]]),
            straight,
            curved,
            [],
        ]
        result = lines_straightness(lines, IMAGE_HEIGHT)
        per_line = result["per_line"]
        assert len(per_line) == 2
        assert per_line[0] == pytest.approx(0.0, abs=1e-12)
        assert per_line[1] > 0.0
        assert result["mean"] == pytest.approx(
            (per_line[0] + per_line[1]) / 2.0
        )

    def test_no_valid_lines_gives_nan_mean(self):
        result = lines_straightness(
            [np.empty((0, 2)), np.array([[1.0, 1.0]])], IMAGE_HEIGHT
        )
        assert result["per_line"] == []
        assert math.isnan(result["mean"])


class TestCer:
    def test_identical_text_is_zero(self):
        assert compute_cer("hello 世界", "hello 世界") == 0.0

    def test_single_substitution(self):
        # abcdef -> abXdef：1 次替换 / 6 个参考字符
        assert compute_cer("abcdef", "abXdef") == pytest.approx(1 / 6)

    def test_single_deletion(self):
        # abcdef -> abdef：删除 c，1 / 6
        assert compute_cer("abcdef", "abdef") == pytest.approx(1 / 6)

    def test_single_insertion(self):
        # abcdef -> abcXdef：插入 X，1 / 6
        assert compute_cer("abcdef", "abcXdef") == pytest.approx(1 / 6)

    def test_normalization_ignores_extra_whitespace_and_line_endings(self):
        raw = "  hello\t  world \r\n\r\n  你好  \r"
        clean = "hello world\n你好"
        assert normalize_text(raw) == clean
        assert compute_cer(raw, clean) == 0.0

    def test_empty_hypothesis_scores_one(self):
        assert compute_cer("abcd", "") == 1.0

    def test_empty_reference_returns_nan(self):
        assert math.isnan(compute_cer("", ""))
        assert math.isnan(compute_cer("", "abc"))
        assert math.isnan(compute_cer(" \n\t ", "abc"))

    def test_levenshtein_distance_basic(self):
        assert levenshtein_distance("kitten", "sitting") == 3
        assert levenshtein_distance("", "abc") == 3
        assert levenshtein_distance("abc", "") == 3


class TestSummarizeTimes:
    def test_median_mean_min_max(self):
        stats = summarize_times([12.0, 10.0, 100.0, 14.0, 11.0])
        assert stats["median"] == pytest.approx(12.0)
        assert stats["mean"] == pytest.approx(29.4)
        assert stats["min"] == pytest.approx(10.0)
        assert stats["max"] == pytest.approx(100.0)

    def test_even_count_median_averages_middle_two(self):
        stats = summarize_times([1.0, 2.0, 3.0, 4.0])
        assert stats["median"] == pytest.approx(2.5)

    def test_empty_list_raises(self):
        with pytest.raises(ValueError):
            summarize_times([])
