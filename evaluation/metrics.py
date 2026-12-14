"""评测指标：不判断对错，只产出可比较的数字。

四个指标都能在 CPU 上瞬间算完，用于「改之前 vs 改之后」的对照：

  sharpness     拉普拉斯方差归一化值，越高越锐（沿用 core.scan.sharpness 的口径）
  whiteness     纸面代表亮度（p90），越高越接近白纸
  contrast      p90 - p10，文字与纸面的分离度
  straightness  最长直线长度 / 对角线，展平好的图边框应接近 1

注意：这些都是代理指标，不能替代人工看图，也不等于 CER。
"""

from __future__ import annotations

import sys

import cv2
import numpy as np

from core.scan import sharpness as _scan_sharpness


def to_gray(bgr: np.ndarray) -> np.ndarray:
    if bgr.ndim == 2:
        return bgr
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)


def sharpness(gray: np.ndarray) -> float:
    """锐度：取 core.scan.sharpness 里的 tenengrad（边缘梯度能量）。

    注意那边返回的是 dict（lap_var / tenengrad / noise / paper / ink），
    这里只抽一个单值用于横向对比；需要分项时直接调 core.scan.sharpness。
    纯白或纯色输入没有边缘，边缘集为空会得到 nan，这里统一压成 0.0。
    """
    value = float(_scan_sharpness(to_gray(gray))["tenengrad"])
    return value if value == value else 0.0          # nan 判断，不用 math.isfinite 以免多导一次 math


def whiteness(gray: np.ndarray) -> float:
    """纸面亮度：取 p90。文字是暗部且占比小，p90 基本落在纸面上。"""
    return float(np.percentile(to_gray(gray), 90))


def contrast(gray: np.ndarray) -> float:
    """文字与纸面的灰度差。p10 近似笔画，p90 近似纸面。"""
    g = to_gray(gray)
    return float(np.percentile(g, 90) - np.percentile(g, 10))


def straightness(bgr: np.ndarray, min_ratio: float = 0.12) -> float:
    """最长直线长度 / 对角线长度。

    纸边是长直线；弯曲或没校正时，检测到的直线会碎成短段，值掉下来。
    min_ratio 过滤掉短于对角线该比例的线段，避免文字笔画干扰。
    参数偏宽松（threshold 50）是刻意的：真实手机照片的纸边常常是弱边缘，
    卡太严会得到一堆 0，指标就失去区分度。
    """
    gray = to_gray(bgr)
    h, w = gray.shape[:2]
    diag = float(np.hypot(w, h))
    edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), 40, 120)
    min_len = max(20, int(diag * min_ratio))
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=50,
                            minLineLength=min_len, maxLineGap=int(diag * 0.04))
    if lines is None:
        return 0.0
    longest = 0.0
    for x1, y1, x2, y2 in lines.reshape(-1, 4):
        longest = max(longest, float(np.hypot(x2 - x1, y2 - y1)))
    return longest / diag


def all_metrics(image: np.ndarray) -> dict[str, float]:
    gray = to_gray(image)
    return {
        "sharpness": sharpness(gray),
        "whiteness": whiteness(gray),
        "contrast": contrast(gray),
        "straightness": straightness(image),
    }


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv:
        print("用法: py -m evaluation.metrics <图片路径>", file=sys.stderr)
        return 2
    img = cv2.imread(argv[0], cv2.IMREAD_COLOR)
    if img is None:
        print(f"读不到图片: {argv[0]}", file=sys.stderr)
        return 1
    for key, value in all_metrics(img).items():
        print(f"{key:12s} {value:10.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
