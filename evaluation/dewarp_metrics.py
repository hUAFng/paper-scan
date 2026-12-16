"""曲面展平评测指标：文字行直线度、CER、耗时汇总。

只依赖 numpy 和标准库，不加载 OpenCV / Qt / 推理框架，
方便在 experiments/ 的对照实验里直接复用。

口径（对应 docs/PROJECT_PLAN.md §8.1）：

  line_straightness   拟合直线后，点到直线的垂直距离 RMS / 图像高度
  compute_cer         (替换数 + 删除数 + 插入数) / 规范化后参考文本字符数
  summarize_times     一组毫秒耗时（如多次重复运行）的 median / mean / min / max

注意：直线度是对人工标注基线点算的，不能拿算法自己检测出的线条当真值；
没有人工参考文本时不要调用 compute_cer，OCR 置信度不等于 CER。
"""

from __future__ import annotations

import math
import re
import statistics
from collections.abc import Sequence

import numpy as np

_LINE_WHITESPACE_RE = re.compile(r"\s+")


def _check_image_height(image_height: float) -> float:
    height = float(image_height)
    if not math.isfinite(height) or height <= 0.0:
        raise ValueError(f"image_height 必须为正的有限数，收到: {image_height!r}")
    return height


def _as_points(points: np.ndarray) -> np.ndarray:
    arr = np.asarray(points, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 2:
        raise ValueError(f"基线点必须为 N×2 的 (x, y) 数组，收到形状: {arr.shape}")
    if not np.isfinite(arr).all():
        raise ValueError("基线点包含 nan 或 inf")
    return arr


def line_straightness(points: np.ndarray, image_height: float) -> float:
    """单行文字基线的直线度残差（越小越直）。

    公式：
      1. 对 N×2 的基线点 (x_i, y_i) 做正交最小二乘（PCA / 总体最小二乘）拟合，
         即找一条直线使各点到直线的**垂直（欧氏）距离平方和**最小。
         对去中心化后的点求协方差，最小特征值 λ_min 就是平均垂直距离平方：
             d_i^2 = 到拟合直线的垂直距离平方
             RMS   = sqrt(mean(d_i^2)) = sqrt(λ_min)
      2. 归一化残差 = RMS / image_height

    与 y = kx + b 的纵向回归相比，正交最小二乘对竖直/大角度基线同样成立，
    且残差定义与「垂直距离」一致。2 个点总能连成一条直线，残差恒为 0；
    所有点重合时残差也为 0。

    points: N×2 的 (x, y)，像素坐标；N 必须 >= 2。
    image_height: 输出图像高度（像素），用于归一化。
    返回非负 float。输入不合法时抛 ValueError。
    """
    height = _check_image_height(image_height)
    pts = _as_points(points)
    if pts.shape[0] < 2:
        raise ValueError("单行直线度至少需要 2 个点")
    centered = pts - pts.mean(axis=0, keepdims=True)
    cov = (centered.T @ centered) / pts.shape[0]
    eigenvalues = np.linalg.eigvalsh(cov)
    rms = math.sqrt(max(float(eigenvalues[0]), 0.0))
    return rms / height


def lines_straightness(
    lines: Sequence[np.ndarray], image_height: float
) -> dict[str, object]:
    """多行文字基线的直线度残差。

    lines: 每行一个 N×2 的 (x, y) 点数组；少于 2 个点的行直接忽略
           （不计入 per_line，也不计入均值）。
    image_height: 输出图像高度（像素）。

    返回 {"per_line": list[float], "mean": float}：
      per_line  每行按 line_straightness 算出的归一化残差，顺序与有效行一致
      mean      有效行残差的算术平均；没有任何有效行时为 nan
    """
    height = _check_image_height(image_height)
    per_line: list[float] = []
    for line in lines:
        arr = np.asarray(line, dtype=np.float64)
        if arr.size == 0:
            continue
        if arr.ndim != 2 or arr.shape[1] != 2:
            raise ValueError(
                f"基线点必须为 N×2 的 (x, y) 数组，收到形状: {arr.shape}"
            )
        if arr.shape[0] < 2:
            continue
        per_line.append(line_straightness(arr, height))
    mean = float(np.mean(per_line)) if per_line else float("nan")
    return {"per_line": per_line, "mean": mean}


def normalize_text(text: str) -> str:
    """CER 使用的文本规范化。

    规则（顺序执行）：
      1. 统一换行：``\\r\\n`` 和 ``\\r`` 都替换成 ``\\n``；
      2. 按行拆分，每行去掉首尾空白，并把行内连续空白（空格、制表符、
         全角空格等 Python 认定的空白字符）压成一个半角空格；
      3. 丢弃规范化后为空的行（空行、纯空白行）；
      4. 用 ``\\n`` 把剩余行重新拼接。

    只统一空白与换行，不改大小写、不改全半角标点、不做 OCR 纠错。
    """
    unified = text.replace("\r\n", "\n").replace("\r", "\n")
    lines: list[str] = []
    for raw_line in unified.split("\n"):
        line = _LINE_WHITESPACE_RE.sub(" ", raw_line.strip())
        if line:
            lines.append(line)
    return "\n".join(lines)


def levenshtein_distance(a: str, b: str) -> int:
    """标准 Levenshtein 编辑距离：替换/删除/插入代价均为 1，按字符计。"""
    if len(a) < len(b):
        a, b = b, a
    if not b:
        return len(a)
    previous = list(range(len(b) + 1))
    for i, char_a in enumerate(a, start=1):
        current = [i]
        for j, char_b in enumerate(b, start=1):
            substitution = previous[j - 1] + (0 if char_a == char_b else 1)
            current.append(
                min(previous[j] + 1, current[j - 1] + 1, substitution)
            )
        previous = current
    return previous[-1]


def compute_cer(reference: str, hypothesis: str) -> float:
    """字符错误率 CER = (替换数 + 删除数 + 插入数) / len(ref)。

    参考文本和识别文本都先经过 normalize_text 规范化；
    分子是规范化后两串的 Levenshtein 编辑距离（单位代价下等于最优对齐的
    替换数 + 删除数 + 插入数），分母是规范化后参考文本的字符数。

    空参考文本：规范化后 reference 为空串时 CER 无定义（分母为 0），
    一律返回 ``float("nan")``，无论 hypothesis 是否为空；
    不返回 0.0，避免把「没有真值」误读成「完全正确」。
    参考文本非空、hypothesis 为空时按公式为 len(ref) / len(ref) = 1.0。
    """
    ref = normalize_text(reference)
    hyp = normalize_text(hypothesis)
    if not ref:
        return float("nan")
    return levenshtein_distance(ref, hyp) / len(ref)


def summarize_times(elapsed_ms: Sequence[float]) -> dict[str, float]:
    """汇总一组毫秒耗时。

    输入：毫秒数序列（不原地修改，例如 [12.5, 10.0, 11.2]）。
    返回：{"median": float, "mean": float, "min": float, "max": float}，
    单位均为毫秒。空序列无法汇总，抛 ValueError。
    """
    values = [float(v) for v in elapsed_ms]
    if not values:
        raise ValueError("elapsed_ms 不能为空")
    return {
        "median": float(statistics.median(values)),
        "mean": float(statistics.fmean(values)),
        "min": min(values),
        "max": max(values),
    }
