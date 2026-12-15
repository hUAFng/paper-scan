"""传统非线性展平：用文字行的弯曲趋势估计纵向位移场。

流程（每一步都可解释、可单独检查）：

  1. 灰度图按检测分辨率做 adaptiveThreshold 二值化，得到墨迹掩膜；
     若调用方给了 valid_mask，掩膜外的像素不参与检测。
  2. 水平膨胀把同一行的字/词连成连通域，再按「宽而扁」的长宽比与尺寸过滤，
     得到文字行候选。
  3. 对每个文字行按列分箱，求每个箱内墨迹像素的 y 质心，作为该行的中心线采样点。
  4. 用最小二乘拟合联合模型：
         y_obs = c_i + A(x) + (y_obs - 0.5) * B(x)
     其中 c_i 是第 i 行的截距，A/B 是 x 的三次（或其他低次）多项式。
     A(x) 描述整体弯曲，B(x) 描述弯曲量随页面纵向位置的变化（上/下边不同）。
  5. 反向映射把模型精确反解：
         y_in = (y_out + A(x) - 0.5 * B(x)) / (1 - B(x))
     再生成 (Hout, Wout, 2) float32 网格 (x_in, y_in)。
  6. cv2.remap 重采样；输出 valid_mask 同时检查输入边界与调用方的 valid_mask。

局限：只估计纵向位移（不做横向非线性拉伸），适合单页、文字行较规则、
弯曲主要沿水平方向变化的场景；文字行少于 3 行时无法判断弯曲趋势，直接失败。
"""

from __future__ import annotations

import time

import cv2
import numpy as np

from ..contracts import (
    DewarpResult,
    check_image,
    check_mask,
    failure,
)

MIN_TEXT_LINES = 3          # 少于 3 行无法区分「弯曲」与「仅有几条横线」
DETECT_MAX_SIDE = 1600      # 检测用最大边长，避免大图二值化/连通域过慢
MIN_BINS_PER_LINE = 4       # 一行至少要有 4 个有效列箱才参与拟合
MAX_SHIFT_FRAC = 0.35       # 纵向位移上限（相对图高），防止多项式外推失控
DENOM_MIN_ABS = 0.1         # 反解公式 1-B 的下限保护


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


def _binarize(gray: np.ndarray, valid_mask_det: np.ndarray | None) -> np.ndarray:
    """局部自适应阈值二值化，返回 255=墨迹、0=纸面的 uint8 图。"""
    dh, dw = gray.shape[:2]
    min_side = min(dh, dw)
    if min_side < 3:
        return np.zeros_like(gray, dtype=np.uint8)

    block = max(11, int(min_side * 0.04))
    if block % 2 == 0:
        block += 1
    if block >= min_side:
        block = max(3, min_side if min_side % 2 == 1 else min_side - 1)

    binary = cv2.adaptiveThreshold(
        gray,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        block,
        10,
    )
    if valid_mask_det is not None:
        binary[~valid_mask_det] = 0
    return binary


def _detect_text_lines(binary: np.ndarray) -> list[np.ndarray]:
    """找文字行并返回每行的 [(x, y_centroid), ...] 列箱采样点（检测分辨率像素坐标）。"""
    dh, dw = binary.shape[:2]
    kw = max(11, int(dw * 0.025))
    if kw % 2 == 0:
        kw += 1
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kw, 3))
    dilated = cv2.dilate(binary, kernel)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(dilated, connectivity=8)

    min_width = max(10, int(dw * 0.08))
    max_height = max(12, int(dh * 0.25))

    lines: list[np.ndarray] = []
    for label in range(1, num_labels):
        x, y, ww, hh, _area = (int(v) for v in stats[label])
        if ww < min_width or hh < 2 or hh > max_height:
            continue
        if ww / float(max(hh, 1)) < 2.5:
            continue

        # 只取属于该连通域、且落在原始二值图里的墨迹像素，避免相邻行串扰
        comp = (binary[y : y + hh, x : x + ww] > 0) & (
            labels[y : y + hh, x : x + ww] == label
        )
        if int(comp.sum()) < 10:
            continue

        n_bins = int(np.clip(ww // 12, 8, 48))
        points: list[tuple[float, float]] = []
        for b in range(n_bins):
            bx0 = x + round(b * ww / n_bins)
            bx1 = x + round((b + 1) * ww / n_bins)
            if bx1 <= bx0:
                continue
            sub = comp[:, bx0 - x : bx1 - x]
            ys, xs = np.nonzero(sub)
            if ys.size < 2:
                continue
            points.append(
                (bx0 + float(xs.mean()), y + float(ys.mean()))
            )
        if len(points) >= MIN_BINS_PER_LINE:
            lines.append(np.asarray(points, np.float64))
    return lines


def _fit_field(
    lines: list[np.ndarray], dw: int, dh: int
) -> tuple[np.ndarray, np.ndarray, int, np.ndarray]:
    """拟合 y = c_i + A(t) + s*B(t)，返回 (A系数, B系数, 次数, 各行截距)。

    所有坐标都先归一化到 [0, 1]；t = 2*x_norm - 1 ∈ [-1, 1]，
    s = y_norm - 0.5 用于稳定最小二乘的条件数。
    """
    degree = min(3, min(len(pts) for pts in lines) - 1)
    degree = max(1, degree)
    n_lines = len(lines)
    n_params = n_lines + 2 * degree

    rows: list[np.ndarray] = []
    rhs: list[float] = []
    for i, pts in enumerate(lines):
        weight = 1.0 / np.sqrt(len(pts))      # 每行总权重相近，避免长行独大
        for xd, yd in pts:
            xn = xd / max(dw - 1, 1)
            yn = yd / max(dh - 1, 1)
            t = 2.0 * xn - 1.0
            s = yn - 0.5
            feat = np.zeros(n_params, dtype=np.float64)
            feat[i] = 1.0
            for k in range(1, degree + 1):
                feat[n_lines + k - 1] = t**k
                feat[n_lines + degree + k - 1] = s * (t**k)
            rows.append(feat * weight)
            rhs.append(yn * weight)

    a_mat = np.asarray(rows, np.float64)
    b_vec = np.asarray(rhs, np.float64)

    # 只对多项式系数加很小的岭正则，截距不约束；防止纵向变化不足时 B 系数病态
    ridge_lam = 1e-3
    ridge = np.zeros((2 * degree, n_params), np.float64)
    for j in range(2 * degree):
        ridge[j, n_lines + j] = ridge_lam
    a_aug = np.vstack([a_mat, ridge])
    b_aug = np.concatenate([b_vec, np.zeros(2 * degree, np.float64)])

    params, *_ = np.linalg.lstsq(a_aug, b_aug, rcond=None)
    intercepts = params[:n_lines]
    coeff_a = params[n_lines : n_lines + degree]
    coeff_b = params[n_lines + degree : n_lines + 2 * degree]
    return coeff_a, coeff_b, degree, intercepts


def _build_grid(
    h: int,
    w: int,
    oh: int,
    ow: int,
    coeff_a: np.ndarray,
    coeff_b: np.ndarray,
    degree: int,
) -> tuple[np.ndarray, float, bool]:
    """由拟合系数生成 (oh, ow, 2) float32 反向网格，返回 (grid, 最大位移像素, 是否截断)。"""
    xo = np.arange(ow, dtype=np.float64)
    yo = np.arange(oh, dtype=np.float64)
    xn = xo / (ow - 1) if ow > 1 else np.zeros(1, np.float64)
    yn_out = yo / (oh - 1) if oh > 1 else np.zeros(1, np.float64)

    t = 2.0 * xn - 1.0
    a_val = np.zeros_like(t)
    b_val = np.zeros_like(t)
    for k in range(1, degree + 1):
        a_val = a_val + coeff_a[k - 1] * (t**k)
        b_val = b_val + coeff_b[k - 1] * (t**k)

    denom = 1.0 - b_val
    safe_denom = np.where(
        np.abs(denom) < DENOM_MIN_ABS,
        np.where(denom >= 0, DENOM_MIN_ABS, -DENOM_MIN_ABS),
        denom,
    )
    y_in_norm = (
        yn_out[:, None] + a_val[None, :] - 0.5 * b_val[None, :]
    ) / safe_denom[None, :]
    shift_norm = y_in_norm - yn_out[:, None]

    clamped = bool(np.any(np.abs(shift_norm) > MAX_SHIFT_FRAC))
    shift_norm = np.clip(shift_norm, -MAX_SHIFT_FRAC, MAX_SHIFT_FRAC)
    y_in_norm = yn_out[:, None] + shift_norm

    # 接近恒等时直接落到整数基线，避免重采样给平直页面引入插值模糊
    max_shift_px_before = float(np.max(np.abs(shift_norm)) * max(h - 1, 1))
    if max_shift_px_before < 1e-3:
        y_in_norm = np.broadcast_to(yn_out[:, None], (oh, ow))

    map_x_1d = xn * (w - 1)
    map_x = np.broadcast_to(map_x_1d[None, :], (oh, ow)).astype(np.float32)
    map_y = (y_in_norm * (h - 1)).astype(np.float32)
    grid = np.stack([map_x, map_y], axis=-1).astype(np.float32)
    max_shift_px = float(np.max(np.abs(shift_norm)) * max(h - 1, 1))
    return grid, max_shift_px, clamped


def dewarp_traditional(image, valid_mask=None, output_size=None) -> DewarpResult:
    """传统非线性展平实现；由 dewarp_document(..., method="traditional") 调用。"""
    t0 = time.perf_counter()

    check_image(image, "image")
    h, w = image.shape[:2]
    if valid_mask is not None:
        check_mask(valid_mask, (h, w), "valid_mask")
    parsed_size = _parse_output_size(output_size)

    def elapsed_ms() -> float:
        return float((time.perf_counter() - t0) * 1000.0)

    if min(h, w) < 16:
        return failure(
            f"输入图太小（{w}×{h}），无法检测文字行",
            diagnostics={"image_shape": [h, w, image.shape[2]]},
            elapsed_ms=elapsed_ms(),
        )
    if valid_mask is not None and not bool(valid_mask.any()):
        return failure(
            "valid_mask 全为 False，没有可用于检测文档内容的像素",
            diagnostics={"image_shape": [h, w, image.shape[2]], "has_valid_mask": True},
            elapsed_ms=elapsed_ms(),
        )

    ow, oh = parsed_size if parsed_size is not None else (w, h)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # 检测阶段按需缩小；拟合在归一化坐标里完成，最后再映射回原图尺寸
    scale = min(1.0, DETECT_MAX_SIDE / float(max(h, w)))
    if scale < 1.0:
        dw = max(1, round(w * scale))
        dh = max(1, round(h * scale))
        gray_det = cv2.resize(gray, (dw, dh), interpolation=cv2.INTER_AREA)
        if valid_mask is not None:
            mask_u8 = cv2.resize(
                valid_mask.astype(np.uint8), (dw, dh), interpolation=cv2.INTER_NEAREST
            )
            mask_det = mask_u8 > 0
        else:
            mask_det = None
    else:
        dw, dh = w, h
        gray_det = gray
        mask_det = valid_mask

    binary = _binarize(gray_det, mask_det)
    lines = _detect_text_lines(binary)

    base_diag = {
        "method": "traditional",
        "image_shape": [h, w, image.shape[2]],
        "output_size": [ow, oh],
        "has_valid_mask": valid_mask is not None,
        "detection_scale": float(scale),
        "detected_text_lines": len(lines),
        "bins_per_line": [len(pts) for pts in lines],
    }
    if len(lines) < MIN_TEXT_LINES:
        return failure(
            f"检测到的文字行不足：{len(lines)} < {MIN_TEXT_LINES}，无法估计弯曲趋势",
            diagnostics=base_diag,
            elapsed_ms=elapsed_ms(),
        )

    coeff_a, coeff_b, degree, intercepts = _fit_field(lines, dw, dh)
    if not (
        np.isfinite(coeff_a).all()
        and np.isfinite(coeff_b).all()
        and np.isfinite(intercepts).all()
    ):
        return failure(
            "弯曲趋势拟合出现非有限值，拒绝生成网格",
            diagnostics={**base_diag, "curve_degree": degree},
            elapsed_ms=elapsed_ms(),
        )

    grid, max_shift_px, clamped = _build_grid(
        h, w, oh, ow, coeff_a, coeff_b, degree
    )
    if not np.isfinite(grid).all():
        return failure(
            "生成的变形网格含 NaN/Inf，拒绝输出",
            diagnostics={**base_diag, "curve_degree": degree},
            elapsed_ms=elapsed_ms(),
        )

    map_x = grid[..., 0]
    map_y = grid[..., 1]
    image_out = cv2.remap(
        image,
        map_x,
        map_y,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(255, 255, 255),
    )

    in_bounds = (
        (map_x >= 0)
        & (map_x <= w - 1)
        & (map_y >= 0)
        & (map_y <= h - 1)
    )
    if valid_mask is None:
        out_valid = in_bounds
    else:
        mask_u8 = valid_mask.astype(np.uint8) * 255
        sampled = cv2.remap(
            mask_u8,
            map_x,
            map_y,
            interpolation=cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
        out_valid = in_bounds & (sampled > 0)

    diagnostics = {
        **base_diag,
        "text_lines_used": len(lines),
        "curve_degree": degree,
        "curve_coeff_a": [float(v) for v in coeff_a],
        "curve_coeff_b": [float(v) for v in coeff_b],
        "line_intercepts_norm": [float(v) for v in intercepts],
        "max_abs_shift_px": float(max_shift_px),
        "shift_clamped": bool(clamped),
        "valid_ratio": float(out_valid.mean()),
    }
    return DewarpResult(
        image=image_out,
        grid=grid,
        valid_mask=out_valid,
        success=True,
        message=(
            f"ok: {len(lines)} text lines, degree={degree}, "
            f"max_shift={max_shift_px:.2f}px"
        ),
        elapsed_ms=elapsed_ms(),
        diagnostics=diagnostics,
    )
