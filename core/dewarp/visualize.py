"""展平结果可视化：纯函数，只画图、不落盘、不引入 Qt。

所有函数遵守项目图像约定：输入/输出都是 BGR uint8 ``H×W×3``。
每个函数都会先复制输入图，再在副本上绘制，**不原地修改入参**；
可选数据（网格、基线点）为空或缺失时返回原图副本，不抛未捕获异常。
"""

from __future__ import annotations

import cv2
import numpy as np

from ..contracts import ContractError, check_image

__all__ = ["draw_baseline", "draw_grid", "draw_result_strip", "side_by_side"]


# ------------------------------------------------------------------ 内部小工具


def _clamp_int(value, default: int, minimum: int = 0) -> int:
    try:
        ivalue = int(value)
    except (TypeError, ValueError):
        return default
    return max(minimum, ivalue)


def _clamp_float(value, default: float) -> float:
    try:
        fvalue = float(value)
    except (TypeError, ValueError):
        return default
    if not np.isfinite(fvalue) or fvalue <= 0:
        return default
    return fvalue


def _color_tuple(color) -> tuple[int, int, int]:
    return tuple(int(c) for c in color)


def _coord_limit(canvas: np.ndarray) -> int:
    """坐标裁剪上限，防止异常网格值在转 int32 时溢出。"""
    return max(canvas.shape[0], canvas.shape[1]) * 4 + 1024


def _draw_polyline(
    canvas: np.ndarray,
    points: np.ndarray,
    color: tuple[int, int, int],
    thickness: int,
    limit: int,
    closed: bool = False,
) -> None:
    """画一条折线；自动跳过 NaN/Inf 点，并把越界坐标裁到安全范围。"""
    arr = np.asarray(points, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] < 2 or arr.shape[0] == 0:
        return
    arr = arr[:, :2]
    finite = np.isfinite(arr).all(axis=1)
    if not finite.any():
        return

    start = None
    for i, ok in enumerate(finite):
        if ok and start is None:
            start = i
        if (not ok or i == len(finite) - 1) and start is not None:
            end = i + 1 if ok else i
            run = arr[start:end]
            if len(run) >= 2:
                run = np.clip(run, -limit, limit)
                pts = np.rint(run).astype(np.int32).reshape(-1, 1, 2)
                cv2.polylines(canvas, [pts], closed, color, thickness, cv2.LINE_AA)
            start = None


def _as_nx2(obj) -> np.ndarray | None:
    """把类似点序列的对象转成 (N, 2) float64；无法解释时返回 None。"""
    if obj is None:
        return None
    try:
        arr = np.asarray(obj, dtype=np.float64)
    except (TypeError, ValueError):
        return None
    if arr.ndim == 2 and arr.shape[1] == 2:
        return arr
    if arr.ndim == 1 and arr.shape == (2,):
        return arr.reshape(1, 2)
    return None


def _normalize_baseline_lines(points_or_lines) -> list[np.ndarray]:
    """把多种接受的基线输入统一成「折线数组列表」，非法项安全跳过。

    支持：
      - None / 空序列 -> []
      - 单个 (N, 2) 点数组，或 [(x, y), ...] 点列表
      - 多条折线：list/tuple/ndarray，每个元素是 (N, 2) 数组或点列表
    """
    if points_or_lines is None:
        return []
    if isinstance(points_or_lines, np.ndarray):
        if points_or_lines.size == 0:
            return []
        if points_or_lines.ndim == 3 and points_or_lines.shape[2] == 2:
            return [np.asarray(p, dtype=np.float64) for p in points_or_lines]
        single = _as_nx2(points_or_lines)
        if single is not None:
            return [single]
        seq = list(points_or_lines)
    elif isinstance(points_or_lines, (list, tuple)):
        if len(points_or_lines) == 0:
            return []
        single = _as_nx2(points_or_lines)
        if single is not None:
            return [single]
        seq = list(points_or_lines)
    else:
        single = _as_nx2(points_or_lines)
        return [] if single is None else [single]

    lines: list[np.ndarray] = []
    for item in seq:
        arr = _as_nx2(item)
        if arr is None:
            continue
        if arr.shape[0] > 0:
            lines.append(arr)
    return lines


def _fit_curve_points(points: np.ndarray, degree: int) -> np.ndarray:
    """对一行基线点做低次多项式拟合，返回用于绘制的采样点。

    拟合退化（点数不足、x 几乎不变化、非有限结果）时返回原始点按 x 排序后的折线。
    """
    pts = np.asarray(points, dtype=np.float64)[:, :2]
    if pts.shape[0] < 2:
        return pts
    if degree < 1 or pts.shape[0] < degree + 1:
        return pts
    x = pts[:, 0]
    y = pts[:, 1]
    if float(np.ptp(x)) <= 1e-6:
        return pts
    use_degree = min(int(degree), pts.shape[0] - 1)
    try:
        coeff = np.polyfit(x, y, use_degree)
    except (np.linalg.LinAlgError, ValueError, TypeError):
        return pts
    if not np.isfinite(coeff).all():
        return pts
    n_samples = int(np.clip(np.ptp(x) + 1.0, 2.0, 512.0))
    xs = np.linspace(float(x.min()), float(x.max()), n_samples)
    ys = np.polyval(coeff, xs)
    curve = np.column_stack([xs, ys])
    if not np.isfinite(curve).all():
        return pts
    return curve


def _ascii_label(text) -> str:
    """OpenCV Hershey 字体只支持 ASCII；非 ASCII 字符用 '?' 代替。"""
    if text is None:
        return ""
    value = str(text)
    return value.encode("ascii", errors="replace").decode("ascii")


# ------------------------------------------------------------------ 公开接口


def draw_grid(
    bgr: np.ndarray,
    grid: np.ndarray | None,
    step: int = 1,
    color: tuple[int, int, int] = (0, 255, 0),
    thickness: int = 1,
) -> np.ndarray:
    """把展平网格画在输入图上，展示「输出像素采到哪里」的形变。

    参数
    ----
    bgr : np.ndarray
        输入 BGR uint8 ``H×W×3`` 图像，不会被修改。
    grid : np.ndarray | None
        ``DewarpResult.grid``，形状 ``(Gh, Gw, 2)``，最后一维是输入图坐标
        ``(x_in, y_in)``（反向采样坐标）。为 None、空数组、维度不对或全 NaN 时
        直接返回原图副本，不抛异常。
    step : int, default 1
        网格抽稀步长：每隔 ``step`` 行/列画一条网格线；非正数按 1 处理。
    color : tuple[int, int, int], default (0, 255, 0)
        BGR 线条颜色。
    thickness : int, default 1
        线宽，至少为 1。

    返回
    ----
    np.ndarray
        新的 BGR uint8 图像，shape 与 ``bgr`` 相同。
    """
    check_image(bgr, "bgr")
    out = bgr.copy()

    if grid is None:
        return out
    try:
        g = np.asarray(grid, dtype=np.float64)
    except (TypeError, ValueError):
        return out
    if g.ndim != 3 or g.shape[2] < 2 or g.shape[0] < 1 or g.shape[1] < 1:
        return out
    if not np.isfinite(g).any():
        return out

    g = g[:, :, :2]
    step_i = _clamp_int(step, 1, 1)
    thick = _clamp_int(thickness, 1, 1)
    color_bgr = _color_tuple(color)
    gh, gw = g.shape[:2]
    limit = _coord_limit(out)

    row_idx = list(range(0, gh, step_i))
    if row_idx[-1] != gh - 1:
        row_idx.append(gh - 1)
    col_idx = list(range(0, gw, step_i))
    if col_idx[-1] != gw - 1:
        col_idx.append(gw - 1)

    for r in row_idx:
        _draw_polyline(out, g[r, :, :], color_bgr, thick, limit)
    for c in col_idx:
        _draw_polyline(out, g[:, c, :], color_bgr, thick, limit)
    return out


def draw_baseline(
    bgr: np.ndarray,
    points_or_lines,
    color: tuple[int, int, int] = (0, 0, 255),
    thickness: int = 2,
    radius: int = 3,
    fit_curve: bool = True,
    degree: int = 2,
) -> np.ndarray:
    """把文字行基线点（及其拟合曲线）画到图上。

    参数
    ----
    bgr : np.ndarray
        输入 BGR uint8 ``H×W×3`` 图像，不会被修改。
    points_or_lines : 多种形式，允许为空
        - 单个 ``(N, 2)`` 点数组（或等价的 ``[(x, y), ...]`` 列表）；
        - 多条基线：list/tuple/ndarray，每个元素是 ``(N, 2)`` 点数组/点列表；
        - None 或空序列：返回原图副本。
        坐标是输入图像素坐标 ``(x, y)``；NaN/Inf 点会被跳过。
    color : tuple[int, int, int], default (0, 0, 255)
        基线颜色（BGR）。
    thickness : int, default 2
        拟合曲线线宽，至少为 1。
    radius : int, default 3
        基线点圆点半径；<=0 时只画曲线不画点。
    fit_curve : bool, default True
        是否对每条基线做多项式拟合后画平滑曲线；拟合退化时回退到折线。
    degree : int, default 2
        拟合多项式次数；实际次数会被钳到 ``点数 - 1``。

    返回
    ----
    np.ndarray
        新的 BGR uint8 图像，shape 与 ``bgr`` 相同。
    """
    check_image(bgr, "bgr")
    out = bgr.copy()
    lines = _normalize_baseline_lines(points_or_lines)
    if not lines:
        return out

    thick = _clamp_int(thickness, 2, 1)
    point_radius = _clamp_int(radius, 3, 0)
    try:
        poly_degree = max(1, int(degree))
    except (TypeError, ValueError):
        poly_degree = 2
    color_bgr = _color_tuple(color)
    limit = _coord_limit(out)

    for raw_pts in lines:
        arr = np.asarray(raw_pts, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] < 2 or arr.shape[0] == 0:
            continue
        arr = arr[:, :2]
        finite = np.isfinite(arr).all(axis=1)
        pts = arr[finite]
        if pts.shape[0] == 0:
            continue

        if point_radius > 0:
            for x, y in pts:
                cx = round(float(np.clip(x, -limit, limit)))
                cy = round(float(np.clip(y, -limit, limit)))
                cv2.circle(out, (cx, cy), point_radius, color_bgr, -1, cv2.LINE_AA)

        curve = _fit_curve_points(pts, poly_degree) if fit_curve else pts
        _draw_polyline(out, curve, color_bgr, thick, limit)
    return out


def side_by_side(
    bgr_list,
    labels=None,
    padding: int = 8,
    bg: tuple[int, int, int] = (255, 255, 255),
    font_scale: float = 0.6,
    text_color: tuple[int, int, int] = (0, 0, 0),
    thickness: int = 1,
) -> np.ndarray:
    """横向拼接多张 BGR 图，可选在顶部加文字标签栏。

    参数
    ----
    bgr_list : 图像序列，可为空
        每张都是 BGR uint8 ``H×W×3``；高度可不同，统一按顶部对齐，
        较矮的图下方用 ``bg`` 填满。``None`` 或空序列返回形状 ``(0, 0, 3)``
        的 uint8 空数组。
    labels : 序列 | str | None, default None
        与图对应的标签；None 或空序列不加标签栏；不足补空串，多余截断。
        标签用 OpenCV Hershey 字体绘制，非 ASCII 字符会显示成 ``?``。
    padding : int, default 8
        四周与图之间的留白像素，非负。
    bg : tuple[int, int, int], default (255, 255, 255)
        画布背景色（BGR）。
    font_scale : float, default 0.6
        标签字号；非正数或非有限值回退到 0.6。
    text_color : tuple[int, int, int], default (0, 0, 0)
        标签文字颜色（BGR）。
    thickness : int, default 1
        标签文字线宽。

    返回
    ----
    np.ndarray
        新的 BGR uint8 拼接图；无图时 shape 为 ``(0, 0, 3)``。
    """
    if bgr_list is None:
        images: list[np.ndarray] = []
    else:
        try:
            images = list(bgr_list)
        except TypeError as exc:
            raise ContractError("bgr_list 必须是图像序列") from exc

    if not images:
        return np.empty((0, 0, 3), dtype=np.uint8)

    for idx, img in enumerate(images):
        check_image(img, f"bgr_list[{idx}]")

    label_list: list[str] | None = None
    if labels is not None:
        if isinstance(labels, str):
            raw_labels = [labels]
        else:
            try:
                raw_labels = list(labels)
            except TypeError as exc:
                raise ContractError("labels 必须是标签序列或字符串") from exc
        if raw_labels:
            normalized = [_ascii_label(label) for label in raw_labels]
            if len(normalized) < len(images):
                normalized.extend([""] * (len(images) - len(normalized)))
            label_list = normalized[: len(images)]

    pad = _clamp_int(padding, 8, 0)
    bg_bgr = _color_tuple(bg)
    text_bgr = _color_tuple(text_color)
    scale = _clamp_float(font_scale, 0.6)
    thick = _clamp_int(thickness, 1, 1)
    font = cv2.FONT_HERSHEY_SIMPLEX

    max_h = max(int(img.shape[0]) for img in images)
    total_w = sum(int(img.shape[1]) for img in images) + pad * (len(images) + 1)

    banner_h = 0
    label_pad = max(3, pad // 2) if pad > 0 else 3
    text_h = 0
    if label_list is not None:
        (_, text_h), _baseline = cv2.getTextSize("Ag", font, scale, thick)
        banner_h = text_h + 2 * label_pad

    total_h = pad + banner_h + max_h + pad
    canvas = np.empty((total_h, total_w, 3), dtype=np.uint8)
    canvas[:, :] = bg_bgr

    x = pad
    y = pad + banner_h
    for idx, img in enumerate(images):
        ih, iw = img.shape[:2]
        canvas[y : y + ih, x : x + iw] = img
        if label_list is not None and label_list[idx]:
            cv2.putText(
                canvas,
                label_list[idx],
                (x, pad + label_pad + text_h),
                font,
                scale,
                text_bgr,
                thick,
                cv2.LINE_AA,
            )
        x += iw + pad
    return canvas


def draw_result_strip(
    panels,
    labels=None,
    **kwargs,
) -> np.ndarray:
    """批量绘制对比条：把多个面板整理后交给 :func:`side_by_side`。

    ``panels`` 中每个元素可写成：
      - 单张 BGR 图；
      - ``(label, image)`` 或 ``(image, label)`` 二元组；
      - ``{"label": ..., "image": ...}`` 字典（键 ``name`` 也可作标签）。

    若 ``labels`` 为 None，则使用面板自带的标签；一个标签都没有时不加标签栏。
    其余关键字参数（padding / bg / font_scale / text_color / thickness）
    原样传给 :func:`side_by_side`。``panels`` 为 None 或空序列时返回空图像。
    """
    if panels is None:
        return side_by_side([], labels, **kwargs)
    try:
        items = list(panels)
    except TypeError as exc:
        raise ContractError("panels 必须是面板序列") from exc
    if not items:
        return side_by_side([], labels, **kwargs)

    images: list[np.ndarray] = []
    auto_labels: list[str] = []
    for item in items:
        label = ""
        img = item
        if isinstance(item, dict):
            img = item.get("image")
            if "label" in item:
                label = item.get("label")
            elif "name" in item:
                label = item.get("name")
        elif isinstance(item, (tuple, list)) and len(item) == 2:
            first, second = item
            if isinstance(first, np.ndarray) and not isinstance(second, np.ndarray):
                img, label = first, second
            elif isinstance(second, np.ndarray) and not isinstance(first, np.ndarray):
                img, label = second, first
            elif isinstance(first, str):
                label, img = first, second
            elif isinstance(second, str):
                img, label = first, second
        images.append(img)
        auto_labels.append("" if label is None else str(label))

    if labels is None:
        final_labels = auto_labels if any(lbl.strip() for lbl in auto_labels) else None
    else:
        final_labels = labels
    return side_by_side(images, final_labels, **kwargs)
