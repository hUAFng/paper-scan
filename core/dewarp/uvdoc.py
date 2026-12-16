"""预训练模型展平：UVDoc 网格版 ONNX。

模型只输出 45×31 的归一化坐标网格（坐标范围 [-1, 1]），再按输出尺寸放大，
按原分辨率对输入图做 cv2.remap —— 采样作用在原图上，不经过低分辨率成品图。
推理流程与 experiments/uvdoc/run_grid.py 保持一致：

  输入   BGR → RGB，resize 到 496×720（宽×高），[0,1] float32，NCHW
  输出   (45, 31, 2) 归一化网格；按 align_corners=True 等价语义放大到
         输出尺寸（与 UVDoc 官方 F.interpolate 一致），乘 shrink 外扩后
         映射到输入图像素坐标
  采样   cv2.remap(INTER_CUBIC, BORDER_REPLICATE)

onnxruntime 只在真正推理时懒加载：没装 dewarp 依赖组的基础环境也能 import 本模块。
权重不进仓库（见 models/README.md），缺失或依赖不可用时返回 failure，
不抛未捕获异常，不伪造成功。

shrink 默认 1.0（忠实模型输出）；实验里 1.12 能把被模型推到画框外的四边拉回来，
代价是四边出现少量拉伸。
"""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from ..contracts import (
    DewarpResult,
    check_image,
    check_mask,
    failure,
)

ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = ROOT / "models" / "uvdoc-grid" / "UVDoc_grid.onnx"

# 网格版固定输入尺寸（宽×高）与输出网格分辨率（与图像版 712×488 不同，别混用）
IN_W, IN_H = 496, 720
GRID_OUT_H, GRID_OUT_W = 45, 31
DEFAULT_SHRINK = 1.0
MIN_SIDE = 16               # 小于该边长没有展平意义，直接失败

# 按权重路径缓存 CPU 推理会话，避免每次调用重复加载 31 MB 外部数据
_SESSIONS: dict[str, Any] = {}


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
    if ow < 2 or oh < 2:
        raise ValueError(
            "output_size 宽高至少为 2（二维反向网格需要可检查面积的网格单元），"
            f"收到 {output_size!r}"
        )
    return int(ow), int(oh)


def _parse_shrink(shrink) -> float:
    try:
        if isinstance(shrink, bool):
            raise TypeError("bool 不是合法的 shrink")
        value = float(shrink)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"shrink 必须是正有限数，收到 {shrink!r}") from exc
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError(f"shrink 必须是正有限数，收到 {shrink!r}")
    return value


def _display_path(path: Path) -> str:
    """诊断里尽量写仓库相对路径，不暴露本机绝对路径。"""
    try:
        return path.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return str(path)


def _get_session(model_path: Path, ort) -> tuple[Any, bool, float]:
    """按路径懒加载并缓存 onnxruntime 会话，返回 (session, 是否命中缓存, 加载毫秒)。"""
    key = str(model_path.resolve())
    cached = _SESSIONS.get(key)
    if cached is not None:
        return cached, True, 0.0
    t0 = time.perf_counter()
    session = ort.InferenceSession(key, providers=["CPUExecutionProvider"])
    load_ms = float((time.perf_counter() - t0) * 1000.0)
    _SESSIONS[key] = session
    return session, False, load_ms


def _predict_grid(session, bgr: np.ndarray) -> np.ndarray:
    """只跑模型，返回 (45, 31, 2) 的归一化坐标网格。"""
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, (IN_W, IN_H), interpolation=cv2.INTER_LINEAR)
    inp = resized.astype(np.float32) / np.float32(255.0)
    input_name = session.get_inputs()[0].name
    output = session.run(None, {input_name: np.ascontiguousarray(inp.transpose(2, 0, 1)[None])})[0]
    grid = np.transpose(output[0], (1, 2, 0)).astype(np.float32)
    if grid.shape != (GRID_OUT_H, GRID_OUT_W, 2):
        raise ValueError(
            f"UVDoc 输出网格形状异常：{grid.shape}，期望 {(GRID_OUT_H, GRID_OUT_W, 2)}"
        )
    return grid


def _identity_grid() -> np.ndarray:
    xs = np.linspace(-1.0, 1.0, GRID_OUT_W, dtype=np.float32)
    ys = np.linspace(-1.0, 1.0, GRID_OUT_H, dtype=np.float32)
    return np.stack(np.meshgrid(xs, ys), axis=-1).astype(np.float32)


def _align_corners_weights(src_len: int, dst_len: int) -> np.ndarray:
    """一维 align_corners=True 双线性插值权重矩阵，形状 (dst_len, src_len)。"""
    pos = np.linspace(0.0, src_len - 1, dst_len, dtype=np.float64)
    i0 = np.floor(pos).astype(np.intp)
    i1 = np.minimum(i0 + 1, src_len - 1)
    frac = pos - i0
    weights = np.zeros((dst_len, src_len), dtype=np.float64)
    rows = np.arange(dst_len)
    weights[rows, i0] += 1.0 - frac
    weights[rows, i1] += frac
    return weights


def _resize_grid_align_corners(
    grid: np.ndarray, ow: int, oh: int
) -> np.ndarray:
    """把 (gh, gw, C) 网格按 align_corners=True 双线性放大到 (oh, ow, C)。

    等价于 PyTorch ``F.interpolate(..., mode="bilinear", align_corners=True)``：
    源坐标 ``pos = dst * (src_len - 1) / (dst_len - 1)``，首尾节点严格对齐。
    按通道、先列后行做可分离插值，避免保留多份全尺寸临时数组；输入不修改。
    """
    gh, gw = grid.shape[:2]
    wy = _align_corners_weights(gh, oh)
    wx = _align_corners_weights(gw, ow)
    src = np.asarray(grid, dtype=np.float64)
    out = np.empty((oh, ow, grid.shape[2]), dtype=np.float32)
    for c in range(grid.shape[2]):
        out[..., c] = wy @ src[..., c] @ wx.T
    return out


def _build_output_grid(
    grid_norm: np.ndarray, w: int, h: int, ow: int, oh: int, shrink: float
) -> np.ndarray:
    """把归一化网格放大到输出尺寸并映射成输入像素坐标（输出→输入的密集反向网格）。

    网格放大采用 align_corners=True 等价语义，与 UVDoc 官方实现一致；不要换回
    cv2.resize 的像素中心语义，否则边界会重复端点并产生人为零面积单元。
    """
    dense = _resize_grid_align_corners(grid_norm, ow, oh)
    out = np.empty((oh, ow, 2), dtype=np.float32)
    out[..., 0] = (
        ((dense[..., 0].astype(np.float64) * shrink) + 1.0) / 2.0
    ) * (w - 1)
    out[..., 1] = (
        ((dense[..., 1].astype(np.float64) * shrink) + 1.0) / 2.0
    ) * (h - 1)
    return out


def model_dewarp(bgr, valid_mask=None, output_size=None, shrink=DEFAULT_SHRINK) -> DewarpResult:
    """UVDoc 网格版曲面展平；由 dewarp_document(..., method="model") 调用。

    参数
    ----
    bgr          : BGR uint8 H×W×3，不原地修改
    valid_mask   : 可选 H×W bool；按同一网格最近邻采样后与越界判定取交集（保守）
    output_size  : 可选 (width, height)，宽高均须 >= 2；None 表示输出与输入同尺寸
    shrink       : 正有限数，默认 1.0 忠实模型；>1 扩大采样范围以保住被推出的纸边

    失败（权重缺失、onnxruntime 未安装、推理异常等）返回 success=False +
    image=None + 可操作的 message，不抛异常、不伪造成功。
    """
    t0 = time.perf_counter()

    check_image(bgr, "image")
    h, w = bgr.shape[:2]
    if valid_mask is not None:
        check_mask(valid_mask, (h, w), "valid_mask")
    parsed_size = _parse_output_size(output_size)
    shrink_value = _parse_shrink(shrink)

    def elapsed_ms() -> float:
        return float((time.perf_counter() - t0) * 1000.0)

    ow, oh = parsed_size if parsed_size is not None else (w, h)
    model_path = Path(MODEL_PATH)
    base_diag = {
        "method": "model",
        "model": "uvdoc-grid",
        "model_path": _display_path(model_path),
        "image_shape": [h, w, bgr.shape[2]],
        "output_size": [ow, oh],
        "has_valid_mask": valid_mask is not None,
        "shrink": float(shrink_value),
        "model_input_size": [IN_W, IN_H],
    }

    if min(h, w) < MIN_SIDE:
        return failure(
            f"输入图太小（{w}×{h}），无法用 UVDoc 展平",
            diagnostics=base_diag,
            elapsed_ms=elapsed_ms(),
        )
    if valid_mask is not None and not bool(valid_mask.any()):
        return failure(
            "valid_mask 全为 False，没有可用于展平的像素",
            diagnostics=base_diag,
            elapsed_ms=elapsed_ms(),
        )
    if not model_path.is_file():
        return failure(
            f"UVDoc 权重不存在：{_display_path(model_path)}"
            "（需要 UVDoc_grid.onnx 与同目录 UVDoc_grid.onnx.data，"
            "下载方法见 models/README.md）",
            diagnostics={**base_diag, "model_exists": False},
            elapsed_ms=elapsed_ms(),
        )

    # onnxruntime 懒导入：base 环境不需要它，缺了也要返回可解释的失败
    try:
        import onnxruntime as ort
    except Exception as exc:  # noqa: BLE001 - 导入/加载失败都要转 failure，不向上抛
        return failure(
            "缺少可用的 onnxruntime，无法运行 UVDoc 模型："
            f'请执行 pip install -e ".[dewarp]"（或 pip install "onnxruntime>=1.19"）：{exc}',
            diagnostics={**base_diag, "model_exists": True},
            elapsed_ms=elapsed_ms(),
        )

    try:
        session, cached, load_ms = _get_session(model_path, ort)
    except Exception as exc:  # noqa: BLE001 - 模型文件损坏/缺 .data 等统一转 failure
        return failure(
            "加载 UVDoc 模型失败（UVDoc_grid.onnx 与 UVDoc_grid.onnx.data "
            f"需同目录，见 models/README.md）：{exc}",
            diagnostics={**base_diag, "model_exists": True},
            elapsed_ms=elapsed_ms(),
        )
    runtime = f"onnxruntime {getattr(ort, '__version__', 'unknown')}"

    try:
        grid_norm = _predict_grid(session, bgr)
    except Exception as exc:  # noqa: BLE001 - 推理异常统一转 failure，不抛给调用方
        return failure(
            f"UVDoc 模型推理失败：{exc}",
            diagnostics={**base_diag, "model_exists": True, "runtime": runtime},
            elapsed_ms=elapsed_ms(),
        )

    if not np.isfinite(grid_norm).all():
        return failure(
            "UVDoc 输出网格含 NaN/Inf，拒绝生成输出",
            diagnostics={**base_diag, "model_exists": True, "runtime": runtime},
            elapsed_ms=elapsed_ms(),
        )

    grid = _build_output_grid(grid_norm, w, h, ow, oh, shrink_value)
    if not np.isfinite(grid).all():
        return failure(
            "生成的变形网格含 NaN/Inf，拒绝输出",
            diagnostics={**base_diag, "model_exists": True, "runtime": runtime},
            elapsed_ms=elapsed_ms(),
        )

    map_x = np.ascontiguousarray(grid[..., 0])
    map_y = np.ascontiguousarray(grid[..., 1])
    image_out = cv2.remap(
        bgr,
        map_x,
        map_y,
        interpolation=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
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

    valid_ratio = float(out_valid.mean())
    diagnostics = {
        **base_diag,
        "model_exists": True,
        "runtime": runtime,
        "model_grid_size": [GRID_OUT_H, GRID_OUT_W],
        "model_load_ms": float(load_ms),
        "session_cached": bool(cached),
        "grid_warp_mean": float(np.abs(grid_norm - _identity_grid()).mean()),
        "valid_ratio": valid_ratio,
    }
    return DewarpResult(
        image=image_out,
        grid=grid,
        valid_mask=out_valid,
        success=True,
        message=(
            f"ok: model=uvdoc-grid shrink={shrink_value:g} "
            f"output={ow}x{oh} valid_ratio={valid_ratio:.3f}"
        ),
        elapsed_ms=elapsed_ms(),
        diagnostics=diagnostics,
    )
