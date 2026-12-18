"""Conservative propagation in source pixel coordinates. No image resampling."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np

from core.contracts import ContractError, check_grid, check_mask


@dataclass(frozen=True)
class Masks:
    valid: np.ndarray
    unreliable: np.ndarray
    uncertain: np.ndarray | None
    outside: np.ndarray


def _bounds(values, limit, cubic):
    # Source footprint of one output pixel, including local minification.
    # Both one-sided steps matter at a bend. A collapsed axis has no
    # observable scale, so cover the full source on that axis if both collapse.
    span = np.zeros_like(values)
    for axis in (0, 1):
        step = np.abs(np.diff(values, axis=axis))
        largest = np.zeros_like(values)
        head, tail = (
            (np.s_[:-1, :], np.s_[1:, :])
            if axis == 0
            else (np.s_[:, :-1], np.s_[:, 1:])
        )
        largest[head] = step
        np.maximum(largest[tail], step, out=largest[tail])
        span += largest
    radius = np.maximum(0, (span - 1) * 0.5)
    extra = (values != np.floor(values)) if cubic else 0
    low = np.minimum(np.floor(values - radius), np.floor(values) - extra)
    high = np.maximum(np.ceil(values + radius), np.ceil(values) + extra)
    if min(values.shape) == 1:
        # A single output row/column does not encode the missing derivative.
        flat = span == 0
        low[flat] = 0
        high[flat] = limit - 1
    return tuple(np.clip(edge, 0, limit - 1).astype(np.intp) for edge in (low, high))


def propagate(valid, unreliable, uncertain, grid, dewarp_valid, *, kernel="linear"):
    """AND geometry, OR risk over actual taps plus a scale-aware envelope.

    Reject nonfinite grids as specified by contract 1.0. Out-of-canvas
    finite centres are invalid and unreliable, with no sampled uncertainty.
    """
    if kernel not in ("linear", "cubic"):
        raise ValueError("unsupported kernel")
    if not isinstance(valid, np.ndarray) or valid.ndim != 2 or not valid.size:
        raise ContractError("invalid source canvas")
    h, w = valid.shape
    for m in (valid, unreliable):
        check_mask(m, (h, w))
    if uncertain is not None:
        check_mask(uncertain, (h, w))
    if (
        not isinstance(dewarp_valid, np.ndarray)
        or dewarp_valid.ndim != 2
        or not dewarp_valid.size
    ):
        raise ContractError("invalid output canvas")
    check_mask(dewarp_valid, dewarp_valid.shape)
    check_grid(grid, dewarp_valid.shape)
    # Double precision avoids overflow on large but finite outliers.
    x, y = grid.astype(np.float64).transpose(2, 0, 1)
    inside = (x >= 0) & (x <= w - 1) & (y >= 0) & (y <= h - 1)
    x0, x1 = _bounds(x, w, kernel == "cubic")
    y0, y1 = _bounds(y, h, kernel == "cubic")
    x1 += 1
    y1 += 1

    def any_in_box(mask):
        area = cv.integral(mask.astype(np.uint8), sdepth=cv.CV_64F)
        return (area[y1, x1] - area[y0, x1] - area[y1, x0] + area[y0, x0]) > 0

    ok = inside & dewarp_valid & ~any_in_box(~valid)
    risk = ~ok | any_in_box(unreliable)
    warning = None if uncertain is None else inside & any_in_box(uncertain)
    return Masks(ok, risk, warning, ~inside)
