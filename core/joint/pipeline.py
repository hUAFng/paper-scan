"""Headless recovery. All indices exposed by Result refer to original inputs."""

from dataclasses import dataclass, field
from numbers import Integral, Real
from pathlib import Path
from time import perf_counter

import cv2 as cv
import numpy as np

from ..contracts import (
    ContractError,
    DewarpResult,
    FusionResult,
    assert_dewarp_result,
    assert_fusion_result,
    check_grid,
    check_image,
    check_mask,
)
from ..dewarp.pipeline import dewarp_document
from ..fusion.pipeline import fuse_documents
from ..fusion.preprocessing import prepare
from ..quad import detect_page
from ..scan import _to_pixels, enhance_color, warp
from .geometry import unsafe_pixels
from .masks import Masks, propagate


@dataclass(frozen=True)
class Options:
    mode: str = "joint"
    order: str = "BA"
    fusion: str = "weighted"
    dewarp: str = "traditional"
    reference_index: int = 0
    output_size: tuple[int, int] | None = None
    shrink: float = 1.0
    long_side: int = 1200
    rotate180: bool = False


@dataclass
class Result:
    status: str = "INVALID_INPUT"
    message: str = ""
    image: np.ndarray | None = None
    raw: np.ndarray | None = None
    valid_mask: np.ndarray | None = None
    unreliable_mask: np.ndarray | None = None
    uncertain_mask: np.ndarray | None = None
    fusion: FusionResult | None = None
    dewarps: dict[int, DewarpResult] = field(default_factory=dict)
    propagated: dict[int, Masks] = field(default_factory=dict)
    frame_indices: list[int] = field(default_factory=list)
    rejected: dict[int, str] = field(default_factory=dict)
    inputs: list = field(default_factory=list)
    diagnostics: dict = field(default_factory=dict)
    times: dict = field(default_factory=dict)

    @property
    def success(self):
        return self.status in {"OK", "LOCAL_RISK"}

    @property
    def partial(self):
        return not self.success and bool(self.fusion)

    def finish(self, status, message):
        self.status = status
        self.message = message
        return self


def _valid(o, n):
    def integer(i):
        return isinstance(i, Integral) and not isinstance(i, bool)

    if o.mode not in (
        "joint",
        "dewarp",
        "fusion",
        "standard",
        "original",
    ) or o.order not in ("AB", "BA"):
        return "INVALID_INPUT", "mode/order"
    if o.dewarp not in ("traditional", "model") or o.fusion not in (
        "weighted",
        "average",
        "median",
    ):
        return "INVALID_INPUT", "unknown method"
    multi = o.mode in ("joint", "fusion")
    if n < (2 if multi else 1):
        return "INSUFFICIENT_INPUT", "too few images"
    if n > (8 if multi else 1):
        return "INVALID_INPUT", "too many images"
    if not integer(o.reference_index) or not 0 <= o.reference_index < n:
        return "INVALID_REFERENCE", "reference_index"
    if not integer(o.long_side) or o.long_side < 2:
        return "INVALID_INPUT", "long_side"
    if o.output_size is not None and (
        o.mode not in ("joint", "dewarp")
        or not isinstance(o.output_size, tuple)
        or len(o.output_size) != 2
        or not all(integer(i) and i >= 2 for i in o.output_size)
    ):
        return "INVALID_INPUT", "output_size requires (width,height), both >=2"
    if (
        not isinstance(o.shrink, Real)
        or isinstance(o.shrink, bool)
        or not np.isfinite(o.shrink)
        or o.shrink <= 0
        or (
            o.shrink != 1 and (o.dewarp != "model" or o.mode not in ("joint", "dewarp"))
        )
    ):
        return "INVALID_INPUT", "shrink is positive and model-only"
    return None


def _dewarp(r, o, i, a, v, u=None, q=None):
    d = dewarp_document(
        a, method=o.dewarp, valid_mask=v, output_size=o.output_size, shrink=o.shrink
    )
    if not isinstance(d, DewarpResult) or not isinstance(d.success, (bool, np.bool_)):
        return "INVALID_DEWARP", "expected DewarpResult with boolean success"
    if (
        not isinstance(d.message, str)
        or not isinstance(d.diagnostics, dict)
        or not isinstance(d.elapsed_ms, Real)
        or not np.isfinite(d.elapsed_ms)
        or d.elapsed_ms < 0
    ):
        return "INVALID_DEWARP", "invalid dewarp metadata"
    # Joint recovery requires both fields even when the shared contract allows None.
    if d.success:
        try:
            hw = check_image(d.image).shape[:2]
            check_mask(d.valid_mask, hw)
        except ContractError as exc:
            return "INVALID_DEWARP", str(exc)
        if hw != (o.output_size or a.shape[:2][::-1])[::-1]:
            return "INVALID_GRID", "unexpected output size"
        try:
            check_grid(d.grid, hw)
        except ContractError as exc:
            return "INVALID_GRID", str(exc)
    try:
        assert_dewarp_result(d)
    except ContractError as exc:
        return "INVALID_DEWARP", str(exc)
    r.dewarps[i] = d
    r.times["dewarp_ms"] = r.times.get("dewarp_ms", 0) + d.elapsed_ms
    if not d.success:
        code = "DEWARP_FAILED"
        if d.message.startswith("NOT_IMPLEMENTED"):
            code = "NOT_IMPLEMENTED"
        elif (
            d.diagnostics.get("model_exists") is False
            or "缺少可用的 onnxruntime" in d.message
        ):
            code = "DEPENDENCY_MISSING"
        elif o.dewarp == "model":
            code = "MODEL_FAILED"
        return code, d.message
    t = perf_counter()
    bad = unsafe_pixels(d.grid)
    m = propagate(
        v,
        ~v if u is None else u,
        q,
        d.grid,
        d.valid_mask & ~bad,
        kernel="cubic" if o.dewarp == "model" else "linear",
    )
    r.propagated[i] = m
    r.diagnostics.setdefault("unsafe_pixels", {})[i] = int(bad.sum())
    r.times["propagation_ms"] = r.times.get("propagation_ms", 0) + 1000 * (
        perf_counter() - t
    )
    if not m.valid.any():
        return "NO_VALID_OUTPUT", "no valid dewarp support"
    return None


def _run(r, o, images, masks):
    ref = o.reference_index
    ids = list(range(len(images)))
    a, v = images[ref], masks[ref]
    r.frame_indices = [ref]
    u, q = ~v, None
    if o.mode == "standard":
        det = detect_page(a)
        if det["status"] != "ok":
            return r.finish("DETECTION_FAILED", "no reliable page corners")
        corners = _to_pixels(det["corners"], a.shape[1], a.shape[0])
        a, H = warp(a, corners, o.long_side, return_h=True)
        v = cv.warpPerspective(v.astype(np.float32), H, a.shape[:2][::-1]) >= 1
        u = ~v
        r.diagnostics["perspective"] = H.tolist()
    if o.mode == "joint" and o.order == "AB":
        ids = []
        for i, (img, mask) in enumerate(zip(images, masks)):
            err = _dewarp(r, o, i, img, mask)
            if err:
                r.rejected[i] = err[1]
                if i == ref:
                    r.frame_indices = []
                    return r.finish(err[0], "reference: " + err[1])
            else:
                ids.append(i)
        if len(ids) < 2:
            r.frame_indices = []
            return r.finish("INSUFFICIENT_FRAMES", "fewer than two dewarped frames")
        images = [r.dewarps[j].image for j in ids]
        masks = [r.propagated[j].valid for j in ids]
    if o.mode in ("joint", "fusion"):
        r.diagnostics["fusion_inputs"] = ids
        f = assert_fusion_result(
            fuse_documents(images, o.fusion, ids.index(ref), masks)
        )
        r.fusion = f
        r.times.update(fusion_ms=f.elapsed_ms, blend_ms=f.diagnostics.get("blend_ms"))
        r.frame_indices = [ids[j] for j in f.frame_indices]
        for row in f.diagnostics.get("registration", []):
            if not row["accepted"]:
                r.rejected[ids[row["index"]]] = row["reason"]
        if not f.success:
            return r.finish(
                "REGISTRATION_FAILED" if r.rejected else "FUSION_FAILED", f.message
            )
        hw = images[0].shape[:2]
        if (
            len(r.frame_indices) < 2
            or ref not in r.frame_indices
            or f.image.shape[:2] != hw
        ):
            return r.finish("INVALID_FUSION", "unexpected frame mapping or canvas")
        a = f.image
        v = check_mask(f.valid_mask, hw)
        u = check_mask(f.unreliable_mask, hw)
        if o.fusion == "weighted":
            q = check_mask(f.diagnostics.get("uncertain_mask"), hw)
        if not v.any():
            return r.finish("NO_VALID_OUTPUT", "empty fusion")
    if o.mode == "dewarp" or (o.mode == "joint" and o.order == "BA"):
        err = _dewarp(r, o, ref, a, v, u, q)
        if err:
            return r.finish(*err)
        m = r.propagated[ref]
        a, v, u, q = r.dewarps[ref].image, m.valid, m.unreliable, m.uncertain
    if not v.any():
        return r.finish("NO_VALID_OUTPUT", "empty canvas")
    r.raw, r.valid_mask, r.unreliable_mask, r.uncertain_mask = a, v, u, q
    t = perf_counter()
    try:
        enhanced = check_image(enhance_color(a.copy()))
        if enhanced.shape != a.shape:
            raise ValueError("enhancement changed geometry")
    except (ValueError, RuntimeError, cv.error) as exc:
        return r.finish("ENHANCEMENT_FAILED", str(exc))
    r.times["enhance_ms"] = 1000 * (perf_counter() - t)
    r.image = enhanced
    risk = u.any() or (q is not None and q.any())
    return r.finish("LOCAL_RISK" if risk else "OK", "inspect masks" if risk else "ok")


def recover(inputs, options=Options(), valid_masks=None):
    """Paths use EXIF normalization. Arrays must already share a BGR canvas."""
    r = Result()
    t = perf_counter()
    phase = "INVALID_INPUT"
    try:
        if not isinstance(inputs, (list, tuple)) or not isinstance(options, Options):
            return r.finish(phase, "expected list and Options")
        err = _valid(options, len(inputs))
        if err:
            return r.finish(*err)
        r.diagnostics["options"] = vars(options).copy()
        if all(isinstance(p, (str, Path)) for p in inputs):
            if valid_masks is not None:
                return r.finish(phase, "valid_masks require normalized arrays")
            phase = "DECODE_FAILED"
            images, masks, r.inputs = prepare(
                inputs, options.reference_index, options.long_side
            )
        else:
            images = [check_image(a) for a in inputs]
            hw = images[0].shape[:2]
            if any(a.shape[:2] != hw for a in images):
                return r.finish(phase, "canvas mismatch")
            masks = (
                [np.ones(hw, bool) for a in images]
                if valid_masks is None
                else [check_mask(m, hw) for m in valid_masks]
            )
            if len(masks) != len(images):
                return r.finish(phase, "mask count")
            r.inputs = [
                {"shape": a.shape, "index": i, "matrix": np.eye(3).tolist()}
                for i, a in enumerate(images)
            ]
        if options.rotate180:
            h, w = images[0].shape[:2]
            images = [cv.flip(a, -1) for a in images]
            masks = [cv.flip(m.astype(np.uint8), -1).astype(bool) for m in masks]
            for entry in r.inputs:
                entry["matrix"] = (
                    np.array([[-1, 0, w - 1], [0, -1, h - 1], [0, 0, 1]])
                    @ entry["matrix"]
                ).tolist()
        r.times["prepare_ms"] = 1000 * (perf_counter() - t)
        phase = "PROCESSING_FAILED"
        return _run(r, options, images, masks)
    except (
        ValueError,
        TypeError,
        OSError,
        cv.error,
        RuntimeError,
        OverflowError,
    ) as exc:
        return r.finish(phase, str(exc))
    finally:
        r.times["total_ms"] = 1000 * (perf_counter() - t)
