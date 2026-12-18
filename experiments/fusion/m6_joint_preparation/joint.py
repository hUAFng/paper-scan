"""Experimental interface only. The default backend is always this checkout."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np

from core.contracts import (
    ContractError,
    DewarpResult,
    FusionResult,
    assert_dewarp_result,
    assert_fusion_result,
    check_grid,
    check_image,
    check_mask,
)
from core.dewarp.pipeline import dewarp_document
from core.fusion.pipeline import fuse_documents
from core.fusion.preprocessing import prepare
from core.scan import enhance_color

from .geometry import unsafe_pixels
from .mask_propagation import Masks, propagate


@dataclass
class Outcome:
    status: str
    message: str
    fusion: FusionResult | None = None
    dewarp: DewarpResult | None = None
    masks: Masks | None = None
    image: np.ndarray | None = None

    @property
    def success(self):
        return self.status in ("OK", "LOCAL_RISK")


def recover(
    images,
    reference_index=0,
    valid_masks=None,
    *,
    method="traditional",
    output_size=None,
    backend=dewarp_document,
):
    if not isinstance(images, (list, tuple)) or method not in ("traditional", "model"):
        return Outcome(
            "INVALID_INPUT", "expected a frame list and supported dewarp method"
        )
    if len(images) < 2:
        return Outcome("INSUFFICIENT_INPUT", "need 2–8 frames")
    try:
        f = fuse_documents(images, "weighted", reference_index, valid_masks)
    except (ValueError, TypeError) as e:
        return Outcome("INVALID_INPUT", str(e))
    except cv.error as e:
        return Outcome("FUSION_FAILED", str(e))
    try:
        assert_fusion_result(f)
        if not f.success:
            status = "FUSION_FAILED"
            if f.message == "fewer than two reliable frames":
                status = (
                    "REGISTRATION_FAILED"
                    if f.diagnostics.get("registration")
                    else "INSUFFICIENT_FRAMES"
                )
            return Outcome(status, f.message, f)
        hw = images[reference_index].shape[:2]
        for mask in (f.valid_mask, f.unreliable_mask):
            check_mask(mask, hw)
        uncertainty = check_mask(f.diagnostics.get("uncertain_mask"), hw)
        if f.image.shape[:2] != hw or not f.valid_mask.any():
            raise ContractError("invalid fusion canvas")
        if len(f.frame_indices) < 2:
            return Outcome("INSUFFICIENT_FRAMES", "need two accepted frames", f)
    except ContractError as e:
        return Outcome("INVALID_FUSION", str(e))
    try:
        d = backend(
            f.image, method=method, valid_mask=f.valid_mask, output_size=output_size
        )
    except ImportError as e:
        return Outcome("DEPENDENCY_MISSING", str(e), f)
    except (RuntimeError, ValueError, cv.error, OSError) as e:
        return Outcome("DEWARP_FAILED", str(e), f)
    try:
        if isinstance(d, DewarpResult) and d.success:
            shape = check_image(d.image).shape[:2]
            if output_size is not None and tuple(output_size) != shape[::-1]:
                raise ContractError("unexpected output size")
            try:
                check_grid(d.grid, shape)
            except ContractError as e:
                return Outcome("INVALID_GRID", str(e), f)
            check_mask(d.valid_mask, shape)
        assert_dewarp_result(d)
    except ContractError as e:
        return Outcome("INVALID_DEWARP", str(e), f)
    if not d.success:
        status = "DEWARP_FAILED"
        if d.message.startswith("NOT_IMPLEMENTED"):
            status = "NOT_IMPLEMENTED"
        elif (
            d.diagnostics.get("model_exists") is False
            or "缺少可用的 onnxruntime" in d.message
        ):
            status = "DEPENDENCY_MISSING"
        return Outcome(status, d.message, f, d)
    unsafe = unsafe_pixels(d.grid)
    masks = propagate(
        f.valid_mask,
        f.unreliable_mask,
        uncertainty,
        d.grid,
        d.valid_mask & ~unsafe,
        kernel="linear" if method == "traditional" else "cubic",
    )
    if not masks.valid.any():
        return Outcome("NO_VALID_OUTPUT", "no geometric support", f, d, masks)
    try:
        image = check_image(enhance_color(d.image.copy()))
        if image.shape != d.image.shape:
            raise ContractError("enhancement changed canvas")
    except (ValueError, cv.error) as e:
        return Outcome("ENHANCEMENT_FAILED", str(e), f, d, masks)
    partial = masks.unreliable.any() or masks.uncertain.any()
    return Outcome(
        "LOCAL_RISK" if partial else "OK",
        "inspect masks" if partial else "ok",
        f,
        d,
        masks,
        image,
    )


def from_paths(paths, reference_index=0, **options):
    if not 2 <= len(paths) <= 8:
        return Outcome(
            "INSUFFICIENT_INPUT" if len(paths) < 2 else "INVALID_INPUT",
            "need 2–8 inputs",
        ), []
    try:
        images, masks, records = prepare(paths, reference_index=reference_index)
    except (ValueError, TypeError, IndexError, OSError, cv.error) as e:
        return Outcome("INVALID_INPUT", str(e)), []
    return recover(images, reference_index, masks, **options), records
