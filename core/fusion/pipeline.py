"""Adaptive and geometric fusion, CONTRACT_VERSION 1.0."""

from time import perf_counter

import numpy as np

from ..contracts import (
    FusionResult,
    assert_fusion_result,
    check_images,
    check_mask,
    failure,
    not_implemented,
)
from .alignment import features, register
from .blending import blend
from .weights import adaptive


def fuse_documents(
    images, method="weighted", reference_index=0, valid_masks=None
) -> FusionResult:
    """Fuse 2–8 equal-size BGR uint8 frames in the selected input frame's coordinates."""
    start = perf_counter()
    frames = check_images(images, min_count=2)
    n = len(frames)
    if n > 8:
        raise ValueError("at most eight frames")
    if (
        isinstance(reference_index, bool)
        or not isinstance(reference_index, (int, np.integer))
        or not 0 <= reference_index < n
    ):
        raise ValueError("reference_index")
    idx = int(reference_index)
    ref = frames[idx]
    hw = ref.shape[:2]
    if any(a.shape != ref.shape for a in frames):
        raise ValueError("inconsistent frame sizes")
    masks = [np.ones(hw, bool)] * n if valid_masks is None else list(valid_masks)
    if len(masks) != n:
        raise ValueError("valid_masks count")
    for m in masks:
        check_mask(m, hw)
    diag = {
        "method": method,
        "reference_index": idx,
        "frames": n,
        "frame_shape": list(ref.shape),
        "has_valid_masks": valid_masks is not None,
    }
    if method not in ("average", "median", "weighted"):
        return assert_fusion_result(
            not_implemented(
                method,
                kind="fusion",
                **{k: v for k, v in diag.items() if k != "method"},
            )
        )
    rm = masks[idx]

    def elapsed():
        return (perf_counter() - start) * 1000

    def fail(reason):
        return assert_fusion_result(
            failure(reason, kind="fusion", diagnostics=diag, elapsed_ms=elapsed())
        )

    if not rm.any():
        return fail("empty reference mask")
    rf = features(ref, rm)
    ref_ms = elapsed()
    aligned, flags, ids, stats = [], [], [], []
    diag.update(
        registration=stats,
        unreliable_mask="no geometric source only",
        weight_maps="linear" if method == "average" else "participation only",
    )
    for i, (a, m) in enumerate(zip(frames, masks)):
        if i == idx:
            img, mask = ref.copy(), rm.copy()
            img[~mask] = 0
            info = {
                "reason": "reference",
                "accepted": True,
                "features": len(rf[0]),
                "H": np.eye(3).tolist(),
                "coverage": 1.0,
                "ms": ref_ms,
            }
        else:
            img, mask, info = register(a, m, ref, rm, rf)
        stats.append(dict(index=i, **info))
        if img is not None:
            aligned.append(img)
            flags.append(mask)
            ids.append(i)
    if len(ids) < 2:
        return fail("fewer than two reliable frames")
    t = perf_counter()
    if method == "weighted":
        image, valid, weights, bad, extra = adaptive(aligned, flags, ids.index(idx))
        diag.update(extra)
    else:
        image, valid, weights = blend(aligned, flags, method)
        bad = ~valid
    diag["blend_ms"] = (perf_counter() - t) * 1000
    if ids != [i for i, r in enumerate(stats) if r["accepted"]] or len(ids) != len(
        weights
    ):
        raise ValueError("frame mapping")
    total = np.zeros(hw, np.float32)
    for w, m in zip(weights, flags):
        if (
            w.shape != hw
            or w.dtype != np.float32
            or not np.isfinite(w).all()
            or (w < 0).any()
            or w[~m].any()
        ):
            raise ValueError("invalid weight map")
        total += w
    if not np.allclose(total, valid):
        raise ValueError("weight normalization")
    return assert_fusion_result(
        FusionResult(
            image=image,
            valid_mask=valid,
            unreliable_mask=bad,
            aligned_images=aligned,
            weight_maps=weights,
            frame_indices=ids,
            success=True,
            message="ok",
            elapsed_ms=elapsed(),
            diagnostics=diag,
        )
    )
