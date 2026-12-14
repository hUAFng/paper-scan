"""Quality product, absolute failure evidence and safe normalization."""

import cv2 as cv
import numpy as np

from .illumination import smooth
from .quality import evaluate

FACTORS = ("shadow", "glare", "sharpness", "exposure")


def normalize(raw, masks):
    safe = [
        np.where(m & np.isfinite(x) & (x > 0), x, 0).astype(np.float32)
        for x, m in zip(raw, masks, strict=True)
    ]
    total = np.sum(safe, axis=0, dtype=np.float64)
    count = np.sum(masks, axis=0, dtype=np.float32)
    fallback = total <= 1e-12
    weights = [
        np.divide(
            np.where(fallback, m, x),
            np.where(fallback, np.maximum(count, 1), total),
            dtype=np.float32,
        )
        for x, m in zip(safe, masks)
    ]
    return weights, fallback


def combine(images, masks, maps, factors=FACTORS):
    raw = []
    for d, m in zip(maps, masks, strict=True):
        x = m.astype(np.float32)
        for k in factors:
            x *= d[k]
        raw.append(smooth(x, m, 2))
    w, fallback = normalize(raw, masks)
    result = np.zeros(images[0].shape, np.float32)
    for a, p in zip(images, w, strict=True):
        result += a * p[..., None]
    return np.rint(result).clip(0, 255).astype(np.uint8), w, fallback


def adaptive(images, masks):
    maps = evaluate(images, masks)
    image, w, fallback = combine(images, masks, maps)
    valid = np.logical_or.reduce(masks)

    def all_sources(fn):
        return valid & np.logical_and.reduce([~m | fn(d) for d, m in zip(maps, masks)])

    # Strong clipping without an alternative is ambiguous even on white paper.
    clipped = all_sources(lambda d: d["clip"] > 0.98)
    # A white field around intact black strokes is not evidence of lost ink.
    # Keep localized blowouts and completely clipped frames as uncertainty.
    if any((d["score"] > 4).any() for d in maps):
        _, labels = cv.connectedComponents(clipped.astype(np.uint8))
        low = all_sources(lambda d: d["background"] < 245)
        near = cv.dilate(low.astype(np.uint8), np.ones((35, 35), np.uint8)) > 0
        clipped &= np.isin(labels, np.unique(labels[near & clipped]))
    reasons = {
        "clipped": clipped,
        "dark": all_sources(lambda d: d["background"] < 35),
        "blur": all_sources(lambda d: d["blur"]),
        "glare": all_sources(
            lambda d: (
                (d["glare_confidence"] > 0.7)
                | (
                    (d["brightness"] > 244)
                    & (d["saturation"] > 0.85)
                    & (d["clip"] < 0.5)
                    & (d["contrast"] < 3)
                )
            )
        ),
        "fallback": fallback,
    }
    # Compare high-pass structure only between credible observations.
    minimum = np.full(valid.shape, 255, np.float32)
    maximum = -minimum
    for a, d, m in zip(images, maps, masks):
        reliable = m & (d["glare"] > 0.45) & (d["shadow"] > 0.4)
        delta = a.astype(np.float32).mean(2) - d["brightness"]
        np.minimum(minimum, delta, out=minimum, where=reliable)
        np.maximum(maximum, delta, out=maximum, where=reliable)
    reasons["conflict"] = (
        smooth((maximum - minimum > 85).astype(np.float32), valid, 3) > 0.20
    )
    bad = np.logical_or.reduce(list(reasons.values()))
    return (
        image,
        valid,
        w,
        bad,
        {
            "quality": maps,
            "risk": reasons,
            "unreliable_mask": "absolute risk or no source; retain observed blend",
            "weight_maps": "adaptive product",
        },
    )
