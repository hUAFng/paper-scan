"""Quality product, absolute failure evidence and safe normalization."""

import cv2 as cv
import numpy as np

from .illumination import ramp, smooth
from .quality import evaluate, structural_support

FACTORS = ("shadow", "glare", "sharpness", "exposure")


def normalize(raw, masks):
    safe = [
        np.where(m & np.isfinite(x) & (x > 0), x, 0).astype(np.float32, copy=False)
        for x, m in zip(raw, masks, strict=True)
    ]
    total = np.zeros_like(safe[0], dtype=np.float64)
    for x in safe:
        total += x
    fallback = total <= 1e-12
    if not fallback.any():
        for x in safe:
            np.divide(x, total, dtype=np.float32, out=x)
        return safe, fallback
    count = np.zeros_like(safe[0])
    for m in masks:
        count += m
    divisor = np.where(total <= 1e-12, np.maximum(count, 1), total)
    fallback = total <= 1e-12
    weights = [
        np.divide(
            np.where(fallback, m, x),
            divisor,
            dtype=np.float32,
        )
        for x, m in zip(safe, masks)
    ]
    return weights, fallback


def _robust(weights, maps, grays, reference):
    """Reweight in place only on owned maps. A strict majority is a weighted median."""
    d = maps[reference]
    gate = (
        ramp(weights[reference], 0.5, 0.75)
        * d["glare"]
        * d["shadow"]
        * d["photometric_sharpness"]
        * ramp(d["score"], 1, 5)
    )
    if not gate.any():
        return
    total = weights[reference].copy()
    for i, w in enumerate(weights):
        if i == reference:
            continue
        similar = 1 - ramp(cv.absdiff(d["background"], maps[i]["background"]), 10, 32)
        err = cv.absdiff(grays[i], grays[reference])
        w *= 1 - gate * similar * (1 - 20 / np.maximum(err, 20))
        total += w
    # Outside the gate leave M4 weights untouched, including all-invalid pixels.
    total[gate == 0] = 1
    for w in weights:
        w /= total


def combine(images, masks, maps, factors=FACTORS, *, grays=None, reference=0):
    raw = []
    for d, m in zip(maps, masks, strict=True):
        x = m.astype(np.float32)
        for k in factors:
            x *= d[k]
        raw.append(smooth(x, m, 2))
    w, fallback = normalize(raw, masks)
    if grays is not None:
        _robust(w, maps, grays, reference)
    result = np.zeros(images[0].shape, np.float32)
    for a, p in zip(images, w, strict=True):
        result += cv.multiply(a, cv.merge([p] * 3), dtype=cv.CV_32F)
    return np.rint(result).clip(0, 255).astype(np.uint8), w, fallback


def adaptive(images, masks, reference=0):
    grays = [cv.cvtColor(a, cv.COLOR_BGR2GRAY).astype(np.float32) for a in images]
    maps = evaluate(images, masks, grays=grays)
    # Do not let a blurred or glared anchor veto better observed strokes.
    trust = (1 - maps[reference]["texture_loss"]) * maps[reference]["glare"]
    for d, confidence in zip(
        maps, structural_support(images, masks, reference, grays=grays), strict=True
    ):
        confidence = 1 - trust * (1 - confidence)
        d["structure"] = confidence
        d["photometric_sharpness"] = d["sharpness"]
        d["sharpness"] = confidence * d["sharpness"]
    image, w, fallback = combine(images, masks, maps, grays=grays, reference=reference)
    del grays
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
    # Grow only existing high-confidence cores into adjacent jointly clipped
    # pixels. A geometric dilation alone would include recoverable strokes.
    support = valid.copy()
    for a, m in zip(images, masks, strict=True):
        support &= ~m | (cv.inRange(a, (252, 252, 252), (255, 255, 255)) > 0)
    # Uniform paper can touch a dark printed block. A page-wide clipping
    # component with clear detail is ambiguous, not a local highlight.
    white_page = support.sum() > 0.55 * valid.sum() and any(
        (d["score"] > 4).any() for d in maps
    )
    if white_page:
        clipped.fill(False)
    clipped |= support & (
        cv.dilate(clipped.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
    )
    reasons = {
        "clipped": clipped,
        "dark": all_sources(lambda d: d["background"] < (8 if white_page else 35)),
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
        delta = (
            cv.transform(a.astype(np.float32), np.full((1, 3), 1 / 3, np.float32))
            - d["brightness"]
        )
        np.minimum(minimum, delta, out=minimum, where=reliable)
        np.maximum(maximum, delta, out=maximum, where=reliable)
    reasons["conflict"] = (
        smooth((maximum - minimum > 85).astype(np.float32), valid, 3) > 0.20
    )
    # Conflict can flag a single recoverable outlier. Keep it visible without
    # claiming that all observations were lost.
    count = np.zeros(valid.shape, np.uint8)
    weak = valid.copy()
    for d, m in zip(maps, masks):
        count += (
            m
            & (d["glare"] > 0.45)
            & (d["shadow"] > 0.4)
            & (d["photometric_sharpness"] > 0.4)
            & (d["exposure"] > 0.3)
            & ~d["blur"]
        )
        weak &= ~m | (d["score"] < 2.2)
    density = cv.boxFilter(reasons["blur"].astype(np.float32), -1, (15, 15))
    reasons["local_blur"] = (density > 0.40) & weak
    concentrated = np.maximum.reduce(w) > 0.92
    uncertain = reasons["conflict"] | (count == 0) | concentrated
    bad = np.logical_or.reduce([x for k, x in reasons.items() if k != "conflict"])
    return (
        image,
        valid,
        w,
        bad,
        {
            "quality": maps,
            "risk": reasons,
            "trusted_count": count,
            "uncertain_mask": uncertain,
            "concentrated": concentrated,
            "unreliable_mask": "absolute risk or no source; conflict alone is uncertainty",
            "weight_maps": "normalized robust linear coefficients on aligned BGR",
        },
    )
