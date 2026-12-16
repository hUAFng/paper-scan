"""Local evidence before inter-frame normalization."""

import cv2 as cv
import numpy as np

from .illumination import background, ramp, smooth, smoother


def measure(a, m, g=None):
    if g is None:
        g = cv.cvtColor(a, cv.COLOR_BGR2GRAY).astype(np.float32)
    bg = background(g, m)
    # All derivative stencils must be contained in the valid area.
    inner = cv.erode(m.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    x = cv.GaussianBlur(g, (3, 3), 0.8)
    grad = cv.magnitude(cv.Sobel(x, -1, 1, 0), cv.Sobel(x, -1, 0, 1)) / 8
    lap = np.abs(cv.Laplacian(g, -1))
    interior = smoother(inner, 4)
    paper = smoother(m, 4)
    highlights = smoother(m, 3)
    noise = interior(np.minimum(lap, 10))
    energy = interior(grad)
    detail = interior(np.minimum(lap, 100))
    contrast = paper(cv.absdiff(g, bg))
    score = (energy + 0.25 * detail) / (1 + 0.04 * noise)
    clip = highlights(cv.inRange(a, (252, 252, 252), (255, 255, 255)) > 0)
    return {
        "background": bg,
        "brightness": paper(g),
        "contrast": contrast,
        "score": score,
        "clip": clip,
        "blur": m & (contrast > 4) & (energy > 0.4) & (detail < 0.48 * energy),
        "saturation": highlights(cv.inRange(a, (0, 0, 0), (253, 253, 253)) == 0),
    }


def evaluate(images, masks, *, grays=None):
    maps = [
        measure(a, m, None if grays is None else grays[i])
        for i, (a, m) in enumerate(zip(images, masks, strict=True))
    ]

    def peak(key):
        return np.maximum.reduce([np.where(m, d[key], 0) for d, m in zip(maps, masks)])

    top = peak("score")
    best = peak("contrast")
    low = np.minimum.reduce(
        [np.where(m, d["brightness"], 255) for d, m in zip(maps, masks)]
    )
    texture = ramp(top, 1, 5)
    contrast_gate = ramp(best, 4, 14)
    for d, m in zip(maps, masks):
        loss = ramp((top - d["score"]) / (top + 1), 0.08, 0.65) * texture
        fade = ramp((best - d["contrast"]) / (best + 3), 0.12, 0.8) * contrast_gate
        excess = ramp(d["brightness"] - low, 8, 48)
        high = ramp(d["background"], 208, 251)
        glare = smooth(
            high
            * excess
            * np.maximum(0.95 * loss, 0.85 * fade + 0.15 * d["saturation"]),
            m,
            3,
        )
        d.update(
            texture_loss=loss * m,
            glare_confidence=glare,
            glare=np.exp(-5 * glare) * m,
            sharpness=np.exp(-2 * loss) * m,
            exposure=(0.08 + 0.92 * ramp(d["background"], 18, 90))
            * (1 - 0.85 * d["clip"] * excess)
            * m,
        )
    # Do not treat a specular highlight as the preferred lighting level.
    target = np.maximum.reduce(
        [d["background"] * (1 - 0.45 * d["glare_confidence"]) for d in maps]
    )
    for d, m in zip(maps, masks):
        diff = np.maximum(target - d["background"], 0) * m
        shadow = smooth(ramp(diff / (target + 1), 0.035, 0.25), m, 4)
        d.update(
            background_gap=diff,
            shadow_confidence=shadow,
            shadow=np.exp(-4 * shadow) * m,
        )
    return maps


def structural_support(images, masks, reference=0, *, grays=None):
    """High-pass correlation is insensitive to offsets and positive gain.
    Do not penalize missing texture, clipped paper or masked neighbourhoods.
    """

    def residual(i):
        g = (
            grays[i]
            if grays is not None
            else cv.cvtColor(images[i], cv.COLOR_BGR2GRAY).astype(np.float32)
        )
        return g - cv.GaussianBlur(g, (0, 0), 2)

    def mean(x):
        return cv.boxFilter(x, -1, (17, 17))

    ref = residual(reference)
    power = mean(ref * ref)
    for i, (a, m) in enumerate(zip(images, masks, strict=True)):
        if i == reference:
            yield np.ones_like(power)
            continue
        r = residual(i)
        q = mean(r * r)
        corr = mean(ref * r) / np.sqrt(power * q + 1)
        safe = cv.erode(
            (m & masks[reference]).astype(np.uint8), np.ones((33, 33), np.uint8)
        )
        yield np.exp(
            -3 * ramp(0.96 - corr, 0, 0.50) * ramp(np.minimum(q, power), 9, 64) * safe
        )
