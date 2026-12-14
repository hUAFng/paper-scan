"""Local evidence before inter-frame normalization."""

import cv2 as cv
import numpy as np

from .illumination import background, ramp, smooth


def measure(a, m):
    g = cv.cvtColor(a, cv.COLOR_BGR2GRAY).astype(np.float32)
    bg = background(g, m)
    # All derivative stencils must be contained in the valid area.
    inner = cv.erode(m.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    x = cv.GaussianBlur(g, (3, 3), 0.8)
    grad = cv.magnitude(cv.Sobel(x, -1, 1, 0), cv.Sobel(x, -1, 0, 1)) / 8
    lap = np.abs(cv.Laplacian(g, -1))
    noise = smooth(np.minimum(lap, 10), inner, 4)
    energy = smooth(grad, inner, 4)
    detail = smooth(np.minimum(lap, 100), inner, 4)
    contrast = smooth(np.abs(g - bg), m, 4)
    score = (energy + 0.25 * detail) / (1 + 0.04 * noise)
    clip = smooth((a.min(2) >= 252).astype(np.float32), m, 3)
    return {
        "background": bg,
        "brightness": smooth(g, m, 4),
        "contrast": contrast,
        "score": score,
        "clip": clip,
        "blur": m & (contrast > 4) & (energy > 0.4) & (detail < 0.48 * energy),
        "saturation": smooth((a.max(2) >= 254).astype(np.float32), m, 3),
    }


def evaluate(images, masks):
    maps = [measure(a, m) for a, m in zip(images, masks, strict=True)]

    def peak(key):
        return np.maximum.reduce([np.where(m, d[key], 0) for d, m in zip(maps, masks)])

    top = peak("score")
    best = peak("contrast")
    low = np.minimum.reduce(
        [np.where(m, d["brightness"], 255) for d, m in zip(maps, masks)]
    )
    for d, m in zip(maps, masks):
        loss = ramp((top - d["score"]) / (top + 1), 0.08, 0.65) * ramp(top, 1, 5)
        fade = ramp((best - d["contrast"]) / (best + 3), 0.12, 0.8) * ramp(best, 4, 14)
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
