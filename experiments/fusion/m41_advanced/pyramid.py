"""Normalized convolution on every down/up transition, including odd sizes."""

import cv2 as cv
import numpy as np

from core.fusion.weights import normalize


def resample(x, support, size=None):
    def op(y):
        return cv.pyrDown(y) if size is None else cv.pyrUp(y, dstsize=size)

    den = op(support)
    if x.ndim == 3:
        return op(x * support[:, :, None]) / np.maximum(den[:, :, None], 1e-8), den
    return op(x * support) / np.maximum(den, 1e-8), den


def pyramid(a, m, w, q, depth, split=False, preview=None):
    g = [x.astype("f") for x in a]
    support = [x.astype("f") for x in m]
    scores = w
    layers = []
    for k in range(depth):
        masks = [s > 1e-7 for s in support]
        weights, _ = normalize(scores, masks)
        if split and k == 0:
            weights, _ = normalize(
                [np.sqrt(x) * d["sharpness"] * d["glare"] for x, d in zip(w, q)], masks
            )
        if k + 1 < depth:
            next_g, next_s = map(
                list, zip(*(resample(x, s) for x, s in zip(g, support)))
            )
            bands = [
                x - resample(y, t, x.shape[1::-1])[0]
                for x, y, t in zip(g, next_g, next_s)
            ]
            if split and k == 0:
                scores = [d["shadow"] * d["exposure"] * d["glare"] for d in q]
            scores = [resample(x, s)[0] * t for x, s, t in zip(scores, support, next_s)]
        else:
            bands = g
        merged = sum(x * p[:, :, None] for x, p in zip(bands, weights))
        layers.append((merged, np.maximum.reduce(support)))
        if preview is not None:
            preview.append(
                (
                    str(k),
                    np.clip(merged + (128 if k + 1 < depth else 0), 0, 255).astype(
                        "uint8"
                    ),
                )
            )
        if k + 1 < depth:
            g, support = next_g, next_s
    out, s = layers.pop()
    while layers:
        band, t = layers.pop()
        out = band + resample(out, s, band.shape[1::-1])[0]
        s = t
    out[s == 0] = 0
    return np.rint(out).clip(0, 255).astype("uint8")
