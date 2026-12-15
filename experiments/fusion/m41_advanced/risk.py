"""Keep loss evidence separate from conflicting but recoverable observations."""

import cv2 as cv
import numpy as np


def classify(q, m, w, reasons):
    trusted = np.zeros_like(m[0], np.uint8)
    for d, ok in zip(q, m):
        trusted += (
            ok
            & (d["glare"] > 0.45)
            & (d["shadow"] > 0.4)
            & (d["photometric_sharpness"] > 0.4)
            & (d["exposure"] > 0.3)
            & ~d["blur"]
        )
    blur = reasons["blur"]
    # Coherent weak detail around a missing stroke, never smoothness alone.
    density = cv.boxFilter(blur.astype("f"), -1, (15, 15))
    weak = np.logical_and.reduce([~ok | (d["score"] < 2.2) for d, ok in zip(q, m)])
    uncertain = reasons["conflict"] | (trusted == 0) | (np.maximum.reduce(w) > 0.92)
    loss = np.logical_or.reduce([x for k, x in reasons.items() if k != "conflict"])
    loss |= (density > 0.40) & weak
    return loss, {"trusted": trusted, "uncertain": uncertain, "blur_density": density}
