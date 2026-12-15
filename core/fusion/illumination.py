"""Masked local paper level, in gray levels (0..255)."""

import cv2 as cv
import numpy as np


def smoother(mask, sigma):
    """Share one denominator across statistics with the same support."""
    if mask.all():
        return lambda x: cv.GaussianBlur(np.asarray(x, dtype=np.float32), (0, 0), sigma)
    denominator = cv.GaussianBlur(mask.astype(np.float32), (0, 0), sigma)
    np.maximum(denominator, 1e-6, out=denominator)

    def apply(x):
        blurred = cv.GaussianBlur(
            np.where(mask, x, 0).astype(np.float32, copy=False), (0, 0), sigma
        )
        blurred /= denominator
        blurred[~mask] = 0
        return blurred

    return apply


def smooth(x, mask, sigma):
    return smoother(mask, sigma)(x)


def background(gray, mask):
    # Neutral extrema keep invalid pixels out of both morphological passes.
    kernel = np.ones((15, 15), np.uint8)
    hi = cv.dilate(np.where(mask, gray, 0), kernel)
    paper = cv.erode(np.where(mask, hi, 255), kernel)
    return smooth(paper, mask, 6)


def ramp(x, low, high):
    return np.clip((x - low) / (high - low), 0, 1).astype(np.float32)
