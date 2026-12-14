"""Masked local paper level, in gray levels (0..255)."""

import cv2 as cv
import numpy as np


def smooth(x, mask, sigma):
    m = mask.astype(np.float32)

    def blur(a):
        return cv.GaussianBlur(a, (0, 0), sigma)

    return np.where(
        mask,
        blur(np.where(mask, x, 0).astype(np.float32)) / np.maximum(blur(m), 1e-6),
        0,
    )


def background(gray, mask):
    # Neutral extrema keep invalid pixels out of both morphological passes.
    kernel = np.ones((15, 15), np.uint8)
    hi = cv.dilate(np.where(mask, gray, 0), kernel)
    paper = cv.erode(np.where(mask, hi, 255), kernel)
    return smooth(paper, mask, 6)


def ramp(x, low, high):
    return np.clip((x - low) / (high - low), 0, 1).astype(np.float32)
