"""Diagnostic only: reject locally collapsed or reversed output cells."""

import numpy as np


def unsafe_pixels(grid):
    g = grid.astype(np.float64)
    top = np.diff(g, axis=1)
    left = np.diff(g, axis=0)
    bad = np.zeros((g.shape[0] - 1, g.shape[1] - 1), bool)
    for dx in (top[:-1], top[1:]):
        for dy in (left[:, :-1], left[:, 1:]):
            bad |= dx[..., 0] * dy[..., 1] <= dx[..., 1] * dy[..., 0]
    pixels = np.zeros(g.shape[:2], bool)
    for y in range(2):
        for x in range(2):
            pixels[y : y + bad.shape[0], x : x + bad.shape[1]] |= bad
    return pixels
