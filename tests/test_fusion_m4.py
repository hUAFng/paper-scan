"""Structural confidence and localized risk regression."""

import cv2 as cv
import numpy as np
import pytest

from core.fusion import fuse_documents
from core.fusion.illumination import smoother
from core.fusion.quality import structural_support
from core.fusion.weights import adaptive


def page():
    a = np.full((160, 280, 3), 215, np.uint8)
    for i in range(28, 160, 27):
        cv.putText(a, "Field 2046", (10, i), 0, 0.88, (26, 26, 26), 2)
    return a


def test_structure_response():
    a = page()
    b = np.roll(a, 2, axis=1)
    m = np.ones(a.shape[:2], bool)
    maps = list(structural_support([a, a // 2, b], [m] * 3))
    assert maps[1].mean() > 0.99 and maps[2][:, :115].mean() < 0.75
    assert maps[2][:, 210:].min() == 1


def test_reference_index_and_no_mutation():
    a = page()
    b = np.roll(a, 1, axis=1)
    c = b.copy()
    m = np.ones(a.shape[:2], bool)
    z = adaptive([b, a], [m, m], reference=1)
    assert np.array_equal(b, c)
    assert np.all(z[4]["quality"][1]["structure"] == 1)
    assert np.allclose(sum(z[2]), 1)
    assert all(np.isfinite(w).all() and w.min() >= 0 for w in z[2])


def test_blurred_anchor_does_not_suppress_clean_source():
    a = page()
    b = cv.blur(a, (15, 1))
    m = np.ones(a.shape[:2], bool)
    y, *_ = adaptive([b, a], [m, m])
    assert cv.absdiff(a, y).mean() < cv.absdiff(a, b).mean() / 2


def test_clip_reconstruction():
    a = page()
    a[35:100, 45:125] = 255
    z = fuse_documents([a, a])
    assert z.valid_mask.all()
    assert z.diagnostics["risk"]["clipped"][35:100, 45:125].all()
    assert not z.unreliable_mask[:25].any()
    assert np.array_equal(z.image, a)


def test_white_paper_next_to_dark_print():
    a = page()
    a[a == 215] = 255
    a[20:140, 170:245] = 24
    z = fuse_documents([a, a])
    assert not z.diagnostics["risk"]["clipped"].any()
    assert not z.diagnostics["risk"]["dark"].any()


@pytest.mark.parametrize("full", [True, False])
def test_reused_denominator(full):
    m = np.ones((88, 96), bool)
    if not full:
        m[:, :20] = False
    apply = smoother(m, 4)
    for v in [15, 105]:
        a = np.full(m.shape, v, np.float32)
        a[~m] = 255
        y = apply(a)
        assert not y[~m].any() and np.allclose(y[m], v)


def test_no_source():
    a = page()
    m = np.zeros(a.shape[:2], bool)
    z = fuse_documents([a, a], valid_masks=[m, m])
    assert not z.success and z.image is None
