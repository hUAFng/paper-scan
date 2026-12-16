import cv2 as cv
import numpy as np

from core.fusion.weights import adaptive


def page():
    a = np.full((240, 360, 3), 222, np.uint8)
    for i in range(25, 239, 26):
        cv.putText(
            a, "Quality TEXT 012345", (5, i), 0, 0.85, (20, 20, 20), 2, cv.LINE_AA
        )
    return a


def pair(a, b):
    return adaptive([a, b], [np.ones(a.shape[:2], bool)] * 2)


def test_local_blur():
    a = page()
    b = a.copy()
    b[:, :180] = cv.GaussianBlur(a, (0, 0), 4)[:, :180]
    y, _, w, _, _ = pair(a, b)
    assert w[0][30:180, 20:150].mean() > 0.7
    assert cv.absdiff(y, a).mean() < cv.absdiff(b, a).mean() / 2


def test_all_blur():
    a = cv.GaussianBlur(page(), (0, 0), 4)
    assert pair(a, a)[4]["risk"]["blur"].mean() > 0.5


def test_white_and_black():
    a = page()
    a[a == 222] = 255
    _, _, _, bad, d = pair(a, a)
    assert not bad.any()
    assert not d["quality"][0]["glare_confidence"].any()


def test_exposure():
    a = page()
    b = a // 10
    assert pair(a, b)[2][0].mean() > 0.95
    assert pair(b, b)[3].all()


def test_residual_and_color():
    a = page()
    b = np.roll(a, 1, axis=1)
    b[:, :, 1] -= 10
    y, _, w, _, _ = pair(a, b)
    assert np.allclose(np.sum(w, axis=0), 1)
    assert np.allclose(y, a * w[0][..., None] + b * w[1][..., None], atol=0.501)


def test_structural_conflict():
    a = page()
    b = np.roll(a, 9, axis=1)
    assert pair(a, b)[4]["risk"]["conflict"].any()
