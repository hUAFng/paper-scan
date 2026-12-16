import cv2 as cv
import numpy as np
import pytest

from core.fusion import fuse_documents
from core.fusion.alignment import geometry, project


def page(seed=9):
    rng = np.random.default_rng(seed)
    a = np.full((420, 500, 3), 210, np.uint8)
    for x, y in rng.integers(10, 410, (240, 2)):
        cv.circle(a, (int(x), int(y)), int(rng.integers(2, 10)), (20, 40, 80), -1)
    return a


@pytest.mark.parametrize(
    "T",
    [
        [[1, 0, 21], [0, 1, -12], [0, 0, 1]],
        [*cv.getRotationMatrix2D((250, 210), 14, 1), [0, 0, 1]],
        [[0.96, 0.04, 5], [0.02, 1, 6], [0.00013, -0.00008, 1]],
    ],
)
def test_direction_and_mask(T):
    T = np.array(T, float)
    a = page()
    b = cv.warpPerspective(a, T, (500, 420))
    m = np.ones(a.shape[:2], bool)
    hole = m.copy()
    hole[80:140, 100:170] = False
    z = fuse_documents([b, a], "average", 1, [hole, m])
    assert z.success and z.frame_indices == [0, 1]
    H = np.array(z.diagnostics["registration"][0]["H"])
    p = [[30, 30], [430, 40], [400, 360], [60, 370]]
    assert np.max(np.abs(project(p, H @ T) - p)) < 1.5
    x, y = np.rint(project([[135, 110]], np.linalg.inv(T))[0]).astype(int)
    assert z.weight_maps[0][y, x] == 0 and z.weight_maps[1][y, x] == 1
    assert np.array_equal(z.image[y, x], a[y, x])
    assert np.abs(z.image.astype(float) - a).mean() < 4


@pytest.mark.parametrize("value", [0, 255])
def test_light_change(value):
    a = page()
    b = a.copy()
    b[:, 50:150] = value
    a[:, 210:310] = value
    z = fuse_documents([a, b], "average")
    assert z.success and z.diagnostics["registration"][1]["fixed"]
    assert np.array_equal(z.image, np.rint((a.astype(float) + b) / 2))


def test_wrong_page_and_skipped_index():
    a = page()
    z = fuse_documents([a, page(33), a], "median")
    assert z.frame_indices == [0, 2] and np.array_equal(z.image, a)
    assert not fuse_documents([a, page(33)], "average").success


def test_cluster():
    a = page()
    a[100:] = 200
    a[:, 100:] = 200
    b = np.roll(a, 3, axis=1)
    z = fuse_documents([a, b], "average")
    assert not z.success and z.image is None
    assert z.diagnostics["registration"][1]["reason"] == "clustered"


def test_unsafe():
    for x in [-1, 0, 5]:
        assert not geometry(np.diag([float(x), 1.0, 1.0]), 500, 420)
