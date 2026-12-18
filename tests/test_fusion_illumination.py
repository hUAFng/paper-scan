import numpy as np

from core.fusion.illumination import background
from core.fusion.quality import evaluate


def test_mask_and_print():
    x = np.full((120, 160), 200, np.float32)
    x[:, 40:43] = 0
    m = x >= 0
    m[:, :20] = False
    x[~m] = 255
    p = background(x, m)
    assert np.allclose(p[m], 200) and not p[~m].any()
    x[~m] = 0
    assert np.array_equal(p, background(x, m))


def test_shadow_not_ink():
    a = np.full((120, 160, 3), 220, np.uint8)
    a[:, 32:34] = 0
    a[:, 100:140] = 45
    b = a.copy()
    b[:, :80] //= 2
    d, e = evaluate([a, b], [np.ones(a.shape[:2], bool)] * 2)
    assert d["shadow_confidence"].max() < 0.01
    assert e["shadow_confidence"][60, 33] > 0.95
    assert e["shadow_confidence"][60, 120] < 0.01
