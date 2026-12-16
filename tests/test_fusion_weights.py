import numpy as np

from core.fusion.weights import adaptive, normalize


def test_nonfinite():
    a = np.array([[np.inf, np.nan, -1, 0, 1]], np.float32)
    m = np.array([[True] * 4 + [False]])
    w, f = normalize([a, np.zeros_like(a)], [m, m])
    assert np.allclose(w, [m * 0.5, m * 0.5]) and f.all()
    assert all(x.dtype == np.float32 and np.isfinite(x).all() for x in w)


def test_only_one_source():
    a = np.full((64, 80, 3), 210, np.uint8)
    m = np.ones(a.shape[:2], bool)
    n = m.copy()
    n[:, :40] = False
    m[:, :10] = False
    y, v, w, bad, _ = adaptive([a, a // 2], [m, n])
    assert not v[:, :10].any() and bad[:, :10].all()
    assert not y[:, :10].any() and not w[1][:, :40].any()
    assert np.array_equal(y[:, 10:40], a[:, 10:40]) and np.allclose(np.sum(w, 0), v)
