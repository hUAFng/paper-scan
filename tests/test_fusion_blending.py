import numpy as np
import pytest

from core.fusion.blending import blend


@pytest.mark.parametrize("method,expected", [("average", 90), ("median", 20)])
def test_masks(method, expected):
    a = [np.full((2, 3, 3), v, np.uint8) for v in [10, 20, 240]]
    m = np.ones((3, 2, 3), bool)
    m[:, 0, 0] = False
    m[1:, 0, 1] = False
    m[0, 0, 2] = False
    out, v, w = blend(a, m, method)
    assert not v[0, 0] and np.all(out[0, 0] == 0)
    assert np.all(out[0, 1] == 10) and np.all(out[0, 2] == 130)
    assert np.all(out[1] == expected)
    assert all(
        x.dtype == np.float32 and x.ndim == 2 and np.isfinite(x).all() for x in w
    )
    assert np.allclose(np.sum(w, 0), v)
    assert np.all(np.array(w)[~m] == 0)
