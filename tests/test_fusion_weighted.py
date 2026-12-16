import numpy as np
import pytest

from core.fusion import fuse_documents
from core.fusion.weights import adaptive


def target():
    a = np.full((180, 320, 3), 215, np.uint8)
    a[::7, 10:310] = 15
    return a


@pytest.mark.parametrize("kind", ["shadow", "glare", "mixed"])
def test_complementary(kind):
    a = target()
    b, c = a.copy(), a.copy()
    b[:, :140] = 255 if kind == "glare" else a[:, :140] // 2
    c[:, 180:] = a[:, 180:] // 2 if kind == "shadow" else 255
    before = b.copy()
    y, _, w, _, d = adaptive([b, c], [np.ones(a.shape[:2], bool)] * 2)
    assert np.array_equal(b, before)
    assert w[0][:, 30:100].mean() < 0.1 and w[1][:, 200:290].mean() < 0.1
    assert np.abs(y.astype(float) - a).mean() < 4
    if kind != "shadow":
        assert d["quality"][1]["glare_confidence"][:, 210:290].mean() > 0.5
        assert np.abs(y[a < 30].astype(float) - 15).mean() < 5


def test_all_clipped_and_hole():
    a = target()
    a[40:130, 30:115] = 255
    m = np.ones(a.shape[:2], bool)
    m[:10] = False
    z = fuse_documents([a, a], valid_masks=[m, m])
    assert z.success and z.unreliable_mask[60:100, 50:90].all()
    assert z.valid_mask[60:100, 50:90].all()
    assert not z.valid_mask[:10].any() and z.unreliable_mask[:10].all()
    assert np.all(z.image[60:100, 50:90] == 255)
    assert not fuse_documents([a, a], valid_masks=[~np.ones_like(m)] * 2).success
