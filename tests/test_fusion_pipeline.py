import numpy as np
import pytest

from core.contracts import assert_fusion_result
from core.fusion import fuse_documents

a = np.random.default_rng(1).integers(0, 256, (64, 80, 3), np.uint8)


@pytest.mark.parametrize("method", ["average", "median"])
def test_identical(method):
    b = a.copy()
    mask = np.ones(a.shape[:2], bool)
    z = assert_fusion_result(fuse_documents([b, b], method, valid_masks=[mask, mask]))
    assert z.success and np.array_equal(z.image, a)
    assert np.array_equal(b, a) and mask.all()
    assert not z.unreliable_mask.any()
    assert all(np.all(w == 0.5) for w in z.weight_maps)


def test_empty():
    m = np.zeros(a.shape[:2], bool)
    z = fuse_documents([a, a], "average", valid_masks=[m, m])
    assert not z.success and z.image is None


@pytest.mark.parametrize(
    "frames,idx,masks",
    [
        ([a], 0, None),
        ([a] * 9, 0, None),
        ([a, a[:-1]], 0, None),
        ([a, a[:, :, 0]], 0, None),
        ([a, a.astype(float)], 0, None),
        ([a, a], -1, None),
        ([a, a], 2, None),
        ([a, a], 0.5, None),
        ([a, a], 0, [a[:, :, 0]] * 2),
        ([a, a], 0, [np.ones((10, 10), bool)] * 2),
    ],
)
def test_invalid(frames, idx, masks):
    with pytest.raises(ValueError):
        fuse_documents(frames, "median", idx, masks)


def test_unknown_method():
    z = fuse_documents([a, a], method="future")
    assert z.message.startswith("NOT_IMPLEMENTED") and not z.success and z.image is None


def test_common_hole():
    m = np.ones(a.shape[:2], bool)
    m[1:6, 2:7] = False
    z = fuse_documents([a, a], "median", valid_masks=[m, m])
    assert np.array_equal(z.valid_mask, m) and np.array_equal(z.unreliable_mask, ~m)
    assert not z.image[~m].any() and not np.array(z.weight_maps)[:, ~m].any()
