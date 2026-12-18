"""The public maps must still reconstruct the observed image."""

import cv2 as cv
import numpy as np
import pytest

from core.fusion import fuse_documents
from core.fusion.weights import adaptive, normalize
from experiments.fusion.m41_advanced.candidates import consensus
from experiments.fusion.m41_advanced.corpus import cases
from experiments.fusion.m41_advanced.joint import gated
from experiments.fusion.m41_advanced.pyramid import pyramid


def sample(name):
    return next(x[1:] for x in cases(419) if x[0] == name)


@pytest.mark.parametrize("ref", [0, 1, 2])
def test_robust_linear_and_immutable(ref):
    _, a, m, _, _ = sample("dx1.0")
    original = [x.copy() for x in a]
    for mask in m:
        mask[:10] = False
    y, v, w, bad, diag = adaptive(a, m, ref)
    assert all(np.array_equal(x, t) for x, t in zip(a, original))
    assert all(np.isfinite(x).all() and x.min() >= 0 for x in w)
    assert np.allclose(sum(w), v)
    assert np.all(bad[:10]) and not v[:10].any() and not y[:10].any()
    reconstructed = sum(x * p[:, :, None] for x, p in zip(a, w))
    assert np.array_equal(y, np.rint(reconstructed).astype("uint8"))
    assert np.all(diag["quality"][ref]["structure"] == 1)


def test_recoverable_conflict_and_outlier_reduction():
    truth, a, m, _, chars = sample("dx1.0")
    y, _, _, bad, d = adaptive(a, m)
    assert d["risk"]["conflict"].any()
    assert not bad.any() and d["uncertain_mask"][d["risk"]["conflict"]].all()
    from core.fusion.weights import combine

    base, w, _ = combine(a, m, d["quality"])
    assert cv.absdiff(y, truth)[chars].mean() < cv.absdiff(base, truth)[chars].mean()
    candidate, _ = gated(a, m, w, d["quality"])
    assert cv.absdiff(y, candidate).max() <= 1


def test_blur_has_neighborhood_evidence():
    _, a, m, _, _ = sample("blur")
    _, _, _, bad, d = adaptive(a, m)
    assert d["risk"]["local_blur"].any()
    assert bad[d["risk"]["local_blur"]].all()
    assert d["trusted_count"].dtype == np.uint8


def test_flat_patch_is_not_proof():
    _, a, m, lost, _ = sample("gray")
    _, _, _, bad, _ = adaptive(a, m)
    assert not bad[lost].any()


def test_normalize_owns_storage():
    x = np.full((5, 5), 0.6, np.float32)
    m = np.ones_like(x, bool)
    w, _ = normalize([x, x], [m, m])
    assert np.all(x == 0.6) and np.all(w[0] == 0.5)
    assert not np.shares_memory(x, w[0])


@pytest.mark.parametrize("depth", [2, 3, 4])
@pytest.mark.parametrize("split", [True, False])
def test_odd_pyramid(depth, split):
    truth, _, m, lost, _ = sample("hole")
    a = [truth.copy() for _ in m]
    for i, x in enumerate(a):
        x[lost] = i * 100
    _, valid, w, _, d = adaptive(a, m)
    y = pyramid(a, m, w, d["quality"], depth, split)
    assert np.array_equal(y[valid], truth[valid])
    assert not y[lost].any()
    a[:] = [np.full_like(truth, 153) for _ in m]
    m[0][:] = True
    a[1][lost] = 255
    _, _, w, _, d = adaptive(a, m)
    assert np.all(pyramid(a, m, w, d["quality"], depth, split) == 153)


def test_consensus_does_not_leak_invalid_pixels():
    _, a, m, lost, _ = sample("hole")

    def result():
        q = adaptive(a, m)[4]["quality"]
        return consensus(a, m, q, "loo")[0][0]

    before = result()
    for x in a:
        x[lost] = 255
    assert np.array_equal(before, result())


def test_public_nonzero_reference_and_invalid():
    a = sample("clean")[0]
    m = np.ones(a.shape[:2], bool)
    z = fuse_documents([a, a], reference_index=1, valid_masks=[m, m])
    assert z.success and np.array_equal(a, z.image)
    assert z.diagnostics["reference_index"] == 1
    z = fuse_documents([a, a], valid_masks=[~m, ~m])
    assert not z.success and z.image is None
