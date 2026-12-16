"""Only the B experiment is exercised here. No A checkout or model required."""

import numpy as np
import pytest

from core.contracts import CONTRACT_VERSION, ContractError, DewarpResult, failure
from experiments.fusion.m6_joint_preparation import joint
from experiments.fusion.m6_joint_preparation.geometry import unsafe_pixels
from experiments.fusion.m6_joint_preparation.mask_propagation import propagate
from experiments.fusion.m6_joint_preparation.synthetic import scenarios, verify, xy


@pytest.mark.parametrize("name,g", list(scenarios()))
def test_exact(name, g):
    assert verify(name, g)["mismatches"] == 0


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_nonfinite(value):
    v = np.ones((5, 6), bool)
    g = xy(*v.shape)
    g[1, 2, 0] = value
    with pytest.raises(ContractError):
        propagate(v, ~v, None, g, v)


def test_cubic_outer_taps_and_no_uncertainty():
    v = np.ones((6, 7), bool)
    risk = ~v
    risk[1, 1] = True
    g = xy(*v.shape) + 0.25
    assert not propagate(v, risk, None, g, v).unreliable[2, 2]
    m = propagate(v, risk, None, g, v, kernel="cubic")
    assert m.unreliable[2, 2] and m.uncertain is None
    assert not propagate(~risk, risk, None, g, v, kernel="cubic").valid[2, 2]


def test_all_invalid():
    v = np.zeros((3, 4), bool)
    m = propagate(v, v, v, xy(*v.shape), ~v)
    assert not m.valid.any() and m.unreliable.all() and not m.uncertain.any()


def test_disjoint_risks_survive_large_reduction():
    v = np.ones((15, 15), bool)
    risk = ~v
    risk[0, 0] = True
    m = propagate(v, risk, risk[::-1], xy(3, 3) * 5 + 2, np.ones((3, 3), bool))
    assert m.valid.all()
    assert np.argwhere(m.unreliable).tolist() == [[0, 0]]
    assert np.argwhere(m.uncertain).tolist() == [[2, 0]]


def test_degenerate_and_reversed():
    g = xy(5, 6)
    assert not unsafe_pixels(np.rot90(g)).any()
    assert unsafe_pixels(g[::-1]).all()
    g[:, 1] = g[:, 0]
    np.testing.assert_array_equal(unsafe_pixels(g), xy(5, 6)[..., 0] < 2)


@pytest.fixture
def frames():
    img = np.full((70, 95, 3), 205, np.uint8)
    return [img, img.copy()]


def forbidden(*args, **kw):
    pytest.fail("dewarp called after failed fusion")


def test_input_and_failed_registration(frames):
    assert CONTRACT_VERSION == "1.0"
    assert joint.recover([], backend=forbidden).status == "INSUFFICIENT_INPUT"
    assert (
        joint.recover([frames[0], frames[1][:, :, 0]], backend=forbidden).status
        == "INVALID_INPUT"
    )
    frames[1][:] = 0
    assert joint.recover(frames, backend=forbidden).status == "REGISTRATION_FAILED"


def test_failed_fusion(frames):
    v = np.zeros(frames[0].shape[:2], bool)
    result = joint.recover(frames, valid_masks=[v, v], backend=forbidden)
    assert (
        not result.success and result.status == "FUSION_FAILED" and result.image is None
    )


@pytest.mark.parametrize(
    "reason,status",
    [
        ("too few lines", "DEWARP_FAILED"),
        ("NOT_IMPLEMENTED: traditional", "NOT_IMPLEMENTED"),
        ("missing weights", "DEPENDENCY_MISSING"),
    ],
)
def test_partial(frames, reason, status):
    def backend(img, **kw):
        return failure(
            reason, diagnostics={"model_exists": reason != "missing weights"}
        )

    result = joint.recover(frames, backend=backend)
    assert result.status == status and not result.success
    assert result.image is None and result.fusion.success and result.message == reason


@pytest.mark.parametrize(
    "case,status",
    [
        ("none", "INVALID_GRID"),
        ("dtype", "INVALID_GRID"),
        ("nan", "INVALID_GRID"),
        ("size", "INVALID_GRID"),
        ("mask", "INVALID_DEWARP"),
        ("outside", "NO_VALID_OUTPUT"),
        ("collapse", "NO_VALID_OUTPUT"),
        ("ok", "OK"),
    ],
)
def test_output(frames, case, status, monkeypatch):
    grid = xy(70, 95)
    valid = np.ones((70, 95), bool)
    if case == "none":
        grid = None
    elif case == "dtype":
        grid = grid.astype(float)
    elif case == "nan":
        grid[0, 0] = np.nan
    elif case == "size":
        grid = grid[:-1]
    elif case == "mask":
        valid = None
    elif case == "outside":
        grid += 200
    elif case == "collapse":
        grid[:] = 0
    marker = frames[0].copy()
    marker[:, 2] = 111

    def backend(img, **kw):
        assert kw["valid_mask"].all()
        return DewarpResult(image=marker, grid=grid, valid_mask=valid, success=True)

    monkeypatch.setattr(joint, "enhance_color", lambda a: a)
    result = joint.recover(frames, backend=backend)
    assert result.status == status
    if case == "ok":
        np.testing.assert_array_equal(result.image, marker)
    else:
        assert result.image is None and not result.success


def test_partial_rejection(frames):
    result = joint.recover(
        frames + [np.zeros_like(frames[0])], backend=lambda *a, **kw: failure("reject")
    )
    assert result.fusion.frame_indices == [0, 1] and result.status == "DEWARP_FAILED"


def test_paths(tmp_path, frames):
    import cv2 as cv

    files = [tmp_path / f"page{i}.png" for i in range(2)]
    for p, img in zip(files, frames):
        cv.imencode(".png", img)[1].tofile(p)
    result, records = joint.from_paths(
        files, reference_index=1, backend=lambda *a, **kw: failure("too few lines")
    )
    assert len(records) == 2 and records[1]["index"] == 1
    assert (
        result.status == "DEWARP_FAILED"
        and result.fusion.diagnostics["reference_index"] == 1
    )
