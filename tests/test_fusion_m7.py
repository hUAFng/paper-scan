"""Integration including real dewarping, conservative support and failure paths."""

import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import pytest

from core.contracts import DewarpResult
from core.dewarp import uvdoc
from core.joint import Options, masks, pipeline, recover
from experiments.fusion.m6_joint_preparation import mask_propagation as frozen
from experiments.fusion.m6_joint_preparation.probe import page
from experiments.fusion.m6_joint_preparation.synthetic import scenarios


@pytest.fixture(scope="module")
def frames():
    return page()


@pytest.mark.parametrize("order", ["AB", "BA"])
@pytest.mark.parametrize("fusion", ["weighted", "median", "average"])
def test_real_methods(frames, order, fusion):
    before = frames[1].copy()
    r = recover(
        frames,
        Options(order=order, reference_index=1, fusion=fusion, output_size=(501, 333)),
    )
    assert r.success and r.frame_indices == [0, 1]
    assert set(r.dewarps) == ({0, 1} if order == "AB" else {1})
    assert r.raw.shape == r.image.shape == (333, 501, 3)
    assert r.raw.dtype == r.image.dtype == np.uint8
    for m in [r.valid_mask, r.unreliable_mask]:
        assert m.shape == (333, 501) and m.dtype == bool
    assert (r.uncertain_mask is not None) == (fusion == "weighted")
    assert np.all(r.unreliable_mask[~r.valid_mask])
    assert np.array_equal(before, frames[1])
    assert all(x.grid.shape == (333, 501, 2) for x in r.dewarps.values())


@pytest.mark.parametrize("order", ["AB", "BA"])
def test_real_uvdoc(frames, order):
    if not uvdoc.MODEL_PATH.is_file():
        pytest.skip("UVDoc weights unavailable")
    pytest.importorskip("onnxruntime")
    r = recover(frames, Options(order=order, dewarp="model", shrink=1.12))
    assert r.success, r.message
    assert len(r.dewarps) == (2 if order == "AB" else 1)
    assert all(d.diagnostics["shrink"] == 1.12 for d in r.dewarps.values())


def test_partial_and_reference(frames):
    bad = np.full_like(frames[0], 215)
    seq = [bad, *frames]
    r = recover(seq, Options(order="AB", reference_index=1))
    assert r.success and r.frame_indices == [1, 2] and set(r.rejected) == {0}
    assert r.diagnostics["fusion_inputs"] == [1, 2]
    r = recover(seq, Options(order="AB"))
    assert not r.success and not r.fusion and r.status == "DEWARP_FAILED"
    assert (
        recover(seq[:2], Options(order="AB", reference_index=1)).status
        == "INSUFFICIENT_FRAMES"
    )
    partial = recover([bad, bad])
    assert (
        partial.partial and partial.image is None and partial.status == "DEWARP_FAILED"
    )


@pytest.mark.parametrize(
    "op",
    [
        Options(shrink=1.1),
        Options(output_size=(1, 5)),
        Options(output_size=(12.5, 3)),
        Options(dewarp="model", shrink=np.nan),
        Options(order="XY"),
        Options(reference_index=True),
        Options(reference_index=-1),
        Options(reference_index=2),
        Options(fusion="x"),
    ],
)
def test_invalid_options(frames, op):
    assert recover(frames, op).status in ("INVALID_INPUT", "INVALID_REFERENCE")


def test_input(frames, tmp_path):
    assert recover([]).status == "INSUFFICIENT_INPUT"
    assert recover(frames * 5).status == "INVALID_INPUT"
    assert recover([frames[0].astype(float)] * 2).status == "INVALID_INPUT"
    assert recover([frames[0][:, :3], frames[0]]).status == "INVALID_INPUT"
    assert (
        recover([frames[0], np.zeros_like(frames[0])]).status == "REGISTRATION_FAILED"
    )
    p = tmp_path / "a.jpg"
    p.write_bytes(b"invalid")
    assert recover([p, p]).status == "DECODE_FAILED"
    assert recover([frames[0]] * 8, Options(mode="fusion", fusion="average")).success


@pytest.mark.parametrize("name,g", list(scenarios()))
def test_frozen_masks(name, g):
    rng = np.random.default_rng(7)
    arrays = [rng.random((7, 9)) > 0.5 for _ in range(3)]
    for kernel in ["linear", "cubic"]:
        args = [*arrays, g, np.ones(g.shape[:2], bool)]
        a = masks.propagate(*args, kernel=kernel)
        b = frozen.propagate(*args, kernel=kernel)
        for key, x in vars(a).items():
            np.testing.assert_array_equal(x, getattr(b, key))


@pytest.mark.parametrize("case", ["missing", "nan", "shape", "collapsed", "local"])
def test_bad_grid(frames, case, monkeypatch):
    def backend(img, **kwargs):
        h, w = img.shape[:2]
        grid = np.indices((h, w), np.float32)[::-1].transpose(1, 2, 0).copy()
        if case == "missing":
            grid = None
        elif case == "nan":
            grid[1, 1] = np.nan
        elif case == "shape":
            grid = grid[1:]
        elif case == "collapsed":
            grid[:] = 0
        else:
            grid[:, 1] = grid[:, 0]
        return DewarpResult(
            image=img.copy(), valid_mask=np.ones((h, w), bool), grid=grid, success=True
        )

    monkeypatch.setattr(pipeline, "dewarp_document", backend)
    r = recover(frames)
    if case == "local":
        assert r.status == "LOCAL_RISK" and not r.valid_mask[:, :2].any()
    else:
        assert r.status == (
            "NO_VALID_OUTPUT" if case == "collapsed" else "INVALID_GRID"
        )
        assert r.partial and r.image is None


def test_model_failures(frames, monkeypatch, tmp_path):
    opt = Options(dewarp="model")
    with monkeypatch.context() as scope:
        scope.setattr(uvdoc, "MODEL_PATH", tmp_path / "missing.onnx")
        r = recover(frames, opt)
        assert r.status == "DEPENDENCY_MISSING" and r.partial and r.image is None
    f = tmp_path / "dummy.onnx"
    Path(f).touch()
    monkeypatch.setattr(uvdoc, "MODEL_PATH", f)
    with monkeypatch.context() as scope:
        scope.setitem(sys.modules, "onnxruntime", None)
        assert "onnxruntime" in recover(frames, opt).message
    pytest.importorskip("onnxruntime")

    def broken(*args):
        raise RuntimeError("inference test")

    monkeypatch.setattr(uvdoc, "_get_session", lambda *a: (None, False, 0))
    monkeypatch.setattr(uvdoc, "_predict_grid", broken)
    assert recover(frames, opt).status == "MODEL_FAILED"


def test_enhance_failure(frames, monkeypatch):
    def broken(*args):
        raise cv.error("enhance")

    monkeypatch.setattr(pipeline, "enhance_color", broken)
    r = recover(frames)
    assert r.status == "ENHANCEMENT_FAILED" and r.image is None and r.raw is not None


def test_source_masks(frames):
    v = np.ones(frames[0].shape[:2], bool)
    mask = v.copy()
    mask[150:170, 100:130] = False
    r = recover([frames[0]] * 2, Options(order="AB"), [v, mask])
    assert (
        r.success
        and (r.propagated[0].valid & ~r.propagated[1].valid & r.valid_mask).any()
    )
    assert recover(frames, valid_masks=[~v, ~v]).status == "FUSION_FAILED"
