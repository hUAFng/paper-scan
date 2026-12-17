"""Joint boundary regressions with controlled backend outputs and real fusion."""

from unittest.mock import Mock

import numpy as np
import pytest

from core.contracts import DewarpResult, assert_fusion_result
from core.joint import Options, pipeline, recover
from experiments.fusion.m6_joint_preparation.probe import page


@pytest.fixture(scope="module")
def frames():
    return page()


def output(image):
    hw = image.shape[:2]
    grid = np.indices(hw, dtype=np.float32)[::-1].transpose(1, 2, 0).copy()
    return DewarpResult(
        image=image.copy(), grid=grid, valid_mask=np.ones(hw, bool), success=True
    )


@pytest.mark.parametrize(
    ("field", "change", "expected"),
    [
        ("valid_mask", lambda m: None, "INVALID_DEWARP"),
        ("valid_mask", lambda m: [True], "INVALID_DEWARP"),
        ("valid_mask", lambda m: m.astype(np.uint8), "INVALID_DEWARP"),
        ("valid_mask", lambda m: m[1:], "INVALID_DEWARP"),
        ("valid_mask", np.zeros_like, "NO_VALID_OUTPUT"),
        ("grid", lambda g: None, "INVALID_GRID"),
        ("grid", lambda g: [], "INVALID_GRID"),
        ("grid", lambda g: g.astype(float), "INVALID_GRID"),
        ("grid", lambda g: g[:, 1:], "INVALID_GRID"),
        ("grid", lambda g: np.full_like(g, np.nan), "INVALID_GRID"),
        ("grid", lambda g: np.full_like(g, np.inf), "INVALID_GRID"),
        ("image", lambda a: None, "INVALID_DEWARP"),
        ("image", lambda a: a[:, :, 0], "INVALID_DEWARP"),
        ("image", lambda a: a.astype(float), "INVALID_DEWARP"),
    ],
)
def test_result_fields(monkeypatch, frames, field, change, expected):
    d = output(frames[0])
    setattr(d, field, change(getattr(d, field)))
    monkeypatch.setattr(pipeline, "dewarp_document", Mock(return_value=d))
    r = recover(frames[:1], Options(mode="dewarp"))
    assert r.status == expected, r.message
    assert not r.success and r.image is None and r.raw is None


@pytest.mark.parametrize(
    "bad",
    [
        None,
        object(),
        DewarpResult(),
        DewarpResult(message="failed", image=np.zeros((2, 2, 3), np.uint8)),
    ],
)
def test_bad_object(monkeypatch, frames, bad):
    monkeypatch.setattr(pipeline, "dewarp_document", Mock(return_value=bad))
    assert recover(frames[:1], Options(mode="dewarp")).status == "INVALID_DEWARP"


def test_backend_error_is_not_contract_error(monkeypatch, frames):
    monkeypatch.setattr(
        pipeline, "dewarp_document", Mock(side_effect=ValueError("grid backend error"))
    )
    assert recover(frames[:1], Options(mode="dewarp")).status == "PROCESSING_FAILED"


def test_ba_partial(monkeypatch, frames):
    d = output(frames[0])
    d.valid_mask = None
    monkeypatch.setattr(pipeline, "dewarp_document", Mock(return_value=d))
    r = recover(frames, Options(order="BA"))
    assert r.status == "INVALID_DEWARP" and r.partial and not r.success
    assert assert_fusion_result(r.fusion).success and r.fusion.image is not None
    assert r.image is r.raw is None


@pytest.mark.parametrize(
    ("ref", "count", "status"),
    [(0, 3, "INVALID_DEWARP"), (1, 3, "success"), (1, 2, "INSUFFICIENT_FRAMES")],
)
def test_ab_rejection(monkeypatch, frames, ref, count, status):
    seq = [frames[0], *frames][:count]
    outputs = [output(a) for a in seq]
    outputs[0].valid_mask = outputs[0].valid_mask.astype(np.uint8)
    backend = Mock(side_effect=outputs)
    monkeypatch.setattr(pipeline, "dewarp_document", backend)
    r = recover(seq, Options(order="AB", reference_index=ref))
    assert set(r.rejected) == {0} and r.rejected[0]
    assert backend.call_count == (1 if ref == 0 else count)
    if status == "success":
        assert (
            r.success
            and r.frame_indices == [1, 2]
            and r.diagnostics["fusion_inputs"] == [1, 2]
        )
    else:
        assert r.status == status and r.fusion is None and r.image is None


@pytest.mark.parametrize(
    "mode,order", [("dewarp", "BA"), ("joint", "BA"), ("joint", "AB")]
)
def test_valid_outputs(monkeypatch, frames, mode, order):
    monkeypatch.setattr(pipeline, "dewarp_document", lambda a, **kw: output(a))
    r = recover(
        frames[:1] if mode == "dewarp" else frames, Options(mode=mode, order=order)
    )
    assert r.success and r.image is not None and r.valid_mask.any()
