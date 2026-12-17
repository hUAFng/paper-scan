from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from experiments.fusion.m8_web import web_backend
from experiments.fusion.m8_web.web_app import _render, build_app


def _image(path: Path, value: int = 245) -> Path:
    assert cv2.imwrite(str(path), np.full((32, 48, 3), value, np.uint8))
    return path


def test_upload_validation_checks_count_and_creates_private_copy(tmp_path, monkeypatch):
    monkeypatch.setattr(web_backend, "UPLOAD_ROOT", tmp_path / "private")
    p = _image(tmp_path / "frame.png")
    safe, temp = web_backend.validate_and_copy([p], multiple=False)
    try:
        assert safe[0].parent.parent == tmp_path / "private"
        assert safe[0].read_bytes() == p.read_bytes()
    finally:
        temp.cleanup()
    with pytest.raises(ValueError, match="单帧模式"):
        web_backend.validate_and_copy([p, p], multiple=False)
    with pytest.raises(ValueError, match="2至8张"):
        web_backend.validate_and_copy([p], multiple=True)


def test_upload_validation_rejects_bad_image(tmp_path, monkeypatch):
    monkeypatch.setattr(web_backend, "UPLOAD_ROOT", tmp_path / "private")
    p = tmp_path / "not-image.png"
    p.write_bytes(b"not a real image")
    with pytest.raises((ValueError, OSError)):
        web_backend.validate_and_copy([p], multiple=False)


def test_task_runs_real_legacy_pipeline_and_cleans_upload_copy(monkeypatch):
    source = Path("data/raw/1_shadow.jpg")
    monkeypatch.setattr(web_backend, "UPLOAD_ROOT", Path(__import__("tempfile").gettempdir()) / "m8-test-private")
    out = web_backend.run_task([source], mode="legacy")
    assert out["ok"] is True
    assert out["raw"].shape[:2] == (1211, 938)
    assert not list(web_backend.UPLOAD_ROOT.iterdir())
    exported = out["downloads"]["raw"]
    assert Path(exported).is_file()
    assert "data" not in json_text(out["diagnostics"])


def test_failure_render_clears_old_outputs():
    rendered = _render([], "fusion", "weighted", "traditional", "BA", 1,
                       1200, 1.0, 0, 0, False, "原色恢复", False)
    assert len(rendered) == 20
    assert "INSUFFICIENT_INPUT" in rendered[0] or "请先上传" in rendered[0]
    assert all(item is None for item in rendered[1:10])
    assert all(item is None for item in rendered[12:18])


def test_web_app_builds_six_navigation_pages():
    app = build_app()
    assert len(app.config["components"]) > 40


def json_text(value):
    import json

    return json.dumps(value, ensure_ascii=False)
