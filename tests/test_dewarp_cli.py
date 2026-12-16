"""端到端入口测试：CLI/scan_one 的展平开关、输出目录与批量处理。"""

from __future__ import annotations

import json

import cv2
import numpy as np
import pytest

import app as app_pkg
import core.quad
from app import cli
from core.dewarp import uvdoc
from core.scan import PipelineFailure, run_pipeline

WEIGHTS_AVAILABLE = uvdoc.MODEL_PATH.is_file()
try:
    import onnxruntime  # noqa: F401
except ImportError:
    HAS_ONNXRUNTIME = False
else:
    HAS_ONNXRUNTIME = True


def _curved_page() -> np.ndarray:
    img = np.full((400, 600, 3), 255, np.uint8)
    xs = np.arange(60, 540)
    for y0 in (80, 150, 220, 290, 360):
        ys = np.rint(y0 + 30.0 * np.sin(np.pi * (xs - 60) / 480.0)).astype(int)
        for x, y in zip(xs, ys):
            img[y - 3 : y + 4, x] = 0
    return img


def _write_png(path, img) -> None:
    ok, buf = cv2.imencode(".png", img)
    assert ok
    buf.tofile(str(path))


def _fake_detect(bgr, scale=None):
    return {
        "status": "ok",
        "corners": np.float32([[0, 0], [1, 0], [1, 1], [0, 1]]),
        "clusters": 4,
        "candidates": 4,
        "area": 1.0,
        "cov_min": 1.0,
        "cov_avg": 1.0,
        "score": 1.0,
    }


@pytest.fixture
def curved_file(tmp_path):
    path = tmp_path / "curved.png"
    _write_png(path, _curved_page())
    return path


class TestInputEnumeration:
    def test_all_images_when_limit_none(self, tmp_path):
        for i in range(7):
            _write_png(tmp_path / f"{i}.png", np.zeros((4, 4, 3), np.uint8))
        files, ignored = app_pkg.iter_inputs(tmp_path, limit=None)
        assert len(files) == 7
        assert ignored == 0

    def test_default_limit_keeps_five(self, tmp_path):
        for i in range(7):
            _write_png(tmp_path / f"{i}.png", np.zeros((4, 4, 3), np.uint8))
        files, ignored = app_pkg.iter_inputs(tmp_path)
        assert len(files) == 5
        assert ignored == 2


class TestOptions:
    def test_shrink_requires_model(self, tmp_path):
        target = tmp_path / "x.png"
        target.write_bytes(b"x")
        rc = cli.main(
            [str(target), "--no-gui", "--dewarp", "traditional", "--shrink", "1.12"]
        )
        assert rc == 2

    def test_out_requires_no_gui(self, tmp_path):
        target = tmp_path / "x.png"
        target.write_bytes(b"x")
        rc = cli.main([str(target), "--out", str(tmp_path / "out")])
        assert rc == 2

    @pytest.mark.parametrize("bad", ["0", "-1", "nan", "inf"])
    def test_model_shrink_must_be_positive_finite(self, tmp_path, bad):
        target = tmp_path / "x.png"
        target.write_bytes(b"x")
        rc = cli.main(
            [str(target), "--no-gui", "--dewarp", "model", "--shrink", bad]
        )
        assert rc == 2


class TestScanOne:
    def test_forwards_dewarp_and_shrink(self, tmp_path, monkeypatch):
        captured = {}

        def fake_run_pipeline(path, **kwargs):
            captured.update(kwargs)
            return np.zeros((8, 8), np.uint8)

        monkeypatch.setattr(app_pkg, "run_pipeline", fake_run_pipeline)
        img, info = app_pkg.scan_one(
            tmp_path / "x.png", dewarp="model", shrink=1.12
        )
        assert img is not None
        assert captured["dewarp"] == "model"
        assert captured["dewarp_shrink"] == 1.12
        assert info == {}

    def test_pipeline_failure_maps_to_dewarp_error(self, tmp_path, monkeypatch):
        def fail(*args, **kwargs):
            raise PipelineFailure("dewarp", "展平失败：文字行不足")

        monkeypatch.setattr(app_pkg, "run_pipeline", fail)
        img, info = app_pkg.scan_one(tmp_path / "x.png", dewarp="traditional")
        assert img is None
        assert info["error"] == "dewarp"
        assert "文字行不足" in info["error_detail"]

    def test_meta_includes_dewarp_block(self):
        img = np.zeros((8, 8), np.uint8)
        info = {"dewarp": {"method": "traditional", "success": True}}
        meta = app_pkg.build_meta("x.png", img, info)
        assert meta["dewarp"] == info["dewarp"]


class TestPipelineIntegration:
    def test_dewarp_before_enhance_returns_gray(self, curved_file):
        info = {}
        img = run_pipeline(
            curved_file,
            corners=[[0, 0], [1, 0], [1, 1], [0, 1]],
            width=1440,
            out_long=None,
            mode="gray",
            k=0,
            auto=False,
            info=info,
            dewarp="traditional",
        )
        assert img.ndim == 2
        assert info["dewarp"]["method"] == "traditional"
        assert info["dewarp"]["success"] is True
        assert info["dewarp"]["diagnostics"]["text_lines_used"] >= 3


class TestCliEndToEnd:
    def test_traditional_end_to_end(self, curved_file, tmp_path, monkeypatch):
        monkeypatch.setattr(core.quad, "detect_page", _fake_detect)
        out = tmp_path / "out"
        rc = cli.main(
            [
                str(curved_file),
                "--no-gui",
                "--dewarp",
                "traditional",
                "--out",
                str(out),
            ]
        )
        assert rc == 0
        png = out / curved_file.stem / "result.png"
        assert png.is_file()
        meta = json.loads(png.with_suffix(".json").read_text(encoding="utf-8"))
        assert meta["dewarp"]["method"] == "traditional"
        assert meta["dewarp"]["success"] is True
        assert len(meta["shape"]) == 2

    def test_default_path_has_no_dewarp_meta(
        self, curved_file, tmp_path, monkeypatch
    ):
        monkeypatch.setattr(core.quad, "detect_page", _fake_detect)
        out = tmp_path / "out"
        rc = cli.main([str(curved_file), "--no-gui", "--out", str(out)])
        assert rc == 0
        meta = json.loads(
            (out / curved_file.stem / "result.json").read_text(encoding="utf-8")
        )
        assert "dewarp" not in meta

    def test_dewarp_failure_is_skipped_not_faked(
        self, tmp_path, monkeypatch, capsys
    ):
        monkeypatch.setattr(core.quad, "detect_page", _fake_detect)
        blank = tmp_path / "blank.png"
        _write_png(blank, np.full((400, 600, 3), 255, np.uint8))
        out = tmp_path / "out"
        rc = cli.main(
            [
                str(blank),
                "--no-gui",
                "--dewarp",
                "traditional",
                "--out",
                str(out),
            ]
        )
        assert rc == 1
        assert not (out / blank.stem / "result.png").exists()
        printed = capsys.readouterr().out
        assert "reason=dewarp" in printed
        assert "展平失败" in printed

    def test_all_processes_every_image(self, curved_file, tmp_path, monkeypatch):
        monkeypatch.setattr(core.quad, "detect_page", _fake_detect)
        src_dir = tmp_path / "src"
        src_dir.mkdir()
        for i in range(6):
            _write_png(src_dir / f"{i}.png", _curved_page())
        out = tmp_path / "out"
        rc = cli.main(
            [str(src_dir), "--no-gui", "--dewarp", "traditional", "--all", "--out", str(out)]
        )
        assert rc == 0
        assert len(list(out.glob("*/result.png"))) == 6

    def test_cli_forwards_model_shrink(self, tmp_path, monkeypatch):
        target = tmp_path / "x.png"
        _write_png(target, np.zeros((8, 8, 3), np.uint8))
        captured = {}

        def fake_scan(path, *, dewarp=None, shrink=1.0):
            captured.update(dewarp=dewarp, shrink=shrink)
            return np.zeros((8, 8), np.uint8), {"source": "auto"}

        monkeypatch.setattr(cli, "scan_one", fake_scan)
        out = tmp_path / "out"
        rc = cli.main(
            [
                str(target),
                "--no-gui",
                "--dewarp",
                "model",
                "--shrink",
                "1.12",
                "--out",
                str(out),
            ]
        )
        assert rc == 0
        assert captured == {"dewarp": "model", "shrink": 1.12}


@pytest.mark.skipif(
    not (WEIGHTS_AVAILABLE and HAS_ONNXRUNTIME),
    reason="UVDoc 权重或 onnxruntime 缺失",
)
def test_model_end_to_end(tmp_path, monkeypatch):
    monkeypatch.setattr(core.quad, "detect_page", _fake_detect)
    path = tmp_path / "curved.png"
    _write_png(path, _curved_page())
    out = tmp_path / "out"
    rc = cli.main(
        [
            str(path),
            "--no-gui",
            "--dewarp",
            "model",
            "--shrink",
            "1.12",
            "--out",
            str(out),
        ]
    )
    assert rc == 0
    meta = json.loads((out / path.stem / "result.json").read_text(encoding="utf-8"))
    assert meta["dewarp"]["method"] == "model"
    assert meta["dewarp"]["shrink"] == 1.12
    assert meta["dewarp"]["success"] is True
