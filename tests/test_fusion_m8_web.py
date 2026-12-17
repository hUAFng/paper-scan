from __future__ import annotations

import builtins
import io
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from experiments.fusion.m8_web import web_backend
from experiments.fusion.m8_web.web_app import (
    build_app,
    clear_dewarp_page,
    clear_fusion_page,
    clear_standard_page,
    empty_outputs,
    render,
    render_dewarp_page,
    render_fusion_page,
    render_standard_page,
    select_preview,
)


def _png_bytes(width: int = 48, height: int = 32, value: int = 245) -> bytes:
    image = Image.fromarray(np.full((height, width, 3), value, np.uint8))
    stream = io.BytesIO()
    image.save(stream, format="PNG")
    return stream.getvalue()


def _redirect_runtime(monkeypatch, tmp_path):
    monkeypatch.setattr(web_backend, "UPLOAD_ROOT", tmp_path / "uploads")
    monkeypatch.setattr(web_backend, "OUTPUT_ROOT", tmp_path / "outputs")


def test_binary_upload_validation_copies_to_private_temp_folder(tmp_path, monkeypatch):
    _redirect_runtime(monkeypatch, tmp_path)
    payload = _png_bytes()
    safe, temp = web_backend.validate_and_copy(payload, multiple=False)
    try:
        assert safe[0].parent.parent == tmp_path / "uploads"
        assert safe[0].read_bytes() == payload
    finally:
        temp.cleanup()

    with pytest.raises(ValueError, match="上传数据无效"):
        web_backend.validate_and_copy([tmp_path / "server-secret.png"], multiple=False)
    with pytest.raises(ValueError, match="2至8张"):
        web_backend.validate_and_copy([payload], multiple=True)
    with pytest.raises(ValueError, match="单帧模式"):
        web_backend.validate_and_copy([payload, payload], multiple=False)


def test_binary_upload_validation_rejects_corrupt_and_animated_files(tmp_path, monkeypatch):
    _redirect_runtime(monkeypatch, tmp_path)
    with pytest.raises(ValueError, match="损坏"):
        web_backend.validate_and_copy(b"not an image", multiple=False)

    stream = io.BytesIO()
    Image.new("RGB", (8, 8), "white").save(
        stream, format="GIF", save_all=True, append_images=[Image.new("RGB", (8, 8), "black")]
    )
    with pytest.raises(ValueError, match="支持的图片格式"):
        web_backend.validate_and_copy(stream.getvalue(), multiple=False)


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("mode", "oops", "模式"),
        ("fusion", "oops", "融合方法"),
        ("dewarp", "oops", "展平方法"),
        ("order", "ABBA", "处理顺序"),
        ("reference", 1.5, "参考帧"),
        ("reference", float("nan"), "参考帧"),
        ("long_side", 1200.5, "工作长边"),
        ("long_side", float("inf"), "工作长边"),
        ("width", 800.5, "必须为整数"),
        ("height", -1, "不能为负数"),
        ("width", 2401, "超过上限"),
        ("shrink", float("nan"), "有限数"),
        ("shrink", 1.2, "只有 UVDoc"),
        ("display", "other", "显示模式"),
        ("ocr", False, "OCR"),
        ("rotate180", 1, "布尔值"),
    ],
)
def test_api_parameters_are_strictly_validated(field, value, message):
    args = {
        "mode": "joint", "fusion": "weighted", "dewarp": "traditional", "order": "BA",
        "reference": 1, "long_side": 1200, "shrink": 1.0, "width": 0, "height": 0,
        "rotate180": False, "display": "原色恢复", "ocr": "不执行", "file_count": 2,
    }
    args[field] = value
    assert message in web_backend.validate_options(**args)


def test_outputs_clear_all_component_types():
    cleared = empty_outputs()
    assert len(cleared) == 25
    assert all(item is None for item in cleared[1:10])
    assert cleared[10:14] == ([], [], [], [])
    assert cleared[14:16] == ("{}", "{}")
    assert all(item is None for item in cleared[16:23])
    assert cleared[23:] == ("", None)


def test_preview_switch_uses_cached_values_without_pipeline_call(monkeypatch):
    raw = np.zeros((2, 3, 3), np.uint8)
    enhanced = np.ones((2, 3, 3), np.uint8)
    monkeypatch.setattr(web_backend, "run_task", lambda *args, **kwargs: pytest.fail("pipeline rerun"))
    assert select_preview(raw, enhanced, "原色恢复") is raw
    assert select_preview(raw, enhanced, "增强结果") is enhanced


def test_ocr_off_does_not_import_or_initialize_engine(monkeypatch, tmp_path):
    _redirect_runtime(monkeypatch, tmp_path)
    real_import = builtins.__import__

    def guarded_import(name, *args, **kwargs):
        if name == "rapidocr":
            pytest.fail("OCR engine imported while OCR is disabled")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded_import)
    out = web_backend.run_task(Path("data/raw/1_shadow.jpg").read_bytes(), mode="legacy", ocr="不执行")
    assert out["ok"] is True
    assert out["ocr_text"] == ""
    assert out["diagnostics"]["ocr"] == "未请求 OCR"


def test_successful_task_creates_outputs_and_cleans_upload_copy(monkeypatch, tmp_path):
    _redirect_runtime(monkeypatch, tmp_path)
    payload = Path("data/raw/1_shadow.jpg").read_bytes()
    out = web_backend.run_task(payload, mode="legacy")
    assert out["ok"] is True
    assert out["raw"].shape[:2] == (1211, 938)
    assert list(web_backend.UPLOAD_ROOT.iterdir()) == []
    assert Path(out["downloads"]["raw"]).is_file()
    assert "D:\\\\paper-scan" not in json.dumps(out["diagnostics"])


def test_render_failure_clears_stale_result_values():
    rendered = render([], mode="fusion")
    assert len(rendered) == 25
    assert "INVALID_INPUT" in rendered[0]
    assert all(item is None for item in rendered[1:10])
    assert rendered[10:14] == ([], [], [], [])
    assert rendered[23:] == ("", None)


def test_page_specific_callbacks_clear_and_return_matching_output_counts():
    assert len(clear_standard_page()) == 7
    assert len(clear_dewarp_page()) == 10
    assert len(clear_fusion_page()) == 13
    assert len(render_standard_page([], "原有灰度扫描")) == 7
    assert len(render_dewarp_page([], "traditional")) == 10
    assert len(render_fusion_page([], "weighted", 1)) == 13


def test_weight_maps_keep_fixed_zero_to_one_scale():
    valid = np.ones((3, 3), dtype=bool)
    dark = web_backend._weight_map(np.full((3, 3), 0.2, np.float32), valid, "x")[0]
    bright = web_backend._weight_map(np.full((3, 3), 0.8, np.float32), valid, "x")[0]
    assert not np.array_equal(dark, bright)


def test_risk_overlay_keeps_invalid_and_unreliable_semantics_separate():
    image = np.zeros((30, 30, 3), np.uint8)
    valid = np.ones((30, 30), bool)
    valid[10, 10] = False
    unreliable = np.zeros((30, 30), bool)
    unreliable[10, 10] = True
    unreliable[20, 20] = True
    overlay = web_backend._mask_overlay(image, valid, unreliable, None, opacity=0.5)
    assert tuple(overlay[10, 10]) == (55, 55, 55)
    assert tuple(overlay[20, 20]) == (110, 17, 22)


def test_expired_task_files_are_removed_without_touching_recent_files(tmp_path, monkeypatch):
    _redirect_runtime(monkeypatch, tmp_path)
    old = web_backend.OUTPUT_ROOT / "old-task"
    recent = web_backend.OUTPUT_ROOT / "recent-task"
    old.mkdir(parents=True)
    recent.mkdir()
    (old / "ocr.txt").write_text("secret", encoding="utf-8")
    (recent / "image.png").write_bytes(b"png")
    import os
    import time

    past = time.time() - 7200
    os.utime(old, (past, past))
    removed = web_backend.cleanup_expired_outputs(max_age_seconds=3600)
    assert removed == 1
    assert not old.exists()
    assert recent.exists()


def test_web_app_builds_six_pages_and_all_heavy_callbacks_share_concurrency():
    app = build_app()
    tabs = [c for c in app.config["components"] if c.get("type") == "tabitem"]
    assert len(tabs) == 6
    heavy_events = [
        event for event in app.fns.values()
        if event.concurrency_id == "paper-scan-heavy-recovery"
    ]
    assert len(heavy_events) == 7
    assert all(event.concurrency_limit == 1 for event in heavy_events)


def test_app_has_no_explicit_shared_private_path_allowlist():
    import inspect

    from experiments.fusion.m8_web import web_app

    source = inspect.getsource(web_app)
    assert "allowed_paths=" not in source
    assert "share=False" in source


def test_joint_parameters_and_report_sources(monkeypatch):
    from experiments.fusion.m8_web import web_app

    monkeypatch.setattr(web_app, "render", lambda files, **kwargs: kwargs)
    args = web_app.joint_callback([], "weighted","model","AB",2,800,1,0,0,False,"原色恢复","不执行",True,True,True,.45)
    assert (args["mode"],args["reference"],args["order"]) == ("joint",2,"AB")
    records = web_app.EVALUATION_DATA
    for key,cer in (("m5_raw_fullpage_cer_percent",15.74),("m7_e06_fullpage_cer_percent",20.66)):
        assert records[key]["methods"][0].get("cer",records[key]["methods"][0].get("raw")) == cer
        assert str(cer) in (Path("experiments/fusion") / records[key]["source"]).read_text(encoding="utf-8")


@pytest.mark.parametrize("setting", ["识别原色结果", "识别增强结果"])
def test_ocr_source(monkeypatch, tmp_path, setting):
    import sys
    from types import SimpleNamespace

    from experiments.fusion.m8_web.examples import examples

    seen = []
    def recognize(image):
        seen.append(image.copy())
        return SimpleNamespace(txts=["demo"],elapse=1)
    monkeypatch.setitem(sys.modules,"rapidocr",SimpleNamespace(RapidOCR=lambda:recognize))
    monkeypatch.setattr(web_backend,"_OCR_ENGINE",None)
    monkeypatch.setattr(web_backend,"OUTPUT_ROOT",tmp_path)
    out = web_backend.run_task(examples("fusion",2),mode="fusion",long_side=600,ocr=setting)
    assert out["ok"] and out["ocr_text"] == "demo"
    assert np.array_equal(seen[0][:,:,::-1],out["raw" if "原色" in setting else "enhanced"])
