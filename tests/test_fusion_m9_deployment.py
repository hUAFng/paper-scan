from zipfile import ZipFile

import pytest

from experiments.fusion.m8_web.space_entry import initialize
from experiments.fusion.m9_deployment import package_studio, studio


def test_public_archive(tmp_path):
    target = tmp_path / "studio.zip"
    package_studio.build(target)
    with ZipFile(target) as z:
        assert z.testzip() is None
        assert "app/__init__.py" not in z.namelist()
        for name in z.namelist():
            assert name in {
                "README.md",
                "models/README.md",
                "UVDoc-LICENSE",
                "app.py",
                "requirements.txt",
            } or (
                name.startswith(("core/", "experiments/fusion/m8_web/"))
                and name.endswith(".py")
            )
        assert b"gradio==6.29.1" in z.read("requirements.txt")
        assert b"entry_file: app.py" in z.read("README.md")
        assert z.read("app.py") == (package_studio.HERE / "studio.py").read_bytes()


def test_checksum_failure(tmp_path):
    folder = tmp_path / "models" / "uvdoc-grid"
    folder.mkdir(parents=True)
    (folder / "UVDoc_grid.onnx").write_bytes(b"bad")
    with pytest.raises(RuntimeError, match="checksum"):
        initialize(tmp_path)


def test_no_model():
    assert studio.compute(False, "联合恢复", "平均", "UVDoc", "AB · 先展平")[
        0
    ].startswith("DEPENDENCY_MISSING")


@pytest.mark.parametrize("bad", ["legacy", None, [], b"image"])
def test_enums_only(bad):
    assert studio.compute(True, bad, "平均", "传统", "BA · 先融合") == (
        "INVALID_INPUT",
        None,
        None,
        None,
    )


def test_studio_events():
    demo = studio.build(False, "offline")
    components = {c["id"]: c for c in demo.config["components"]}
    events = [e for e in demo.config["dependencies"] if e["backend_fn"]]
    assert len(events) == 1
    assert [components[i]["type"] for i in events[0]["inputs"]] == ["radio"] * 4
    assert all(
        not c["props"]["interactive"]
        for c in components.values()
        if c["type"] == "image"
    )


def test_history():
    page = studio.evaluation()
    assert all(
        value in page for value in ("18.88", "30.78", "7706", "7.56755", "10.69")
    )
