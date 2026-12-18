import io

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient
from PIL import Image

from experiments.fusion.m91_upload import server as s

client = TestClient(s.create(False, "offline"))
URL = "/restore?source=upload&mode=fusion&fusion=weighted&dewarp=traditional&order=BA"


def post(sizes, body=b"", url=URL):
    return client.post(
        url,
        content=body,
        headers={"content-type": "application/octet-stream", "x-frame-sizes": sizes},
    )


@pytest.mark.parametrize(
    "sizes", ["", "1", "1,1,1,1,1,1", "0,2", "10000001,1", "1,2", "a,b", "1,1"]
)
def test_invalid(sizes):
    assert post(sizes, b"xx").status_code == 400


def test_busy():
    with s.GATE:
        assert post("").status_code == 429


def test_mode():
    assert post("1,1", b"xx", URL.replace("fusion&", "dewarp&")).status_code == 400
    assert (
        post(
            "1,1",
            b"xx",
            URL.replace("mode=fusion", "mode=joint").replace("traditional", "model"),
        ).status_code
        == 503
    )


def image(fmt="PNG", size=(100, 80), orientation=1):
    out = io.BytesIO()
    exif = Image.Exif()
    exif[274] = orientation
    Image.new("RGB", size, "white").save(out, fmt, exif=exif)
    return out.getvalue()


@pytest.mark.parametrize("fmt", ["PNG", "JPEG", "WEBP"])
def test_normalization(fmt):
    im = Image.open(io.BytesIO(s.normalize(image(fmt, (2400, 1600), 6))))
    assert im.size == (800, 1200)
    assert not im.getexif()


def test_large(monkeypatch):
    data = image(size=(5000, 4001))
    monkeypatch.setattr(Image.Image, "thumbnail", lambda *a: pytest.fail("decoded"))
    with pytest.raises(s.Invalid, match="2000"):
        s.normalize(data)


def test_refusal(tmp_path, monkeypatch):
    monkeypatch.setattr(s.tempfile, "tempdir", str(tmp_path))
    data = image(size=(640, 480))
    first = s.examples("fusion")[0]
    res = post(f"{len(first)},{len(data)}", first + data).json()
    assert res["status"] == "REGISTRATION_FAILED"
    assert not res["ok"] and res["status"] not in (
        "PROCESSING_FAILED",
        "INVALID_UPLOAD",
    )
    assert "raw" not in res
    assert not list(tmp_path.iterdir())


def test_type_and_size():
    for data in (image("BMP"), b"x" * 10000001, image("JPEG")[:-80]):
        with pytest.raises(s.Invalid):
            s.normalize(data)


def test_page():
    html = client.get("/").text
    assert "M5" in html and "自定义文档图片" in html
