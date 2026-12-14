import cv2 as cv
import numpy as np

from core.fusion.preprocessing import orientation, prepare


def test_letterbox(tmp_path):
    paths = [tmp_path / f"{i}.png" for i in range(2)]
    a = np.full((200, 100, 3), 130, np.uint8)
    cv.imwrite(str(paths[0]), a)
    cv.imwrite(str(paths[1]), np.full((90, 120, 3), 80, np.uint8))
    images, m, r = prepare(paths, long_side=100)
    assert images[1].shape == (100, 50, 3) and not m[1][0].any()
    assert r[1]["extra_clockwise"] == 90 and m[1][50, 25]
    M = np.array(r[1]["matrix"])
    assert np.allclose(M @ [59.5, 44.5, 1], [24.5, 49.5, 1])
    assert np.allclose(np.linalg.svd(M[:2, :2], compute_uv=False), 50 / 90)


def test_exif():
    assert (
        orientation(bytes.fromhex("49492a00080000000100120103000100000006000000")) == 6
    )


def test_real_jpeg_orientation_once(tmp_path):
    a = np.zeros((32, 48, 3), np.uint8)
    a[:16] = 255
    b = cv.imencode(".jpg", a)[1].tobytes()
    exif = b"Exif\0\0" + bytes.fromhex(
        "49492a0008000000010012010300010000000600000000000000"
    )
    p = tmp_path / "portrait.jpg"
    p.write_bytes(
        b[:2] + b"\xff\xe1" + (len(exif) + 2).to_bytes(2, "big") + exif + b[2:]
    )
    frames, _, meta = prepare([p, p])
    assert frames[0].shape == (48, 32, 3) and meta[0]["exif"] == 6
    assert frames[0][:, 24:].mean() > 250 and frames[0][:, :8].mean() < 5
