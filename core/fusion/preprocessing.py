"""Map stored pixel centres into a shared canvas, without enhancing the frames."""

from pathlib import Path

import cv2 as cv
import numpy as np


def orientation(data):
    """Read IFD0 orientation from TIFF or EXIF-prefixed TIFF."""
    b = data.removeprefix(b"Exif\0\0")
    if b[:2] not in (b"II", b"MM"):
        return 1

    def num(i, size=2):
        return int.from_bytes(b[i : i + size], "little" if b[:2] == b"II" else "big")

    start = num(4, 4)
    for i in range(start + 2, min(len(b) - 11, start + 2 + 12 * num(start)), 12):
        if num(i) == 274 and num(i + 2) == 3 and num(i + 8) in range(1, 9):
            return num(i + 8)
    return 1


def read_frame(path):
    buf = np.fromfile(path, np.uint8)
    flags = cv.IMREAD_COLOR | cv.IMREAD_IGNORE_ORIENTATION
    if hasattr(cv, "imdecodeWithMetadata"):
        a, types, meta = cv.imdecodeWithMetadata(buf, flags)
        code = next(
            (
                orientation(x.tobytes())
                for t, x in zip(types, meta)
                if t == cv.IMAGE_METADATA_EXIF
            ),
            1,
        )
    else:
        a = cv.imdecode(buf, flags)
        code = orientation(b"Exif\0\0" + buf.tobytes().partition(b"Exif\0\0")[2])
    if a is None:
        raise ValueError(str(path))
    h, w = a.shape[:2]
    # Oriented coordinates are a signed permutation plus a corner offset.
    axes = [(1, 2), (-1, 2), (-1, -2), (1, -2), (2, 1), (-2, 1), (-2, -1), (2, -1)][
        code - 1
    ]
    T = np.eye(3)
    for i, k in enumerate(axes):
        T[i] = np.eye(3)[abs(k) - 1] * np.sign(k)
        if k < 0:
            T[i, 2] = (w, h)[abs(k) - 1] - 1
    return a, T, code


def prepare(paths, reference_index=0, long_side=1200):
    paths = list(map(Path, paths))
    if not 0 <= reference_index < len(paths) or long_side < 1:
        raise ValueError("canvas")

    def load(p):
        a, T, code = read_frame(p)
        h, w = a.shape[:2]
        if code >= 5:
            h, w = w, h
        return a, T, code, h, w

    ref = load(paths[reference_index])
    rh, rw = ref[-2:]
    scale = min(1, long_side / max(rh, rw))
    H, W = max(1, round(rh * scale)), max(1, round(rw * scale))
    images, masks, records = [], [], []
    for i, p in enumerate(paths):
        a, T, code, h, w = ref if i == reference_index else load(p)
        turn = (h > w) != (rh > rw) and min(
            max(w, h) / min(w, h), max(rh, rw) / min(rh, rw)
        ) > 1.1
        if turn:
            # Resolve aspect mismatch only. SIFT still estimates residual rotation.
            T = np.array([[0, -1, h - 1], [1, 0, 0], [0, 0, 1]]) @ T
            h, w = w, h
        s = min(W / w, H / h)
        M = (
            np.array(
                [
                    [s, 0, (W - 1 - s * (w - 1)) / 2],
                    [0, s, (H - 1 - s * (h - 1)) / 2],
                    [0, 0, 1],
                ]
            )
            @ T
        )
        images.append(cv.warpPerspective(a, M, (W, H), borderMode=cv.BORDER_REPLICATE))
        mask = cv.warpPerspective(
            np.ones(a.shape[:2], np.uint8), M, (W, H), flags=cv.INTER_NEAREST
        ).astype(bool)
        images[-1][~mask] = 0
        masks.append(mask)
        records.append(
            {
                "index": i,
                "file": p.name,
                "shape": a.shape,
                "exif": code,
                "extra_clockwise": 90 * int(turn),
                "matrix": M.tolist(),
            }
        )
    return images, masks, records
