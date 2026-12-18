"""Generated text and controlled stress cases, never used as real E06 photos."""

import cv2 as cv
import numpy as np

from app import scan_one
from experiments.fusion.m5_final_evaluation.common import dump

from .audit import new
from .experiment import run, save


def cases():
    a = np.full((400, 540, 3), 50, np.uint8)
    a[20:380, 30:510] = 245
    rng = np.random.default_rng(7)
    for j in range(10):
        s = f"PaperScan {j} " + str(rng.integers(100000, 999999)) + "   Test page"
        cv.putText(a, s, (49, 58 + 32 * j), 0, 0.72, (25, 25, 25), 2, cv.LINE_AA)
    y, x = np.indices(a.shape[:2], dtype=np.float32)

    def curve(k):
        return cv.remap(
            a,
            x,
            y - k * np.sin(np.pi * (x - 30) / 480),
            cv.INTER_LINEAR,
            borderMode=cv.BORDER_REPLICATE,
        )

    b = curve(18)
    xs = [152, 370, 261]
    shadow = [
        (b * (1 - 0.55 * np.exp(-(((x - i) / 65) ** 2)))[..., None]).astype(np.uint8)
        for i in xs
    ]
    glare = [
        np.clip(
            b.astype(float)
            + 245 * np.exp(-((x - i) ** 2 + (y - 154) ** 2) / 2300)[..., None],
            0,
            255,
        ).astype(np.uint8)
        for i in xs
    ]
    blocked = [
        cv.rectangle(t.copy(), (135, 125), (260, 197), (10, 10, 10), -1) for t in shadow
    ]
    return {
        "S01_flat": [a, a],
        "S02_curve": [b, b],
        "S03_shadow": shadow,
        "S04_glare": glare,
        "S05_blocked": blocked,
        "S06_shift": [b, cv.remap(b, x + 0.45, y + 0.25, cv.INTER_LINEAR)],
        "S07_shape": [b, curve(-23), curve(6)],
        "S08_partial": [b, np.full_like(b, 240), b],
    }


if __name__ == "__main__":
    out = new("synthetic")
    sets = cases()
    scans = {}
    for key, frames in sets.items():
        folder = out / key
        folder.mkdir()
        for i, a in enumerate(frames):
            save(folder / f"{i}.png", a)
        img, info = scan_one(folder / "0.png")
        scans[key] = {"ok": img is not None, "reason": info.get("error")}
        if img is not None:
            save(folder / "native.png", img)
    dump(out / "native.json", scans)
    run(out, sets)
