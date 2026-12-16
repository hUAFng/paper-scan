"""Independent synthetic checks of background choice and weight exponents."""

from datetime import datetime
from pathlib import Path

import cv2 as cv
import numpy as np

from core.fusion.illumination import background, smooth
from core.fusion.weights import FACTORS, adaptive, combine

from .run import dump, save, synthetic


def ssim(x, y):
    a, b = [cv.cvtColor(i, cv.COLOR_BGR2GRAY).astype(np.float64) for i in (x, y)]

    def g(z):
        return cv.GaussianBlur(z, (11, 11), 1.5)

    u, v = g(a), g(b)
    score = ((2 * u * v + 6.5025) * (2 * (g(a * b) - u * v) + 58.5225)) / (
        (u * u + v * v + 6.5025) * (g(a * a + b * b) - u * u - v * v + 58.5225)
    )
    return float(score[5:-5, 5:-5].mean())


def main(out):
    synthetic(out)
    truth = cv.imread(str(out / "truth.png"))
    ink = truth[:, :, 0] < 100
    m = np.ones_like(ink)
    shadow = truth.copy()
    shadow[:, :250] //= 2
    ideal = np.full(ink.shape, 220, np.float32)
    ideal[:, :250] = 110
    gray = shadow[:, :, 0].astype(np.float32)
    log = {}
    for k, b in [("gaussian", smooth(gray, m, 6)), ("closed", background(gray, m))]:
        log[k] = float(np.abs(b - ideal).mean())
        save(out / (k + ".png"), b.astype("uint8"))
    for k in ["average", "median", "weighted"]:
        log[k + "_ssim"] = ssim(truth, cv.imread(str(out / (k + ".png"))))
    for case in [
        "balanced",
        "two_shadows",
        "blur",
        "shift",
        "color",
        "underexposed",
        "all_blur",
        "all_glare",
        "holes",
    ]:
        frames = [truth.copy() for _ in range(3)]
        masks = [m.copy() for _ in frames]
        if case == "balanced":
            frames = [cv.imread(str(out / f"input_{i}.png")) for i in range(3)]
        if case == "two_shadows":
            frames[0][:, :330] //= 2
            frames[1][:, 160:] //= 2
        if case == "blur":
            frames[0][:, :300] = cv.GaussianBlur(truth, (0, 0), 4)[:, :300]
        if case == "shift":
            frames[0] = np.roll(truth, 1, axis=1)
        if case == "color":
            frames[0][:, :, 1] //= 2
        if case == "underexposed":
            frames[0] //= 12
        if case == "all_blur":
            frames = [cv.GaussianBlur(a, (0, 0), 4) for a in frames]
        if case == "all_glare":
            for a in frames:
                a[70:230, 150:350] = 255
        if case == "holes":
            masks[0][:, :300] = False
        dest = out / case
        dest.mkdir()
        for i, (a, v) in enumerate(zip(frames, masks)):
            save(dest / f"{i}.png", a)
            save(
                dest / f"changed_{i}.png",
                ((a != truth).any(2) | ~v).astype("uint8") * 255,
            )
        _, _, _, bad, diag = adaptive(frames, masks)
        save(dest / "risk.png", bad.astype("uint8") * 255)
        log[case] = {"risk": float(bad.mean())}
        for power in (0, 0.5, 1, 2):
            maps = [{k: d[k] ** power for k in FACTORS} for d in diag["quality"]]
            a, _, _ = combine(frames, masks, maps)
            save(dest / f"power_{power}.png", a)
            err = cv.absdiff(a, truth)
            log[case][str(power)] = {
                "mae": float(err.mean()),
                "ink": float(err[ink].mean()),
                "ssim": ssim(truth, a),
            }
    dump(out / "probe.json", log)
    print(out, log["closed"], log["gaussian"])
    for k, v in log.items():
        if isinstance(v, dict):
            print(
                k,
                [round(z["mae"], 3) for z in list(v.values())[1:]],
                round(v["risk"], 3),
            )


if __name__ == "__main__":
    main(
        Path(__file__).parent
        / "runs"
        / datetime.now().strftime("probe-%Y%m%d-%H%M%S-%f")
    )
