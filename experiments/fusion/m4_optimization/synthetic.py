"""Held-out synthetic test. No real evaluation reference used."""

import importlib

import cv2 as cv
import numpy as np

from core.fusion.blending import blend
from core.fusion.weights import adaptive
from experiments.fusion.adaptive_weights.probe import ssim
from experiments.fusion.adaptive_weights.run import synthetic
from experiments.fusion.m2_baseline.run import panel, save

from .common import dump, folder, frozen


def confusion(pred, truth):
    tp = int((pred & truth).sum())
    fp = int((pred & ~truth).sum())
    fn = int((~pred & truth).sum())
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": tp / max(1, tp + fp),
        "recall": tp / max(1, tp + fn),
        "f1": 2 * tp / max(1, 2 * tp + fp + fn),
        "fpr": fp / max(1, int((~truth).sum())),
    }


def trials(seed):
    rng = np.random.default_rng(seed)
    held = seed != 101
    final = seed in (8671, 9241)
    page = np.full((250, 390, 3), 222, np.uint8)
    for y in range(28, 245, 29 if held else 31):
        s = "".join(
            rng.choice(
                list(
                    "D5rT6Ex8cUonz"
                    if final
                    else "GH23JKmbQ9XYZ"
                    if held
                    else "ABC174lpqw"
                ),
                18,
            )
        )
        cv.putText(
            page,
            s,
            (9, y),
            cv.FONT_HERSHEY_COMPLEX if final else cv.FONT_HERSHEY_DUPLEX if held else 0,
            0.76,
            (24, 24, 24),
            1 if held else 2,
            cv.LINE_AA,
        )
    for name in (
        "shift_0.25",
        "shift_0.75",
        "shift_1.5",
        "shadow",
        "glare",
        "mixed",
        "motion",
        "white_print",
        "clipped",
        "blur",
        "occluded",
        "invalid",
        "conflict",
    ):
        a = page.copy()
        if name == "white_print":
            a[a == 222] = 255
            a[45:146, 44:154] = 24
        frames = [a.copy() for _ in range(3)]
        masks = [np.ones(a.shape[:2], bool) for _ in frames]
        lost = np.zeros_like(masks[0])
        x = int(rng.integers(125, 250))
        yy, xx = np.indices(lost.shape)
        patch = (
            ((xx - x) ** 2 + ((yy - 127) * 0.9) ** 2 < 65**2)
            if held
            else (abs(xx - x) < 60) & (abs(yy - 127) < 62)
        )
        if final:
            patch = (abs(xx - x + 0.28 * (yy - 124)) / 81 + abs(yy - 124) / 94) < 1
        if name.startswith("shift"):
            for i in (1, 2):
                frames[i] = cv.warpAffine(
                    a,
                    np.float32([[1, 0, float(name[6:]) * (-1) ** i], [0, 1, 0]]),
                    (390, 250),
                    borderMode=cv.BORDER_REFLECT,
                )
        if name in ("shadow", "glare", "mixed"):
            for i in (0, 1):
                roi = np.roll(patch, 35 * i, axis=0)
                if name == "shadow" or (name == "mixed" and i == 0):
                    frames[i][roi] //= 2
                else:
                    frames[i][roi] = 255
        if name == "motion":
            frames[0][patch] = cv.blur(a, (11, 1))[patch]
            frames[1][patch] = cv.blur(a, (7, 1))[patch]
        if name in ("clipped", "occluded", "invalid", "blur"):
            lost = patch
            for b, m in zip(frames, masks):
                if name == "invalid":
                    m[patch] = False
                elif name == "blur":
                    b[patch] = cv.GaussianBlur(a, (0, 0), 4)[patch]
                else:
                    b[patch] = 255 if name == "clipped" else 52
        if name == "conflict":
            frames[2][patch] = np.roll(a, 10, axis=1)[patch]
        yield name, a, frames, masks, lost


def score(a, y, valid):
    delta = cv.absdiff(a, y)
    # Evaluate holes separately. In this trial only invalid lacks a full canvas.
    return {
        "mae": delta[valid].mean(),
        "ink": delta[valid & (a[:, :, 0] < 100)].mean(),
        "psnr": cv.PSNR(a, y) if valid.all() else None,
        "ssim": ssim(a, y) if valid.all() else None,
    }


def main():
    root = folder("synthetic")
    frozen(root)
    prior = importlib.import_module("m3.core.fusion.weights").adaptive
    synthetic(root / "repeat")
    inputs = [cv.imread(str(root / "repeat" / f"input_{i}.png")) for i in range(3)]
    truth = cv.imread(str(root / "repeat" / "lost.png"), 0) > 0
    masks = [np.ones_like(truth)] * 3
    old = prior(inputs, masks)
    new = adaptive(inputs, masks)
    k = np.minimum.reduce([q["clip"] for q in old[4]["quality"]])
    risks = {
        "M3": old[3],
        "threshold90": k > 0.9,
        "threshold50": k > 0.5,
        "dilate": cv.dilate(old[3].astype("uint8"), np.ones((15, 15), np.uint8)) > 0,
        "M4": new[3],
    }
    risk = {name: confusion(b, truth) for name, b in risks.items()}
    dump(root / "thresholds.json", risk)
    panel(
        root / "risk.png",
        [
            (
                name,
                np.stack([b & ~truth, b & truth, truth & ~b], axis=2).astype("uint8")
                * 255,
            )
            for name, b in risks.items()
        ],
        480,
        280,
    )
    print(risk, flush=True)
    for seed in (101, 709, 3127, 8671, 9241):
        data = {}
        for name, a, frames, masks, lost in trials(seed):
            dest = root / str(seed) / name
            dest.mkdir(parents=True)
            save(dest / "truth.png", a)
            save(dest / "lost.png", lost.astype("uint8") * 255)
            for i, (x, m) in enumerate(zip(frames, masks)):
                save(dest / f"input{i}.png", x)
                save(dest / f"valid{i}.png", m.astype("uint8") * 255)
            data[name] = {}
            for method in ("average", "median", "M3", "M4"):
                if method in ("M3", "M4"):
                    y, valid, _, bad, _ = (adaptive if method == "M4" else prior)(
                        frames, masks
                    )
                else:
                    y, valid, _ = blend(frames, masks, method)
                    bad = ~valid
                save(dest / (method + ".png"), y)
                save(dest / (method + "_risk.png"), bad.astype("uint8") * 255)
                data[name][method] = {**score(a, y, valid), **confusion(bad, lost)}
        dump(root / f"{seed}.json", data)
        print(seed, flush=True)


if __name__ == "__main__":
    main()
